# Guía de iniciante — Fase 2 (Machine Learning)


> Esta guía es para **vos**, que vas a escribir y entrenar el modelo.
> Explica desde cero qué vamos a hacer, por qué, y cómo implementarlo paso a paso
> en este repo (`quant-engine/`). Al final tenés un checklist anti-leakage y un glosario.
>
> **Regla de oro:** en Fase 1 el scorer es determinista (pesos escritos a mano).
> En Fase 2 los pesos los **aprende** el modelo a partir de datos históricos.
> La Fase 1 es el *baseline* contra el que Fase 2 tiene que demostrar que aporta.

---

## 0. Qué vamos a construir (en una frase)

Un **clasificador** (Random Forest) que, mirando solo información disponible hasta la vela `t`,
estima la probabilidad de que en las próximas `H` velas el precio toque una ganancia objetivo
(`+TP`) antes de tocar una pérdida máxima (`-SL`).

Después medimos dos cosas:

1. ¿Supera al scorer de Fase 1? (AUC, retorno)
2. ¿Cuánto se **inflan** las métricas si evaluamos mal (data leakage)? → esto es el hallazgo del artículo.

---

## 1. Ideas de ML explicadas desde cero

### 1.1 Qué es un modelo supervisado

Tenés una tabla con dos partes:

- **X (features)**: columnas con números que describen la situación de una vela `t`
  (RSI, distancia al soporte, volumen, etc.).
- **Y (etiqueta)**: la respuesta correcta para esa vela (`1` = la operación ganó, `0` = perdió).

El modelo aprende una función `f(X) ≈ Y`. Después, cuando llega una vela nueva (sin `Y` conocido),
le pasás su `X` y devuelve una probabilidad entre 0 y 1.

### 1.2 Entrenamiento vs prueba

Si entrenás y evaluás con los **mismos** datos, el modelo puede "memorizar" las respuestas
(como estudiar con el examen y sus respuestas al lado). A eso se le llama **overfitting**.

Por eso se parte el dataset:

- **train**: el modelo aprende acá.
- **test**: datos que el modelo **nunca vio**; ahí se mide de verdad.

### 1.3 Por qué las series de tiempo son especiales

En trading los datos tienen **orden temporal**. No es lo mismo mezclar filas al azar que
respetar el tiempo.

- **Mal (leakage):** elegir filas al azar para train y test. El modelo entrena con velas de
  diciembre y testea con velas de noviembre → "ve el futuro".
- **Bien (walk-forward):** entrenar siempre con el **pasado** y testear con el **futuro** que sigue.

```
Fold 1:  [====train====][test]
Fold 2:  [========train========][test]
Fold 3:  [============train============][test]
```

Esto se llama **walk-forward con ventana expandida**. Es la forma honesta para time series.

### 1.4 Data leakage (el tema del artículo)

Es cuando información del futuro (o del test) se filtra al entrenamiento o a las features.
Ejemplos típicos en este proyecto:

- Calcular la media/desvío de estandarización con **todo** el dataset en vez de solo train.
- Calcular una feature en `t` usando la vela `t+1`.
- Usar noticias publicadas después de `t`.
- Barajar (shuffle) el dataset antes de separar train/test.
- Elegir hiperparámetros mirando el test.

El artículo mide el **delta** entre evaluar mal (split aleatorio) y evaluar bien (walk-forward).

### 1.5 ¿Qué es el Random Forest?

Un conjunto de muchos **árboles de decisión**. Cada árbol hace preguntas tipo "¿RSI < 35?"
y "¿distancia al soporte < 2%?". El bosque promedia/vota las respuestas de todos los árboles.

Ventajas: robusto, fácil de usar, funciona bien con features numéricas y da importancia
de features. Desventajas: no "entiende" el tiempo; por eso el walk-forward y las features
sin lookahead son responsabilidad nuestra.

---

## 2. Estructura que vamos a tocar

```
quant-engine/src/modules/ml/
├── domain/
│   ├── sentiment.py     ✅ YA EXISTE (fetch_news + analyze_sentiment + aggregate_sentiment)
│   ├── features.py      ⬅️ crear: arma la matriz X sin lookahead
│   ├── labeling.py      ⬅️ crear: arma la etiqueta Y (triple barrera)
│   └── model.py         ⬅️ crear: entrena/evalúa (Random Forest + walk-forward)
├── services/service.py  ⬅️ orquestar (features → labeling → model)
├── controllers/         ⬅️ exponer resultados por API si querés
└── dto/
```

Instalá lo que falta (cuando lo necesites):

```bash
cd quant-engine
.venv/bin/pip install scikit-learn joblib
```

> Congelá versiones al final: `.venv/bin/pip freeze > requirements.txt`.

---

## 3. Paso 0 — Los datos

Las velas están en PostgreSQL (tabla `Candle`), con `symbol`, `interval`, `openTime`, OHLCV.
Se leen con Prisma, igual que en `QuantService._load_candles`:

```python
candles = await db.candle.find_many(
    where={"symbol": symbol, "interval": interval},
    order={"openTime": "asc"},
)
```

**Cuántas velas necesitás:** para ML querés bastante historia (idealmente 1000+ velas por
símbolo/timeframe). Hoy hay ~300-500 por intervalo; podés bajar más con:

```bash
curl -X POST http://localhost:8000/api/v1/market/candles/fetch \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"ETHUSDT","interval":"1h","limit":1000}'
```

> Ojo: la API de Binance limita a 1000 velas por request. Para más historia habría que
> paginar con `startTime/endTime`. Para empezar, 1000 velas de 1h alcanzan y sobran.

---

## 4. Paso 1 — Features (`features.py`)

### 4.1 Qué es una feature

Un número que describe la vela `t` usando **solo** información hasta `t` (inclusive).
Las features del experimento están en `docs/EXPERIMENTO.md` §3. Las repito acá con su idea:

| Feature | Idea intuitiva |
|---|---|
| `rsi_14` | ¿está sobrevendido o sobrecomprado? |
| `rsi_cross_up_30` | ¿acaba de salir de sobreventa? (señal de rebote) |
| `ema50`, `ema200` | tendencia corta y larga |
| `above_ema200` | ¿precio en tendencia alcista estructural? |
| `ema50_slope` | ¿la tendencia corta acelera? |
| `ema_spread` | separación entre EMA50 y EMA200 (fuerza de tendencia) |
| `atr_14` | volatilidad (tamaño típico de vela) |
| `atr_ratio` | `atr_14 / close` (volatilidad relativa) |
| `dist_support` | distancia % al soporte fuerte más cercano |
| `volume_zscore` | volumen actual vs media de 20 velas |
| `ret_1`, `ret_3`, `ret_5` | retornos logarítmicos recientes |
| `news_sentiment` | sentimiento promedio de noticias en 24h (-1..1) |
| `news_count_24h` | nº de titulares en 24h |
| `news_momentum` | cambio de sentimiento vs el día anterior |

### 4.2 Reutilizá el motor de Fase 1

Las ecuaciones ya están implementadas en `src/modules/quant/domain/equations/`:
`ema`, `rsi`, `atr`, `find_support_levels`, `find_resistance_levels`, `rsi_divergence`, `macd`, `bollinger_bands`.
**No las reescribas**: importalas.

### 4.3 Regla anti-lookahead para cada fila

Cada fila `t` se calcula con las velas `0..t`. Las funciones de `equations` devuelven arrays
alineados con `close`, así que la posición `t` ya usa solo velas `<= t` (las EMA/RSI son
recursivas hacia atrás; los soportes se calculan con mínimos locales de la ventana).

> Cuidado con `find_support_levels`: si lo corrés sobre **todas** las velas y tomás el nivel,
> el clustering usa también velas futuras. Para un dataset de investigación estricto, calculá
> los niveles sobre la ventana disponible hasta `t` (o al menos usá una ventana móvil).
> Para la primera versión podés usar el soporte calculado con `lows[: t+1]`.

### 4.4 Esqueleto de código

```python
# src/modules/ml/domain/features.py
from __future__ import annotations

import numpy as np
import pandas as pd

from src.modules.quant.domain import equations as eq
from . import sentiment


def build_features(candles, news=None) -> pd.DataFrame:
    """Devuelve un DataFrame indexado por el índice de la vela (t), con features sin lookahead."""
    closes = np.array([c.close for c in candles], dtype=float)
    highs = np.array([c.high for c in candles], dtype=float)
    lows = np.array([c.low for c in candles], dtype=float)
    volumes = np.array([c.volume for c in candles], dtype=float)

    ema50 = eq.ema(closes, 50)
    ema200 = eq.ema(closes, 200)
    rsi14 = eq.rsi(closes, 14)
    atr14 = eq.atr(highs, lows, closes, 14)

    rsi_cross_up_30 = np.zeros(len(closes))
    rsi_cross_up_30[1:] = (rsi14[:-1] < 30) & (rsi14[1:] >= 30)

    vol_mean = pd.Series(volumes).rolling(20).mean().to_numpy()
    vol_std = pd.Series(volumes).rolling(20).std().to_numpy()
    volume_z = np.where(vol_std > 0, (volumes - vol_mean) / vol_std, 0.0)

    ret_1 = np.concatenate(([0.0], np.diff(np.log(closes))))
    ret_3 = np.concatenate(([0.0, 0.0], np.log(closes[3:] / closes[:-3])))
    ret_5 = np.concatenate(([0.0] * 5, np.log(closes[5:] / closes[:-5])))

    df = pd.DataFrame(
        {
            "rsi_14": rsi14,
            "rsi_cross_up_30": rsi_cross_up_30,
            "ema50": ema50,
            "ema200": ema200,
            "above_ema200": (closes > ema200).astype(float),
            "ema50_slope": ema50 - np.concatenate(([ema50[0]] * 5, ema50[:-5])),
            "ema_spread": (ema50 - ema200) / ema200,
            "atr_14": atr14,
            "atr_ratio": atr14 / closes,
            "volume_zscore": volume_z,
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_5": ret_5,
        }
    )

    # dist_support: distancia % al soporte más cercano por debajo (ventana hasta t)
    dist_support = np.full(len(closes), np.nan)
    for t in range(len(closes)):
        if t < 20:
            continue
        levels = eq.find_support_levels(lows[: t + 1])
        below = [s for s in levels if s <= closes[t]]
        if below:
            sup = max(below)
            dist_support[t] = (closes[t] - sup) / sup * 100
    df["dist_support"] = dist_support

    # Features de noticias (si pasás noticias)
    if news is not None:
        sent, count, mom = [], [], []
        for c in candles:
            f = sentiment.aggregate_sentiment(news, c.openTime)
            sent.append(f["news_sentiment"])
            count.append(f["news_count_24h"])
            mom.append(f["news_momentum"])
        df["news_sentiment"] = sent
        df["news_count_24h"] = count
        df["news_momentum"] = mom

    return df
```

> Nota: `dist_support` con un loop por vela es O(n²) pero para ~1000 velas es instantáneo.
> En una segunda versión se puede optimizar. Lo importante ahora es que sea correcto.

**Chequeo de sanidad:** las primeras ~200 filas van a tener `NaN` (EMA200, etc.).
No las borres todavía: se eliminan al armar el dataset final (después del labeling).

---

## 5. Paso 2 — Etiquetado (`labeling.py`): triple barrera

### 5.1 La idea

Para cada vela `t` miramos las siguientes `H` velas (por defecto 15):

- Si en alguna de esas velas el **máximo** toca `close[t] * (1 + TP)` → la operación ganó (`Y = 1`).
- Si antes el **mínimo** toca `close[t] * (1 - SL)` → perdió (`Y = 0`).
- Si no toca ninguna antes de `H` velas → **time-out**: gana si `close[t+H] > close[t]`.

Parámetros del experimento (`EXPERIMENTO.md` §4): `TP = +10%`, `SL = -3%`, `H = 15`.
Para timeframes más cortos (1h, 5m) vas a querer barreras más chicas (ej. TP +1.5%, SL -0.8%).

### 5.2 Regla anti-lookahead

- El `close[t]` de referencia es de la vela `t` (conocido al final de `t`).
- Solo se miran velas `t+1 .. t+H` (el futuro que queremos predecir; eso es la etiqueta, no una feature).
- Las últimas `H` filas del dataset **no tienen etiqueta** (no hay futuro suficiente) → se descartan.

### 5.3 Esqueleto

```python
# src/modules/ml/domain/labeling.py
import numpy as np


def triple_barrier_labels(highs, lows, closes, tp=0.10, sl=0.03, horizon=15) -> np.ndarray:
    """Y[t] = 1 si toca +tp antes que -sl en las próximas `horizon` velas; 0 si no.
    Las últimas `horizon` filas devuelven -1 (sin etiqueta)."""
    n = len(closes)
    y = np.full(n, -1, dtype=int)
    for t in range(n - horizon):
        entry = closes[t]
        upper = entry * (1 + tp)
        lower = entry * (1 - sl)
        label = None
        for k in range(1, horizon + 1):
            if highs[t + k] >= upper:
                label = 1
                break
            if lows[t + k] <= lower:
                label = 0
                break
        if label is None:
            label = 1 if closes[t + horizon] > entry else 0
        y[t] = label
    return y
```

**Balance de clases:** imprimí `y.mean()` sobre las filas con etiqueta.
Si < 20% o > 80%, anotalo y usá `class_weight="balanced"` en el modelo (y reportalo en el paper).

---

## 6. Paso 3 — Entrenar y evaluar (`model.py`)

### 6.1 Armar el dataset final

```python
df = build_features(candles, news)
y = triple_barrier_labels(highs, lows, closes, tp=0.10, sl=0.03, horizon=15)

valid = (y != -1) & df.notna().all(axis=1)
X = df[valid].to_numpy(dtype=float)
y = y[valid]
```

### 6.2 Walk-forward (la parte importante)

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler


def walk_forward_splits(n: int, n_folds: int = 8):
    """Genera (train_idx, test_idx) donde train es estrictamente anterior a test."""
    test_size = n // (n_folds + 1)
    for i in range(n_folds):
        test_start = n - (n_folds - i) * test_size
        test_end = test_start + test_size
        if test_start <= 0:
            continue
        yield np.arange(0, test_start), np.arange(test_start, test_end)


def evaluate_walk_forward(X, y, n_folds=8):
    probs = np.zeros(len(y))
    tested = np.zeros(len(y), dtype=bool)

    for train_idx, test_idx in walk_forward_splits(len(y), n_folds):
        sc = StandardScaler().fit(X[train_idx])          # escalar SOLO con train
        Xtr = sc.transform(X[train_idx])
        Xte = sc.transform(X[test_idx])

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(Xtr, y[train_idx])
        probs[test_idx] = model.predict_proba(Xte)[:, 1]
        tested[test_idx] = True

    yt = y[tested]
    pt = probs[tested]
    pred = (pt >= 0.5).astype(int)
    return {
        "n_test": int(tested.sum()),
        "roc_auc": roc_auc_score(yt, pt) if len(set(yt)) > 1 else float("nan"),
        "brier": brier_score_loss(yt, pt),
        "precision": precision_score(yt, pred, zero_division=0),
        "recall": recall_score(yt, pred, zero_division=0),
        "f1": f1_score(yt, pred, zero_division=0),
        "base_rate": float(yt.mean()),
    }
```

### 6.3 El contraste del artículo (leakage)

Corré **dos** evaluaciones con los mismos datos:

```python
# A) CON leakage: split aleatorio + scaler con todo el dataset
from sklearn.model_selection import train_test_split

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
sc = StandardScaler().fit(X)                 # <-- fuga: usa también test
model = RandomForestClassifier(random_state=42).fit(sc.transform(Xtr), ytr)
auc_leak = roc_auc_score(yte, model.predict_proba(sc.transform(Xte))[:, 1])

# B) SIN leakage: walk-forward honesto (6.2)
auc_honest = evaluate_walk_forward(X, y)["roc_auc"]

print("AUC con leakage:", auc_leak, "| AUC honesto:", auc_honest, "| delta:", auc_leak - auc_honest)
```

Ese `delta` es el resultado central del paper. **No lo tunees** para que quede grande o chico:
corré el protocolo y reportá lo que salga.

### 6.4 Baselines para comparar

1. **Scorer Fase 1** (score 0-100) → usarlo como predictor de `Y` y calcular su AUC.
2. **Azar** (AUC ≈ 0.5).
3. **Buy & hold** (retorno de mantener).
4. (Opcional) **Regresión logística**.

### 6.5 Métricas

- Discriminación: ROC-AUC, precision, recall, F1.
- Probabilísticas: Brier, log loss.
- Económicas (backtest): retorno, win rate, profit factor, max drawdown, Sharpe. **Restá comisiones**
  (ej. 0.1% por lado) y slippage.

---

## 7. Paso 4 — Backtest simple (sin trampas)

Con las probabilidades fuera de muestra (las de walk-forward):

```python
def backtest(probs, closes, y, threshold=0.6, cost=0.001):
    """Entra solo cuando prob >= threshold. Retorno simple por operación."""
    rets = []
    for i in range(len(probs)):
        if probs[i] >= threshold:
            # retorno aproximado de la etiqueta (o usar closes si tenés el horizonte)
            r = (0.10 if y[i] == 1 else -0.03) - 2 * cost
            rets.append(r)
    if not rets:
        return {"trades": 0, "win_rate": 0.0, "total_return": 0.0}
    rets = np.array(rets)
    return {
        "trades": len(rets),
        "win_rate": float((rets > 0).mean()),
        "total_return": float(rets.sum()),
        "avg_return": float(rets.mean()),
    }
```

> Para un backtest más realista usá los precios reales de salida (TP/SL) en vez de `+10%/-3%`
> fijos, y considerá si hubo time-out. Empezá simple y después refiná.

---

## 8. Paso 5 — Conectarlo al backend/app (cuando lo tengas andando)

1. **Guardar el modelo:** `joblib.dump(model, "models/rf_eth_1h.joblib")` (creá `quant-engine/models/`).
2. **Servicio:** `MlService.train(...)` y `MlService.predict(...)` en `ml/services/service.py`.
3. **Endpoints** (en `ml/controllers/controller.py`):
   - `POST /api/v1/ml/train` (offline, devuelve métricas).
   - `GET /api/v1/ml/predict/{symbol}?interval=1h` (probabilidad de la última vela).
4. **UI:** el panel *Predicter* del detalle ya consume el predictor de Fase 1
   (`GET /quant/predict/{symbol}`). Cuando el modelo esté validado, se puede sumar una
   segunda tarjeta o reemplazar el método por el del modelo, mostrando **siempre** el baseline
   de volatilidad al lado para comparar.

> Importante: el predictor de Fase 1 (volatilidad, primer paso) **ya está implementado**.
> El modelo de Fase 2 tiene que ganarle en Brier/AUC de forma honesta (walk-forward) para
> justificar reemplazarlo.

---

## 9. Cómo integrar las noticias (features 14-16)

Ya tenés en `ml/domain/sentiment.py`:

- `fetch_news(symbol=None, days=7, limit=60)` → titulares reales de RSS (CoinTelegraph, Decrypt, CryptoSlate).
- `analyze_sentiment(title)` → `+1 / 0 / -1` (baseline por palabras clave).
- `aggregate_sentiment(news, as_of)` → `{news_sentiment, news_count_24h, news_momentum}` sin lookahead.

**Cuidado con el lookahead en noticias:**

- Cada noticia tiene `published_at` (UTC). Para la vela `t` usá `as_of = c.openTime`
  (o el **cierre** de `t`, si decidís que la noticia se conoce al cierre; documentá cuál elegiste).
- `aggregate_sentiment` ya filtra `published_at <= as_of`, pero **solo si `as_of` es correcto**.
  No uses `datetime.now()` para filas históricas.
- Cachear RSS: `fetch_news` cachea 5 min; para armar features históricas conviene bajar una vez
  una lista más grande (`days=30`) y reutilizarla.

---

## 10. Checklist anti-leakage (pegala en el escritorio)

- [ ] Features en `t` usan solo datos `<= t` (revisar soportes/noticias especialmente).
- [ ] La etiqueta `Y[t]` mira `t+1..t+H` (eso es el futuro a predecir, no una feature).
- [ ] `StandardScaler` (o cualquier preprocesamiento) se ajusta **solo con train**.
- [ ] Train siempre **antes** que test (walk-forward, sin shuffle).
- [ ] `RandomForest` no ve nunca `y` del test.
- [ ] Noticias filtradas por `published_at <= as_of`.
- [ ] Las últimas `H` filas se descartan (no tienen etiqueta).
- [ ] Hiperparámetros elegidos sin mirar el test (ideal: validación dentro del train).
- [ ] Reportás `base_rate` y balance de clases.
- [ ] Reportás el contraste con leakage **y** el honesto, con IC (bootstrap) si podés.
- [ ] Semilla fija (`random_state=42`) y `requirements.txt` congelado.
- [ ] `NaN` eliminados antes de entrenar y contás cuántas filas quedaron.

---

## 11. Comandos útiles

```bash
cd quant-engine
source .venv/bin/activate          # o usá .venv/bin/python directo

# tests
.venv/bin/python -m pytest tests/ -q

# entrenar (cuando crees el script)
.venv/bin/python -m src.modules.ml.domain.model   # o un script en scripts/

# bajar más velas
curl -X POST http://localhost:8000/api/v1/market/candles/fetch \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"ETHUSDT","interval":"1h","limit":1000}'

# ver features de noticias
curl "http://localhost:8000/api/v1/ml/news/features?symbol=ETHUSDT"
```

---

## 12. Glosario

- **Feature (X):** número que describe la situación en `t`.
- **Etiqueta (Y):** respuesta correcta (ganó/perdió).
- **Overfitting:** memorizar el train y fallar en datos nuevos.
- **Walk-forward:** entrenar con pasado y evaluar con futuro, avanzando en el tiempo.
- **Data leakage:** meter información del futuro (o del test) en train/features.
- **Triple barrera:** regla para etiquetar según TP, SL y horizonte.
- **ROC-AUC:** probabilidad de que el modelo puntúe más alto una operación ganadora que una perdedora (0.5 = azar, 1 = perfecto).
- **Brier score:** error cuadrático medio de las probabilidades (más bajo = mejor calibración).
- **Base rate:** proporción de `Y=1`. Tu modelo debe superarla; si no, no aporta.
- **Calibración:** si el modelo dice 70%, que acierte ~70% de las veces.
- **Baseline:** referencia contra la que comparás (scorer, azar, buy & hold).

---

## 13. Orden recomendado para empezar (primera sesión)

1. Crear `features.py` y probar `build_features` con ETH 1h; imprimir `df.tail()` y verificar que no haya `inf`.
2. Crear `labeling.py` y chequear `y.mean()` (base rate) y que las últimas 15 filas sean `-1`.
3. Crear `model.py` con `evaluate_walk_forward` y `evaluate` con leakage; correr con 1 símbolo/1 timeframe.
4. Comparar AUC con el scorer de Fase 1 y con azar.
5. Recién después: features de noticias y más símbolos/timeframes.

> Si algo sale raro (AUC ~0.99, win rate 95%), sospechá **leakage** antes de festejar.
> Volvé al checklist de la sección 10.
