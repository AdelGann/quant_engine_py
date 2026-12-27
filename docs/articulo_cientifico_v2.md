# Replanteo del artículo científico (v2 — propuesta para discutir)

> Este documento reemplaza conceptualmente la idea original de `articulo_cientifico.md` / `EXPERIMENTO.md`.
> Motivo: cambió el sistema (NestJS para producto+ingesta, Python solo para Quant/ML), se decidió usar
> **FinBERT preentrenado** para noticias, y la Fase 2 (ML) la vas a implementar vos.
> La idea original (“data leakage en Random Forest con indicadores técnicos”) sigue siendo válida como
> base, pero quedó desactualizada y demasiado genérica para el estado actual.

---

## 1. Punto de partida real (datos y sistema)

**Lo que ya existe**
- Ingesta de velas OHLCV con **NestJS + PostgreSQL** (6 pares: BTC, ETH, SOL, LINK, AVAX, BNB; 8 temporalidades `1m..1w`).
  Hoy hay ~30k velas; 1D ~500 velas por símbolo (ago-2025 → dic-2026); 1w varios años.
- Ingesta de noticias RSS (CoinTelegraph, Decrypt, CryptoSlate) → tabla `News` en PostgreSQL.
- Motor determinista Fase 1 en Python (EMA, RSI, ATR, soportes/resistencias, scorer 0–100, predictor por bootstrap).
- Separación de servicios y pipeline reproducible (NestJS :8000 público / Python :8001 interno).

**Lo que falta / condiciona el artículo**
- Fase 2 (ML) **no implementada** (la vas a hacer vos).
- Noticias: cobertura histórica muy corta (recién desde 2026-12-18; ~76 titulares iniciales).
  Para features de FinBERT en un backtest de velas 1D de 1.4 años **no hay noticias históricas suficientes**.
- FinBERT (`ProsusAI/finbert`) está pensado para titulares financieros en inglés; no es específico de cripto.
- Para un artículo serio hacen falta **más velas históricas** (paginación >1000 velas; hoy el endpoint limita a 1000)
  y decidir cómo resolver el histórico de noticias (ver §4).

---

## 2. Idea central propuesta (híbrido)

**Título de trabajo (ES):**
> *“Data leakage y sentimiento preentrenado en el trading de criptoactivos: una evaluación walk-forward de variables técnicas y FinBERT”*

**Título de trabajo (EN):**
> *“Data Leakage and Pre-trained Sentiment in Cryptocurrency Trading: A Walk-Forward Evaluation of Technical and FinBERT Features”*

**Pregunta de investigación general:**
> ¿Cuánto inflan las métricas los distintos niveles de fuga de información (leakage) en un modelo híbrido
> técnico + NLP para criptoactivos, y qué aporta realmente FinBERT cuando se evalúa de forma honesta?

### Preguntas específicas
- **RQ1 (metodológica):** ¿Cuánto se inflan AUC/Brier/retorno al pasar de una evaluación ingenua
  (split aleatorio + escalado global + etiquetas solapadas sin purga) a un walk-forward honesto con
  **purga/embargo**?
- **RQ2 (NLP):** ¿Las features de sentimiento de **FinBERT** agregan capacidad predictiva (AUC/Brier)
  sobre un modelo solo-técnico bajo walk-forward honesto?
- **RQ3 (económica):** ¿La mejora de ranking (si existe) se traduce en retorno neto después de comisiones
  y slippage frente al scorer determinista de Fase 1 y baselines (azar, momentum, buy & hold)?
- **RQ4 (interacción):** ¿El delta de leakage es mayor cuando se agregan features NLP?

### Hipótesis (a confirmar o refutar; cualquiera es un hallazgo)
- **H1:** La evaluación con leakage infla materialmente AUC y Brier respecto al walk-forward honesto.
- **H2:** FinBERT aporta una mejora pequeña o nula en AUC honesto sobre las features técnicas solas.
- **H3:** Aun si el ML supera al scorer en AUC, la ventaja no se traduce necesariamente en retorno neto
  después de costos.
- **H4:** El uso de etiquetas triple-barrera solapadas sin purga/embargo genera una fuga adicional
  medible (incluso dentro de un esquema walk-forward).

### Contribución (lo que haría publicable)
1. **Descomposición cuantitativa de 3 capas de leakage** (no una sola):
   - L1: split aleatorio (train/test mezclan tiempo) + escalado global (preprocesamiento con test).
   - L2: walk-forward sin purga/embargo (etiquetas `t+1..t+H` se solapan entre train y test).
   - L3: walk-forward honesto con `StandardScaler`/TF-IDF ajustados solo en train y **purga + embargo**
     de `H` velas entre train y test.
   Reportar el **delta** de cada salto (L1→L2→L3) en AUC, Brier y backtest. L2 es la parte más novedosa
   y menos tratada en trabajos aplicados.
2. **Ablación de FinBERT vs léxico vs solo-técnico** usando el mismo pipeline y walk-forward honesto.
3. **Backtest con costos** (comisión + slippage) y **significancia** (bootstrap de AUC / DeLong / McNemar).
4. **Reproducibilidad**: datos desde PostgreSQL, scripts y arquitectura separada (NestJS ingesta / Python ML),
   versiones congeladas, semillas fijas, un comando por experimento.

---

## 3. Alternativas de enfoque (para elegir)

| Enfoque | Centro del paper | Pros | Contras / requisito |
|---|---|---|---|
| **A. Leakage-first (recomendado si no hay news históricas)** | Cuantificar inflación L1/L2/L3 + comparar ML vs scorer con features técnicas (FinBERT como caso de estudio prospectivo) | Se puede hacer **ya** con velas; hallazgo robusto; no depende de noticias históricas | Menos “NLP”; FinBERT queda secundario |
| **B. FinBERT-first (aplicado a NLP)** | ¿Aporta FinBERT al trading cripto? Evaluación honesta + ablación | Novedoso en NLP financiero cripto; encaja con tu interés en FinBERT | **Requiere histórico de noticias alineado** con las velas (años, no días) |
| **C. Híbrido A+B (ideal, más ambicioso)** | Leakage L1–L3 + ablación FinBERT + costos | Contribución doble; artículo más completo | Más trabajo y requiere resolver datos de noticias históricas |

**Recomendación:** **C si se consigue archivo histórico de noticias**; si no, **A** ahora y B/C como
trabajo futuro (o importar noticias de un archivo externo para un subestudio).

---

## 4. El problema de datos (decisión clave antes de programar)

### Velas
- Actualizar la ingesta NestJS para **paginar** `GET /klines` (`startTime/endTime`) y traer ≥3–5 años de
  1D/4H (y algunas temporalidades más cortas) para 4–6 pares. Hoy 1D tiene ~500 velas (poco para walk-forward
  con 5–8 folds y etiquetas de 15 velas). Objetivo: ≥1500–2500 velas por símbolo en 1D/4H.
- Congelar un snapshot versionado (fecha de corte, símbolos, intervalos) en CSV/Parquet o tabla.

### Noticias + FinBERT
Opciones para tener cobertura histórica:
1. **Importar un archivo histórico** (CryptoPanic, GDELT, NewsAPI histórica, Kaggle “crypto news”,
   CoinDesk/CoinTelegraph archives) a la tabla `News` (`title`, `source`, `publishedAt`, `url`).
   Luego FinBERT puntúa los títulos y se agregan por ventana 24h/48h por activo.
2. **Estudio prospectivo**: empezar a acumular noticias desde ahora (ya corre el cron) y hacer una
   evaluación *paper-trading* hacia adelante con ventana reciente (limitación de muestra).
3. **Sin noticias históricas**: usar solo features técnicas para el estudio principal (enfoque A) y hacer
   un **caso de estudio** FinBERT con la ventana reciente como evidencia exploratoria (declarando limitación).

> Regla anti-lookahead para noticias: para la vela `t` usar solo `publishedAt <= cierre(t)`. Para el
> vectorizador/FinBERT no hay fit (FinBERT es preentrenado); si se usa TF-IDF/léxico, ajustar solo en train.
> Definir `FinBERT polarity = P(positive) − P(negative)` y agregar: media 24h, conteo 24h, momentum 24h vs 24–48h.

---

## 5. Metodología propuesta (protocolo experimental)

### Datos
- **Mercado:** cripto Spot Binance, 4–6 pares líquidos (BTC, ETH, SOL, LINK, AVAX, BNB), `1D` y `4H`
  (opcional `1H`), desde 2019/2020 hasta fecha de corte. (Acciones queda como validación externa si se quiere;
  ya no está implementado `yfinance` en Python).
- **Noticias:** según §4.

### Features (sin lookahead)
- Técnicas: `rsi_14`, `rsi_cross_up_30`, `ema50`, `ema200`, `above_ema200`, `ema50_slope`, `ema_spread`,
  `atr_14`, `atr_ratio`, `dist_support` (causal, `lows[:t+1]` o ventana; documentar), `volume_zscore`,
  `ret_1`, `ret_3`, `ret_5`.
- NLP: `news_sentiment_finbert` (media 24h de polarity), `news_count_24h`, `news_momentum_finbert`.
  Ablación: solo-técnico vs técnico+léxico vs técnico+FinBERT.

### Etiquetado (triple barrera)
- `Y=1` si toca `+TP` antes que `-SL` en `H` velas; time-out por signo del retorno final.
- Configuración principal: `1D` TP +10% / SL −3% / H=15 (documentar si se ajusta por volatilidad/ATR).
- Regla de empate intrabar: conservadora (SL primero si ambas se tocan en la misma vela).
- **Purga/embargo:** entre fin de train y comienzo de test, dejar `H` velas de separación (y considerar
  etiquetas que cruzan el borde de train) para evitar fuga por solapamiento de etiquetas.

### Validación (3 configuraciones para medir leakage)
1. **L1 (leakage fuerte):** split aleatorio 80/20 + `StandardScaler` ajustado con todo X + sin purga.
2. **L2 (leakage sutil):** walk-forward expandido sin purga/embargo (etiquetas solapadas entre folds).
3. **L3 (honesto):** walk-forward expandido, `StandardScaler` solo en train, **purga/embargo H velas**,
   y para TF-IDF/léxico ajuste solo en train.

Reportar `delta_L1 = L1 − L3`, `delta_L2 = L2 − L3`, y por qué.

### Modelos y baselines
- Modelo principal: Random Forest (`class_weight=balanced`, semilla fija, hiperparámetros fijos o
  validados dentro de train). Opcional: Regresión logística / HistGradientBoosting como robustez.
- Baselines: scorer determinista Fase 1 (como score continuo para AUC), momentum simple, azar (0.5),
  buy & hold.
- Ablaciones: técnico / técnico+léxico / técnico+FinBERT; con y sin features de noticias.

### Métricas
- Discriminación: ROC-AUC, precision, recall, F1, accuracy.
- Probabilísticas: Brier, log loss, calibración (curva/reliability).
- Económicas: retorno neto acumulado con comisión (ej. 0.1% por lado) + slippage, win rate, profit factor,
  max drawdown, Sharpe; operar solo si `p >= umbral` (declarar umbral sin mirar test).
- Significancia: bootstrap (IC 95% del AUC/delta), DeLong o McNemar para diferencias; múltiples semillas.

---

## 6. Estructura del paper (borrador)

1. **Introducción**: motivación (ML financiero popular, métricas infladas, NLP preentrenado); pregunta y contribución.
2. **Trabajo relacionado**: leakage/no-estacionariedad en finanzas (López de Prado, purged CV), evaluación walk-forward, FinBERT y NLP financiero, estudios cripto.
3. **Datos y arquitectura reproducible**: Binance OHLCV, noticias RSS/archivo, NestJS/PostgreSQL/Python, alineación temporal, límites.
4. **Metodología**: features técnicas + FinBERT, triple barrera, capas de leakage L1/L2/L3, purga/embargo, modelos, baselines, métricas y tests.
5. **Resultados**: (a) inflación por capa de leakage (tabla AUC/Brier/retorno), (b) ablación FinBERT vs técnico, (c) backtest con costos, (d) robustez por símbolo/timeframe.
6. **Discusión**: por qué se infla, cuándo el NLP aporta/no aporta, costo computacional de FinBERT, limitaciones (tamaño, cobertura de noticias, sesgo de fuente, FinBERT no cripto-específico, costos/liquidez).
7. **Conclusión y trabajo futuro**: guías prácticas (purga/embargo obligatorio, reportar L1/L2/L3, costos), extensión a más activos/mercados.

---

## 7. Estado y próximos pasos (orden sugerido)

1. **Decidir enfoque** (A, B o C) y la fuente de noticias históricas (§4). Sin esto no se puede cerrar el protocolo.
2. **Ampliar histórico de velas** (paginación en NestJS) y congelar snapshot.
3. Reescribir `EXPERIMENTO.md` como **EXPERIMENTO v2** con: datos, features, labeling, las 3 capas de leakage, purga/embargo, métricas, baselines y umbral de decisión **antes** de codear.
4. Implementar Fase 2 (vos) usando `docs/libro_de_estudio_velas_y_ecuaciones.md` + `docs/guia_ml_fase2.md`; sumar `FinBertScorer` solo si se va por B/C.
5. Correr piloto con 1 símbolo/1 timeframe, revisar resultados y recién después escalar a todos los símbolos/folds.
6. Escribir el paper (empezar por Metodología y Resultados).

### Decisiones que necesito que confirmes
- ¿Vamos por **A**, **B** o **C**?
- ¿Tenés/querés conseguir un archivo histórico de noticias (cuál fuente) o hacemos estudio prospectivo con lo que se acumula desde ahora?
- ¿Mercado: solo cripto (BTC/ETH/SOL/LINK/AVAX/BNB) o también acciones?
- ¿Timeframes: `1D` + `4H` (recomendado) o sumamos `1H`?
- ¿El foco del paper es más **metodológico** (leakage/purga) o más **aplicado a FinBERT**?
