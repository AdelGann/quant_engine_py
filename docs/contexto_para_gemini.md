# Contexto maestro de Meridian — para consultar con Gemini

> Este documento es autocontenido: describe el proyecto, su arquitectura actual, la lógica de velas
> y ecuaciones, el estado real de los datos, el replanteo del artículo científico y las decisiones
> abiertas. Sirve para pegarse como contexto en una conversación con Gemini (u otro LLM) y pedir
> feedback sobre el artículo, la metodología y el diseño.
>
> Nota: no contiene secretos ni credenciales. Fecha de corte del estado: diciembre 2026.

---

## 1. Qué es Meridian

- **Proyecto de investigación e ingeniería**: asistente analítico/predictivo para *swing trading*
  conservador en **Binance Spot** (criptoactivos, sin futuros ni apalancamiento).
- **No es asesoría financiera ni un bot para “hacerse rico”**. Postura: evaluar de forma honesta y
  reproducible si señales técnicas y ML tienen capacidad predictiva real; un resultado nulo o negativo
  también es un hallazgo válido.
- **Fases**:
  - **Fase 1 (determinista, implementada)**: motor matemático (EMA, RSI, ATR, soportes/resistencias,
    MACD, Bollinger, divergencias), **scorer 0–100**, **ETA** y predictor de rangos por bootstrap.
  - **Fase 2 (ML, NO implementada — la hará el autor)**: clasificador (Random Forest) con etiquetado
    por triple barrera y validación walk-forward; features técnicas + sentimiento de noticias
    (idea: FinBERT preentrenado `ProsusAI/finbert`).
- Se había iniciado un andamiaje de Fase 2 (tokenizador, features, labeling, modelo, CLI, tests y
  descarga de FinBERT) y **se deshizo por decisión del autor** para implementarla él mismo. Quedó
  únicamente el motor de ecuaciones/Fase 1.

---

## 2. Arquitectura actual (separación NestJS / Python)

```
Frontend Next.js (meridian.adelgann.dev)          App móvil Expo/React Native
                 │                                          │
                 └───────────────► NestJS API pública ◄────┘
                                   (meridian-api.adelgann.dev, :8000)
                                     ├─ /api/v1/auth/*        registro/login/me/config/Google OAuth/dev-login
                                     ├─ /api/v1/market/*      Binance/Yahoo + upsert de velas (Candle)
                                     ├─ /api/v1/ml/news*      RSS (CoinTelegraph/Decrypt/CryptoSlate) → tabla News
                                     ├─ /api/v1/health
                                     └─ proxy /api/v1/quant/* y /api/v1/ws/* ──► Python :8001 (solo 127.0.0.1)
                                                                                    └─ Motor Quant / Fase 1
                                                                                       (ecuaciones, scorer,
                                                                                        predictor, series, WS)
```

- **PostgreSQL compartido** (schema `quant_engine`):
  - Tablas: `Candle`, `News`, `User`, `Trade`, `Signal`.
  - Escritura: NestJS → `User`, `Candle`, `News`; Python → solo lee velas para Fase 1; ML futuro leerá
    `Candle` + `News` y escribirá resultados/predicciones.
- **NestJS (`api/`)**: API pública, auth, ingesta continua de velas desde Binance, ingesta RSS de
  noticias (al arrancar y cada 5 min), proxy HTTP + WebSocket hacia Python.
- **Python (`quant-engine/`)**: servicio interno en `127.0.0.1:8001`, **solo Fase 1**:
  `GET /api/v1/quant/score/{symbol}?interval=`, `/quant/screener`, `/quant/series/{symbol}`,
  `/quant/predict/{symbol}` y `/quant/predict/{symbol}/auto`, WS `/api/v1/ws/screener?interval=`.
- **Web**: Next.js (dashboard, screener, detalle con gráfico + predictor + paper trading, noticias,
  paper trading local, backtest, calculadora, login).
- **Móvil**: Expo Router / React Native; login, Screener, Noticias, Cuenta, detalle con gráfico
  (velas, volumen, ejes, EMA50/200, soporte/resistencia, precio vivo, scroll), Paper Trading en el
  detalle, Predictor; release Android firmado con keystore propio.
- **Despliegue**: servidor casero Linux; PM2: `meridian-api` (NestJS), `meridian-quant` (Python),
  `meridian-web`; Caddy y cloudflared apuntan a `:8000`. Dominios: `meridian.adelgann.dev` (web),
  `meridian-api.adelgann.dev` (API).
- **Repos**: `AdelGann/quant_engine_py` (Python), `AdelGann/meridian-api` (NestJS),
  `AdelGann/meridian_frontend`, `AdelGann/meridian_mobile`.

### Auth
- JWT HS256 con `JWT_SECRET`; contraseñas PBKDF2-SHA256 (120k iteraciones).
- NestJS y Python comparten formato (tokens existentes válidos); `dev-login` solo en dev,
  deshabilitado en producción (`APP_ENV=production`).

---

## 3. Datos disponibles al corte (diciembre 2026)

### Velas OHLCV (`Candle`, PostgreSQL)
- 6 símbolos: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `LINKUSDT`, `AVAXUSDT`, `BNBUSDT`.
- 8 temporalidades: `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`, `1w`.
- ~30,000 velas totales. Aprox. por símbolo/timeframe:
  - `1m`: 800–1,374 (~4 días)
  - `5m`: ~997 (~3.5 días)
  - `15m`: 683 (~7 días)
  - `30m`: 500 (~10 días)
  - `1h`: 500–529 (~21 días)
  - `4h`: 500–507 (~83 días)
  - `1d`: 500–501 (ago-2025 → dic-2026; ~1.4 años)
  - `1w`: 327–489 (varios años; BTC/ETH ~9 años)
- La vela actual en formación se actualiza con upsert; los indicadores/volumen deben usar la última
  vela cerrada.
- El endpoint `POST /api/v1/market/candles/fetch` trae hasta 1000 velas por llamada (Binance);
  **no hay paginación histórica >1000** todavía (pendiente si se quiere más historia para el paper).
- Nota de calidad: el precio en vivo reemplaza el cierre de la última vela solo para cálculo
  intradiario (no persistido).

### Noticias (`News`, PostgreSQL)
- Fuente: RSS de CoinTelegraph, Decrypt, CryptoSlate; ingesta NestJS cada 5 min.
- Campos: `title` (único), `source`, `url`, `publishedAt`, `tag` (`BTC/ETH/SOL/LINK/AVAX/BNB/MACRO`),
  `score` (-1/0/1 por léxico simple para la UI), `sentiment` (“positivo/negativo/neutral”), `createdAt`.
- **Cobertura histórica muy corta**: al inicio ~76 titulares entre 2026-12-18 y 2026-12-25
  (50 MACRO, 20 BTC, 5 ETH, 1 SOL; la tabla sigue creciendo con el cron).
- **No hay archivo histórico de noticias** para entrenar/backtestear features NLP sobre las velas
  1D de 2025–2026. Para el paper hay que: importar un archivo externo (CryptoPanic, GDELT, NewsAPI,
  Kaggle, archivos de medios), o hacer estudio prospectivo con lo que se acumule, o hacer el estudio
  principal solo-técnico y un caso de estudio FinBERT con la ventana reciente.
- Endpoints públicos: `GET /api/v1/ml/news?symbol=BTCUSDT&days=30&limit=60`,
  `/api/v1/ml/news/features?symbol=BTCUSDT`, `/api/v1/ml/sentiment?text=...`.

### Recursos de cómputo
- Laptop: i5-1334U (10c/12h), 11 GB RAM, sin GPU NVIDIA (Iris Xe), ~32 GB disco libre.
- Servidor: Ryzen 7 3700U (4c/8h), 7.2 GB RAM (6+ libres), sin GPU NVIDIA, ~452 GB disco libre.
- Conclusión: Random Forest / HistGradientBoosting / LightGBM tabular con ~10^4–10^5 filas es
  viable en CPU; deep learning/GPU no. FinBERT (Transformer pequeño, ~110M parámetros) puede correr
  en CPU para pocos titulares, pero en el servidor conviene limitar hilos/memoria.

---

## 4. Lógica de las velas (resumen para discusión)

- Una **vela** resume un intervalo de tiempo (timeframe) con 5 valores: **Open** (primer precio),
  **High** (máximo), **Low** (mínimo), **Close** (último precio), **Volume** (volumen operado).
  En la DB además: `symbol`, `interval`, `openTime` (inicio del intervalo, UTC; clave única).
- **Cuerpo** = `|close − open|`; **mecha superior** = `high − max(open, close)`; **mecha inferior** =
  `min(open, close) − low`; **rango** = `high − low`.
  - `close > open` → alcista (verde); `close < open` → bajista (roja); `open ≈ close` → doji.
  - Cuerpo grande = convicción; mechas largas = rechazo/volatilidad intrabar.
  - Invariantes: `low ≤ min(open,close) ≤ max(open,close) ≤ high`; `volume ≥ 0`; `openTime` único y
    creciente; `high ≥ low`.
- **Vela cerrada vs en formación**: la última vela puede estar abierta (OHLCV parcial). Para
  indicadores/volumen se usa la última cerrada; para el cálculo en vivo se reemplaza el close de la
  última vela por el último precio, y el volumen parcial no se usa.
- **Agregación**: una vela mayor (ej. 15m) se arma con `open` de la primera vela menor, `high` máximo,
  `low` mínimo, `close` de la última, `volume` suma; requiere alineación temporal y UTC.
- **Temporalidades**: en cripto 24/7; Binance usa UTC. Más chica la vela = más ruido; más grande =
  menos datos y señales más lentas. Cambio 24h se calcula contra la vela más cercana a 24h antes.
- **Retornos**: simple `(C_t − C_{t−1})/C_{t−1}`; log `ln(C_t/C_{t−1})` (se suma en el tiempo,
  base de volatilidad/ETA). Volatilidad por vela = `std(retornos log, ddof=1)`.
- **Causalidad / lookahead**: una señal en `t` sólo puede usar información `≤ cierre(t)`. Los pivotes
  de soporte con ventana `t−k..t+k` necesitan `k` velas futuras para confirmarse → hay que calcularlos
  con `lows[:t+1]` o aceptar `k` velas de warmup; no usar el futuro para decidir en `t`.
- Existe un **libro de estudio** con teoría, ejemplos numéricos, 57 ejercicios propuestos y
  soluciones: `docs/libro_de_estudio_velas_y_ecuaciones.md` (también en `quant-engine/docs/`),
  complementado por `docs/guia_numpy_ecuaciones.md`.

---

## 5. Lógica de Fase 1 (ecuaciones, scorer y predictor)

Implementación: `quant-engine/src/modules/quant/domain/equations/` y
`quant-engine/src/modules/quant/services/service.py` (39 tests pasan).

### Indicadores (todos causales y alineados con `close`)
- **SMA(N)**: media de las últimas N velas; NaN en las primeras N−1.
- **EMA(N)**: `α = 2/(N+1)`; semilla = SMA(N) en `t=N−1` (estilo TradingView); NaN antes.
- **Suavizado de Wilder(N)**: semilla SMA(N), luego `(prev·(N−1)+x_t)/N`; usado en RSI y ATR.
- **RSI(14)**: `delta = diff(close)`, `U=max(delta,0)`, `D=max(−delta,0)`, Wilder sobre U/D,
  `RS = avg_gain/avg_loss`, `RSI = 100 − 100/(1+RS)`; antepone NaN para alinear con `close`.
  - Convención del código: si `avg_loss == 0` → RSI 100 (incluye serie totalmente plana; limitación
    conocida, un RSI 50 sería más razonable en ese caso).
  - `rsi_score = clip((70 − RSI)/40·100, 0, 100)`; si hay divergencia alcista → 100.
- **Divergencia alcista** (`lookback=5`): mínimo de precio actual más bajo que el anterior y RSI en
  ese mínimo más alto.
- **ATR(14)**: `TR = max(H−L, |H−C_prev|, |L−C_prev|)`; Wilder(14). `ATR% = ATR/close`.
- **MACD(12,26,9)**: `EMA12−EMA26`; `signal=EMA9(macd)`; `hist=macd−signal`; válido desde t≈33.
- **Bollinger(20,2)**: `middle=SMA20`, `σ` poblacional (ddof=0), bandas `±2σ`; NaN 19 iniciales.
- **Soportes/resistencias**:
  - Pivote: mínimo/máximo local en ventana `t−k..t+k`.
  - Clustering: valores ordenados; si `|v − primer_valor_cluster|/primer_valor ≤ threshold`, se
    agrupan; `level = promedio`, `touches = cantidad`.
  - Ajuste actual: `PIVOT_K = {1m:5, 5m:5, 15m:4, 30m:4, 1h:3, 4h:3, 1d:2, 1w:2}` y
    `cluster_thr = clip(0.8·ATR%, 0.003, 0.05)`. Antes (1.5% fijo y k=5) los soportes en 1D salían
    fragmentados/lejanos; ahora mejoran (ej. BTC 1D: soporte ~45,058 con 2 toques vs 42,507 con 1).
  - **Polaridad**: soportes rotos por encima del precio se agregan como resistencias (se toma el
    máximo de toques).
  - Soporte más cercano = mayor nivel `≤ close`; resistencia más cercana = menor nivel `≥ close`.
- **Volumen**: `vol_z = (vol_última_cerrada − media20) / std20(poblacional)`; si std=0 → 0;
  `volume_score = clip(50 + 20·vol_z, 0, 100)`.
- **Tendencia**: `spread% = (close−EMA200)/EMA200·100`;
  `slope% = (EMA50_t − EMA50_{t−5})/EMA50_{t−5}·100`;
  `x = spread%/10 + slope%/3`; `trend_score = 100/(1+e^−x)` (sigmoid; 50 = precio en EMA200).
- **Soporte score**: si hay soporte debajo: `100·exp(−dist_support/8)` (dist en %);
  si hay resistencia arriba: se resta `0.5·100·exp(−dist_resistance/8)`; `max(0, …)`.
- **Score final**: `0.25·trend + 0.35·support + 0.25·rsi + 0.15·volume`; **BUY si Score ≥ 75**, si no WAIT.
- **ETA**: objetivo = resistencia cercana (BUY) o soporte cercano (WAIT) o fallback ±10%/±3%;
  `velas = ceil((|ln(target/close)|/σ)^2)` con `σ=std(últimos 100 retornos log, ddof=1)`;
  `horas = velas · horas_por_vela`. Es una estimación de camino aleatorio, no una promesa.
- **Predictor auto (Fase 1)**: bootstrap Monte Carlo (2000 rutas) de retornos sobre vela base 1m
  (horizontal 1 min) y 1h (1h, 1d, 1w, 1mo) con checkpoints (1,24,168,720), ventana de sesión ±1h,
  deriva amortiguada `×1/(1+h/6)`, σ/hora desde velas 1h; devuelve cuantiles p25/p50/p75 de
  máximo/mínimo alcanzado y probabilidades de cierre arriba/abajo. Es Fase 1 (no ML).

---

## 6. Fase 2 (ML) — diseño previsto (NO implementado)

- Objetivo: clasificador binario `Y=1` si en las próximas `H` velas el precio toca `+TP` antes que
  `−SL` (**triple barrera**); time-out por signo del cierre; ventana `H` y barreras configurables
  (`1D`: TP +10%, SL −3%, H=15; timeframes más cortos: barreras más chicas).
- Features técnicas sin lookahead (14): `rsi_14`, `rsi_cross_up_30`, `ema50`, `ema200`,
  `above_ema200`, `ema50_slope`, `ema_spread`, `atr_14`, `atr_ratio`, `dist_support` (causal),
  `volume_zscore`, `ret_1`, `ret_3`, `ret_5`.
- Features de noticias (3): `news_sentiment`, `news_count_24h`, `news_momentum` (24h vs 24–48h).
  Regla: para la vela `t` usar solo noticias con `publishedAt ≤ cierre(t)`.
- Idea de NLP: **FinBERT** (`ProsusAI/finbert`, preentrenado en inglés financiero) para sentimiento:
  `polarity = P(positive) − P(negative)`; agregados por ventana 24h/48h; alternativa baseline léxico;
  ablar técnico vs técnico+léxico vs técnico+FinBERT. **Hoy FinBERT no está instalado ni descargado**
  (se deshizo el intento). Si se usa: instalar torch CPU + transformers y descargar el modelo en
  `quant-engine/models/finbert/` (ignorado por git) o usar caché HF; documentar versión/seed.
- Validación: walk-forward expandido; **purga/embargo de H velas** entre train y test por solapamiento
  de etiquetas (importante y ausente en la guía original). Escalado/vectorizador ajustado solo en train.
- Baselines: scorer Fase 1 como score continuo (AUC), momentum, azar, buy & hold.
- Métricas: AUC, Brier, log loss, precision/recall/F1; económicas netas de comisión (~0.1% por lado)
  y slippage; bootstrap/DeLong/McNemar para significancia.
- Guía conceptual: `docs/guia_ml_fase2.md`.

---

## 7. Idea original del artículo (v1) vs replanteo (v2)

### Idea original (desactualizada)
“Data leakage in Financial Machine Learning: Quantifying Metric Inflation and Mitigation via
Walk-Forward Validation”. Comparaba Random Forest (features técnicas + noticias básicas) contra
scorer determinista; contraste split aleatorio (con leakage) vs walk-forward honesto. Incluía
mercado cripto + acciones (`yfinance`), ingesta FastAPI/Prisma/Podman y cronograma de 12 semanas.
Hoy quedó desactualizada: cambió la arquitectura, no hay `yfinance` en Python, no hay ML implementado
y se decidió usar FinBERT para noticias.

### Replanteo v2 (documento completo: `docs/articulo_cientifico_v2.md`)
**Título de trabajo (ES):** *“Data leakage y sentimiento preentrenado en el trading de criptoactivos:
una evaluación walk-forward de variables técnicas y FinBERT”*
**Título de trabajo (EN):** *“Data Leakage and Pre-trained Sentiment in Cryptocurrency Trading:
A Walk-Forward Evaluation of Technical and FinBERT Features”*

**Pregunta general:** ¿cuánto inflan las métricas los distintos niveles de fuga de información en un
modelo híbrido técnico + NLP para criptoactivos, y qué aporta realmente FinBERT bajo evaluación honesta?

**Preguntas específicas**
- RQ1: ¿Cuánto se inflan AUC/Brier/retorno al pasar de evaluación ingenua a walk-forward honesto con purga/embargo?
- RQ2: ¿FinBERT agrega capacidad predictiva (AUC/Brier) sobre solo-técnico bajo walk-forward honesto?
- RQ3: ¿La mejora de ranking (si existe) se traduce en retorno neto tras comisiones y slippage vs
  scorer Fase 1 y baselines?
- RQ4: ¿El delta de leakage es mayor al agregar features NLP?

**Hipótesis**
- H1: la evaluación con leakage infla materialmente AUC y Brier respecto al walk-forward honesto.
- H2: FinBERT aporta mejora pequeña o nula en AUC honesto sobre features técnicas solas.
- H3: superar en AUC no se traduce necesariamente en retorno neto tras costos.
- H4: las etiquetas triple-barrera solapadas sin purga/embargo generan una fuga adicional medible
  incluso dentro de un esquema walk-forward.

**Contribuciones propuestas**
1. **Descomposición en 3 capas de leakage**:
   - **L1 (fuerte)**: split aleatorio 80/20 + escalado global (preprocesamiento con test) + sin purga.
   - **L2 (sutil)**: walk-forward expandido sin purga/embargo (etiquetas `t+1..t+H` se solapan entre
     train y test).
   - **L3 (honesto)**: walk-forward expandido, scaler/TF-IDF solo en train, **purga + embargo de H velas**.
   Reportar `delta_L1 = L1 − L3` y `delta_L2 = L2 − L3` en AUC, Brier y backtest.
2. **Ablación NLP**: técnico vs técnico+léxico vs técnico+FinBERT con el mismo pipeline.
3. **Backtest con costos** y significancia estadística (bootstrap de AUC, DeLong/McNemar, varias semillas).
4. **Pipeline reproducible**: snapshot de datos, arquitectura NestJS+PostgreSQL+Python, semillas y
   versiones congeladas, comandos reproducibles.

**Enfoques alternativos**
- **A. Leakage-first**: se puede hacer ya con velas; FinBERT queda como caso de estudio prospectivo.
- **B. FinBERT-first**: requiere archivo histórico de noticias alineado con velas (años, no días).
- **C. Híbrido A+B**: ideal y más ambicioso, condicionado a conseguir noticias históricas.

**Restricciones de datos para el paper**
- Velas 1D actuales (~500 por símbolo) son pocas para walk-forward con 5–8 folds y H=15; conviene
  paginar y traer ≥1,500–2,500 velas por símbolo en 1D/4H.
- Noticias históricas: hoy solo desde 2026-12-18 (~días). Opciones: importar archivo externo
  (CryptoPanic/GDELT/NewsAPI/Kaggle), estudio prospectivo, o estudio técnico + caso FinBERT reciente.
- FinBERT entrenado en inglés financiero (no cripto-específico); sesgo de fuentes RSS; cobertura
  desigual por activo; 24/7 vs horarios de noticias.
- Laptop/servidor sin GPU: RF/GBM tabular viable; FinBERT en CPU con batches chicos; deep learning
  fuera de alcance.

**Estructura tentativa del paper**: 1) Introducción; 2) Trabajo relacionado (leakage/purged CV,
FinBERT/NLP financiero, cripto); 3) Datos y arquitectura reproducible; 4) Metodología (features,
labels, L1/L2/L3, purga/embargo, modelos, baselines, métricas); 5) Resultados (inflación por capa,
ablación FinBERT, backtest costos, robustez); 6) Discusión y limitaciones; 7) Conclusión/trabajo futuro.

**Decisiones abiertas**: enfoque A/B/C; fuente de noticias históricas; mercado solo cripto o también
acciones; timeframes (1D+4H recomendado, ¿sumar 1H?); foco metodológico (leakage/purga) vs aplicado
(FinBERT); umbral de operación y costos asumidos.

---

## 8. Documentación disponible

En la raíz del workspace (`docs/`, fuera de git) y copias versionadas en `quant-engine/docs/`:
- `libro_de_estudio_velas_y_ecuaciones.md` — libro de velas + ecuaciones + 57 ejercicios + soluciones.
- `guia_numpy_ecuaciones.md` — ecuaciones paso a paso en NumPy.
- `guia_ml_fase2.md` — guía conceptual de ML (Fase 2).
- `articulo_cientifico_v2.md` — este replanteo en detalle.
- `articulo_cientifico.md`, `EXPERIMENTO.md` — idea original (v1) y protocolo inicial.
- `libro_de_estudio_quant.md`, `contexto_maestro_y_plan_de_estudio_quant.md` — material previo.
- `arquitectura_nestjs_python.md` — separación de servicios y flujo de datos.
- `README.md` — índice general de docs.
- `api/README.md` — backend NestJS; `quant-engine/README.md` — motor Python/Quant;
  `quant-engine/PENDIENTES.md` — estado y pendientes.

---

## 9. Preguntas sugeridas para Gemini

1. **Originalidad y encuadre**: ¿La descomposición L1/L2/L3 de leakage (split aleatorio → walk-forward
   sin purga → walk-forward con purga/embargo) es una contribución suficientemente novedosa para un
   paper/workshop? ¿Cómo la posicionarías frente a la literatura de *purged cross-validation* (López
   de Prado) y trabajos de leakage en ML financiero?
2. **Título y alcance**: ¿conviene enfocar el paper en leakage (A), en FinBERT (B) o híbrido (C)?
   ¿Qué título/resumen sería más atractivo y honesto?
3. **Diseño experimental**: ¿la matriz de evaluaciones L1/L2/L3 + ablación técnico/léxico/FinBERT +
   baselines + costos es suficiente? ¿Qué control o test estadístico agregarías (DeLong, bootstrap
   por bloques, embargo, múltiples semillas, corrección por múltiples comparaciones)?
4. **Purga/embargo con triple barrera**: ¿cómo implementar exactamente la purga cuando las etiquetas
   `t` miran `t+1..t+H` y los folds son expandidos? ¿Cuántas velas de embargo recomendarías?
5. **FinBERT**: ¿es adecuado `ProsusAI/finbert` para titulares cripto en inglés? ¿Cómo agregarías
   sentimiento (polarity P(pos)−P(neg), media 24h, conteo, momentum) y qué alternativas (FinBERT
   crypto, VADER, LLM, embeddings) compararías? ¿Cómo evitar lookahead con noticias?
6. **Datos**: ¿cómo conseguir/construir un dataset histórico de noticias cripto alineado con velas
   (fuentes abiertas, licencias, cobertura)? Si no se consigue, ¿es defendible un paper A (leakage)
   con features técnicas y un caso de estudio FinBERT prospectivo?
7. **Poder estadístico**: con ~500–2,500 velas 1D, 6 activos y walk-forward, ¿qué tamaño de muestra y
   qué métricas/intervalos de confianza harían falta para conclusiones creíbles? ¿Recomendás 4H/1H o
   más activos?
8. **Riesgos de revisión**: ¿qué críticas recibiría el paper (lookahead residual, supervivencia,
   costos, data snooping, sesgo de noticias, overfitting de hiperparámetros, tamaño de muestra) y
   cómo mitigarlas antes de escribir?
9. **Backtest**: ¿cómo convertir probabilidades en operaciones sin lookahead (entrada al cierre de
   `t`/apertura `t+1`, salidas TP/SL/timeout, comisiones, slippage) y qué métricas económicas
   reportar para no repetir el error de “win rate vs expectativa”?
10. **Plan de trabajo**: ¿qué orden de implementación/experimentos recomendarías para un autor solo
    que implementa Fase 2 por primera vez (empezar con 1 activo/1 timeframe, etc.)?

---

## 10. Preferencias del autor y principios del proyecto

- Idioma de trabajo: español; código/identificadores en inglés cuando corresponde.
- Preferencias: soluciones claras y legibles, sin mocks ni hardcode, tiempo real por temporalidad,
  mostrar porcentajes y precios, reproducibilidad, sin asesoría financiera.
- Rigor ante todo: un resultado negativo/nulo es válido; reportar siempre baselines, costos y
  validación honesta; sospechar de AUC ~0.99 o win rate ~95% (probable leakage).
