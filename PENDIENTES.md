# Pendientes del backend — qué falta y cómo implementarlo

> **Arquitectura actual (split NestJS/Python):** la API pública de producto (auth, market/velas,
> noticias RSS -> tabla `News`, proxy `/quant` + WS) vive en `../api` (NestJS :8000). Este repo
> (`quant-engine`) es el motor quant/ML interno (:8001): Fase 1 (ecuaciones/scorer/predictor/WS)
> y Fase 2 (ML consume `Candle` y `News` desde PostgreSQL). Ver `docs/arquitectura_nestjs_python.md`.


> Estado real del proyecto (actualizado). Lo que ya está hecho vive en el código;
> acá quedan las tareas que faltan, con pistas de cómo hacerlas.

---

## ✅ Ya implementado (referencia)

- **Motor de ecuaciones** (`quant/domain/equations/`): EMA, RSI, ATR, soportes, resistencias, divergencia RSI, MACD, Bollinger.
- **Scorer** (`quant/services/service.py`): tendencia (sigmoid), soporte (exp), RSI, volumen; `live_price`; `action`; ETA aproximado.
- **API Quant**: `/quant/score/{symbol}`, `/quant/screener`, `/quant/predict/{symbol}` (predictor Fase 1 por volatilidad), WS `/ws/screener?interval=...`.
- **Market**: symbols, tickers, futuros, acciones (yfinance), precios, velas (últimas N), `POST /market/candles/fetch`.
- **Noticias**: `ml/domain/sentiment.py` (`fetch_news` RSS CoinTelegraph/Decrypt/CryptoSlate, sentimiento por palabras clave, `aggregate_sentiment`) + endpoints `/ml/news`, `/ml/news/features`.
- **Auth**: modelo `User` en Prisma, `/auth/register`, `/auth/login`, `/auth/me`, `/auth/config`, Google OAuth (server-side) `/auth/google` + `/auth/google/callback`.
- **Tests**: `tests/test_equations.py`, `test_ws.py`, `test_predict.py`, `test_auth.py`.

---

## 1. ML Fase 2 (el corazón del artículo)

**Base implementada** (ver `docs/ml_inicio_rapido.md`): `text.py` (tokenizador + léxico),
`features.py`, `labeling.py`, `model.py`, `services/dataset.py`, `scripts/train_ml.py` y
`tests/test_ml_fase2.py`. El CLI entrena por símbolo/timeframe, evalúa walk-forward vs leakage,
hace backtest simple y guarda `models/rf_*.joblib` + métricas JSON.

Pendiente para vos / iteración:
- Ajustar features, tokenizador/léxico, barreras por timeframe e hiperparámetros (sin mirar test).
- Bajar más velas (paginación >1000) y evaluar baselines (scorer Fase 1, azar, buy & hold).
- Integrar `MlService.train/predict` y endpoints NestJS `POST /ml/train`, `GET /ml/predict/{symbol}`.
- Noticias históricas: `News` se acumula desde dic-2026; importar archivo externo si querés cobertura pasada.

---

## 1.b Predicciones históricas + cronjob (dataset para ML)

Ver **`docs/guia_predicciones_cronjob.md`**: guía paso a paso para crear la tabla `Prediction`,
generar predicciones en todas las temporalidades, resolver cuáles se cumplieron (y cuánto se
pasaron o faltó) y programar el cronjob (APScheduler o `crontab`).

---

## 2. Predictor Fase 2

- Entrenar un clasificador binario "¿toca +X% (o un precio) en H velas?" y exponerlo en un endpoint.
- Mostrar en el panel *Predicter* del detalle la probabilidad del modelo + la del baseline de volatilidad (comparación honesta).
- Persistir modelos con `joblib` en `quant-engine/models/`.

---

## 3. Persistencia de operaciones y señales (modelos ya en Prisma)

- `Trade`: CRUD (`/trades`) para el diario/analítica (`frontend/app/(app)/trading` hoy muestra estado vacío).
- `Signal`: guardar señales BUY cuando `score >= 75` (hoy solo se calculan al vuelo).
- Frontend: conectar analítica/dashboard a esos endpoints cuando existan.

---

## 4. Watchlist por usuario

Hoy los favoritos viven en `localStorage`. Para guardarlos por cuenta:
- Modelo `Watchlist` (o `UserWatchlist`) en Prisma.
- Endpoints `GET/PUT /watchlist` con el token JWT (`get_current_user` ya existe en `auth/controllers/controller.py`).

---

## 5. Proteger endpoints con auth (opcional)

Hoy `/auth/me` usa JWT pero el resto de la API es pública. Si querés cerrarla:
- Agregar dependencia `get_current_user` a los controllers que correspondan.
- El frontend ya guarda el token en `localStorage` (`lib/auth.ts`).

---

## 6. Google OAuth — activar credenciales

1. Google Cloud Console → APIs & Services → Credentials → OAuth 2.0 Client ID (Web).
2. Redirect URI: `http://localhost:8000/api/v1/auth/google/callback`.
3. En `quant-engine/.env`:
   ```env
   GOOGLE_CLIENT_ID="tu-client-id"
   GOOGLE_CLIENT_SECRET="tu-client-secret"
   ```
4. Reiniciar el backend. El botón "Continuar con Google" se habilita solo (`/auth/config`).

---

## 7. Notificaciones y automatización

- **Telegram**: módulo `notifications/` (o servicio simple) que envíe alerta cuando `score >= 75`.
- **APScheduler**: ingesta periódica de velas para la watchlist (hoy se refresca a mano vía `POST /market/candles/fetch`).

---

## 8. Deuda técnica / pulido

- `docs/codigo/` y `docs/EXPERIMENTO.md` pueden quedar desfasados con la estructura modular actual.
- Tests para `MarketService.list_candles` (últimas N velas) y para `sentiment.fetch_news` (parseo RSS con XML fake).
- `requirements.txt`: agregar `scikit-learn` y `joblib` cuando se implemente Fase 2.
