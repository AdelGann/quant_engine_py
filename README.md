# Meridian Quant Engine (Python — Fase 1: ecuaciones y scorer)

Servicio interno de Meridian (`127.0.0.1:8001`). **Solo motor determinista/Quant**:
EMA, SMA, Wilder, RSI, ATR, MACD, Bollinger, divergencias, soportes/resistencias, scorer 0–100,
ETA, predictor por bootstrap y WebSocket del screener (`/api/v1/ws/screener`).

- API pública (auth, market/velas, noticias RSS, proxy): **NestJS** en `../api`.
- Fase 2 (ML): **pendiente**; la implementás vos. Ver `docs/guia_ml_fase2.md`.
- Datos: PostgreSQL compartido, tablas `Candle` (velas) y `News` (noticias, las llena NestJS).

## Documentación
- `docs/libro_de_estudio_velas_y_ecuaciones.md` — **libro de estudio**: velas, OHLCV, ecuaciones, ejercicios y soluciones.
- `docs/guia_numpy_ecuaciones.md` — ecuaciones paso a paso en NumPy.
- `docs/guia_ml_fase2.md` — guía conceptual de Fase 2.
- `docs/articulo_cientifico_v2.md` — replanteo del artículo científico.
- `PENDIENTES.md` — estado y tareas pendientes.
- `docs/README.md` — índice general (también en `../docs/`).

## Correr local
```bash
cd quant-engine
# (si usás la DB remota de desarrollo) ./scripts/dev_db_tunnel.sh
API_PORT=8001 .venv/bin/python scripts/run_api.py
```
El proxy de NestJS (`http://localhost:8000/api/v1/quant/*` y `/api/v1/ws/*`) apunta a `http://127.0.0.1:8001`.

## Tests
```bash
.venv/bin/python -m pytest tests/ -q
```
39 tests: ecuaciones, predictor Fase 1 y WebSocket (los tests de auth/market/news se movieron con NestJS).
