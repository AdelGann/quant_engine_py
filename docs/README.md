# Documentación del proyecto Meridian

> Los docs están en `docs/` en la raíz del workspace (`/home/chafic-laptop/Documentos/workstation/personal/economist/docs`),
> que **no es un repositorio git**. Los repos son `quant-engine/` (Python Quant/Fase 1),
> `api/` (NestJS) y `frontend/` / `mobile/`.

## Empezar por acá
| Documento | Qué contiene |
|---|---|
| **`contexto_para_gemini.md`** | Contexto maestro autocontenido (estado, arquitectura, velas, ecuaciones, datos, artículo v2 y preguntas) para consultar con Gemini/LLM |

| **`libro_de_estudio_velas_y_ecuaciones.md`** | Libro de estudio de velas (OHLCV), agregación, retornos, EMA/SMA/Wilder/RSI/ATR/MACD/Bollinger, soportes/resistencias, scorer/ETA, **ejercicios propuestos + soluciones** y plan de 4 semanas |
| **`guia_numpy_ecuaciones.md`** | Explicación ecuación por ecuación con implementación NumPy paso a paso |

## Arquitectura y operación
| Documento | Qué contiene |
|---|---|
| **`arquitectura_nestjs_python.md`** | Separación NestJS (API pública, auth, market, News, proxy) / Python (solo Quant/Fase 1; Fase 2 pendiente) |
| **`guia_ssh_db_dev.md`** | Túnel SSH a PostgreSQL de desarrollo |
| **`guia_predicciones_cronjob.md`** | Guía planificada para predicciones históricas + cronjob |
| **`../api/README.md`** | README del backend NestJS (endpoints, env, deploy) |
| **`../quant-engine/PENDIENTES.md`** | Estado y pendientes del motor Python |

## Investigación / ML (Fase 2 pendiente)
| Documento | Qué contiene |
|---|---|
| **`guia_ml_fase2.md`** | Guía conceptual de Fase 2 (features, labeling, Random Forest, walk-forward, leakage) |
| **`EXPERIMENTO.md`** | Protocolo experimental original (en revisión por replanteo del artículo) |
| **`articulo_cientifico.md`** | Idea original del artículo (en revisión por replanteo) |
| **`libro_de_estudio_quant.md`** | Libro general del proyecto (incluye visión, Fase 1 y conceptos de ML) |
| **`contexto_maestro_y_plan_de_estudio_quant.md`** | Contexto y hoja de ruta original |
| **`articulo_cientifico_v2.md`** | Replanteo propuesto del artículo (FinBERT + leakage + walk-forward) |

## Nota de estado
- Python (`quant-engine`) quedó **solo con el motor de ecuaciones/Fase 1** (`/api/v1/quant/*` y `/api/v1/ws/screener`).
  Se eliminaron de Python auth, market REST, noticias RSS y todo el andamiaje de ML/FinBERT que se había iniciado.
- La API pública (auth, market/velas, noticias RSS → tabla `News`, proxy a Python) está en NestJS (`api/`).
- La Fase 2 (ML) queda para implementarla vos; `Candle` y `News` ya están en PostgreSQL.
