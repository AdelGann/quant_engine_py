# Libro de estudio — Velas y ecuaciones del motor quant (Fase 1)

> Objetivo: entender **qué es una vela**, cómo se convierte en números y cómo se calculan a mano
> (y en NumPy) todas las ecuaciones del motor: SMA, EMA, Wilder, RSI, ATR, MACD, Bollinger,
> divergencia, soportes/resistencias, volumen, scorer y ETA.
>
> Este libro es autocontenido. El código de referencia está en
> `quant-engine/src/modules/quant/domain/equations/` y `quant-engine/src/modules/quant/services/service.py`.
> La Fase 2 (Machine Learning) queda fuera: este libro es la base matemática que necesitás antes de ML.

---

## Cómo usar este libro

1. Leé una sección y **hacé el ejemplo a mano** antes de mirar el código.
2. Resolvé los ejercicios de la Parte III en un cuaderno o en Python; al final están las
   soluciones/pistas (Parte IV).
3. Verificá tus fórmulas contra el repo:
   ```bash
   cd quant-engine
   .venv/bin/python -m pytest tests/ -q
   ```
4. Si algo no coincide con el código, compará con `quant-engine/src/modules/quant/domain/equations/*.py`.
   El código es la fuente de verdad cuando hay diferencias de convención.

### Plan sugerido (4 semanas, 1 h/día)
| Semana | Contenido | Ejercicios |
|---|---|---|
| 1 | Parte I: velas, OHLCV, temporalidades, volumen, agregación | A y B |
| 2 | Retornos, volatilidad, SMA, EMA, Wilder, RSI, ATR | C y D (1–8) |
| 3 | MACD, Bollinger, divergencia, soportes/resistencias | D (9–12) y E |
| 4 | Scorer, ETA, interpretación, lookahead, debugging | F y repaso |

---

# Parte I — La vela (OHLCV)

## 1.1 Qué es una vela

Una **vela** (candlestick) resume la actividad de un activo durante un **intervalo de tiempo**
(llamado *temporalidad* o *timeframe*). Para ese intervalo se guardan cinco valores:

| Campo | Significado |
|---|---|
| **O**pen | Primer precio negociado al inicio del intervalo |
| **H**igh | Precio máximo alcanzado durante el intervalo |
| **L**ow | Precio mínimo alcanzado durante el intervalo |
| **C**lose | Último precio negociado al cierre del intervalo |
| **V**olume | Cantidad negociada durante el intervalo (en cripto spot de Binance: volumen en el activo base, ej. BTC) |

En la base de datos además guardamos:

- `symbol`: par (ej. `BTCUSDT`).
- `interval`: duración de la vela (`1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`, `1w`).
- `openTime`: **inicio** del intervalo en UTC (clave de unicidad junto con símbolo e intervalo).

> **Idea clave:** una vela no es "un precio", es un **resumen de una subasta durante un tiempo**.
> El mismo mercado produce velas distintas según el intervalo que elijas (una vela de 1h contiene
> 12 velas de 5m, 60 de 1m, etc.).

### Vela cerrada vs vela en formación

- Una vela está **cerrada** cuando su intervalo terminó: OHLCV ya no cambia y es la que usás para
  calcular señales/indicadores.
- La **vela en curso** (la última) está abierta: su `high`, `low`, `close` y `volume` siguen
  cambiando hasta el cierre. En el motor se distingue:
  - Para el **volumen** se usa la última vela cerrada (el volumen parcial engaña).
  - Para el **precio en vivo** se reemplaza temporalmente el `close` de la última vela por el
    último precio (solo para el cálculo en tiempo real).
- ¿Cómo saber si está en formación? `openTime + duración(interval) > ahora(UTC)`.

## 1.2 Anatomía de una vela

```
Alcista (C >= O)                    Bajista (C < O)
                                    
      │  mecha superior (wick)           │
      │                                 ┌─┐  mecha superior
    ┌─┴─┐  H                           │ │
    │   │                               │ │
    │   │  cuerpo (body)                │ │  cuerpo
    │   │                               │ │
    └─┬─┘  L                           └─┴┐
      │                                 │
      │  mecha inferior                   │  mecha inferior
```

- **Cuerpo**: distancia entre `open` y `close`. Si `close > open` (verde/alcista), los compradores
  dominaron el intervalo; si `close < open` (rojo/bajista), los vendedores.
- **Mecha superior**: `high - max(open, close)`. Muestra hasta dónde subió el precio antes de
  ser rechazado/cerrar más abajo.
- **Mecha inferior**: `min(open, close) - low`. Muestra hasta dónde bajó antes de recuperar.
- **Rango total**: `high - low`.
- **Doji**: cuerpo casi nulo (`open ≈ close`), indecisión.

### Ejemplo numérico

| Vela | O | H | L | C | V | Cuerpo | Mecha sup. | Mecha inf. | Rango | Cambio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 100 | 110 | 95 | 105 | 1200 | 5 (verde) | 5 | 5 | 15 | +5% |
| B | 105 | 108 | 100 | 101 | 900 | 4 (roja) | 3 | 1 | 8 | -3.81% |
| C | 101 | 101.5 | 100.5 | 101 | 700 | 0 (doji) | 0.5 | 0.5 | 1 | 0% |

Lectura:
- A: compradores empujaron de 100 a 105, pero rechazo en 110 y absorción en 95 → rango amplio.
- B: vendedores devolvieron parte; mecha inferior corta (1) → poca recuperación.
- C: indecisión, rango chico, volumen menor.

La **dirección** de una vela se define por `close` vs `open`, **no** por el color de la mecha.
Un cuerpo verde con mecha superior enorme = compradores ganaron el cierre pero los vendedores
fueron fuertes en el máximo.

## 1.3 Invariantes que siempre deben cumplirse

Para toda vela:

1. `low <= min(open, close) <= max(open, close) <= high`
2. `volume >= 0`
3. `openTime` es único por `(symbol, interval)` y estrictamente creciente en la serie.
4. El `openTime` de la vela siguiente es `openTime + duración(interval)` (salvo velas faltantes).
5. `high >= low` (y `high == low` solo si no hubo movimiento).

En la DB la restricción `@@unique([symbol, interval, openTime])` garantiza unicidad; al refrescar
velas se hace **upsert** (inserta si no existe, actualiza si ya existe; por ejemplo, la vela en
formación que cambia con el tiempo).

### Velas faltantes y huecos

- En cripto (Binance Spot, 24/7) no hay cierres de mercado diarios; pueden faltar velas por caídas
  de datos/red o porque el activo no operaba.
- En acciones hay huecos por apertura/cierre de sesión y fines de semana; por eso el **True Range**
  mira también el cierre anterior (para contar el gap).
- Si falta una vela, `openTime` salta: no asumas que el índice `t` es exactamente `t` minutos.

## 1.4 Temporalidades

| Temporalidad | Duración | Velas por día (24/7) | Velas por año |
|---|---|---|---|
| `1m` | 1 minuto | 1440 | ~525,600 |
| `5m` | 5 minutos | 288 | ~105,120 |
| `15m` | 15 minutos | 96 | ~35,040 |
| `30m` | 30 minutos | 48 | ~17,520 |
| `1h` | 1 hora | 24 | ~8,760 |
| `4h` | 4 horas | 6 | ~2,190 |
| `1d` | 1 día | 1 | ~365 |
| `1w` | 1 semana | 1/7 | ~52 |

- En el motor las velas se guardan en **UTC**; Binance también usa UTC para `openTime`.
- Más chica la temporalidad = **más ruido** y más velas; más grande = **más contexto** pero menos
  datos para aprender y señales más lentas.
- El **lookahead** (mirar el futuro) en velas aparece cuando usás la vela `t` para decidir algo
  antes de su cierre o cuando una ecuación usa velas `t+1..t+k` para calcular algo en `t`
  (ojo con pivotes de soporte: `find_support_zones(lows, k=2)` necesita `k` velas a la derecha
  para confirmar el mínimo → las últimas `k` velas no pueden tener soporte confirmado).

## 1.5 Volumen

- En Binance Spot, para `BTCUSDT`, `volume` suele ser volumen en **BTC** (activo base);
  `quoteAssetVolume` es en USDT. Nuestra tabla guarda `volume`.
- El volumen confirma movimiento: una vela grande con volumen bajo es sospechosa; una ruptura con
  volumen alto es más creíble.
- En el motor:
  - `vol_mean = media de las últimas 20 velas` (cerradas)
  - `vol_std = desvío estándar de las últimas 20` (poblacional, `ddof=0` en NumPy)
  - `volume_z = (última vela cerrada - vol_mean) / vol_std` (si `vol_std > 0`, si no `0`)
  - `volume_score = clip(50 + 20 * volume_z, 0, 100)`

## 1.6 Agregar velas (1m → 5m → 1h)

Una vela mayor se construye a partir de las menores del intervalo:

- `open` = primer `open` del bloque.
- `high` = máximo de los `high`.
- `low` = mínimo de los `low`.
- `close` = último `close` del bloque.
- `volume` = suma de los `volume`.
- `openTime` = primer `openTime` del bloque.

Ejemplo con tres velas de 5m (`00:00`, `00:05`, `00:10`) para formar una de 15m (`00:00`):

| 5m | O | H | L | C | V |
|---|---:|---:|---:|---:|---:|
| 00:00 | 100 | 104 | 99 | 103 | 10 |
| 00:05 | 103 | 107 | 102 | 105 | 20 |
| 00:10 | 105 | 106 | 101 | 102 | 15 |
| **15m resultante** | **100** | **107** | **99** | **102** | **45** |

¡Atención! Para que la agregación sea correcta, las velas menores deben estar alineadas al bloque
de tiempo (00:00–00:15) y en UTC. Si la última vela de 5m está en formación, la de 15m también.

---

# Parte II — De la vela a las ecuaciones

Convenciones del repo:
- Arrays ordenados de **vieja a nueva**: índice `0` es la vela más antigua, `-1` (o `t = n-1`) la última **cerrada**.
- Todo se calcula con `numpy` (`np.asarray(..., dtype=float)`).
- Las ecuaciones devuelven un array **alineado con `close`**: `out[t]` corresponde a la vela `t`.
- Al inicio hay `NaN` por **calentamiento** (warmup): se necesitan `N` velas para el primer valor válido.
- **Causalidad**: cada valor en `t` usa solo información `<= t` (salvo la etiqueta futura de ML, que no es una ecuación de Fase 1).

## 2.1 Retornos y volatilidad

### Retorno simple
$$r_t = \frac{C_t - C_{t-1}}{C_{t-1}}$$

### Retorno logarítmico
$$r_t = \ln\left(\frac{C_t}{C_{t-1}}\right)$$

Ventajas del logarítmico: se suman en el tiempo ($\ln(C_3/C_0) = r_1 + r_2 + r_3$), son más
simétricos (subir 10% y bajar 10% no se cancela en simple, sí casi en log), y son la base de la
volatilidad y del predictor.

- **Volatilidad por vela**: `σ = std(retornos logarítmicos, ddof=1)`. En el predictor/ETA se usan
  los últimos 100 retornos.
- **Cambio 24h** (`_change_24h`): busca la vela cuyo `openTime` está más cerca de `openTime_última - 24h`
  y calcula `(close_actual - close_ref) / close_ref * 100`. Funciona en cualquier temporalidad.

Ejemplo: closes `[100, 110, 99]` → retornos simples `+10%`, `-10%`; log `ln(1.1)=0.09531`, `ln(0.9)=-0.10536`.

## 2.2 SMA — Media Móvil Simple

$$SMA_t(N) = \frac{1}{N}\sum_{i=t-N+1}^{t} C_i$$

- Primer valor válido: `t = N-1`; antes `NaN`.
- En código: `equations/sma.py` (bucle sobre ventanas; para N=3, closes `[10,11,12,13,14]` → `[NaN, NaN, 11, 12, 13]`).

## 2.3 EMA — Media Móvil Exponencial (semilla SMA)

$$EMA_t = \alpha C_t + (1-\alpha) EMA_{t-1}, \qquad \alpha = \frac{2}{N+1}$$

- **Semilla**: en `t = N-1` se usa `SMA(N)` de las primeras `N` velas (como TradingView).
- Antes de `N-1`: `NaN`.
- El código salta `NaN` iniciales (útil para EMA de la línea MACD).
- Ejemplo N=3, closes `[10,11,12,13,14]`: semilla en `t=2` = 11; `α=0.5`; `t=3`: `0.5·13 + 0.5·11 = 12`; `t=4`: `0.5·14 + 0.5·12 = 13`.
- Código: `equations/ema.py`.

**¿Por qué EMA?** Da más peso a lo reciente y suaviza el ruido; el cruce de precio/EMA o EMA50/EMA200
se usa para tendencia.

## 2.4 Suavizado de Wilder

Igual que una EMA pero con $\alpha = 1/N$ y semilla SMA(N):

$$S_t = \frac{S_{t-1}(N-1) + x_t}{N}, \qquad S_{N-1} = \frac{1}{N}\sum_{i=0}^{N-1} x_i$$

Se usa en RSI y ATR. Ejemplo N=3, valores `[1,2,3,4,5]`: semilla `t=2` = 2; `t=3` = (2·2+4)/3 = 2.6667; `t=4` = (2.6667·2+5)/3 = 3.4444.
Código: `equations/wilder.py`.

## 2.5 RSI — Índice de Fuerza Relativa

Pasos:
1. `delta = diff(close)` → `U_t = max(delta_t, 0)`, `D_t = max(-delta_t, 0)`.
2. Suavizar `U` y `D` con **Wilder** período `N=14` → `avg_gain`, `avg_loss`.
3. `RS = avg_gain / avg_loss`; `RSI = 100 - 100/(1+RS)`.
4. Alinear con `close`: como `delta` tiene un elemento menos, se antepone un `NaN`.

Detalles importantes:
- `avg_loss == 0` → el código devuelve **RSI = 100** (evita división por cero). En una serie
  **totalmente plana** (`avg_gain = avg_loss = 0`) el código actual también devuelve 100; es una
  convención/limitación a tener en cuenta (lo correcto suele ser 50 o 0). Ejercicio F5.
- Todo sube (`avg_loss=0`) → 100; todo baja (`avg_gain=0, avg_loss>0`) → 0.
- Interpretación: `RSI > 70` sobrecompra, `RSI < 30` sobreventa; `50` equilibrio.
- **Divergencia alcista** (`equations/divergence.py`): compara dos ventanas consecutivas de
  `lookback=5`: si el mínimo de precio actual es **más bajo** que el mínimo anterior pero el RSI en
  ese mínimo es **más alto** → divergencia alcista (posible agotamiento de la caída).
- En el **scorer**: `rsi_score = clip((70 - RSI)/40 * 100, 0, 100)` → RSI 30 → 100, RSI 50 → 50,
  RSI 70 → 0; si hay divergencia alcista → 100 (el scorer busca sobreventa/rebote, no momentum).

## 2.6 ATR — Average True Range

El **True Range** de la vela `t` es el mayor de:
$$\text{TR}_t = \max\big(H_t - L_t,\; |H_t - C_{t-1}|,\; |L_t - C_{t-1}|\big)$$

- Incluye el **gap** respecto al cierre anterior (importante en acciones y huecos).
- En `t=0` el código usa `prev_close = close[0]` → `TR_0 = H_0 - L_0`.
- `ATR = Wilder(TR, period=14)`; primer valor válido en el índice 13.
- `ATR% = ATR / close` se usa para umbrales adaptativos (soportes) y stops dinámicos.
- Ejemplo con gap: `C_{t-1}=100`, `H_t=108`, `L_t=96` → `TR = max(12, 8, 4) = 12`.

Código: `equations/atr.py`.

## 2.7 MACD y Bandas de Bollinger

### MACD
- `MACD_line = EMA(close, 12) - EMA(close, 26)`.
- `Signal = EMA(MACD_line, 9)`.
- `Histogram = MACD_line - Signal`.
- Primer `MACD_line` válido en `t=25` (EMA26); `Signal` salta los NaN iniciales y su primer valor
  válido es en `t=33`; `Histogram` válido desde `t=33`.
- Código: `equations/macd.py`.

### Bollinger
- `middle = SMA(close, 20)`
- `σ = desvío estándar poblacional (ddof=0)` de las últimas 20 velas
- `upper = middle + 2σ`, `lower = middle - 2σ`
- Implementación con `sliding_window_view`; NaN en las primeras 19 filas.
- Ejemplo periodo 3, closes `[1,2,3]`: media 2, σ poblacional `sqrt(2/3) ≈ 0.8165`,
  upper ≈ 3.633, lower ≈ 0.367.
- Código: `equations/bollinger.py`.

## 2.8 Soportes y resistencias

### Idea
Un **soporte** es una zona donde el precio rebotó varias veces (mínimos locales); una
**resistencia** es donde fue rechazado (máximos locales). No son líneas mágicas: son **zonas**.

### Detección (`find_support_zones` / `find_resistance_zones`)
1. Un punto `t` es mínimo local si `low[t]` es el mínimo de la ventana `low[t-k .. t+k]`
   (ventana de `2k+1` velas).
2. Se juntan los mínimos ordenados: si `|valor - primer_valor_del_cluster| / primer_valor <= threshold`,
   se agregan al mismo cluster; si no, se crea otro.
3. Cada zona devuelve `{"level": promedio del cluster, "touches": cantidad de mínimos}`.

Ejemplo con `k=2`, `threshold=0.015` (1.5%), lows:
`[10, 9, 8, 9, 10, 9, 8.1, 9, 10]`
- Mínimos locales: `t=2` (8) y `t=6` (8.1).
- Distancia: `|8.1-8|/8 = 1.25% <= 1.5%` → mismo cluster.
- Zona: `level = (8+8.1)/2 = 8.05`, `touches = 2`.

### Ajustes del motor actual (importante para 1D)
- Un `threshold` fijo de 1.5% fragmentaba los niveles en 1D y `k=5` ignoraba los mínimos recientes.
  Ahora:
  - `cluster_thr = clip(0.8 * ATR% , 0.003, 0.05)` (0.3% a 5%).
  - `PIVOT_K = {1m:5, 5m:5, 15m:4, 30m:4, 1h:3, 4h:3, 1d:2, 1w:2}`.
- **Polaridad**: un soporte roto (nivel `> close`) se agrega como resistencia (y viceversa
  conceptualmente); en el código los soportes por encima del precio se suman a `resistance_touches`.
- **Soporte más cercano**: el mayor `level <= close`.
- **Resistencia más cercana**: el menor `level >= close` (considerando resistencias + soportes rotos).
- `dist_support = (close - support) / support * 100`.
- **Cuidado con la causalidad**: los pivotes necesitan `k` velas a la derecha para confirmarse.
  Para features de ML estrictas hay que calcularlos solo con `lows[:t+1]` o aceptar que las últimas
  `k` velas no tienen pivote confirmado. En Fase 1 (estado actual) se calculan sobre toda la serie
  histórica disponible.

## 2.9 Volumen, tendencia y ETA (scorer)

### Score de tendencia (`_trend_score`)
$$spread = \frac{close - EMA200}{EMA200}\cdot 100, \qquad slope = \frac{EMA50_t - EMA50_{t-5}}{EMA50_{t-5}}\cdot 100$$
$$x = \frac{spread}{10} + \frac{slope}{3}, \qquad trend = \frac{100}{1 + e^{-x}}$$

- `close = EMA200` y `slope = 0` → 50; por encima → >50; por debajo → <50 (sigmoid suave, nunca 0).

### Score de soporte (`_support_score`)
- Si hay soporte debajo: `score = 100 · exp(-dist_support / 8)`.
- Si hay resistencia arriba: se resta `0.5 · 100 · exp(-dist_resistance / 8)`.
- `score = max(0, score)`. Nunca queda exactamente en 0 de golpe: decae exponencialmente.

### Score de volumen (`_volume_score`)
- `volume_z = (vol_última_cerrada - media_20) / std_20`
- `volume_score = clip(50 + 20·z, 0, 100)` → z=0 da 50, z=+2.5 da 100, z=-2.5 da 0.

### Score final
$$Score = 0.25\cdot trend + 0.35\cdot support + 0.25\cdot rsi + 0.15\cdot volume$$
- `BUY` si `Score >= 75`; si no, `WAIT`.
- Ejemplo: trend 40, support 50, rsi 25, volume 60 → `0.25·40 + 0.35·50 + 0.25·25 + 0.15·60 = 10 + 17.5 + 6.25 + 9 = 42.75` → WAIT.

### ETA (`_eta`)
- Si `BUY`: objetivo = resistencia más cercana o `close·1.1`; si `WAIT`: objetivo = soporte más
  cercano o `close·0.97`.
- `σ = std(retornos logarítmicos de las últimas 100 velas, ddof=1)`.
- `d = |ln(objetivo / close)|`; `velas = ceil((d/σ)^2)`; `horas = velas · horas_por_vela`.
- Es una estimación de camino aleatorio (no una promesa); la distribución real tiene colas pesadas.

## 2.10 Predictor automático (Fase 1) — idea general

El predictor de Fase 1 no es ML: simula **rutas Monte Carlo** con bootstrap de retornos históricos
(2000 rutas) sobre la vela base (`1h` para horizontes de 1h a 1 mes; `1m` para 1 minuto), con
checkpoints (1, 24, 168, 720 pasos), ventana de sesión (±1h), deriva amortiguada y σ/hora desde
velas de 1h. Devuelve cuantiles del máximo/mínimo alcanzado (p25/p50/p75), probabilidades de tocar
objetivos y de cierre arriba/abajo. Se apoya en las mismas velas OHLCV; no usa futuro.

---

# Parte III — Ejercicios propuestos

> Notación: `*` básico, `**` intermedio, `***` avanzado. Las soluciones/pistas están en la Parte IV.

## A. Velas y OHLCV

- **A1 (*)** Dada la vela `O=50, H=58, L=47, C=55`: calcular cuerpo, mecha superior, mecha inferior,
  rango total y cambio porcentual.
- **A2 (*)** ¿Es alcista o bajista? ¿Qué te dice la mecha superior de 3 unidades?
- **A3 (*)** Escribí los 5 invariantes que debe cumplir toda vela y encontralos en el schema Prisma
  (`quant-engine/prisma/schema.prisma`).
- **A4 (*)** ¿Cuál es la diferencia entre una vela de 1h cerrada y la vela de 1h en curso? ¿Por qué
  el motor usa la última vela cerrada para el volumen?
- **A5 (*)** Dada la vela `O=100, H=100, L=100, C=100, V=0`: ¿qué tipo de vela es? ¿Es válida?
- **A6 (**)** Tenés tres velas de 5m alineadas a las 12:00, 12:05 y 12:10:
  `(O=10,H=12,L=9,C=11,V=5)`, `(11,13,10,12,7)`, `(12,12,8,9,4)`. Construí la vela de 15m
  resultante (OHLCV y openTime).
- **A7 (**)** ¿Por qué una vela de 1D de Binance no necesariamente empieza a la medianoche de tu
  país? ¿Qué zona horaria usa Binance y cómo se guarda en la DB?
- **A8 (**)** Escribí una función Python `assert_valid_candle(c)` que lance `AssertionError` si se
  viola algún invariante OHLCV.
- **A9 (**)** ¿Qué significa que falte una vela en `1h`? ¿Qué chequeo harías sobre `openTime` para
  detectar huecos en una serie?
- **A10 (**)** Leé `src/modules/quant/services/service.py` (`compute_score`) y explicá qué pasa
  con `highs[-1]` y `lows[-1]` cuando llega `live_price`. ¿Por qué no se hace lo mismo con el volumen?
- **A11 (*)** ¿Qué es el volumen en Binance Spot para `BTCUSDT` (BTC o USDT)? ¿Qué campo de la API
  de Binance trae el volumen en USDT?
- **A12 (**)** ¿Por qué una vela con cuerpo verde y mecha superior muy larga puede ser señal de
  debilidad? Escribí un ejemplo numérico.
- **A13 (**)** Un activo cotiza 24/7. ¿Cuántas velas de 4h hay en una semana? ¿Y de 1w en un año
  (aproximado)?
- **A14 (*)** ¿Qué diferencia hay entre `openTime` y `closeTime` de una vela? ¿Cuál usás como clave
  única y por qué?
- **A15 (**)** Escribí en Python una función `to_15m(candles_5m)` que agregue velas de 5m a 15m
  (asumiendo bloques alineados) y devuelva una lista de dicts OHLCV.

## B. Volumen y agregación

- **B1 (*)** ¿Por qué el volumen de una vela en formación no sirve para calcular el z-score?
- **B2 (**)** Con las últimas 20 velas cerradas de volumen, la media es 1000 y el desvío poblacional
  200. La última vela cerrada tuvo volumen 1400. Calculá `volume_z` y `volume_score`.
- **B3 (**)** ¿Qué `volume_z` se necesita para que `volume_score` llegue a 90? ¿Y a 0?
- **B4 (**)** Si el volumen de las últimas 20 velas es constante (std=0), ¿qué devuelve el código
  para `volume_z` y `volume_score`?
- **B5 (**)** Verificá que agregar velas de 1m a 5m con la regla OHLCV estándar conserva el volumen
  total y el rango máximo/mínimo del bloque. ¿Qué pasa con el `open` si la primera vela de 1m falta?
- **B6 (***)** Implementá `aggregate_candles(candles, factor)` en Python que agrupe cada `factor`
  velas consecutivas y devuelva OHLCV agregado; usalo para pasar de 5m a 15m con `factor=3`.

## C. Retornos y volatilidad

- **C1 (*)** Con closes `[100, 110, 99]` calculá retornos simples y logarítmicos de cada paso.
- **C2 (*)** ¿Por qué se prefiere el retorno logarítmico para calcular volatilidad?
- **C3 (**)** Con retornos logarítmicos `[0.01, -0.02, 0.015, 0.005]`, calculá la volatilidad por
  vela con `ddof=1`.
- **C4 (**)** Escribí una función `log_returns(closes)` en NumPy que devuelva un array de longitud
  `len(closes)-1` (sin rellenos).
- **C5 (**)** En una serie de velas de 1h, ¿cómo calcula `_change_24h` el cambio 24h? ¿Qué pasa si
  no hay una vela exactamente a 24h antes?
- **C6 (***)** Si `σ` por vela de 1h es 0.01 (1%) y el precio es 100, ¿cuántas velas estima el ETA
  para un objetivo de 110? Usá la fórmula de caminata aleatoria y verificá con `_eta` mentalmente.

## D. Indicadores

- **D1 (*)** Calculá a mano SMA(3) de closes `[10, 11, 12, 13, 14]`.
- **D2 (*)** Calculá a mano EMA(3) de los mismos closes con semilla SMA (α=0.5).
- **D3 (**)** Suavizado de Wilder N=3 sobre `[1,2,3,4,5]`: calcular los valores desde el seed.
- **D4 (**)** ¿Cuál es el primer índice con valor válido (no NaN) para SMA(20), EMA(200), RSI(14),
  ATR(14), MACD histograma(12,26,9) y Bollinger(20)?
- **D5 (**)** Closes `[10, 11, 12, 11, 12, 13]`, RSI con `period=3`: seguí el cálculo de Wilder y
  verificá que los valores en los índices 3, 4 y 5 son ≈ 66.67, 77.78, 85.19.
- **D6 (**)** Calculá el True Range de una vela con `H=108, L=96, C_prev=100`. ¿Cuál de los tres
  términos gana?
- **D7 (**)** ¿Qué RSI obtiene el código actual con una serie de precios totalmente plana? ¿Por qué?
  ¿Qué valor creés que sería más razonable y cómo lo arreglarías?
- **D8 (**)** Con RSI=28 y sin divergencia, calculá `rsi_score`, `trend_score` si `close=105`,
  `EMA200=100`, `EMA50_actual=104`, `EMA50_hace5=100`. Luego calculá el `score` final si
  `support_score=80` y `volume_score=60`. ¿Es BUY o WAIT?
- **D9 (**)** MACD: si `EMA12=105`, `EMA26=100`, `Signal=4.2`, ¿cuánto valen `MACD_line`,
  `Histogram`? ¿Qué indica un histograma positivo?
- **D10 (**)** Bollinger(3) con closes `[1,2,3]`: calculá media, σ poblacional y bandas.
- **D11 (**)** Divergencia alcista: en dos ventanas consecutivas de 5 velas, el mínimo de precio
  pasa de 100 a 98, pero el RSI en esos mínimos pasa de 28 a 34. ¿Hay divergencia? ¿Qué condición
  exacta evalúa `rsi_divergence`?
- **D12 (***)** Implementá en NumPy `macd(close, 12, 26, 9)` reutilizando `ema` y verificá contra
  `equations.macd` con una serie aleatoria.

## E. Soportes y resistencias

- **E1 (*)** ¿Qué significa `touches` en una zona de soporte? ¿Un nivel con 1 toque es más o menos
  confiable que uno con 3?
- **E2 (**)** Aplicá `find_support_zones` a mano a lows `[10, 9, 8, 9, 10, 9, 8.1, 9, 10]` con
  `k=2, threshold=0.015`. ¿Cuántas zonas hay, cuál es el nivel y cuántos toques?
- **E3 (**)** ¿Por qué `find_support_zones` con `k=5` no puede detectar un mínimo en las últimas 5
  velas? ¿Qué implicancia tiene para backtesting/ML (lookahead)?
- **E4 (**)** En el motor actual, `close=100`, hay soportes en `[95, 90]` y resistencias en
  `[105, 120]`. Calculá `dist_support`, `dist_resistance`, `support_score`.
- **E5 (**)** Mismo caso pero sin soporte debajo y con resistencia en `100` (precio justo en
  resistencia). ¿Qué devuelve `_support_score`?
- **E6 (**)** Explicá la polaridad: si un soporte estaba en 110 y el precio cae a 100, ¿cómo entra
  ese nivel en el cálculo de resistencias? ¿Qué toques se usan?
- **E7 (***)** Un soporte con 1 toque en 1D: explicá por qué con el threshold fijo de 1.5% y `k=5`
  aparecían niveles "raros" y cómo lo corrige `cluster_thr = clip(0.8·ATR%, 0.003, 0.05)` con
  `PIVOT_K[1d]=2`.
- **E8 (***)** Implementá `nearest_levels(close, supports, resistances)` que devuelva
  `(soporte_más_cercano_debajo, resistencia_más_cercana_arriba, dist_sup_pct, dist_res_pct)`.

## F. Scorer, interpretación, lookahead y debugging

- **F1 (*)** ¿Cuáles son los pesos del scorer y a qué suma 100%? ¿Qué componente pesa más?
- **F2 (*)** ¿Qué umbral de Score dispara BUY? ¿Por qué un Score 74 no es BUY?
- **F3 (**)** Calculá el Score final con `trend=70, support=90, rsi=60, volume=55`. ¿BUY o WAIT?
- **F4 (**)** `_support_score` con soporte a +2% da `100·exp(-2/8)`. Sin resistencia, ¿cuánto vale?
  Con una resistencia a +1%, ¿cuánto queda? (calculá aproximado).
- **F5 (**)** Encontrá un caso donde `rsi_score` sea 100 sin divergencia. ¿Qué RSI lo produce?
- **F6 (**)** ¿Por qué `ema50_slope` usa `ema50[-6]` y no `ema50[-1]`? ¿Qué representa?
- **F7 (**)** Detectá el bug conceptual: "para calcular el score de la vela `t` uso el máximo de
  las velas `t+1..t+5` para saber si el soporte se rompió". ¿Qué tipo de error es y cómo se corrige?
- **F8 (**)** En un backtest, ¿por qué usar la vela en formación en `t` para decidir una entrada
  en `t` es lookahead? ¿Qué columna deberías usar como instante de decisión?
- **F9 (***)** Compará `find_support_zones` con `k=5, threshold=0.015` vs parámetros adaptativos
  en BTCUSDT 1D (usá los datos de la DB o inventá un ejemplo con 300 velas). ¿Cuántos niveles
  aparecen en cada caso y cuál es más razonable?
- **F10 (***)** Escribí un test mental/real para verificar que `ema(close, N)` no cambia los valores
  pasados si agregás velas futuras. ¿Por qué las EMA/RSI/ATR son causales y los pivotes con ventana
  `t-k..t+k` no lo son estrictamente?

---

# Parte IV — Soluciones y pistas

## A. Velas y OHLCV
- **A1**: cuerpo `|55-50|=5`; mecha sup `58-55=3`; mecha inf `50-47=3`; rango `58-47=11`; cambio `(55-50)/50=+10%`.
- **A2**: alcista (`C>O`). Mecha superior 3: el precio llegó a 58 pero cerró en 55; hubo rechazo vendedor en la zona alta, aunque el cierre fue positivo.
- **A3**: `low <= min(open,close) <= max(open,close) <= high`; `volume >= 0`; `openTime` único por `(symbol, interval)` (schema: `@@unique([symbol, interval, openTime])`) y creciente; `high >= low`; `openTime` en UTC.
- **A4**: la cerrada ya no cambia (OHLCV final); la en curso cambia hasta el cierre. El volumen parcial de la en curso subestima el volumen real → se usa la última cerrada para el z-score.
- **A5**: doji perfecto (`O=H=L=C`), sin rango ni volumen; es válida por invariantes (low<=...<=high, volume=0) pero anómala en mercado real (posible activo ilíquido o dato malo).
- **A6**: `open=10` (primer open), `high=13` (max), `low=8` (min), `close=9` (último close), `volume=5+7+4=16`, `openTime=12:00`.
- **A7**: Binance usa UTC; en tu país (ej. UTC-4) la vela diaria empieza a las 20:00 hora local. Se guarda `openTime` UTC; al mostrar/interpretar convertí a UTC o a la zona deseada explícitamente.
- **A8**: 
  ```python
  def assert_valid_candle(c):
      o, h, l, cl, v = c["open"], c["high"], c["low"], c["close"], c["volume"]
      assert l <= min(o, cl) <= max(o, cl) <= h, "OHLC inconsistente"
      assert v >= 0, "volumen negativo"
      assert h >= l, "high < low"
  ```
- **A9**: faltó un intervalo; se detecta comparando `openTime[i+1] - openTime[i]` con la duración esperada del intervalo (`INTERVAL_HOURS` / segundos). Huecos pueden distorsionar retornos/indicadores y agregaciones.
- **A10**: `closes[-1]=live_price`, `highs[-1]=max(...,live_price)`, `lows[-1]=min(...,live_price)` para que indicadores y soportes/resistencias reflejen el precio actual. El volumen no se toca porque el volumen en vivo no viene en el precio tick y sería parcial; se usa la última vela cerrada.
- **A11**: `volume` en Binance Spot para BTCUSDT es en BTC (activo base); `quoteAssetVolume` es en USDT.
- **A12**: Ej. O=100, H=115, L=99, C=102: cuerpo verde +2, mecha sup 13 (rechazo fuerte). Los vendedores dominaron el máximo; el verde solo refleja el cierre vs apertura.
- **A13**: 4h: 6/día × 7 = 42 velas/semana; 1w: 52/año (365/7 ≈ 52.14).
- **A14**: `openTime` = inicio del intervalo (clave única, no cambia); `closeTime` = fin (en Binance suele ser `openTime + duración - 1 ms`). Se usa `openTime` porque identifica la vela de forma estable y ordenada.
- **A15**:
  ```python
  def to_15m(candles_5m):
      out = []
      for i in range(0, len(candles_5m) - 2, 3):
          b = candles_5m[i:i+3]
          out.append({
              "openTime": b[0]["openTime"],
              "open": b[0]["open"],
              "high": max(x["high"] for x in b),
              "low": min(x["low"] for x in b),
              "close": b[-1]["close"],
              "volume": sum(x["volume"] for x in b),
          })
      return out
  ```

## B. Volumen y agregación
- **B1**: porque el volumen de la vela abierta es parcial (crece hasta el cierre); compararlo con medias de velas completas sesga el z-score hacia abajo.
- **B2**: `z = (1400-1000)/200 = 2.0`; `volume_score = clip(50+20·2, 0,100) = 90`.
- **B3**: `50+20z=90 → z=2`; `volume_score=0 → 50+20z<=0 → z<=-2.5`.
- **B4**: `vol_std=0` → `volume_z=0` → `volume_score=50`.
- **B5**: volumen total se conserva (suma); high/low globales = max/min de las velas; el `open` sería el de la primera vela disponible (si falta la primera del bloque, el open real del bloque es desconocido → dato incorrecto).
- **B6**:
  ```python
  def aggregate_candles(candles, factor):
      out = []
      for i in range(0, len(candles) - factor + 1, factor):
          b = candles[i:i+factor]
          out.append({
              "openTime": b[0]["openTime"],
              "open": b[0]["open"],
              "high": max(c["high"] for c in b),
              "low": min(c["low"] for c in b),
              "close": b[-1]["close"],
              "volume": sum(c["volume"] for c in b),
          })
      return out
  ```

## C. Retornos y volatilidad
- **C1**: simples `(110-100)/100=+10%`, `(99-110)/110≈-10.0%`; log `ln(1.1)=0.09531`, `ln(99/110)=ln(0.9)=-0.10536`.
- **C2**: se suman en el tiempo (retorno multi-periodo = suma), son aproximadamente simétricos y más aptos para modelos/volatilidad; el log-retorno de un periodo es el log del cociente de precios.
- **C3**: media = `(0.01-0.02+0.015+0.005)/4 = 0.0025`; desvíos: 0.0075, -0.0225, 0.0125, 0.0025; cuadrados: 5.625e-5, 5.0625e-4, 1.5625e-4, 6.25e-6; suma = 7.25e-4; varianza muestral = 7.25e-4/3 ≈ 2.4167e-4; `σ ≈ 0.01555` (1.555%).
- **C4**: `def log_returns(closes): return np.diff(np.log(np.asarray(closes, float)))` (o `np.log(c[1:]/c[:-1])`).
- **C5**: busca la vela con `openTime` más cercano a `openTime_última - 24h` y compara `close_actual` contra su `close`; si no hay exacta, usa la más cercana (puede haber error de minutos/horas según temporalidad).
- **C6**: `d = ln(110/100) ≈ 0.09531`; `(d/0.01)^2 ≈ 90.85` → `ceil = 91 velas` de 1h → 91 horas.

## D. Indicadores
- **D1**: `[NaN, NaN, 11, 12, 13]`.
- **D2**: semilla t=2 = 11 (SMA3); t=3 = 0.5·13+0.5·11 = 12; t=4 = 0.5·14+0.5·12 = 13.
- **D3**: seed t=2 = media(1,2,3)=2; t=3=(2·2+4)/3=2.6667; t=4=(2·2.6667+5)/3=3.4444.
- **D4**: SMA20 → índice 19; EMA200 → 199; RSI14 → índice 14 (delta tiene 14 valores: seed en delta idx 13 → close idx 14); ATR14 → índice 13; MACD hist(12,26,9) → índice 33; Bollinger20 → índice 19.
- **D5**: deltas `[+1,+1,-1,+1,+1]`; gains `[1,1,0,1,1]`, losses `[0,0,1,0,0]`; seed idx delta 2: gain `2/3`, loss `1/3` → RS=2 → RSI=66.67 (close idx 3); siguiente: gain `(2/3·2+1)/3=7/9`, loss `(1/3·2+0)/3=2/9` → RS=3.5 → RSI=77.78 (idx 4); siguiente: gain `(7/9·2+1)/3=23/27`, loss `(2/9·2)/3=4/27` → RS=5.75 → RSI≈85.19 (idx 5).
- **D6**: `max(108-96=12, |108-100|=8, |96-100|=4) = 12` → gana `H-L`.
- **D7**: el código da **100** porque `avg_loss==0` activa `np.where(avg_loss == 0, 100.0, ...)`; en una serie plana `avg_gain=avg_loss=0`, y RS sería 0/0. Alternativa razonable: RSI=50 cuando ambos son 0 (sin movimiento), y 100 solo si `avg_loss==0` y `avg_gain>0`; se arregla detectando `(avg_gain==0)&(avg_loss==0)` antes del `where`.
- **D8**: `rsi_score = (70-28)/40·100 = 105 → clip 100`. Trend: `spread=(105-100)/100·100=5`; `slope=(104-100)/100·100=4`; `x=5/10+4/3=1.8333`; sigmoid `≈ 86.22`. Score = `0.25·86.22 + 0.35·80 + 0.25·100 + 0.15·60 = 21.56 + 28 + 25 + 9 = 83.56` → **BUY**.
- **D9**: `MACD_line = 105-100 = 5`; `Histogram = 5 - 4.2 = 0.8`; histograma positivo = MACD por encima de su señal → momentum alcista.
- **D10**: media 2; σ = `sqrt(((1-2)^2+(2-2)^2+(3-2)^2)/3) = sqrt(2/3) ≈ 0.8165`; upper ≈ 3.633, lower ≈ 0.367.
- **D11**: sí: precio hace mínimo más bajo (98<100) y RSI en ese mínimo es más alto (34>28) → divergencia alcista. Condición en código: `close[actual_idx] < close[prev_idx] and rsi[actual_idx] > rsi[prev_idx]`.
- **D12**:
  ```python
  def macd(close, fast=12, slow=26, signal=9):
      m = ema(close, fast) - ema(close, slow)
      s = ema(m, signal)
      return m, s, m - s
  ```

## E. Soportes y resistencias
- **E1**: cantidad de mínimos locales que cayeron en el mismo cluster. Más toques = zona más testeada/confiable (subjetivo; no garantía).
- **E2**: mínimos locales en t=2 (8) y t=6 (8.1); distancia 1.25% ≤ 1.5% → 1 zona, `level=8.05`, `touches=2`.
- **E3**: el pivote necesita `k` velas a la derecha (`low[t]` debe ser mínimo en `t-k..t+k`); para las últimas `k` velas no hay confirmación futura. Usar niveles sobre toda la serie en features/backtest introduce lookahead si se evalúa en vivo; para ML calcular con `lows[:t+1]` o aceptar warmup de `k` velas.
- **E4**: soporte más cercano 95; `dist_support=(100-95)/95·100=5.263%`; resistencia más cercana 105; `dist_resistance=(105-100)/100=5%`; `support_score = 100·exp(-5.263/8) - 0.5·100·exp(-5/8) = 100·0.518 - 50·0.535 ≈ 51.8 - 26.75 = 25.05`.
- **E5**: no hay soporte debajo → `score=0`, `nearest_support=None`; resistencia en 100 → `dist_resistance=0`; política: `score = max(0, 0 - 0.5·100·exp(0)) = 0` → devuelve `score=0` (la penalización se topa con max(0,...)); en la práctica estar justo en resistencia da soporte score 0.
- **E6**: `for z in support_zones if z.level > close: resistance_touches[z.level] = max(existing, z.touches)`; luego `resistances = sorted(resistance_touches)`; el nivel 110 entra como resistencia con sus toques (posible solapamiento con resistencias reales; se toma máximo de toques).
- **E7**: con threshold 1.5% los mínimos diarios (volatilidad ~5% ATR) quedaban fragmentados en muchos niveles de 1 toque y `k=5` exigía 5 días a cada lado (ignoraba los últimos 5 días → soporte viejo/lejano). Con `ATR%≈5.6%`, `cluster_thr≈0.8·5.6%=4.5%` agrupa mínimos cercanos en zonas con más toques; `PIVOT_K 1d=2` permite detectar swings recientes con solo 2 días de confirmación. En BTC 1d pasó de soporte 42,507 (1 toque) a 45,058 (2 toques) aprox.
- **E8**:
  ```python
  def nearest_levels(close, supports, resistances):
      below = [s for s in supports if s <= close]
      above = [r for r in resistances if r >= close]
      sup = max(below) if below else None
      res = min(above) if above else None
      dist_sup = (close - sup) / sup * 100 if sup else None
      dist_res = (res - close) / close * 100 if res else None
      return sup, res, dist_sup, dist_res
  ```

## F. Scorer, interpretación, lookahead y debugging
- **F1**: tendencia 0.25, soporte 0.35, RSI 0.25, volumen 0.15 (suma 1.00); el soporte pesa más.
- **F2**: `BUY` si `score >= 75`; 74 no alcanza el umbral (es WAIT). El umbral es una decisión de diseño, no una verdad matemática.
- **F3**: `0.25·70 + 0.35·90 + 0.25·60 + 0.15·55 = 17.5 + 31.5 + 15 + 8.25 = 72.25` → WAIT.
- **F4**: `100·e^{-2/8} = 100·e^{-0.25} ≈ 77.88`. Con resistencia +1%: `77.88 - 50·e^{-0.125} ≈ 77.88 - 44.12 = 33.76`.
- **F5**: RSI ≤ 30 da `(70-RSI)/40 ≥ 1` → clip 100 (ej. RSI 30 da exactamente 100; RSI 25 también). Sin divergencia.
- **F6**: `ema50[-1]` es la EMA actual y `ema50[-6]` es la EMA de 5 velas atrás (índice -6 = -1-5); la diferencia mide el cambio de la EMA50 en las últimas 5 velas (pendiente/pendiente reciente), expresada como % de la EMA de hace 5 velas.
- **F7**: es **lookahead** (usar datos `t+1..t+5` para decidir en `t`). Se corrige usando solo velas `<= t` (o `<= cierre de t`) y aceptando que los pivotes requieren `k` velas de confirmación (o recalcular con ventana pasada `lows[:t+1]`).
- **F8**: comprar en `t` usando OHLC de `t` que incluye el cierre de `t` significa operar a un precio que ya pasó (a veces con el máximo/mínimo del futuro dentro de `t`); el instante de decisión honesto es el **cierre** de `t` (o la apertura de `t+1`), nunca el máximo/mínimo de `t` como si lo conocieras antes.
- **F9**: (respuesta abierta; con datos reales de BTC 1D podés verlo con un script; el punto es que el umbral fijo fragmenta y `k=5` desplaza los niveles hacia el pasado; los valores adaptativos dan menos zonas y más toques).
- **F10**: EMA/RSI/ATR son recursivos hacia atrás: `out[t]` depende solo de `x[0..t]`; agregar valores en `t+1..` no modifica `out[t]`. `find_support_zones(lows, k)` mira `lows[t-k..t+k]`: el pivote en `t` depende de `k` valores futuros; por eso en un pipeline estricto hay que usar solo el pasado hasta `t` (o aceptar que el pivote se confirma `k` velas después).

---

# Parte V — Cómo practicar y verificar

## Con datos reales (local)
Con el backend NestJS en `:8000` y el túnel de DB activo (`quant-engine/scripts/dev_db_tunnel.sh`):
```bash
curl -s "http://localhost:8000/api/v1/quant/score/BTCUSDT?interval=1d" | python3 -m json.tool
curl -s "http://localhost:8000/api/v1/quant/series/BTCUSDT?interval=1d&limit=5"
```
Para leer velas desde Python:
```python
import asyncio
from src.core.database import prisma_client

async def main():
    await prisma_client.connect()
    candles = await prisma_client.candle.find_many(
        where={"symbol": "BTCUSDT", "interval": "1d"},
        order={"openTime": "asc"},
    )
    print(len(candles), candles[-1].openTime, candles[-1].close)
    await prisma_client.disconnect()

asyncio.run(main())
```

## Cómo saber si entendiste (checklist)
- [ ] Puedo explicar O/H/L/C/V y calcular cuerpo, mechas, rango y cambio de una vela.
- [ ] Sé agregar velas de 1m→5m→1h sin mirar apuntes.
- [ ] Distingo vela cerrada vs en formación y sé por qué importa para el volumen y el live price.
- [ ] Puedo calcular SMA, EMA (con seed), Wilder, RSI, ATR a mano en una serie corta.
- [ ] Sé por qué EMA/RSI/ATR son causales y por qué los pivotes de soporte necesitan velas a la derecha.
- [ ] Puedo explicar el scorer completo con sus pesos y calcular un Score a mano.
- [ ] Sé detectar lookahead en una feature o en un backtest.
- [ ] Resolví al menos 40 de los ejercicios y verifiqué los cálculos con NumPy.

## Recursos del repo
- `quant-engine/src/modules/quant/domain/equations/` — implementación de cada ecuación.
- `quant-engine/src/modules/quant/services/service.py` — scorer, ETA y predictor Fase 1.
- `quant-engine/tests/test_equations.py` — ejemplos numéricos verificados.
- `docs/guia_numpy_ecuaciones.md` — explicación alternativa ecuación por ecuación con foco en NumPy.
- `docs/libro_de_estudio_quant.md` — libro general del proyecto (incluye visión y Fase 2 a futuro).
- `docs/guia_ml_fase2.md` — guía conceptual de ML para cuando encares Fase 2.

---

## Glosario mínimo
- **OHLCV**: Open, High, Low, Close, Volume.
- **Timeframe**: duración de una vela (`1m..1w`).
- **Warmup**: primeras velas sin valor válido (`NaN`) porque el indicador necesita `N` datos.
- **Wilder**: suavizado con `α = 1/N` y seed SMA(N) (RSI, ATR).
- **True Range**: rango real incluyendo gap (`max(H-L, |H-Cprev|, |L-Cprev|)`).
- **Lookahead**: usar información futura al calcular una señal/decisión en `t`.
- **Pivote**: mínimo/máximo local confirmado con `k` velas a cada lado.
- **Soporte/resistencia**: zona de mínimos/máximos locales agrupados por proximidad.
- **Score**: combinación ponderada 0–100 de tendencia, soporte, RSI y volumen.
- **BUY**: Score ≥ 75; en otro caso WAIT.
