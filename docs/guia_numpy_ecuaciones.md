# Guía: Las Ecuaciones y su implementación en NumPy

> Cómo se piensa, se matemátiza y se programa cada ecuación del motor (Fase 1).
> Ordenado por ecuación: **el porqué → la matemática → NumPy → cómo influye en el scorer/ML**.
> Este documento usa las implementaciones reales de `src/modules/quant/equations.py`.

---

## 0. Mini-prontuario de NumPy (lo que aparece en todas las ecuaciones)

NumPy es una librería para operar sobre **arrays numéricos** (vectores de números) de una vez, sin `for`.

| Operación                    | Qué hace                                 | Ejemplo                   |
| ---------------------------- | ---------------------------------------- | ------------------------- |
| `np.asarray(x, dtype=float)` | convierte lista → array de floats        | `[1,2] → array([1., 2.])` |
| `arr[i]`                     | elemento en posición `i`                 | `arr[0]`                  |
| `arr[a:b]`                   | **slice**: elementos `a` hasta `b-1`     | `arr[2:5]` → pos 2,3,4    |
| `arr[:n]` / `arr[n:]`        | primeros `n` / desde `n`                 |                           |
| `arr[-1]`                    | último                                   |                           |
| `len(arr)`                   | nº de elementos                          |                           |
| `arr.min()` / `arr.max()`    | valor mínimo / máximo                    |                           |
| `arr.argmin()`               | **posición** del mínimo                  | `[5,2,8].argmin() → 1`    |
| `np.diff(arr)`               | diferencias consecutivas (largo n-1)     | `[10,12,9] → [2,-3]`      |
| `np.where(cond, a, b)`       | "si cond → a, si no → b" **vectorizado** |                           |
| `np.maximum(a, b)`           | máximo elemento a elemento               |                           |
| `np.abs(a)`                  | valor absoluto                           |                           |
| `np.empty_like(arr)`         | array vacío del mismo largo              |                           |
| `np.zeros(n, dtype=bool)`    | array de `n` `False`                     |                           |
| `np.nan` / `np.nanmean`      | "vacío" numérico / media ignorando NaN   |                           |
| `np.concatenate(([x], arr))` | pega un elemento al inicio               |                           |
| `np.clip(a, lo, hi)`         | recorta a un rango                       |                           |

**Aritmética con escalares** (broadcasting): si `arr` es un array, `arr * 2`, `arr + 1` operan sobre **todos** sus elementos de una vez.

**Lista vs array:** una lista Python no tiene `.min()`/`.argmin()` ni hace aritmética elemento a elemento. Por eso todas las funciones empiezan con `x = np.asarray(x, dtype=float)`.

---

## 1. EMA — Media Móvil Exponencial

### ¿Por qué?
El precio diario es ruidoso (sube y baja). La EMA **suaviza** la serie para ver la **tendencia**, dando **más peso a lo reciente**. Se usa como filtro de tendencia: precio sobre EMA200 = tendencia alcista; cruce EMA50 sobre EMA200 = señal.

### La matemática
$$\alpha = \frac{2}{N+1}, \qquad \text{EMA}_t = \alpha \cdot C_t + (1-\alpha)\cdot \text{EMA}_{t-1}$$

- `N` grande → `α` chico → EMA lenta/suave.
- `N` chico → `α` grande → EMA rápida/reactiva.
- Es **recursiva**: cada valor depende del anterior. Por eso se calcula con un `for` (no se puede vectorizar trivialmente).

### NumPy paso a paso
```python
close = np.asarray(close, dtype=float)   # lista -> array
alpha = 2 / (period + 1)                 # escalar
out = np.empty_like(close)               # array del mismo largo, vacío
out[0] = close[0]                        # seed: arranca en el primer precio
for t in range(1, len(close)):
    out[t] = alpha * close[t] + (1 - alpha) * out[t - 1]
return out
```
- `out[t - 1]` = la EMA de ayer (ya calculada).
- Se usa `np.empty_like` (crea el array destino) y se rellena índice por índice.

### Cómo influye
- **Scorer:** `above_ema200` (precio > EMA200) y `ema50` con pendiente positiva → sub-puntaje de **tendencia**.
- **ML:** features `above_ema200`, `ema50_slope`, `ema_spread`.

---

## 2. Suavizado de Wilder (`_wilder_smooth`) — helper de RSI y ATR

### ¿Por qué?
Es una media exponencial con `α = 1/N` (más suave que la EMA normal). La usan el RSI y el ATR para promediar ganancias/pérdidas o el rango. Se calcula una sola vez y se reutiliza.

### La matemática
$$\overline{X}_t = \frac{\overline{X}_{t-1}\cdot(N-1) + X_t}{N}$$

Seed: el primer valor es la **media simple** de los primeros `N`.

### NumPy paso a paso
```python
out = np.empty_like(values)
out[:period - 1] = np.nan          # zona de calentamiento (sin datos suficientes)
out[period - 1] = np.nanmean(values[:period])   # seed = SMA(N)
for t in range(period, len(values)):
    out[t] = (out[t-1] * (period - 1) + values[t]) / period
```
- `out[:period-1] = np.nan` → slice asignado a NaN (no hay suficiente historia).
- `np.nanmean(...)` → media de los primeros `N` valores.

### Cómo influye
- Es la base del **RSI** y del **ATR** (ambos la llaman).

---

## 3. RSI — Índice de Fuerza Relativa

### ¿Por qué?
Mide la **velocidad y magnitud** de los cambios de precio → detecta **sobrecompra** (>70, probable corrección) y **sobreventa** (<30, probable rebote). Es la señal de **momentum/agotamiento**.

### La matemática
1. $\Delta_t = C_t - C_{t-1}$
2. $U_t = \max(\Delta_t, 0)$, $D_t = \max(-\Delta_t, 0)$
3. Promedios suavizados de Wilder de $U$ y $D$
4. $RS = \bar{U}/\bar{D}$, $\text{RSI} = 100 - 100/(1+RS)$

### NumPy paso a paso
```python
close = np.asarray(close, dtype=float)
delta = np.diff(close)                          # largos n-1 (no hay delta para la vela 0)
gain = np.where(delta > 0, delta, 0.0)          # si subió -> delta, si no -> 0
loss = np.where(delta < 0, -delta, 0.0)         # si bajó -> -delta (positivo), si no -> 0

avg_gain = _wilder_smooth(gain, period)
avg_loss = _wilder_smooth(loss, period)

loss_safe = np.where(avg_loss == 0, 1e-10, avg_loss)   # evita división por cero
rs = avg_gain / loss_safe
rsi_values = 100 - 100 / (1 + rs)
rsi_values = np.where(avg_loss == 0, 100.0, rsi_values)  # sin pérdidas => RSI 100

return np.concatenate(([np.nan], rsi_values))   # alinear con close (delta tenía n-1)
```
- **`np.diff`** calcula todas las diferencias de una vez.
- **`np.where`** reemplaza un `if` por elemento (vectorizado).
- **División por cero:** si no hubo pérdidas (`avg_loss == 0`), el RSI es 100.
- **`np.concatenate`** antepone un `NaN` para que el array mida igual que `close`.

### Cómo influye
- **Scorer:** RSI bajo (<30) → más puntaje (zona de compra); alto (>70) → menos.
- **ML:** features `rsi_14`, `rsi_cross_up_30`, y divergencia.

---

## 4. ATR — Average True Range

### ¿Por qué?
Mide la **volatilidad** (cuánto se mueve el precio) para ubicar el **stop-loss fuera del ruido normal**: `stop = C - 1.5·ATR`. Si la moneda se mueve mucho, el stop va más lejos.

### La matemática
$$\text{TR}_t = \max\big(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|\big)$$
$$\text{ATR}_t = \text{Wilder}(\text{TR}, N)$$

El `True Range` captura también los **gaps** (saltos respecto al cierre anterior).

### NumPy paso a paso
```python
# cierre anterior desplazado una posición (sin usar bucles)
prev_close = np.empty_like(close)
prev_close[0] = close[0]
prev_close[1:] = close[:-1]          # prev_close[t] = close[t-1]

tr = np.maximum.reduce([             # máximo, elemento a elemento, de las 3 opciones
    high - low,
    np.abs(high - prev_close),
    np.abs(low  - prev_close),
])
return _wilder_smooth(tr, period)
```
- **`close[:-1]` + `prev_close[1:]`** = desplazar la serie una posición (el "ayer").
- **`np.maximum.reduce([...])`** = máximo de 3 arrays elemento a elemento.
- **`np.abs`** = valor absoluto.

### Cómo influye
- **Scorer:** `atr_ratio = atr/close` (volatilidad relativa).
- **Gestión de riesgo:** `stop = C - 1.5·ATR` (stop dinámico).
- **ML:** features `atr_14`, `atr_ratio`.

---

## 5. Soportes (mínimos locales + clustering)

### ¿Por qué?
Un **soporte** es un nivel de precio donde el precio suele **rebotar** (los compradores aparecen ahí). Saber la distancia al soporte te dice si estás en zona de compra.

### La matemática
- **Mínimo local:** `Low[t]` es el mínimo de la ventana `[t-k, t+k]` (k=5).
- **Clustering:** agrupar mínimos que distan ≤ 1.5%; si un nivel se repite ≥2 veces → soporte fuerte.

### NumPy paso a paso
```python
low = np.asarray(low, dtype=float)
local_mins = []
for t in range(k, len(low) - k):               # arranca en k para no salir del array
    window = low[t - k : t + k + 1]            # ventana centrada en t (t-k ... t+k)
    if low[t] == window.min():                 # ¿es el mínimo de su ventana?
        local_mins.append(low[t])

levels = []
for val in sorted(local_mins):                 # ordena y agrupa
    if not levels or abs(val - levels[-1]) / levels[-1] > threshold:
        levels.append(val)
return levels
```
- **Ventana deslizante:** el slice `low[t-k : t+k+1]` se mueve con `t`.
- **Comparación:** `low[t] == window.min()`.
- **Clustering (distancia %):** si la diferencia relativa al nivel anterior supera el umbral, es un nivel nuevo.

### Cómo influye
- **Scorer (peso 0.35, el más alto):** `dist_support = (close - S)/S·100`. Cerca del soporte → puntaje alto.
- **ML:** feature `dist_support`.

---

## 6. Resistencias (máximos locales)

### ¿Por qué?
Simétrico al soporte: un **techo** donde el precio suele frenarse. Estar cerca de una resistencia es **peor** entrada (poco recorrido hacia arriba).

### La matemática / implementación
Exactamente `find_support_levels` pero con `high` y `max`:
- `window.max()`, `high[t] == window.max()`.
- Mismo clustering.

### Cómo influye
- **Scorer:** penalizar el `support_score` cuando el precio está cerca de una resistencia.
- **ML:** feature `dist_resistance`.

---

## 7. Divergencia de RSI

### ¿Por qué?
Una **divergencia alcista** ocurre cuando el precio hace un **mínimo más bajo** pero el RSI hace un **mínimo más alto**. El precio cae más, pero el RSI "se niega" a caer tanto → el impulso bajista se agota → probable rebote. Es una señal de **reversión**.

### La matemática / concepto
Comparar **dos puntos en el tiempo** (no dos indicadores distintos):
```
Precio: 100 (mín previo) → 95 (mín actual)   ← mínimo más BAJO
RSI:     25 (en previo)  → 35 (en actual)    ← mínimo más ALTO
→ divergencia alcista
```

### NumPy paso a paso
```python
close = np.asarray(close, dtype=float)
r = rsi(close, period)                         # UN solo RSI
out = np.zeros(len(close), dtype=bool)         # un bool por vela

for i in range(2 * lookback, len(close)):      # desde 2*lookback por la ventana previa
    act_window  = close[i - lookback + 1 : i + 1]              # últimas `lookback` velas
    prev_window = close[i - 2*lookback + 1 : i - lookback + 1] # las anteriores

    actual_idx = (i - lookback + 1)   + act_window.argmin()    # índice real del mínimo
    prev_idx   = (i - 2*lookback + 1) + prev_window.argmin()

    if close[actual_idx] < close[prev_idx] and r[actual_idx] > r[prev_idx]:
        out[i] = True

return out
```
- **`argmin()`** da la posición del mínimo **dentro** de la ventana; sumando el inicio de la ventana obtenés el índice real en `close`.
- Se compara `close[actual_idx]` vs `close[prev_idx]` (precio) y `r[...]` (RSI) **en esos mismos instantes**.

### Cómo influye
- **Scorer:** si hay divergencia en la última vela → `rsi_score = 100` (rebote inminente).
- **ML:** feature `rsi_divergence` (booleana).
- **Ojo con el test:** una caída lineal da RSI plano en 0 → no hay divergencia. Usá una caída que desacelera.

---

## 8. MACD — (stub a implementar)

### ¿Por qué?
Mide el **momentum** comparando dos EMAs (rápida y lenta). Cuando la rápida cruza sobre la lenta → momentum alcista. Es un indicador de cruce (tendencia + momentum).

### La matemática
$$\text{MACD} = \text{EMA}_{\text{fast}} - \text{EMA}_{\text{slow}}$$
$$\text{Signal} = \text{EMA}(\text{MACD}, \text{signal})$$
$$\text{Histogram} = \text{MACD} - \text{Signal}$$

### Cómo implementar (guía — lo hacés vos)
1. `macd_line = ema(close, fast) - ema(close, slow)` (resta de arrays, elemento a elemento).
2. `signal_line = ema(macd_line, signal)` (reutilizás `ema`).
3. `histogram = macd_line - signal_line`.
4. Devolver `(macd_line, signal_line, histogram)`.

> Pista: todo se resuelve reutilizando `ema` y restas de arrays. No necesitás bucles nuevos.

---

## 9. Bandas de Bollinger — (stub a implementar)

### ¿Por qué?
Miden **volatilidad** alrededor de la media. Si el precio toca la banda inferior, está "barato" (posible rebote); si toca la superior, "caro". Sirven para detectar **expansión** (bandas se ensanchan) o **compresión** (se achican).

### La matemática
$$\text{middle} = \text{SMA}(C, N)$$
$$\sigma = \text{desvío estándar de } C \text{ en la ventana}$$
$$\text{upper} = \text{middle} + k\cdot\sigma, \qquad \text{lower} = \text{middle} - k\cdot\sigma$$

### Cómo implementar (guía — lo hacés vos)
1. Para cada ventana de `N` precios, calculá la **media** y el **desvío estándar**.
2. `middle[t]`, `upper[t]`, `lower[t]`.
3. Devolver `(upper, middle, lower)`.

> Pista NumPy: podés usar una ventana deslizante con `for` + `close[t-N+1:t+1].mean()` y `.std()`, o `np.lib.stride_tricks.sliding_window_view(close, N)` para obtener todas las ventanas de una vez y aplicar `.mean(axis=1)`/`.std(axis=1)`.

---

## 10. Tabla resumen: ecuación → NumPy → feature → influencia

| Ecuación | Operaciones NumPy clave | Feature | Influencia en el scorer |
|---|---|---|---|
| EMA | `empty_like`, `for`, `out[t-1]` | `above_ema200`, `ema_slope`, `ema_spread` | Tendencia (0.25) |
| RSI | `np.diff`, `np.where`, `concatenate` | `rsi_14`, `rsi_cross_up_30` | RSI (0.25) |
| ATR | `maximum.reduce`, `abs`, shift | `atr_ratio` | Volatilidad / stop-loss |
| Soportes | slice, `min`, clustering | `dist_support` | Soporte (0.35, el mayor) |
| Resistencias | slice, `max`, clustering | `dist_resistance` | Penaliza el soporte |
| Divergencia | slice, `argmin`, bool array | `rsi_divergence` | RSI → 100 si hay divergencia |
| MACD | reutiliza `ema`, resta | `macd_hist` | Momentum (extra) |
| Bollinger | ventana, `mean`, `std` | `bollinger_pos` | Volatilidad (extra) |

> **En una línea:** cada ecuación **mide una cosa del mercado** (tendencia, momentum, soporte, volatilidad), y **en NumPy se escribe como operaciones sobre arrays** (slices, `min/max/argmin`, `np.where`, `np.diff`, `np.maximum`, aritmética elemento a elemento). Todo el motor es eso.
