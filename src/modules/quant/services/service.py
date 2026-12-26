"""Servicio del módulo Quant (solo la clase; la DI va en providers.py)."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from zlib import crc32

import numpy as np
from prisma import Prisma

from ..domain import equations
from ..config.config import (
    INTERVAL_HOURS,
    PIVOT_K,
    PREDICT_DEFAULT_MOVE_PCT,
    PREDICT_DRIFT_DAMP_HOURS,
    PREDICT_RUNS,
    W_RSI,
    W_SUPPORT,
    W_TREND,
    W_VOLUME,
)


class QuantService:
    def __init__(self, db: Prisma):
        self.db = db

    # ------------------------------------------------------------------ público
    async def compute_score(self, symbol: str, interval: str = "1d", live_price: float | None = None) -> dict:
        candles = await self._load_candles(symbol, interval)
        if candles is None:
            return {"symbol": symbol, "score": 0.0, "error": "insufficient data"}

        closes = np.array([c.close for c in candles], dtype=float)
        highs = np.array([c.high for c in candles], dtype=float)
        lows = np.array([c.low for c in candles], dtype=float)
        volumes = np.array([c.volume for c in candles], dtype=float)

        # Si la última vela aún está en formación su volumen es parcial:
        # el z-score de volumen siempre usa la última vela cerrada.
        duration = timedelta(hours=INTERVAL_HOURS.get(interval, 24.0))
        last_forming = candles[-1].openTime + duration > datetime.now(timezone.utc)
        volume_input = volumes[:-1] if (last_forming and len(volumes) > 1) else volumes

        # Precio en vivo: reemplaza el cierre de la última vela para recalcular en tiempo real
        if live_price is not None and live_price > 0:
            closes[-1] = live_price
            highs[-1] = max(highs[-1], live_price)
            lows[-1] = min(lows[-1], live_price)

        close = closes[-1]

        ema50 = equations.ema(closes, 50)
        ema200 = equations.ema(closes, 200)
        rsi14 = equations.rsi(closes, 14)

        # Soportes/resistencias: pivote y umbral de clustering adaptados al timeframe/volatilidad.
        # En 1D un umbral fijo de 1.5% fragmentaba niveles y una ventana k=5 ignoraba los
        # mínimos recientes; ahora el umbral escala con el ATR (0.8·ATR%) y k se ajusta por TF.
        atr14 = equations.atr(highs, lows, closes, 14)
        atr_pct = float(atr14[-1]) / close if close and not math.isnan(atr14[-1]) else 0.015
        cluster_thr = max(0.003, min(0.05, 0.8 * atr_pct))
        pivot_k = PIVOT_K.get(interval, 5)
        support_zones = equations.find_support_zones(lows, k=pivot_k, threshold=cluster_thr)
        resistance_zones = equations.find_resistance_zones(highs, k=pivot_k, threshold=cluster_thr)
        supports = [z["level"] for z in support_zones]
        support_touches = {z["level"]: z["touches"] for z in support_zones}
        resistance_touches = {z["level"]: z["touches"] for z in resistance_zones}
        # Polaridad: un soporte roto (nivel por encima del precio) actúa como resistencia
        for z in support_zones:
            if z["level"] > close:
                resistance_touches[z["level"]] = max(
                    resistance_touches.get(z["level"], 0), z["touches"]
                )
        resistances = sorted(resistance_touches)

        divergence = equations.rsi_divergence(closes)
        macd_line, macd_signal, macd_hist = equations.macd(closes)
        bb_upper, bb_middle, bb_lower = equations.bollinger_bands(closes)

        trend = self._trend_score(close, ema50, ema200)
        support = self._support_score(close, supports, resistances)
        nearest_support_touches = (
            support_touches.get(support["nearest_support"])
            if support["nearest_support"] is not None
            else None
        )
        nearest_resistance_touches = (
            resistance_touches.get(support["nearest_resistance"])
            if support["nearest_resistance"] is not None
            else None
        )
        r = float(rsi14[-1])
        rsi_divergence = bool(divergence[-1])
        rsi_score = self._rsi_score(r, rsi_divergence)
        volume_score = self._volume_score(volume_input)
        change_24h = self._change_24h(candles, close)

        score = (
            W_TREND * trend
            + W_SUPPORT * support["score"]
            + W_RSI * rsi_score
            + W_VOLUME * volume_score
        )
        action = "BUY" if score >= 75 else "WAIT"
        eta_candles, eta_hours, eta_target = self._eta(
            close, closes, action, support, interval
        )

        return {
            "symbol": symbol,
            "price": round(float(close), 4),
            "change_24h": round(float(change_24h), 4),
            "score": round(score, 2),
            "rsi": round(r, 2),
            "ema200": round(float(ema200[-1]), 4),
            "ema_state": "above" if close > ema200[-1] else "below",
            "support": round(float(support["nearest_support"]), 4) if support["nearest_support"] else None,
            "dist_support": round(float(support["dist_pct"]), 4) if support["nearest_support"] else None,
            "support_touches": nearest_support_touches,
            "resistance": round(float(support["nearest_resistance"]), 4) if support["nearest_resistance"] else None,
            "dist_resistance": round(float(support["dist_resistance"]), 4) if support["nearest_resistance"] else None,
            "resistance_touches": nearest_resistance_touches,
            "rsi_divergence": rsi_divergence,
            "macd_line": round(float(macd_line[-1]), 4),
            "macd_signal": round(float(macd_signal[-1]), 4),
            "macd_hist": round(float(macd_hist[-1]), 4),
            "bb_upper": round(float(bb_upper[-1]), 4),
            "bb_middle": round(float(bb_middle[-1]), 4),
            "bb_lower": round(float(bb_lower[-1]), 4),
            "action": action,
            "trend_score": round(float(trend), 2),
            "support_score": round(float(support["score"]), 2),
            "rsi_score": round(float(rsi_score), 2),
            "volume_score": round(float(volume_score), 2),
            "eta_candles": eta_candles,
            "eta_hours": eta_hours,
            "eta_target": eta_target,
        }

    async def compute_series(self, symbol: str, interval: str = "1d", limit: int = 300) -> dict:
        """Series EMA50/EMA200 calculadas sobre TODO el histórico de la DB.

        Es la única fuente de verdad: la tarjeta (compute_score) y el gráfico
        consumen estas mismas EMA. Devuelve los últimos `limit` puntos.
        """
        candles = await self._load_candles(symbol, interval)
        if candles is None:
            return {"symbol": symbol, "interval": interval, "points": [], "error": "insufficient data"}

        closes = np.array([c.close for c in candles], dtype=float)
        ema50 = equations.ema(closes, 50)
        ema200 = equations.ema(closes, 200)

        start = max(0, len(candles) - max(1, limit))
        points = []
        for i in range(start, len(candles)):
            points.append(
                {
                    "openTime": candles[i].openTime,
                    "ema50": None if math.isnan(ema50[i]) else round(float(ema50[i]), 6),
                    "ema200": None if math.isnan(ema200[i]) else round(float(ema200[i]), 6),
                }
            )
        return {"symbol": symbol, "interval": interval, "points": points}

    async def auto_predict(
        self,
        symbol: str,
        interval: str = "1h",
        source_interval: str | None = None,
        live_price: float | None = None,
    ) -> dict:
        """Predicción automática con bootstrap histórico (Monte Carlo).

        Para cada plazo se muestrean velas históricas reales (OHLC) del timeframe
        base adecuado y se simulan `paths` trayectorias aplicando los factores
        high/open, low/open y close/open de cada vela muestreada.

        Captura:
          - deriva empírica (retornos históricos, no deriva 0),
          - colas pesadas y saltos,
          - mechas intrabar (tocar objetivo dentro de la vela),
          - efecto sesión (muestreo por hora UTC del día),
          - doble barrera con plazo (qué nivel se toca primero).
        """
        score = await self.compute_score(symbol, interval, live_price=live_price)
        if score.get("error"):
            return {"symbol": symbol, "error": score["error"]}

        price = float(score["price"])
        default_pct = PREDICT_DEFAULT_MOVE_PCT.get(interval, 1.5)

        resistance = score.get("resistance")
        if resistance and resistance > price:
            up_target, up_source = float(resistance), "resistance"
        else:
            up_target, up_source = price * (1 + default_pct / 100), "percent"

        support = score.get("support")
        if support and support < price:
            down_target, down_source = float(support), "support"
        else:
            down_target, down_source = price * (1 - default_pct / 100), "percent"

        cache: dict[str, list | None] = {}

        async def get_candles(base: str):
            if base not in cache:
                cache[base] = await self._load_candles(symbol, base)
            return cache[base]

        # Máximos y mínimos del período (últimas 300 velas del timeframe fuente,
        # típicamente el del gráfico) para evaluar largo vs corto plazo.
        if not source_interval or source_interval not in INTERVAL_HOURS:
            source_interval = interval
        period_high = None
        period_low = None
        period_info = None
        src_candles = await get_candles(source_interval)
        if src_candles:
            window = src_candles[-300:]
            period_high = float(max(c.high for c in window))
            period_low = float(min(c.low for c in window))
            period_info = {
                "window_interval": source_interval,
                "candles": len(window),
                "high": {
                    "target": round(period_high, 4),
                    "target_source": "period_high",
                    "distance_pct": round((period_high - price) / price * 100, 2),
                },
                "low": {
                    "target": round(period_low, 4),
                    "target_source": "period_low",
                    "distance_pct": round((period_low - price) / price * 100, 2),
                },
            }

        # σ/hora de referencia (base 1h, consistente con la simulación)
        sigma_candle = 0.0
        sigma_hour = 0.0
        hour_candles = await get_candles("1h")
        if not hour_candles and interval != "1h":
            hour_candles = await get_candles(interval)
        if hour_candles:
            closes = np.array([c.close for c in hour_candles], dtype=float)
            rets = np.diff(np.log(closes[-501:]))
            if len(rets) > 1:
                sigma_hour = float(rets.std(ddof=1))
                sigma_candle = sigma_hour

        now = datetime.now(timezone.utc)
        start_hour = now.hour + now.minute / 60.0 + now.second / 3600.0
        paths = 2000

        horizons = []
        for run in PREDICT_RUNS:
            base = run["base"]
            base_candles = await get_candles(base)
            run_horizons = run["horizons"]
            if not base_candles:
                for cfg in run_horizons:
                    horizons.append(
                        {
                            "key": cfg["key"],
                            "label": cfg["label"],
                            "hours": round(float(cfg["hours"]), 4),
                            "base": base,
                            "steps": cfg["checkpoint"],
                            "n_candles": None,
                            "range_low": None,
                            "range_high": None,
                            "max_reached": None,
                            "min_reached": None,
                            "close_above": None,
                            "close_below": None,
                            "up": {"prob_touch": None, "prob_close": None, "prob_first": None},
                            "down": {"prob_touch": None, "prob_close": None, "prob_first": None},
                            "period_high": None,
                            "period_low": None,
                            "prob_none": None,
                            "extreme_none": None,
                        }
                    )
                continue

            checkpoints = [cfg["checkpoint"] for cfg in run_horizons]
            seed = crc32(f"{symbol}:{interval}:{base}".encode())
            sims = self._simulate_checkpoints(
                price,
                up_target,
                down_target,
                base_candles,
                steps=run["steps"],
                checkpoints=checkpoints,
                session=run["session"],
                base_hours=INTERVAL_HOURS.get(base, 1.0),
                start_hour=start_hour,
                paths=paths,
                seed=seed,
                drift_damp_hours=PREDICT_DRIFT_DAMP_HOURS,
                period_high=period_high,
                period_low=period_low,
            )
            for cfg in run_horizons:
                sim = sims[cfg["checkpoint"]]
                has_period = sim.get("prob_touch_high") is not None
                horizons.append(
                    {
                        "key": cfg["key"],
                        "label": cfg["label"],
                        "hours": round(float(cfg["hours"]), 4),
                        "base": base,
                        "steps": cfg["checkpoint"],
                        "n_candles": len(base_candles),
                        "range_low": round(sim["range_low"], 4),
                        "range_high": round(sim["range_high"], 4),
                        "max_reached": {
                            "p25": round(sim["max_reached"]["p25"], 4),
                            "p50": round(sim["max_reached"]["p50"], 4),
                            "p75": round(sim["max_reached"]["p75"], 4),
                        },
                        "min_reached": {
                            "p25": round(sim["min_reached"]["p25"], 4),
                            "p50": round(sim["min_reached"]["p50"], 4),
                            "p75": round(sim["min_reached"]["p75"], 4),
                        },
                        "close_above": round(sim["close_above"], 4),
                        "close_below": round(sim["close_below"], 4),
                        "up": {
                            "prob_touch": round(sim["prob_touch_up"], 4),
                            "prob_close": round(sim["prob_close_up"], 4),
                            "prob_first": round(sim["prob_first_up"], 4),
                        },
                        "down": {
                            "prob_touch": round(sim["prob_touch_down"], 4),
                            "prob_close": round(sim["prob_close_down"], 4),
                            "prob_first": round(sim["prob_first_down"], 4),
                        },
                        "period_high": (
                            {
                                "prob_touch": round(sim["prob_touch_high"], 4),
                                "prob_close": round(sim["prob_close_high"], 4),
                                "prob_first": round(sim["prob_first_high"], 4),
                            }
                            if has_period
                            else None
                        ),
                        "period_low": (
                            {
                                "prob_touch": round(sim["prob_touch_low"], 4),
                                "prob_close": round(sim["prob_close_low"], 4),
                                "prob_first": round(sim["prob_first_low"], 4),
                            }
                            if has_period
                            else None
                        ),
                        "prob_none": round(sim["prob_none"], 4),
                        "extreme_none": (
                            round(sim["extreme_none"], 4) if has_period else None
                        ),
                    }
                )

        return {
            "symbol": symbol,
            "interval": interval,
            "price": round(price, 4),
            "sigma": round(sigma_candle, 5),
            "sigma_hour": round(sigma_hour, 5),
            "up": {
                "target": round(up_target, 4),
                "target_source": up_source,
                "distance_pct": round((up_target - price) / price * 100, 2),
            },
            "down": {
                "target": round(down_target, 4),
                "target_source": down_source,
                "distance_pct": round((down_target - price) / price * 100, 2),
            },
            "period": period_info,
            "horizons": horizons,
            "paths": paths,
            "method": "historical_bootstrap_monte_carlo",
        }

    @staticmethod
    def _simulate_checkpoints(
        price: float,
        up_target: float,
        down_target: float,
        candles,
        steps: int,
        checkpoints: list[int],
        session: bool,
        base_hours: float,
        start_hour: float,
        paths: int = 2000,
        seed: int = 42,
        drift_damp_hours: float = 6.0,
        period_high: float | None = None,
        period_low: float | None = None,
    ) -> dict[int, dict]:
        """Monte Carlo con bootstrap de velas OHLC y checkpoints en una misma trayectoria.

        La deriva empírica se amortigua por paso: keep_k = 1/(1 + horas/6), así a
        plazos cortos se conserva el momentum y a plazos largos tiende a 0.
        Opcionalmente evalúa también los extremos del período (period_high/period_low).
        """
        rng = np.random.default_rng(seed)

        opens = np.array([c.open for c in candles], dtype=float)
        highs = np.array([c.high for c in candles], dtype=float)
        lows = np.array([c.low for c in candles], dtype=float)
        closes = np.array([c.close for c in candles], dtype=float)
        ok = opens > 0
        hi_f = highs[ok] / opens[ok]
        lo_f = lows[ok] / opens[ok]
        cl_f = closes[ok] / opens[ok]
        mu = float(np.mean(np.log(cl_f)))  # deriva media por vela (log)

        all_idx = np.arange(len(cl_f))
        pools: dict[int, np.ndarray] = {}
        if session:
            hours = np.array([c.openTime.hour for c in candles], dtype=int)[ok]
            for h in range(24):
                # Ventana de sesión ±1 hora (3 horas) para reducir el sesgo de buckets chicos
                dist = np.minimum((hours - h) % 24, (h - hours) % 24)
                idx = np.where(dist <= 1)[0]
                if len(idx) >= 12:
                    pools[h] = idx

        current = np.full(paths, price, dtype=float)
        max_seen = np.full(paths, price, dtype=float)
        min_seen = np.full(paths, price, dtype=float)
        first = np.zeros(paths, dtype=np.int8)  # 0 ninguno, 1 arriba, -1 abajo
        ever_up = np.zeros(paths, dtype=bool)
        ever_down = np.zeros(paths, dtype=bool)

        has_period = period_high is not None and period_low is not None
        first_ext = np.zeros(paths, dtype=np.int8) if has_period else None
        ever_ph = np.zeros(paths, dtype=bool) if has_period else None
        ever_pl = np.zeros(paths, dtype=bool) if has_period else None

        wanted = set(checkpoints)
        out: dict[int, dict] = {}

        for k in range(1, steps + 1):
            if session:
                hour = int((start_hour + (k - 1) * base_hours) % 24)
                pool = pools.get(hour, all_idx)
            else:
                pool = all_idx

            pick = pool[rng.integers(0, len(pool), size=paths)]

            # Deriva amortiguada según horas transcurridas
            elapsed = k * base_hours
            keep = 1.0 / (1.0 + elapsed / drift_damp_hours) if drift_damp_hours > 0 else 1.0
            shift = math.exp(-(1.0 - keep) * mu)
            hi_k = hi_f[pick] * shift
            lo_k = lo_f[pick] * shift
            cl_k = cl_f[pick] * shift

            high_p = current * hi_k
            low_p = current * lo_k
            max_seen = np.maximum(max_seen, high_p)
            min_seen = np.minimum(min_seen, low_p)
            hit_up = high_p >= up_target
            hit_down = low_p <= down_target
            ever_up |= hit_up
            ever_down |= hit_down

            untracked = first == 0
            only_up = untracked & hit_up & ~hit_down
            only_down = untracked & hit_down & ~hit_up
            both = untracked & hit_up & hit_down
            first[only_up] = 1
            first[only_down] = -1
            if both.any():
                up_dir = cl_k >= 1.0
                first[both & up_dir] = 1
                first[both & ~up_dir] = -1

            if has_period:
                hit_ph = high_p >= period_high
                hit_pl = low_p <= period_low
                ever_ph |= hit_ph
                ever_pl |= hit_pl
                untracked_ext = first_ext == 0
                only_ph = untracked_ext & hit_ph & ~hit_pl
                only_pl = untracked_ext & hit_pl & ~hit_ph
                both_ext = untracked_ext & hit_ph & hit_pl
                first_ext[only_ph] = 1
                first_ext[only_pl] = -1
                if both_ext.any():
                    up_dir = cl_k >= 1.0
                    first_ext[both_ext & up_dir] = 1
                    first_ext[both_ext & ~up_dir] = -1

            current = current * cl_k

            if k in wanted:
                max_q = np.percentile(max_seen, [25, 50, 75])
                min_q = np.percentile(min_seen, [25, 50, 75])
                stats = {
                    "prob_touch_up": float(ever_up.mean()),
                    "prob_touch_down": float(ever_down.mean()),
                    "prob_close_up": float((current >= up_target).mean()),
                    "prob_close_down": float((current <= down_target).mean()),
                    "prob_first_up": float((first == 1).mean()),
                    "prob_first_down": float((first == -1).mean()),
                    "prob_none": float((first == 0).mean()),
                    "close_above": float((current > price).mean()),
                    "close_below": float((current < price).mean()),
                    "range_low": float(np.percentile(current, 16)),
                    "range_high": float(np.percentile(current, 84)),
                    "max_reached": {
                        "p25": float(max_q[0]),
                        "p50": float(max_q[1]),
                        "p75": float(max_q[2]),
                    },
                    "min_reached": {
                        "p25": float(min_q[0]),
                        "p50": float(min_q[1]),
                        "p75": float(min_q[2]),
                    },
                }
                if has_period:
                    stats.update(
                        {
                            "prob_touch_high": float(ever_ph.mean()),
                            "prob_touch_low": float(ever_pl.mean()),
                            "prob_close_high": float((current >= period_high).mean()),
                            "prob_close_low": float((current <= period_low).mean()),
                            "prob_first_high": float((first_ext == 1).mean()),
                            "prob_first_low": float((first_ext == -1).mean()),
                            "extreme_none": float((first_ext == 0).mean()),
                        }
                    )
                out[k] = stats

        return out

    @staticmethod
    def _simulate_horizon(
        price: float,
        up_target: float,
        down_target: float,
        candles,
        steps: int,
        session: bool,
        base_hours: float,
        start_hour: float,
        paths: int = 2000,
        seed: int = 42,
    ) -> dict:
        """Atajo para un solo plazo (usado en tests)."""
        sims = QuantService._simulate_checkpoints(
            price,
            up_target,
            down_target,
            candles,
            steps=steps,
            checkpoints=[steps],
            session=session,
            base_hours=base_hours,
            start_hour=start_hour,
            paths=paths,
            seed=seed,
        )
        return sims[steps]

    @staticmethod
    def _prob_for_hours(price: float, target: float, sigma_hour: float, hours: float):
        """P(tocar) y P(cerrar más allá) para un plazo en horas (primer paso)."""
        if price <= 0 or target <= 0 or sigma_hour <= 0 or hours <= 0:
            return None, None

        def cdf(x: float) -> float:
            return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

        z = abs(math.log(target / price)) / (sigma_hour * math.sqrt(hours))
        prob_close = 1.0 - cdf(z)
        prob_touch = min(1.0, 2.0 * prob_close)
        return prob_touch, prob_close

    async def predict(
        self,
        symbol: str,
        interval: str = "1h",
        hours: float = 24.0,
        target: float | None = None,
        target_pct: float | None = None,
    ) -> dict:
        """P(tocar el precio objetivo dentro de `hours` horas).

        Modelo de volatilidad (primer paso, camino aleatorio sin deriva):
          sigma = desvío de retornos logarítmicos recientes (por vela)
          z = ln(target / precio) / (sigma * sqrt(velas))
          P(cierre cruce) = 1 - Φ(|z|)
          P(toque en algún momento) ≈ 2 * P(cierre cruce)   (principio de reflexión)
        """
        candles = await self._load_candles(symbol, interval)
        if candles is None:
            return {"symbol": symbol, "error": "insufficient data"}

        closes = np.array([c.close for c in candles], dtype=float)
        price = float(closes[-1])

        is_relative = target is None
        if is_relative:
            if target_pct is None:
                return {"symbol": symbol, "error": "falta target o target_pct"}
            target = price * (1.0 + target_pct / 100.0)
        target = float(target)
        if target <= 0:
            return {"symbol": symbol, "error": "target inválido"}

        horizon_candles = max(1, int(round(hours / INTERVAL_HOURS.get(interval, 1.0))))
        log_rets = np.diff(np.log(closes[-101:]))
        sigma = float(log_rets.std(ddof=1)) if len(log_rets) > 1 else 0.0
        if sigma <= 0 or not math.isfinite(sigma):
            return {"symbol": symbol, "error": "volatilidad inválida"}

        prob_touch, prob_close = self._first_passage(price, target, sigma, horizon_candles)
        return {
            "symbol": symbol,
            "interval": interval,
            "price": round(price, 4),
            "target": round(target, 4),
            "target_mode": "relative" if is_relative else "absolute",
            "direction": "up" if target >= price else "down",
            "distance_pct": round((target - price) / price * 100.0, 2),
            "horizon_hours": round(float(hours), 2),
            "horizon_candles": horizon_candles,
            "sigma": round(sigma, 5),
            "prob_touch": round(prob_touch, 4),
            "prob_close": round(prob_close, 4),
            "method": "volatility_first_passage",
        }

    @staticmethod
    def _first_passage(price: float, target: float, sigma: float, candles: int):
        def cdf(x: float) -> float:
            return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

        b = math.log(target / price)
        z = b / (sigma * math.sqrt(candles))
        prob_close = 1.0 - cdf(abs(z))
        prob_touch = min(1.0, 2.0 * prob_close)
        return prob_touch, prob_close

    # ------------------------------------------------------------------ privados
    async def _load_candles(self, symbol: str, interval: str):
        candles = await self.db.candle.find_many(
            where={"symbol": symbol, "interval": interval},
            order={"openTime": "asc"},
        )
        return candles if len(candles) >= 200 else None

    @staticmethod
    def _trend_score(close: float, ema50, ema200) -> float:
        # Sigmoid suave: 50 = precio en EMA200, >50 alcista, <50 bajista (nunca se pega en 0)
        spread = (close - ema200[-1]) / ema200[-1] * 100 if ema200[-1] else 0.0
        slope = (ema50[-1] - ema50[-6]) / ema50[-6] * 100 if ema50[-6] else 0.0
        x = spread / 10.0 + slope / 3.0
        return float(100.0 / (1.0 + math.exp(-x)))

    @staticmethod
    def _support_score(close: float, supports, resistances) -> dict:
        # Decaimiento exponencial: cerca del soporte ~100, lejos baja suave (nunca 0 de golpe)
        score = 0.0
        nearest_support = None
        dist_pct = None
        below = [s for s in supports if s <= close]
        if below:
            nearest_support = max(below)
            dist_pct = (close - nearest_support) / nearest_support * 100
            score = 100.0 * math.exp(-dist_pct / 8.0)

        nearest_resistance = None
        dist_resistance = None
        above = [r for r in resistances if r >= close]
        if above:
            nearest_resistance = min(above)
            dist_resistance = (nearest_resistance - close) / close * 100
            resistance_proximity = 100.0 * math.exp(-dist_resistance / 8.0)
            score = max(0.0, score - resistance_proximity * 0.5)

        return {
            "score": score,
            "nearest_support": nearest_support,
            "dist_pct": dist_pct,
            "nearest_resistance": nearest_resistance,
            "dist_resistance": dist_resistance,
        }

    @staticmethod
    def _rsi_score(r: float, rsi_divergence: bool) -> float:
        if rsi_divergence:
            return 100.0
        return float(np.clip((70.0 - r) / 40.0 * 100.0, 0.0, 100.0))

    @staticmethod
    def _volume_score(volumes) -> float:
        vol_mean = volumes[-20:].mean()
        vol_std = volumes[-20:].std()
        vol_z = (volumes[-1] - vol_mean) / vol_std if vol_std > 0 else 0.0
        return float(np.clip(50.0 + vol_z * 20.0, 0.0, 100.0))

    @staticmethod
    def _eta(close: float, closes, action: str, support_info: dict, interval: str):
        """Tiempo característico por volatilidad hasta el objetivo.

        Escala de tiempo de un camino aleatorio: (ln(objetivo/precio) / σ)² velas,
        con σ = desvío de retornos logarítmicos por vela (últimas 100 velas).
        Es una estimación (la distribución tiene cola pesada), no una promesa.
        """
        if action == "BUY":
            target = support_info["nearest_resistance"] or close * 1.1
            if target <= close:
                target = close * 1.1
            distance = target - close
        else:
            target = support_info["nearest_support"] or close * 0.97
            if target >= close:
                target = close * 0.97
            distance = close - target

        if distance <= 0 or len(closes) < 21:
            return None, None, None

        log_rets = np.diff(np.log(closes[-101:]))
        sigma = float(log_rets.std(ddof=1)) if len(log_rets) > 1 else 0.0
        if sigma <= 0 or not math.isfinite(sigma):
            return None, None, None

        d = abs(math.log(target / close))
        if d <= 0:
            return None, None, None
        candles = max(1, int(math.ceil((d / sigma) ** 2)))
        hours = candles * INTERVAL_HOURS.get(interval, 24.0)
        return candles, round(hours, 2), round(float(target), 4)

    @staticmethod
    def _change_24h(candles, close: float) -> float:
        target_time = candles[-1].openTime - timedelta(hours=24)
        closest = min(candles, key=lambda c: abs((c.openTime - target_time).total_seconds()))
        return (close - closest.close) / closest.close * 100 if closest.close else 0.0
