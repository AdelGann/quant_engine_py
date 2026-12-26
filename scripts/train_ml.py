#!/usr/bin/env python3
"""Entrena y evalúa el clasificador ML (Fase 2) leyendo velas y noticias de PostgreSQL.

Ejemplos:
  .venv/bin/python scripts/train_ml.py --symbols BTCUSDT --interval 1d --folds 5
  .venv/bin/python scripts/train_ml.py --symbols BTCUSDT,ETHUSDT --interval 1h --macro-news
  .venv/bin/python scripts/train_ml.py --all-symbols --interval 1d --folds 5 --no-save
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import numpy as np  # noqa: E402

from src.core.database import prisma_client  # noqa: E402
from src.modules.ml.domain import model as ml_model  # noqa: E402
from src.modules.ml.services.dataset import build_dataset  # noqa: E402
from src.modules.quant.config.config import WATCHLIST  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento Fase 2 (RF + walk-forward)")
    parser.add_argument(
        "--symbols",
        default="BTCUSDT",
        help="Símbolos separados por coma (default: BTCUSDT)",
    )
    parser.add_argument(
        "--all-symbols",
        action="store_true",
        help="Entrena todos los símbolos del WATCHLIST",
    )
    parser.add_argument("--interval", default="1d", help="Temporalidad (1m..1w, default 1d)")
    parser.add_argument("--tp", type=float, default=None, help="Take profit (fracción, ej. 0.10)")
    parser.add_argument("--sl", type=float, default=None, help="Stop loss (fracción, ej. 0.03)")
    parser.add_argument("--horizon", type=int, default=None, help="Velas del horizonte (default 15)")
    parser.add_argument("--folds", type=int, default=5, help="Folds walk-forward (default 5)")
    parser.add_argument(
        "--threshold", type=float, default=0.6, help="Umbral para backtest simple (default 0.6)"
    )
    parser.add_argument("--cost", type=float, default=0.001, help="Comisión por lado (default 0.001)")
    parser.add_argument("--macro-news", action="store_true", help="Incluir noticias MACRO")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--out", default="models", help="Directorio de salida de modelos")
    parser.add_argument("--no-save", action="store_true", help="No guardar modelo/métricas")
    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def pick_symbols(args: argparse.Namespace) -> list[str]:
    if args.all_symbols:
        return [str(s).upper() for s in WATCHLIST]
    return [s.strip().upper() for s in args.symbols.split(",") if s.strip()]


async def run_symbol(db: Any, symbol: str, args: argparse.Namespace) -> None:
    ds = await build_dataset(
        db,
        symbol,
        args.interval,
        tp=args.tp,
        sl=args.sl,
        horizon=args.horizon,
        include_macro_news=args.macro_news,
    )
    df = ds["features"]
    labels = ds["labels"]
    barriers = ds["barriers"]

    X, y, valid, feature_names = ml_model.prepare_dataset(df, labels)
    rows_total = len(df)
    rows_labeled = int((labels != -1).sum())
    rows_valid = len(y)

    print(f"\n=== {symbol} {args.interval} ===")
    print(
        f"velas DB={ds['raw_candle_count']} cerradas={ds['candle_count']} | "
        f"noticias usadas={ds['news_count']} (macro={'sí' if args.macro_news else 'no'})"
    )
    print(
        f"filas={rows_total} con etiqueta={rows_labeled} válidas={rows_valid} "
        f"(descartadas NaN/timeout={rows_total - rows_valid})"
    )
    if rows_valid == 0:
        raise ValueError("No hay filas válidas para entrenar (faltan datos o NaN)")

    base_rate = float(y.mean())
    print(
        f"barreras TP={barriers['tp']:.2%} SL={barriers['sl']:.2%} H={barriers['horizon']} | "
        f"base_rate={base_rate:.3f} ({int(y.sum())}/{len(y)})"
    )
    if base_rate < 0.2 or base_rate > 0.8:
        print("  [!] clases desbalanceadas: se usa class_weight=balanced y se reporta base_rate")

    n_folds = max(2, min(args.folds, max(2, rows_valid // 20)))
    if n_folds != args.folds:
        print(f"  [i] folds ajustados a {n_folds} por tamaño del dataset")

    honest = ml_model.evaluate_walk_forward(
        X,
        y,
        n_folds=n_folds,
        threshold=0.5,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    leaked = ml_model.evaluate_leakage(
        X,
        y,
        threshold=0.5,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    delta_auc = leaked["roc_auc"] - honest["roc_auc"] if (
        np.isfinite(leaked["roc_auc"]) and np.isfinite(honest["roc_auc"])
    ) else float("nan")

    backtest = ml_model.backtest_simple(
        honest["probs"],
        y,
        threshold=args.threshold,
        tp=float(barriers["tp"]),
        sl=float(barriers["sl"]),
        cost=args.cost,
    )

    bundle = ml_model.fit_final_model(
        X,
        y,
        feature_names,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    top_features = ml_model.feature_importances(bundle, top_n=10)

    latest_prob: float | None = None
    latest_time: str | None = None
    latest_features = df.iloc[-1].to_numpy(dtype=float)
    if np.isfinite(latest_features).all():
        latest_prob = ml_model.predict_probability(bundle, latest_features)
        latest_time = ds["candles"][-1].openTime.isoformat()
    else:
        print("  [!] la última vela tiene NaN en features; no se calcula probabilidad actual")

    print(
        f"Walk-forward honesto ({honest['n_folds']} folds, test={honest['n_test']}): "
        f"AUC={honest['roc_auc']:.4f} Brier={honest['brier']:.4f} "
        f"acc={honest['accuracy']:.3f} prec={honest['precision']:.3f} "
        f"rec={honest['recall']:.3f} f1={honest['f1']:.3f} base={honest['base_rate']:.3f}"
    )
    print(
        f"Con leakage (split aleatorio + scaler full): "
        f"AUC={leaked['roc_auc']:.4f} Brier={leaked['brier']:.4f} "
        f"base={leaked['base_rate']:.3f}"
    )
    print(f"Delta leakage - honesto: AUC={delta_auc:+.4f}")
    print(
        f"Backtest simple (umbral {args.threshold}, costo {args.cost} por lado): "
        f"trades={backtest['trades']} win_rate={backtest['win_rate']:.3f} "
        f"total_return={backtest['total_return']:+.3f} avg={backtest['avg_return']:+.4f} "
        f"maxDD={backtest['max_drawdown']:.3f}"
    )
    if top_features:
        print(
            "Top features: "
            + ", ".join(f"{name}={imp:.3f}" for name, imp in top_features)
        )
    if latest_prob is not None:
        print(
            f"Última vela cerrada ({latest_time}): "
            f"P(TP antes de SL en {barriers['horizon']} velas) = {latest_prob:.3f}"
        )

    if not args.no_save:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = ml_model.save_bundle(
            out_dir / f"rf_{symbol}_{args.interval}.joblib", bundle
        )
        honest_public = {
            k: v
            for k, v in honest.items()
            if k not in {"probs", "tested"}
        }
        metrics = {
            "symbol": symbol,
            "interval": args.interval,
            "trained_at": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
            "barriers": barriers,
            "folds": n_folds,
            "seed": args.seed,
            "rows": {
                "total": rows_total,
                "labeled": rows_labeled,
                "valid": rows_valid,
            },
            "base_rate": base_rate,
            "news": {
                "used": ds["news_count"],
                "include_macro": args.macro_news,
            },
            "feature_names": feature_names,
            "walk_forward": honest_public,
            "leakage": leaked,
            "delta_auc": delta_auc,
            "backtest": backtest,
            "top_features": [{"feature": n, "importance": v} for n, v in top_features],
            "latest": {
                "candle_open_time": latest_time,
                "probability": latest_prob,
            },
            "sklearn_version": bundle["sklearn_version"],
        }
        metrics_path = out_dir / f"metrics_{symbol}_{args.interval}.json"
        metrics_path.write_text(
            json.dumps(json_safe(metrics), indent=2, ensure_ascii=False)
        )
        print(f"Guardado: {bundle_path} y {metrics_path}")


async def main() -> None:
    args = parse_args()
    symbols = pick_symbols(args)
    await prisma_client.connect()
    failed = 0
    try:
        for symbol in symbols:
            try:
                await run_symbol(prisma_client, symbol, args)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[ERROR] {symbol} {args.interval}: {exc}")
    finally:
        await prisma_client.disconnect()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
