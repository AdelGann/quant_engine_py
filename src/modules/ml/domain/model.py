"""Entrenamiento/evaluación de Fase 2: RandomForest + walk-forward + contraste leakage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_dataset(
    df: pd.DataFrame, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Filtra filas sin etiqueta (-1), NaN o inf. Devuelve X, y, máscara y nombres."""
    labels = np.asarray(labels, dtype=int)
    if len(labels) != len(df):
        raise ValueError("df y labels deben tener el mismo largo")
    feature_names = list(df.columns)
    values = df[feature_names].to_numpy(dtype=float)
    valid = (labels != -1) & np.isfinite(values).all(axis=1)
    X = values[valid]
    y = labels[valid]
    return X, y, valid, feature_names


def walk_forward_splits(n: int, n_folds: int = 8):
    """(train_idx, test_idx) con train estrictamente anterior a test."""
    if n <= 0 or n_folds < 1:
        return
    test_size = max(1, n // (n_folds + 1))
    for i in range(n_folds):
        test_start = n - (n_folds - i) * test_size
        test_end = min(n, test_start + test_size)
        if test_start <= 0 or test_end <= test_start:
            continue
        yield np.arange(0, test_start), np.arange(test_start, test_end)


def classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    if len(y_true) == 0:
        return {
            "n": 0,
            "base_rate": float("nan"),
            "roc_auc": float("nan"),
            "brier": float("nan"),
            "log_loss": float("nan"),
            "accuracy": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        }
    pred = (probs >= threshold).astype(int)
    both = len(np.unique(y_true)) > 1
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return {
        "n": int(len(y_true)),
        "base_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, probs)) if both else float("nan"),
        "brier": float(brier_score_loss(y_true, probs)),
        "log_loss": (
            float(log_loss(y_true, clipped, labels=[0, 1]))
            if both
            else float("nan")
        ),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def _fit_rf(
    X: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int,
    n_jobs: int,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
) -> tuple[RandomForestClassifier | None, float]:
    classes = np.unique(y)
    if len(classes) < 2:
        prior = float(y.mean()) if len(y) else 0.5
        return None, prior
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X, y)
    return model, float(y.mean())


def _predict_proba(
    model: RandomForestClassifier | None, prior: float, X: np.ndarray
) -> np.ndarray:
    if model is None:
        return np.full(len(X), prior, dtype=float)
    if 1 in model.classes_:
        idx = int(np.where(model.classes_ == 1)[0][0])
        return model.predict_proba(X)[:, idx]
    return np.zeros(len(X), dtype=float)


def evaluate_walk_forward(
    X,
    y,
    n_folds: int = 8,
    threshold: float = 0.5,
    random_state: int = 42,
    n_jobs: int = -1,
    n_estimators: int = 200,
    max_depth: int | None = 6,
    min_samples_leaf: int = 20,
) -> dict[str, Any]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n = len(y)
    probs = np.full(n, np.nan, dtype=float)
    tested = np.zeros(n, dtype=bool)
    fold_metrics: list[dict[str, Any]] = []

    for train_idx, test_idx in walk_forward_splits(n, n_folds):
        scaler = StandardScaler().fit(X[train_idx])
        Xtr = scaler.transform(X[train_idx])
        Xte = scaler.transform(X[test_idx])
        model, prior = _fit_rf(
            Xtr,
            y[train_idx],
            random_state=random_state,
            n_jobs=n_jobs,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
        )
        fold_probs = _predict_proba(model, prior, Xte)
        probs[test_idx] = fold_probs
        tested[test_idx] = True
        fold_metrics.append(
            {
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                **classification_metrics(y[test_idx], fold_probs, threshold),
            }
        )

    metrics = classification_metrics(y[tested], probs[tested], threshold)
    return {
        "n": int(n),
        "n_test": int(tested.sum()),
        "n_folds": len(fold_metrics),
        **metrics,
        "fold_metrics": fold_metrics,
        "probs": probs,
        "tested": tested,
    }


def evaluate_leakage(
    X,
    y,
    test_size: float = 0.2,
    threshold: float = 0.5,
    random_state: int = 42,
    n_jobs: int = -1,
    n_estimators: int = 200,
    max_depth: int | None = 6,
    min_samples_leaf: int = 20,
) -> dict[str, Any]:
    """Evaluación CON leakage intencional: split aleatorio + scaler sobre todo X."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, shuffle=True, random_state=random_state
    )
    scaler = StandardScaler().fit(X)
    model, prior = _fit_rf(
        scaler.transform(Xtr),
        ytr,
        random_state=random_state,
        n_jobs=n_jobs,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    probs = _predict_proba(model, prior, scaler.transform(Xte))
    return {
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        **classification_metrics(yte, probs, threshold),
    }


def fit_final_model(
    X,
    y,
    feature_names: list[str],
    random_state: int = 42,
    n_jobs: int = -1,
    n_estimators: int = 200,
    max_depth: int | None = 6,
    min_samples_leaf: int = 20,
) -> dict[str, Any]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    scaler = StandardScaler().fit(X)
    model, prior = _fit_rf(
        scaler.transform(X),
        y,
        random_state=random_state,
        n_jobs=n_jobs,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    if model is None:
        raise ValueError("Se necesitan ambas clases para entrenar el modelo final")
    return {
        "model": model,
        "scaler": scaler,
        "prior": prior,
        "feature_names": list(feature_names),
        "sklearn_version": sklearn.__version__,
        "random_state": random_state,
        "trained_rows": int(len(y)),
        "base_rate": float(y.mean()),
    }


def predict_probability(bundle: dict[str, Any], features: Any) -> float:
    values = np.asarray(features, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] != len(bundle["feature_names"]):
        raise ValueError("Cantidad de features inválida para el modelo")
    if not np.isfinite(values).all():
        raise ValueError("Las features contienen NaN/inf")
    scaled = bundle["scaler"].transform(values)
    model = bundle.get("model")
    prior = float(bundle.get("prior", 0.5))
    return float(_predict_proba(model, prior, scaled)[0])


def save_bundle(path: str | Path, bundle: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)


def feature_importances(
    bundle: dict[str, Any], top_n: int = 10
) -> list[tuple[str, float]]:
    model = bundle.get("model")
    names = list(bundle.get("feature_names", []))
    if model is None or not names:
        return []
    pairs = list(zip(names, model.feature_importances_))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [(name, float(value)) for name, value in pairs[:top_n]]


def leakage_contrast(
    X,
    y,
    n_folds: int = 8,
    threshold: float = 0.5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, Any]:
    honest = evaluate_walk_forward(
        X, y, n_folds=n_folds, threshold=threshold,
        random_state=random_state, n_jobs=n_jobs,
    )
    leaked = evaluate_leakage(
        X, y, threshold=threshold, random_state=random_state, n_jobs=n_jobs
    )
    honest_public = {
        k: v for k, v in honest.items() if k not in {"probs", "tested", "fold_metrics"}
    }
    return {
        "honest": honest_public,
        "leakage": leaked,
        "delta_auc": leaked["roc_auc"] - honest_public["roc_auc"],
        "delta_brier": leaked["brier"] - honest_public["brier"],
    }


def backtest_simple(
    probs,
    y,
    threshold: float = 0.6,
    tp: float = 0.10,
    sl: float = 0.03,
    cost: float = 0.001,
) -> dict[str, float | int]:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    mask = np.isfinite(probs) & (probs >= threshold)
    payoff = np.where(y[mask] == 1, tp, -sl) - 2.0 * cost
    if len(payoff) == 0:
        return {
            "threshold": threshold,
            "trades": 0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "avg_return": 0.0,
            "profit_factor": None,
            "max_drawdown": 0.0,
        }
    winners = payoff[payoff > 0]
    losers = payoff[payoff < 0]
    if losers.size and losers.sum() != 0:
        profit_factor: float | None = float(winners.sum() / abs(losers.sum()))
    elif winners.size:
        profit_factor = None
    else:
        profit_factor = 0.0
    equity = np.cumsum(payoff)
    max_drawdown = float(np.max(np.maximum.accumulate(equity) - equity))
    return {
        "threshold": threshold,
        "trades": int(len(payoff)),
        "win_rate": float((payoff > 0).mean()),
        "total_return": float(payoff.sum()),
        "avg_return": float(payoff.mean()),
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }
