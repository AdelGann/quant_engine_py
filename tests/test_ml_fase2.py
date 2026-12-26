"""Tests de Fase 2: tokenización, features sin lookahead, labels y modelo."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.modules.ml.domain import features as ml_features
from src.modules.ml.domain import labeling
from src.modules.ml.domain import model as ml_model
from src.modules.ml.domain import text as ml_text


def _candles(
    n: int = 260,
    seed: int = 0,
    start: datetime | None = None,
    step_hours: int = 1,
) -> list[SimpleNamespace]:
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    highs = closes * (1.0 + np.abs(rng.normal(0.0, 0.003, n)) + 0.001)
    lows = closes * (1.0 - np.abs(rng.normal(0.0, 0.003, n)) - 0.001)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    volumes = rng.uniform(100.0, 1000.0, n)
    t0 = start or datetime(2025, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        out.append(
            SimpleNamespace(
                open=float(opens[i]),
                high=float(highs[i]),
                low=float(lows[i]),
                close=float(closes[i]),
                volume=float(volumes[i]),
                openTime=t0 + timedelta(hours=i * step_hours),
            )
        )
    return out


# ------------------------------------------------------------------ tokenizador
def test_tokenize_normaliza_y_quita_stopwords():
    tokens = ml_text.tokenize("Bitcoin's RALLY: the record high!!")
    assert "bitcoin" in tokens
    assert "rally" in tokens
    assert "the" not in tokens
    assert all(t == t.lower() for t in tokens)


def test_tokenize_quita_acentos():
    assert ml_text.tokenize("Cripto en España") == ["cripto", "espana"]


def test_keyword_score_no_confunde_substrings():
    assert ml_text.keyword_score("Second bank earnings report") == pytest.approx(0.0)
    assert ml_text.keyword_score("Bitcoin rally to record high") > 0
    assert ml_text.keyword_score("Major hack triggers crash") < 0
    assert ml_text.keyword_score("All-time high for Ethereum") > 0
    assert ml_text.keyword_score("") == 0.0


def test_matched_keywords_y_tags():
    assert "rally" in ml_text.matched_keywords("Bitcoin rally to record high")
    assert "all time high" in ml_text.matched_keywords("All-time high")
    assert ml_text.detect_tag("Ethereum upgrade") == "ETH"
    assert ml_text.detect_tag("Macro outlook") == "MACRO"
    assert ml_text.title_mentions_symbol("Chainlink partnership", "LINKUSDT")
    assert not ml_text.title_mentions_symbol("Chainlink partnership", "BTCUSDT")


# ------------------------------------------------------------------ features
def test_build_features_columnas_y_sin_inf():
    candles = _candles(260)
    df = ml_features.build_features(candles)
    assert list(df.columns) == ml_features.FEATURE_COLUMNS
    assert len(df) == 260
    assert np.isnan(df.iloc[:199]["ema200"]).all()
    assert not np.isinf(df.to_numpy(dtype=float)).any()
    assert int(pd.notna(df.iloc[-1]).sum()) >= len(ml_features.FEATURE_COLUMNS) - 1


def test_features_no_lookahead_velas_futuras():
    candles = _candles(240, seed=1)
    t = 220
    df_full = ml_features.build_features(candles)
    modified = [SimpleNamespace(**vars(c)) for c in candles]
    for i in range(t + 1, len(modified)):
        modified[i].high *= 5.0
        modified[i].low *= 0.2
        modified[i].close *= 3.0
        modified[i].volume *= 10.0
    df_modified = ml_features.build_features(modified)
    before = df_full.iloc[t].to_numpy(dtype=float)
    after = df_modified.iloc[t].to_numpy(dtype=float)
    assert np.allclose(before, after, equal_nan=True)


def test_news_features_sin_lookahead_y_tokenizado():
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    candles = _candles(60, start=t0, step_hours=1)
    news = [
        {
            "title": "Bitcoin rally to record high",
            "published_at": t0 + timedelta(hours=10, minutes=30),
        },
        {
            "title": "Bitcoin crash and hack",
            "published_at": t0 + timedelta(hours=11, minutes=30),
        },
        {
            "title": "Future news should not leak",
            "published_at": t0 + timedelta(hours=12, minutes=30),
        },
    ]
    df = ml_features.build_features(candles, news)
    # vela 10 abre 10:00 y cierra 11:00 -> solo cuenta la noticia de 10:30
    assert df.iloc[10]["news_count_24h"] == 1.0
    assert df.iloc[10]["news_sentiment"] > 0
    # vela 11 cierra 12:00 -> ya cuenta la de 11:30 (negativa)
    assert df.iloc[11]["news_count_24h"] == 2.0
    assert df.iloc[11]["news_momentum"] < 0

    # agregar noticias futuras no cambia la fila 10
    future = news + [
        {
            "title": "More future crash hack",
            "published_at": t0 + timedelta(hours=11, minutes=59),
        }
    ]
    df2 = ml_features.build_features(candles, future)
    assert df2.iloc[10]["news_count_24h"] == df.iloc[10]["news_count_24h"]
    assert df2.iloc[10]["news_sentiment"] == df.iloc[10]["news_sentiment"]
    # la de 11:59 sí cuenta en la vela 11 (cierra 12:00)
    assert df2.iloc[11]["news_count_24h"] == 3.0


def test_noticias_sin_datos_dan_ceros():
    candles = _candles(40)
    df = ml_features.build_features(candles, [])
    assert (df["news_sentiment"] == 0).all()
    assert (df["news_count_24h"] == 0).all()
    assert (df["news_momentum"] == 0).all()


# ------------------------------------------------------------------ etiquetas
def test_triple_barrier_tp_primero():
    highs = np.full(10, 101.0)
    lows = np.full(10, 99.0)
    closes = np.full(10, 100.0)
    highs[2] = 111.0
    y = labeling.triple_barrier_labels(highs, lows, closes, tp=0.10, sl=0.03, horizon=3)
    assert y[0] == 1
    assert (y[-3:] == -1).all()


def test_triple_barrier_sl_primero():
    highs = np.full(10, 101.0)
    lows = np.full(10, 99.0)
    closes = np.full(10, 100.0)
    lows[2] = 96.0
    y = labeling.triple_barrier_labels(highs, lows, closes, tp=0.10, sl=0.03, horizon=3)
    assert y[0] == 0


def test_triple_barrier_misma_vela_es_conservador():
    highs = np.full(10, 101.0)
    lows = np.full(10, 99.0)
    closes = np.full(10, 100.0)
    highs[1] = 111.0
    lows[1] = 96.0
    y = labeling.triple_barrier_labels(highs, lows, closes, tp=0.10, sl=0.03, horizon=3)
    assert y[0] == 0


def test_triple_barrier_timeout_segun_cierre():
    highs = np.full(10, 101.0)
    lows = np.full(10, 99.0)
    closes = np.array([100.0, 100.0, 100.0, 101.0, 100.0, 100.0, 100.0, 99.0, 100.0, 100.0])
    y = labeling.triple_barrier_labels(highs, lows, closes, tp=0.10, sl=0.03, horizon=3)
    assert y[0] == 1  # close[3] = 101 > 100
    y_down = labeling.triple_barrier_labels(
        highs, lows, np.full(10, 100.0), tp=0.10, sl=0.03, horizon=3
    )
    assert y_down[0] == 0  # timeout con close igual -> 0


def test_barriers_por_intervalo():
    b = labeling.barriers_for_interval("1d")
    assert b == {"tp": 0.10, "sl": 0.03, "horizon": 15}
    assert labeling.barriers_for_interval("1h")["tp"] < 0.10


# ------------------------------------------------------------------ modelo
def test_walk_forward_splits_ordenados_y_expanden():
    splits = list(ml_model.walk_forward_splits(100, n_folds=4))
    assert len(splits) == 4
    for train_idx, test_idx in splits:
        assert train_idx[0] == 0
        assert train_idx.max() < test_idx.min()
        assert test_idx.max() < 100
    assert [int(test[0]) for _, test in splits] == sorted(int(test[0]) for _, test in splits)
    assert splits[-1][1][-1] == 99


def test_prepare_dataset_filtra_nan_inf_y_sin_etiqueta():
    df = pd.DataFrame(
        {"a": [1.0, 2.0, np.nan, 4.0, 5.0], "b": [0.0, 1.0, 2.0, 3.0, np.inf]}
    )
    labels = np.array([1, 0, 1, -1, 1])
    X, y, mask, names = ml_model.prepare_dataset(df, labels)
    assert names == ["a", "b"]
    assert X.shape == (2, 2)
    assert list(y) == [1, 0]
    assert mask.tolist() == [True, True, False, False, False]


def test_evaluate_walk_forward_y_leakage():
    rng = np.random.default_rng(42)
    n = 240
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] * 0.8 + rng.normal(scale=1.2, size=n) > 0).astype(int)
    res = ml_model.evaluate_walk_forward(
        X, y, n_folds=4, random_state=42, n_jobs=1, n_estimators=30, min_samples_leaf=5
    )
    assert res["n_test"] > 0
    assert 0.0 <= res["roc_auc"] <= 1.0
    assert 0.0 <= res["brier"] <= 1.0
    tested_probs = res["probs"][res["tested"]]
    assert np.isfinite(tested_probs).all()
    assert ((tested_probs >= 0) & (tested_probs <= 1)).all()

    leaked = ml_model.evaluate_leakage(
        X, y, random_state=42, n_jobs=1, n_estimators=30, min_samples_leaf=5
    )
    assert 0.0 <= leaked["roc_auc"] <= 1.0
    contrast = ml_model.leakage_contrast(X, y, n_folds=4, random_state=42, n_jobs=1)
    assert "delta_auc" in contrast
    assert "honest" in contrast and "leakage" in contrast


def test_single_class_fold_no_falla():
    n = 100
    X = np.arange(n * 2, dtype=float).reshape(n, 2)
    y = np.zeros(n, dtype=int)
    y[-5:] = 1
    res = ml_model.evaluate_walk_forward(
        X, y, n_folds=3, n_jobs=1, n_estimators=10, min_samples_leaf=2
    )
    assert res["n_test"] > 0
    tested = res["probs"][res["tested"]]
    assert np.isfinite(tested).all()
    assert ((tested >= 0) & (tested <= 1)).all()


def test_fit_save_load_predict(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + X[:, 1] + rng.normal(scale=0.5, size=120) > 0).astype(int)
    names = ["f0", "f1", "f2", "f3"]
    bundle = ml_model.fit_final_model(
        X, y, names, random_state=42, n_jobs=1, n_estimators=20, min_samples_leaf=5
    )
    prob = ml_model.predict_probability(bundle, X[-1])
    assert 0.0 <= prob <= 1.0
    imp = ml_model.feature_importances(bundle, top_n=2)
    assert len(imp) == 2
    path = ml_model.save_bundle(tmp_path / "m.joblib", bundle)
    loaded = ml_model.load_bundle(path)
    assert ml_model.predict_probability(loaded, X[-1]) == pytest.approx(prob)
    with pytest.raises(ValueError):
        ml_model.predict_probability(bundle, [1.0, np.nan, 0.0, 1.0])


def test_backtest_simple():
    probs = np.array([0.7, 0.6, 0.4, np.nan])
    y = np.array([1, 0, 1, 1])
    res = ml_model.backtest_simple(
        probs, y, threshold=0.6, tp=0.10, sl=0.03, cost=0.001
    )
    assert res["trades"] == 2
    assert res["win_rate"] == pytest.approx(0.5)
    assert res["total_return"] == pytest.approx((0.10 - 0.002) + (-0.03 - 0.002))
    assert res["max_drawdown"] > 0
