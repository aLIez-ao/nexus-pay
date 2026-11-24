import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import generate_synthetic, split_dataset, validate_frame
from fraud_detection.features import build_preprocessor


def _pre(cfg):
    f = cfg["features"]
    return build_preprocessor(f["numeric"], f["categorical"], f["log_transform"])


def _cols(cfg):
    return cfg["features"]["numeric"] + cfg["features"]["categorical"]


def test_preprocessor_fits_only_on_train(base_cfg):
    df = generate_synthetic(5000, 0.05, seed=1)
    train, other = df.iloc[:3000], df.iloc[3000:]
    pre = _pre(base_cfg).fit(train[_cols(base_cfg)])
    # el escalador debe conservar la media de ENTRENAMIENTO, no la de los demás datos
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    assert scaler.mean_[0] == pytest.approx(train["n_tx_24h"].mean())
    assert scaler.mean_[0] != pytest.approx(other["n_tx_24h"].mean(), rel=1e-6)


def test_unknown_category_and_missing_values_do_not_break(base_cfg):
    df = generate_synthetic(2000, 0.05, seed=2)
    pre = _pre(base_cfg).fit(df[_cols(base_cfg)])
    new = df[_cols(base_cfg)].head(3).copy()
    new.loc[new.index[0], "country"] = "ZZ"
    new.loc[new.index[1], "amount"] = np.nan
    out = pre.transform(new)
    assert out.shape[0] == 3 and np.isfinite(out).all()


def test_output_width_is_stable(base_cfg):
    df = generate_synthetic(2000, 0.05, seed=3)
    pre = _pre(base_cfg).fit(df[_cols(base_cfg)])
    assert pre.transform(df[_cols(base_cfg)].head(1)).shape[1] == pre.transform(df[_cols(base_cfg)]).shape[1]


def test_synthetic_is_reproducible():
    a, b = generate_synthetic(1000, 0.05, seed=7), generate_synthetic(1000, 0.05, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_temporal_split_has_no_overlap_and_respects_time(base_cfg):
    df = generate_synthetic(5000, 0.05, seed=4).sample(frac=1, random_state=0)  # desordenado
    tr, va, te = split_dataset(df, base_cfg)
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr["timestamp"].max() <= va["timestamp"].min()
    assert va["timestamp"].max() <= te["timestamp"].min()


def test_stratified_split_keeps_fraud_rate(base_cfg):
    cfg = {**base_cfg, "split": {**base_cfg["split"], "strategy": "stratified"}}
    df = generate_synthetic(20000, 0.05, seed=5)
    parts = split_dataset(df, cfg)
    rates = [p["is_fraud"].mean() for p in parts]
    assert max(rates) - min(rates) < 0.005
    assert sum(len(p) for p in parts) == len(df)


def test_validate_frame_rejects_bad_data(base_cfg):
    df = generate_synthetic(2000, 0.05, seed=6)
    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_frame(df.drop(columns=["amount"]), base_cfg)
    bad = df.copy()
    bad.loc[0, "is_fraud"] = 2
    with pytest.raises(ValueError, match="binaria"):
        validate_frame(bad, base_cfg)


def test_clip_bounds_extreme_numeric_values(base_cfg):
    f = base_cfg["features"]
    df = generate_synthetic(2000, 0.05, seed=8)[_cols(base_cfg)]
    plain = _pre(base_cfg).fit(df)
    clipped = build_preprocessor(f["numeric"], f["categorical"], f["log_transform"], clip=10).fit(df)
    extreme = df.head(2).astype({"n_tx_24h": float})
    extreme.loc[extreme.index[0], ["n_tx_24h", "amount"]] = 1e12
    assert np.abs(plain.transform(extreme)).max() > 10
    out = clipped.transform(extreme)
    assert np.abs(out).max() == 10 and out.dtype == np.float32
    np.testing.assert_allclose(out, np.clip(plain.transform(extreme), -10, 10))
    assert list(clipped.get_feature_names_out()) == list(plain.get_feature_names_out())


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
def test_clip_rejects_invalid_limit(bad):
    with pytest.raises(ValueError, match="clip"):
        build_preprocessor(["a"], [], clip=bad)
