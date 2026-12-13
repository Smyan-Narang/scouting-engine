import numpy as np
import pandas as pd
import pytest

from scouting import features as F
from scouting import roles as R
from scouting.similarity import neighbours, score_matrix


def _players(n=60, seed=0):
    rng = np.random.default_rng(seed)
    cols = {c for _, cs, _ in F.SPEC for c in cs} | {c for _, s, a, _ in F.RATES for c in s + a}
    d = pd.DataFrame({c: rng.integers(5, 200, n).astype(float) for c in cols})
    d["touches"] = rng.integers(800, 3000, n).astype(float)
    d["Min"] = rng.integers(900, 3000, n).astype(float)
    d["pos_primary"] = "MF"
    for s, a in (("passes_cmp", "passes_att"), ("takeons_won", "takeons_att"), ("tackles_won", "tackles")):
        d[a] = d[s] + rng.integers(1, 50, n)
    d["aerials_lost"] = rng.integers(1, 60, n).astype(float)
    return d


def test_eligible_filters_goalkeepers_and_low_minutes():
    df = pd.DataFrame({"Min": [1000, 500, 2000], "pos_primary": ["DF", "DF", "GK"]})
    assert F.eligible(df).tolist() == [True, False, False]


def test_features_have_no_nan_or_inf_and_style_is_per_100_touches():
    d = _players()
    f = F.build_features(d)
    assert np.isfinite(f.values).all()
    assert np.allclose(f["prog_passes"], d["prog_passes"] / d["touches"] * 100)
    assert np.allclose(f["tackles"], d["tackles"] / (d["Min"] / 90))


def test_rate_shrinkage_pulls_small_samples_toward_the_mean():
    d = _players()
    d.loc[0, ["takeons_won", "takeons_att"]] = [3, 3]          # 100% on 3 attempts
    raw = d["takeons_won"].sum() / d["takeons_att"].sum()
    shrunk = F.build_features(d)["takeon_win_pct"].iloc[0]
    unshrunk = F.build_features(d, rate_shrinkage=False)["takeon_win_pct"].iloc[0]
    assert unshrunk == 1.0 and raw < shrunk < 1.0


def test_prune_correlated_keeps_first_in_priority_order():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    x = pd.DataFrame({"a": a, "b": a * 2 + rng.normal(scale=0.01, size=200), "c": rng.normal(size=200)})
    assert F.prune_correlated(x, 0.9) == ["a", "c"]


def test_fit_space_standardises():
    d = _players()
    _, x = F.fit_space(F.build_features(d), "none", "z", 0.9)
    assert np.allclose(x.mean(0), 0, atol=1e-8) and np.allclose(x.std(0), 1, atol=1e-8)


def test_basis_must_be_valid():
    with pytest.raises(ValueError):
        F.build_features(_players(), basis="nope")


def _blobs():
    rng = np.random.default_rng(1)
    return np.vstack([rng.normal(c, 0.3, (60, 4)) for c in (0, 3, 6)])



def test_stability_is_high_for_real_clusters_and_low_for_noise():
    real = R.stability(_blobs(), 3, n_boot=5)
    noise = R.stability(np.random.default_rng(0).normal(size=(180, 4)), 3, n_boot=5)
    assert real > 0.95 and noise < 0.8


def test_choose_k_picks_largest_stable_k_else_most_stable():
    t = pd.DataFrame({"k": [3, 4, 5], "stability_ari": [0.95, 0.85, 0.5]})
    assert R.choose_k(t, 0.8) == 4
    assert R.choose_k(t, 0.99) == 3


def test_similarity_excludes_self_and_finds_the_duplicate_first():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 6)); x[7] = x[3] + 0.001
    meta = pd.DataFrame({"Player": [f"p{i}" for i in range(30)]})
    for metric in ("cosine", "euclidean", "pearson"):
        out = neighbours(x, meta, 3, [f"f{i}" for i in range(6)], n=3, metric=metric)
        assert out.Player.iloc[0] == "p7" and "p3" not in out.Player.tolist()
    with pytest.raises(ValueError):
        score_matrix(x, "nope")


def test_soft_membership_rows_sum_to_one_and_agree_with_hard_labels():
    x = _blobs()
    km = R.fit_kmeans(x, 3, 0)
    u = R.soft_membership(x, km.cluster_centers_)
    assert np.allclose(u.sum(axis=1), 1) and (u.argmax(axis=1) == km.labels_).all()
    on_centre = R.soft_membership(km.cluster_centers_, km.cluster_centers_)
    assert np.allclose(np.diag(on_centre), 1, atol=1e-6)
    soft = R.soft_membership(x, km.cluster_centers_, m=3.0).max(axis=1).mean()
    hard = R.soft_membership(x, km.cluster_centers_, m=1.2).max(axis=1).mean()
    assert hard > soft          # smaller m = closer to hard assignment
