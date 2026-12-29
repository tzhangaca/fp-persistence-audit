"""Release validation for the exact conditional profile (added in 0.2.0).

All randomness uses fixed seeds, so every run checks the same designs.
"""
import itertools
import json
import subprocess
import sys
from fractions import Fraction
from math import comb

import numpy as np
import pandas as pd
import pytest

from fp_persistence.exact import exact_expectations
from fp_persistence.profile import audit_profile

METRICS = ("reach", "U2", "E", "pairs")


def _enumerate(e, s, f):
    """Average the four entity statistics over every admissible allocation."""
    n = e.max() + 1
    options = []
    for j in np.unique(s):
        idx = np.flatnonzero(s == j)
        options.append(list(itertools.combinations(idx, int(f[idx].sum()))))
    rows = []
    for draw in itertools.product(*options):
        q = np.bincount(e[np.array(sum(draw, ()), dtype=int)], minlength=n)
        rows.append([q > 0, q >= 2, np.maximum(q - 1, 0), q * (q - 1) / 2])
    return np.mean(rows, axis=0)


def _rational(e, s, f):
    """Exact per-entity expectations by convolving hypergeometric laws in Fractions."""
    M = np.bincount(s)
    K = np.bincount(s, weights=f).astype(int)
    out = []
    for i in range(e.max() + 1):
        dist = {0: Fraction(1)}
        for j in np.unique(s[e == i]):
            m = int(((e == i) & (s == j)).sum())
            a, b = int(M[j]), int(K[j])
            law = {x: Fraction(comb(b, x) * comb(a - b, m - x), comb(a, m))
                   for x in range(min(m, b) + 1) if m - x <= a - b}
            new = {}
            for u, p in dist.items():
                for v, r in law.items():
                    new[u + v] = new.get(u + v, 0) + p * r
            dist = new
        out.append([
            sum(p for u, p in dist.items() if u >= 1),
            sum(p for u, p in dist.items() if u >= 2),
            sum(p * max(u - 1, 0) for u, p in dist.items()),
            sum(p * Fraction(u * (u - 1), 2) for u, p in dist.items()),
        ])
    return np.array(out, dtype=float).T


def _random_design(rng):
    n = int(rng.integers(1, 10))
    e = pd.factorize(rng.integers(0, rng.integers(1, 5), n))[0]
    s = pd.factorize(rng.integers(0, rng.integers(1, 4), n))[0]
    f = (rng.random(n) < rng.random()).astype(int)
    return e, s, f


@pytest.mark.parametrize("seed", range(8))
def test_seeded_random_exhaustive(seed):
    rng = np.random.default_rng(20261229 + seed)
    for _ in range(50):
        e, s, f = _random_design(rng)
        got = exact_expectations(e, s, f)
        want = _enumerate(e, s, f)
        for k, key in enumerate(METRICS):
            np.testing.assert_allclose(got[key], want[k], rtol=0, atol=1e-12)


def _extreme_designs():
    rng = np.random.default_rng(7)
    rare = np.r_[np.ones(2, int), np.zeros(998, int)]
    yield "rare_flags_large_stratum", np.r_[np.zeros(400, int), np.arange(1, 601)], np.zeros(1000, int), rare
    yield "K_zero_and_K_full", np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 0, 1, 0, 1]), np.array([1, 0, 1, 0, 1, 0])
    yield "dense", np.repeat(np.arange(20), 50), np.tile(np.arange(5), 200), (rng.random(1000) < 0.9).astype(int)
    yield "singletons", np.arange(30), np.arange(30), rng.integers(0, 2, 30)
    yield ("many_strata", pd.factorize(rng.integers(0, 60, 3000))[0],
           pd.factorize(rng.integers(0, 40, 3000))[0], (rng.random(3000) < 0.02).astype(int))


@pytest.mark.parametrize("name,e,s,f", list(_extreme_designs()), ids=lambda x: x if isinstance(x, str) else "")
def test_exact_rational_reference(name, e, s, f):
    got = exact_expectations(e, s, f)
    want = _rational(e, s, f)
    for k, key in enumerate(METRICS):
        np.testing.assert_allclose(got[key], want[k], rtol=1e-9, atol=1e-12, err_msg=f"{name}:{key}")


def test_underflow_is_finite():
    e = np.r_[np.zeros(5000, int), np.arange(1, 10001)]
    f = np.zeros(len(e), int)
    f[::3] = 1
    got = exact_expectations(e, np.zeros(len(e), int), f)
    assert all(np.isfinite(v).all() for v in got.values())
    assert got["reach"][0] == 1.0 and got["U2"][0] == 1.0


def test_structural_zeros_are_exact_and_positive_values_kept():
    # Entities 0-2 have one event; entity 3 has two events in a stratum with one flag;
    # entity 4 has two events in a stratum with two flags and so can be hit twice.
    e = np.array([0, 1, 2, 3, 3, 4, 4, 5, 5])
    s = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    f = np.array([1, 0, 0, 1, 0, 1, 1, 0, 0])
    got = exact_expectations(e, s, f)
    for key in ("U2", "E", "pairs"):
        assert (got[key][:4] == 0.0).all(), key
    assert got["U2"][4] > 0 and got["pairs"][4] > 0
    np.testing.assert_allclose([got["U2"][4], got["pairs"][4]], [1 / 6, 1 / 6], atol=1e-15)
    np.testing.assert_allclose(got["reach"][:3], [1 / 3] * 3, atol=1e-15)


def _profile_frame(seed=11, n=4000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(
        event_id=range(n), entity_id=rng.integers(0, 500, n).astype(str), timestamp="2026-01-01",
        label=(rng.random(n) < 0.03).astype(int), ctx=rng.integers(0, 6, n),
        m1=(rng.random(n) < 0.08).astype(int), m2=(rng.random(n) < 0.05).astype(int)))


def test_profile_conservation_and_additivity():
    r = audit_profile(_profile_frame(), flag_columns=["m1", "m2"], context_columns=["ctx"])
    for (_, scheme), g in r.groupby(["decision", "scheme"]):
        whole = g[g.exposure_group == "all"].iloc[0]
        parts = g[g.exposure_group != "all"]
        assert parts.entities.sum() == whole.entities and parts.cohort_fp.sum() == whole.cohort_fp
        for m in METRICS:
            assert parts[m].sum() == whole[m]
            assert parts["expected_" + m].sum() == pytest.approx(whole["expected_" + m], abs=1e-8)
        np.testing.assert_allclose(g.E, g.cohort_fp - g.reach)
        expected_flags = g.expected_E + g.expected_reach
        if scheme == "context_by_exposure":
            np.testing.assert_allclose(expected_flags, g.cohort_fp, atol=1e-9)
        else:
            assert expected_flags[g.exposure_group == "all"].iloc[0] == pytest.approx(whole.cohort_fp, abs=1e-9)


def test_singleton_cohort_has_exact_zero_and_undefined_ratio():
    r = audit_profile(_profile_frame(), flag_columns=["m1"], context_columns=["ctx"])
    g0 = r[r.exposure_group == "0"]
    assert (g0.expected_U2 == 0).all() and (g0.expected_pairs == 0).all() and (g0.expected_E == 0).all()
    assert g0.ratio_U2.isna().all() and g0.ratio_pairs.isna().all()


@pytest.mark.parametrize("values", [
    ["2026-01-01", "2026-01-01 12:00:00", "2026-01-02T00:00:00Z", "2026-01-03T05:00:00-08:00"],
    ["2026-01-01T00:00:00+01:00", "2026-01-01T00:00:00", "2026-01-01", "2026-01-01T23:59:59.900"],
    pd.to_datetime(["2026-01-01"] * 4),
    pd.to_datetime(["2026-01-01"] * 4).tz_localize("UTC"),
])
def test_mixed_iso8601_and_datetime_timestamps(values):
    d = pd.DataFrame(dict(event_id=range(4), entity_id=list("aabb"), timestamp=values, label=0, x=[1, 1, 0, 0]))
    r = audit_profile(d, flag_columns=["x"])
    assert r.loc[r.exposure_group == "all", "U2"].eq(1).all()


@pytest.mark.parametrize("values", [["x"] * 4, [1, 2, 3, 4], [1.5] * 4, ["2026-13-01"] * 4])
def test_invalid_timestamps_rejected(values):
    d = pd.DataFrame(dict(event_id=range(4), entity_id=list("aabb"), timestamp=values, label=0, x=[1, 1, 0, 0]))
    with pytest.raises(ValueError, match="timestamp"):
        audit_profile(d, flag_columns=["x"])


def test_cli_csv_manifest_and_html(tmp_path):
    events = tmp_path / "events.csv"
    events.write_text(
        "event_id,entity_id,timestamp,label,context,a,b\n"
        "1,x,2026-01-01,0,c1,1,0\n2,x,2026-01-02T08:00:00Z,0,c1,1,1\n3,y,2026-01-01,0,c1,0,1\n"
        "4,y,2026-01-03 10:00:00,1,c2,1,0\n5,z,2026-01-02,0,c2,0,0\n")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"flag_columns": ["a", "b"], "context_columns": ["context"]}))
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "fp_persistence.profile_cli", str(events), str(config), str(out)]
    subprocess.run(cmd, check=True)
    profile = pd.read_csv(out / "profile.csv")
    expected = audit_profile(pd.read_csv(events, dtype={"event_id": "string", "entity_id": "string"}),
                             flag_columns=["a", "b"], context_columns=["context"])
    pd.testing.assert_frame_equal(profile, expected, check_dtype=False)
    manifest = json.loads((out / "manifest.json").read_text())
    import hashlib
    assert manifest["input_sha256"] == hashlib.sha256(events.read_bytes()).hexdigest() and manifest["rows"] == 5
    html = (out / "report.html").read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") and "<table" in html and "undefined" in html
    assert "http://" not in html and "https://" not in html and "<script" not in html
    # Existing output directories are never overwritten.
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    config.write_text(json.dumps({"flag_columns": ["a"], "unknown": 1}))
    assert subprocess.run(cmd[:-1] + [str(tmp_path / "out2")], capture_output=True).returncode != 0


# --- Large strata, rare flags and small positive expectations (numerical stability) ---

def _entity_rational(parts):
    """Exact (reach, U2, E, pairs) for one entity with (m, M, K) in each of its strata."""
    dist = {0: Fraction(1)}
    for m, a, b in parts:
        law = {x: Fraction(comb(b, x) * comb(a - b, m - x), comb(a, m))
               for x in range(min(m, b) + 1) if m - x <= a - b}
        new = {}
        for u, p in dist.items():
            for v, r in law.items():
                new[u + v] = new.get(u + v, 0) + p * r
        dist = new
    return [float(sum(p for u, p in dist.items() if u >= 1)), float(sum(p for u, p in dist.items() if u >= 2)),
            float(sum(p * max(u - 1, 0) for u, p in dist.items())),
            float(sum(p * Fraction(u * (u - 1), 2) for u, p in dist.items()))]


def _population(strata, targets):
    """Events for target entities (list of {stratum: m}); every remaining event is its own entity.

    strata: list of (M, K). Flags go first to target events in stratum order, so callers
    choose K accordingly; only the per-stratum totals matter for the expectations."""
    e, s, f = [], [], []
    used = [0] * len(strata)
    for ent, spec in enumerate(targets):
        for j, m in spec.items():
            e += [ent] * m; s += [j] * m; used[j] += m
    nxt = len(targets)
    for j, (M, _) in enumerate(strata):
        rest = M - used[j]
        e += list(range(nxt, nxt + rest)); s += [j] * rest; nxt += rest
    e, s = np.array(e), np.array(s)
    f = np.zeros(len(e), int)
    for j, (_, K) in enumerate(strata):
        f[np.flatnonzero(s == j)[:K]] = 1
    return e, s, f


@pytest.mark.parametrize("n", [10_000, 150_000, 1_000_000])
def test_two_event_entity_in_one_large_stratum(n):
    # Reviewer case: one entity has two events, all others one; exactly its two events are flagged.
    e = np.r_[0, 0, np.arange(1, n - 1)]
    f = np.r_[1, 1, np.zeros(n - 2, int)]
    got = exact_expectations(e, np.zeros(n, int), f)
    tiny = 2 / (n * (n - 1))
    for key in ("U2", "E", "pairs"):
        assert got[key].sum() == pytest.approx(tiny, rel=1e-8), key
        assert got[key][0] > 0 and (got[key][1:] == 0).all()
    assert got["reach"].sum() == pytest.approx(2 - tiny, rel=1e-14)
    d = pd.DataFrame(dict(event_id=np.arange(n), entity_id=e, timestamp="2026-01-01", label=0, x=f))
    row = audit_profile(d, flag_columns=["x"]).query("scheme == 'context_whole' and exposure_group == 'all'").iloc[0]
    for key in ("U2", "E", "pairs"):
        assert row[key] == 1 and row["ratio_" + key] == pytest.approx(1 / tiny, rel=1e-8)


@pytest.mark.parametrize("strata,targets", [
    # several large strata with rare flags and multi-stratum entities
    ([(200_000, 3), (1_000_000, 2), (50_000, 1)], [{0: 2, 1: 1, 2: 3}, {0: 1, 1: 1}, {1: 2}]),
    # one stratum where the entity is certainly flagged (p0 = 0, p1 = 1) plus a rare large stratum
    ([(3, 3), (1_000_000, 2)], [{0: 1, 1: 1}]),
    # p0 = 0 with p1 < 1 (M=5, K=3, m=3) plus a rare large stratum
    ([(5, 3), (500_000, 1)], [{0: 3, 1: 2}]),
    # two certain strata: U2 = 1 exactly, E = E[X] - 1 from exact integer arithmetic
    ([(2, 2), (4, 3), (300_000, 1)], [{0: 1, 1: 2, 2: 1}]),
    # many flags in a large stratum with a long-history entity
    ([(400_000, 2_000)], [{0: 300}, {0: 2}]),
])
def test_large_strata_against_exact_rationals(strata, targets):
    e, s, f = _population(strata, targets)
    got = exact_expectations(e, s, f)
    for ent, spec in enumerate(targets):
        want = _entity_rational([(m, *strata[j]) for j, m in spec.items()])
        for k, key in enumerate(METRICS):
            # Documented bound: U2 and E lose about eps * reach / U2 in the final subtraction.
            bound = 1e-13 + (1e-14 * want[0] / want[1] if key in ("U2", "E") else 0)
            assert abs(got[key][ent] - want[k]) <= bound * want[k], (ent, key, got[key][ent], want[k])


def test_structural_zero_versus_small_positive():
    # Entity 0: two events, one flag in its stratum -> U2, E, pairs are structural zeros.
    # Entity 1: two events in a stratum of 10^6 with two flags -> small but positive.
    e, s, f = _population([(1_000, 1), (1_000_000, 2)], [{0: 2}, {1: 2}])
    got = exact_expectations(e, s, f)
    for key in ("U2", "E", "pairs"):
        assert got[key][0] == 0.0
        assert got[key][1] == pytest.approx(2 / (1_000_000 * 999_999), rel=1e-8)
    d = pd.DataFrame(dict(event_id=np.arange(len(e)), entity_id=e, timestamp="2026-01-01", label=0, x=f, ctx=s))
    r = audit_profile(d, flag_columns=["x"], context_columns=["ctx"], exposure_edges=[])
    row = r.query("scheme == 'context_whole'").iloc[0]
    # A small positive expectation keeps a finite ratio; it is never suppressed by a threshold.
    assert 0 < row.expected_U2 < 1e-10 and row.ratio_U2 == pytest.approx(row.U2 / row.expected_U2)
    only_zero = d[d.entity_id == 0].assign(event_id=range(2))
    z = audit_profile(only_zero.assign(x=[1, 0]), flag_columns=["x"]).iloc[0]
    assert z.expected_U2 == 0 and z.U2 == 0 and pd.isna(z.ratio_U2)
