import json

import numpy as np
import pytest

from polyfactors import data, stats
from polyfactors.report import apply_to_book, format_report
from polyfactors.scan import build_scan, run_scan, similarity


def synth(T=180, sizes=(8, 6, 5), n_indep=60, seed=0):
    rng = np.random.default_rng(seed)
    N = sum(sizes) + n_indep
    X = rng.standard_normal((T, N))
    truth, start = [], 0
    for s in sizes:
        f = rng.standard_normal(T)
        b = rng.uniform(.5, .85, s) * np.where(rng.random(s) < .25, -1, 1)
        b[0] = abs(b[0])
        idx = list(range(start, start + s))
        X[:, idx] = f[:, None] * b + rng.standard_normal((T, s)) * np.sqrt(1 - b * b)
        truth.append((idx, b))
        start += s
    perm = rng.permutation(N)  # so cluster members aren't adjacent
    Xp = X[:, perm]
    inv = np.argsort(perm)
    truth = [([int(inv[i]) for i in idx], b) for idx, b in truth]
    return (Xp - Xp.mean(0)) / Xp.std(0, ddof=1), truth


def test_mp_edge_and_noise():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 100))
    _, delta = stats.ledoit_wolf(X)
    sp = stats.spectrum(stats.correlation(X), 200)
    assert sp.n_factors == 0  # pure noise: nothing above the edge
    assert delta > 0.5  # and heavy shrinkage
    assert np.allclose(np.diag(sp.cleaned), 1)


def test_recovers_planted_clusters_and_loadings():
    X, truth = synth()
    an = stats.analyze(X)
    assert an.spectrum.n_factors == 3
    for idx, b in truth:
        found = max(an.clusters, key=lambda c: len(set(c) & set(idx)))
        assert len(set(found) & set(idx)) >= 0.8 * len(idx)
        assert len(set(found) - set(idx)) <= 1
        est = np.array([an.loadings.get(i, 0.0) for i in idx])
        sign = np.sign((est * b).sum())
        assert np.abs(sign * est - b).max() < 0.2


def test_fdr_controls_false_links():
    X, truth = synth(seed=3)
    an = stats.analyze(X)
    planted = set()
    for idx, _ in truth:
        planted |= {(min(a, b), max(a, b)) for a in idx for b in idx if a != b}
    false = [l for l in an.links if (l.a, l.b) not in planted]
    assert len(false) <= max(2, 0.1 * len(an.links))


def test_one_factor_exact_on_model_correlation():
    b = np.array([.9, .7, -.6, .5, .8])
    C = np.outer(b, b)
    np.fill_diagonal(C, 1)
    est, share = stats.one_factor(C)
    assert np.allclose(est, b, atol=1e-3)
    assert share == pytest.approx((b * b).mean(), abs=1e-3)


def test_build_panel_ffill_and_increments():
    grid, P, cov = stats.build_panel([{0: .5, 200: .6}, {100: .2}], 0, 400, 100)
    assert P[:, 0].tolist() == [.5, .5, .6, .6]
    assert P[:, 1].tolist() == [.2, .2, .2, .2]  # leading gap back-filled
    assert cov.tolist() == [.5, .25]
    d = stats.logodds_increments(P)
    assert d[1, 0] == pytest.approx(np.log(.6 / .4) - 0)


def test_similarity():
    assert similarity("Pete Hegseth out as Secretary of Defense by Dec 31?",
                      "Will Pete Hegseth leave the Trump administration by Dec 31?") > .35
    assert similarity("Will Bitcoin dip to $35,000?", "Will the Fed cut rates in January?") < .3
    assert similarity("Will Hyperliquid dip to $50 by December 31, 2026?",
                      "Will Zcash dip to $600 by December 31, 2026?") == 0


# ------------------------------------------------------------- end to end on a fake API
class FakeAPI:
    def __init__(self, T=180, bucket=43200, seed=5):
        X, self.truth = synth(T=T, sizes=(6, 5), n_indep=25, seed=seed)
        self.N = X.shape[1]
        rng = np.random.default_rng(seed)
        L = np.cumsum(X * 0.08, axis=0) + rng.uniform(-1.5, 1.5, self.N)
        self.P = np.vstack([np.full(self.N, np.nan), 1 / (1 + np.exp(-L))])
        self.P[0] = self.P[1]
        self.bucket, self.end = bucket, 10_000 * bucket
        self.start = self.end - T * bucket - bucket
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        if url.endswith("/events"):
            if params["offset"] > 0:
                return []
            return [{"title": f"Event {j}", "slug": f"ev{j}", "tags": [{"label": "Crypto" if j < 6 else "X"}],
                     "markets": [{"question": f"Market {j}?", "conditionId": f"c{j}",
                                  "clobTokenIds": json.dumps([f"t{j}", f"n{j}"]),
                                  "outcomePrices": json.dumps(["0.5", "0.5"]), "active": True, "closed": False,
                                  "endDate": "2099-01-01T00:00:00Z", "volumeNum": 1000 - j}]}
                    for j in range(self.N)]
        s, e = params["start"], params["end"]
        assert e - s <= data.MAX_SPAN
        j = int(params["token_id"][1:])
        rows = [{"timestamp": t, "price": float(self.P[(t - self.start) // self.bucket, j])}
                for t in range(s, e, self.bucket) if 0 <= (t - self.start) // self.bucket < len(self.P)]
        return {"data": rows, "pagination": {"has_more": False}}


def test_run_scan_end_to_end_and_apply_to_book():
    api = FakeAPI()
    scan = run_scan(days=(api.end - api.start) / 86400, bucket="12h", events=100, get=api,
                    cache=data.Cache(":memory:"), now=api.end)
    assert scan["meta"]["N"] == api.N
    assert scan["spectrum"]["n_factors"] >= 2
    ids = {m["token_id"]: i for i, m in enumerate(scan["markets"])}
    for idx, _ in api.truth:
        members = {ids[f"t{k}"] for k in idx}
        best = max(scan["clusters"], key=lambda c: len(members & {m["id"] for m in c["members"]}))
        assert len(members & {m["id"] for m in best["members"]}) >= 0.8 * len(members)
    assert "biggest factor explains" in format_report(scan)
    k = api.truth[0][0][0]
    book = {"events": [{"name": "x", "outcomes": ["Yes", "No"], "token_id": f"t{k}", "loading": 0.0},
                       {"name": "y", "outcomes": ["Yes", "No"], "token_id": "nope", "loading": 0.0}]}
    book, n = apply_to_book(scan, book)
    assert n == 1 and book["events"][0]["factor"].startswith("pf") and book["events"][0]["loading"] != 0
    assert book["events"][1]["loading"] == 0.0
    # every history request stayed inside the 15-day cap
    assert all(c[1]["end"] - c[1]["start"] <= data.MAX_SPAN for c in api.calls if "token_id" in c[1])


def test_map_renders():
    from polyfactors.mapviz import render
    X, _ = synth(sizes=(5,), n_indep=10)
    an = stats.analyze(X)
    ms = [{"question": f"q{i}", "event": "e", "event_slug": f"e{i}", "tags": [], "volume": 1.0 + i, "price": .5,
           "token_id": f"t{i}"} for i in range(an.N)]
    page = render(build_scan(ms, X, an, {"days": 90, "bucket": "12h", "fdr": .05, "min_abs_r": .15}))
    assert page.startswith("<!DOCTYPE html>") and "vis.Network" in page


def test_winsorizing_kills_single_shared_jump():
    rng = np.random.default_rng(4)
    T = 180
    L = np.cumsum(rng.normal(0, .02, (T, 2)), axis=0)
    L[90:] += 2.0  # one big simultaneous jump in two unrelated markets
    P = 1 / (1 + np.exp(-L))
    cov = np.ones(2)
    raw = stats.filter_markets(P, cov, winsor=0)
    rob = stats.filter_markets(P, cov)
    assert stats.correlation(raw.X)[0, 1] > .5
    assert abs(stats.correlation(rob.X)[0, 1]) < .2
