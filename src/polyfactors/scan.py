"""End to end: universe -> histories -> analysis -> a JSON scan file."""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter

import numpy as np

from . import data, stats

STOP = set("will the a an of in on by to be for and or is at as before after than with end 2025 2026 2027 2028".split())
GENERIC_TAGS = {"", "All", "Politics", "World", "Featured", "Trending", "New", "Hide From New", "Recurring",
                "Hit Price", "Crypto Prices", "Pre-Market", "Up or Down", "Weekly", "Monthly", "Yearly"}


TEMPLATE = set("dip hit above below reach price win won wins leader out leave announce announced "
               "december january june march yes no top 1st".split())


MONTHS = set("january february march april may june july august september october november december".split())


def _words(q: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$]+", q.lower()) if w not in STOP and w not in TEMPLATE}


def _names(q: str) -> set[str]:
    """Capitalized words after the first word: a cheap proper-noun detector."""
    toks = re.findall(r"[A-Za-z][A-Za-z'.-]+", q)
    return {t.lower() for t in toks[1:] if t[0].isupper() and t.lower() not in STOP | TEMPLATE | MONTHS}


def similarity(a: str, b: str) -> float:
    """Word overlap between two questions, but only if they name the same
    subject (share a proper noun). Template words like 'dip', 'by', 'win'
    don't count, so 'Will BTC dip to X' and 'Will ETH dip to Y' score 0."""
    if not _names(a) & _names(b):
        return 0.0
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(len(wa | wb), 1)


def label_cluster(ms: list[dict]) -> str:
    """Most common topic tag(s) across members, else the top market's question."""
    tags = Counter(t for m in ms for t in set(m["tags"]) if t not in GENERIC_TAGS)
    common = [(t, n) for t, n in tags.most_common(3) if n >= max(2, len(ms) // 4)]
    if common:
        return " + ".join(t for t, _ in common[:2])
    top = max(ms, key=lambda m: m["volume"])
    return top["question"][:60]


def build_scan(markets: list[dict], X: np.ndarray, an: stats.Analysis, meta: dict,
               dropped: dict | None = None, dup_min_r: float = 0.3, dup_min_sim: float = 0.25) -> dict:
    N = an.N
    sp = an.spectrum
    factors = []
    for k in range(sp.n_factors):
        v = sp.eigvecs[:, k] * np.sqrt(sp.eigvals[k])
        if v.sum() < 0:
            v = -v
        top = np.argsort(-np.abs(v))[:8]
        factors.append({"k": k + 1, "eigval": float(sp.eigvals[k]), "share": float(sp.eigvals[k] / N),
                        "top": [{"id": int(i), "w": float(v[i])} for i in top]})
    same = lambda a, b: markets[a]["event_slug"] == markets[b]["event_slug"]
    links = [{"a": l.a, "b": l.b, "r": round(l.r, 4), "same_event": same(l.a, l.b)} for l in an.links]
    clusters = []
    for ci, (members, strength) in enumerate(zip(an.clusters, an.cluster_strength)):
        ms = [markets[i] for i in members]
        clusters.append({"id": ci, "label": label_cluster(ms), "strength": round(strength, 4),
                         "members": [{"id": i, "loading": round(an.loadings[i], 4)} for i in members]})
    dups = []
    for l in an.links:
        if l.r < dup_min_r or same(l.a, l.b):
            continue
        s = similarity(markets[l.a]["question"], markets[l.b]["question"])
        if s >= dup_min_sim:
            dups.append({"a": l.a, "b": l.b, "r": round(l.r, 4), "similarity": round(s, 3),
                         "price_a": markets[l.a]["price"], "price_b": markets[l.b]["price"]})
    raw = stats.correlation(X)
    iu = np.triu_indices(N, 1)
    cross = np.array([not same(a, b) for a, b in zip(*iu)])
    summary = {
        "mean_abs_r_cross_event": float(np.abs(raw[iu][cross]).mean()) if cross.any() else None,
        "mean_abs_r_same_event": float(np.abs(raw[iu][~cross]).mean()) if (~cross).any() else None,
        "null_mean_abs_r": float(np.sqrt(2 / np.pi) / np.sqrt(an.T)),
        "n_pairs": int(len(iu[0])),
        "n_links": len(links),
        "n_links_cross_event": sum(not l["same_event"] for l in links),
        "markets_in_clusters": sum(len(c) for c in an.clusters),
    }
    return {
        "meta": {**meta, "N": N, "T": an.T, "shrinkage": round(an.shrinkage, 4),
                 "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
        "summary": summary,
        "dropped": dict(Counter((dropped or {}).values())),
        "spectrum": {"edge": sp.edge, "n_factors": sp.n_factors,
                     "eigvals": [float(x) for x in sp.eigvals[:20]],
                     "share": [float(x / N) for x in sp.eigvals[:10]]},
        "markets": markets,
        "factors": factors,
        "clusters": clusters,
        "links": links,
        "duplicates": dups,
    }


def run_scan(days: float = 90, bucket: str = "12h", events: int = 600, per_event: int = 3,
             fdr: float = 0.05, min_abs_r: float = 0.25, get=data._get, cache=None, progress=None,
             now: float | None = None, workers: int = 8) -> dict:
    b = data.BUCKETS[bucket]
    universe = data.fetch_universe(events=events, per_event=per_event, get=get, now=now)
    series, start, end = data.fetch_all(universe, days, b, get=get, cache=cache, progress=progress,
                                        end=int(now) if now else None, workers=workers)
    grid, P, cov = stats.build_panel(series, start, end, b)
    f = stats.filter_markets(P, cov)
    an = stats.analyze(f.X, fdr=fdr, min_abs_r=min_abs_r)
    kept = [data.markets_to_json([universe[j]])[0] for j in f.keep]
    for m, j in zip(kept, f.keep):
        m["price"] = float(P[-1, j])
    dropped = {int(j): r for j, r in f.reasons.items()}
    meta = {"days": days, "bucket": bucket, "start": start, "end": end, "universe": len(universe),
            "fdr": fdr, "min_abs_r": min_abs_r}
    return build_scan(kept, f.X, an, meta, dropped)
