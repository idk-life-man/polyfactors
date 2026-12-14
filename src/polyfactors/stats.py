"""The statistics: from a price panel to factors, links and clusters.

Pipeline
1. Panel -> log-odds increments. Prices live in (0, 1), so raw price changes
   are not comparable across a 5c market and a 50c market; changes in
   log(p / (1 - p)) are.
2. Correlation of standardized increments (Ledoit-Wolf intensity reported as
   a noise diagnostic).
3. Random-matrix filter: eigenvalues of a pure-noise correlation matrix stay
   below the Marchenko-Pastur edge (1 + sqrt(N/T))^2, so only eigenvalues
   above it count as real factors.
4. Link graph: every pair gets a Fisher-z test; edges are kept under
   Benjamini-Hochberg false discovery rate control plus an effect-size floor.
   Increments are winsorized first so single coincident jumps don't fake links.
5. Clusters: Louvain communities on the link graph, weighted by |r|.
6. Loadings: a one-factor model per cluster (iterated principal-axis
   factoring), which is exactly the input polykelly's copula wants.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.special import ndtr


# ---------------------------------------------------------------- panel
def build_panel(series: list[dict[int, float]], start: int, end: int, bucket: int):
    """(T, N) price matrix on a regular grid, forward-filled; coverage per market."""
    grid = np.arange(start, end, bucket)
    P = np.full((len(grid), len(series)), np.nan)
    cov = np.zeros(len(series))
    for j, s in enumerate(series):
        for t, p in s.items():
            k = (int(t) - start) // bucket
            if 0 <= k < len(grid):
                P[k, j] = p
        cov[j] = np.isfinite(P[:, j]).mean()
        # forward fill, then back fill the leading gap
        col = P[:, j]
        idx = np.where(np.isfinite(col), np.arange(len(col)), 0)
        np.maximum.accumulate(idx, out=idx)
        col = col[idx]
        first = np.flatnonzero(np.isfinite(col))
        if len(first):
            col[: first[0]] = col[first[0]]
        P[:, j] = col
    return grid, P, cov


def logodds_increments(P: np.ndarray, eps: float = 0.01) -> np.ndarray:
    Q = np.clip(P, eps, 1 - eps)
    L = np.log(Q / (1 - Q))
    return np.diff(L, axis=0)


@dataclass
class Filtered:
    keep: np.ndarray  # indices into the original market list
    X: np.ndarray  # (T, N) standardized increments
    reasons: dict = field(default_factory=dict)


def filter_markets(P, cov, min_coverage=0.9, pmin=0.03, pmax=0.97, max_zero_frac=0.7,
                   winsor: float = 2.5) -> Filtered:
    D = logodds_increments(P)
    keep, reasons, cols = [], {}, []
    for j in range(P.shape[1]):
        if cov[j] < min_coverage or not np.isfinite(P[:, j]).all():
            reasons[j] = "short history"
            continue
        m = P[:, j].mean()
        if not pmin < m < pmax:
            reasons[j] = "near-certain on average"
            continue
        d = D[:, j]
        if (np.abs(d) < 1e-9).mean() > max_zero_frac:
            reasons[j] = "barely trades"
            continue
        sd = d.std(ddof=1)
        if sd < 1e-9:
            reasons[j] = "flat"
            continue
        keep.append(j)
        if winsor:
            # Prediction-market moves are jumpy. One shared jump (a resolution
            # scare, a liquidity event) can make two unrelated markets look
            # correlated under plain Pearson. Scale by a robust spread (MAD,
            # which the jump itself can't inflate) and clip at +-winsor.
            med = np.median(d)
            scale = 1.4826 * np.median(np.abs(d - med))
            if scale < 1e-12:
                scale = 1.2533 * np.abs(d - med).mean()
            z = np.clip((d - med) / scale, -winsor, winsor)
        else:
            z = d
        cols.append((z - z.mean()) / z.std(ddof=1))
    X = np.column_stack(cols) if cols else np.zeros((D.shape[0], 0))
    return Filtered(np.array(keep, int), X, reasons)


# ---------------------------------------------------------------- correlation
def correlation(X: np.ndarray) -> np.ndarray:
    T = X.shape[0]
    C = X.T @ X / (T - 1)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample correlation toward the
    identity. Returns (shrunk matrix, intensity in [0, 1])."""
    T, N = X.shape
    S = X.T @ X / T
    d2 = ((S - np.eye(N)) ** 2).sum() / N
    # sum_t ||x_t x_t' - S||^2 = sum_t ||x_t||^4 - T ||S||^2  (since sum_t x_t x_t' = T S)
    b2 = ((X * X).sum(axis=1) ** 2).sum() - T * (S * S).sum()
    b2 = min(b2 / (T * T) / N, d2)
    delta = 0.0 if d2 == 0 else b2 / d2
    C = (1 - delta) * S + delta * np.eye(N)
    dg = np.sqrt(np.diag(C))
    return C / np.outer(dg, dg), float(delta)


def mp_edge(N: int, T: int) -> float:
    return (1 + np.sqrt(N / T)) ** 2


@dataclass
class Spectrum:
    eigvals: np.ndarray  # descending
    eigvecs: np.ndarray  # columns, matching eigvals
    edge: float
    n_factors: int
    cleaned: np.ndarray  # correlation with noise eigenvalues flattened


def spectrum(C: np.ndarray, T: int) -> Spectrum:
    N = C.shape[0]
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    edge = mp_edge(N, T)
    k = int((w > edge).sum())
    wc = w.copy()
    if k < N:
        wc[k:] = w[k:].mean()  # keep the trace, kill structure inside the noise band
    Cc = (V * wc) @ V.T
    dg = np.sqrt(np.diag(Cc))
    return Spectrum(w, V, edge, k, Cc / np.outer(dg, dg))


# ---------------------------------------------------------------- links
def fisher_pvalues(R: np.ndarray, T: int) -> np.ndarray:
    r = np.clip(R, -0.999999, 0.999999)
    z = np.arctanh(r) * np.sqrt(max(T - 3, 1))
    return 2 * (1 - ndtr(np.abs(z)))


def bh_threshold(p: np.ndarray, q: float) -> float:
    """Largest p-value accepted by Benjamini-Hochberg at FDR q (or -1)."""
    s = np.sort(p)
    m = len(s)
    ok = s <= q * np.arange(1, m + 1) / m
    return float(s[np.flatnonzero(ok).max()]) if ok.any() else -1.0


@dataclass
class Link:
    a: int
    b: int
    r: float
    p: float


def links(R: np.ndarray, T: int, fdr: float = 0.05, min_abs_r: float = 0.15) -> list[Link]:
    N = R.shape[0]
    iu = np.triu_indices(N, 1)
    p = fisher_pvalues(R[iu], T)
    cut = bh_threshold(p, fdr)
    out = []
    for (a, b), pv, r in zip(zip(*iu), p, R[iu]):
        if pv <= cut and abs(r) >= min_abs_r:
            out.append(Link(int(a), int(b), float(r), float(pv)))
    out.sort(key=lambda l: -abs(l.r))
    return out


# ---------------------------------------------------------------- clusters
def clusters(N: int, edges: list[Link], seed: int = 7, min_size: int = 2) -> list[list[int]]:
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for l in edges:
        G.add_edge(l.a, l.b, weight=abs(l.r))
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed, resolution=1.0)
    comms = [sorted(c) for c in comms if len(c) >= min_size]
    comms.sort(key=lambda c: (-len(c), c[0]))
    return comms


def one_factor(C: np.ndarray, iters: int = 50, cap: float = 0.95) -> tuple[np.ndarray, float]:
    """Principal-axis factoring: loadings b with C ~ b b' + diag(1 - b^2).
    Returns (loadings, share of variance explained)."""
    n = C.shape[0]
    if n == 1:
        return np.zeros(1), 0.0
    h2 = np.clip(1 - 1 / np.diag(np.linalg.pinv(C)), 0.05, 0.95)  # squared multiple correlations
    b = np.zeros(n)
    for _ in range(iters):
        Rr = C.copy()
        np.fill_diagonal(Rr, h2)
        w, V = np.linalg.eigh(Rr)
        b = V[:, -1] * np.sqrt(max(w[-1], 0))
        new = np.clip(b * b, 0.0, cap * cap)
        if np.abs(new - h2).max() < 1e-6:
            h2 = new
            break
        h2 = new
    b = np.clip(b, -cap, cap)
    if b.sum() < 0:  # factor sign is arbitrary; make the cluster mostly positive
        b = -b
    return b, float((b * b).mean())


# ---------------------------------------------------------------- driver
@dataclass
class Analysis:
    N: int
    T: int
    shrinkage: float
    spectrum: Spectrum
    R: np.ndarray  # sample correlation
    links: list[Link]
    clusters: list[list[int]]
    loadings: dict[int, float]  # node -> loading on its cluster factor
    cluster_strength: list[float]


def analyze(X: np.ndarray, fdr: float = 0.05, min_abs_r: float = 0.25, seed: int = 7,
            min_loading: float = 0.3) -> Analysis:
    T, N = X.shape
    if N < 3:
        raise ValueError("need at least 3 markets after filtering")
    R = correlation(X)
    # Marchenko-Pastur applies to the raw sample correlation; Ledoit-Wolf
    # intensity is reported as a diagnostic of how much of R is noise.
    _, delta = ledoit_wolf(X)
    sp = spectrum(R, T)
    L = links(R, T, fdr=fdr, min_abs_r=min_abs_r)
    cl = clusters(N, L, seed=seed)
    loads, strength, final = {}, [], []
    for c in cl:
        # within a cluster N is small relative to T, so the raw submatrix is
        # well conditioned; shrinking it would bias every loading toward 0
        b, share = one_factor(R[np.ix_(c, c)])
        # members that barely load on their cluster's factor are treated as independent
        keep = [i for i, v in zip(c, b) if abs(v) >= min_loading]
        if len(keep) < 2:
            continue
        if len(keep) < len(c):
            b, share = one_factor(R[np.ix_(keep, keep)])
        final.append(keep)
        strength.append(share)
        for node, v in zip(keep, b):
            loads[node] = float(v)
    final_order = sorted(range(len(final)), key=lambda k: (-len(final[k]), final[k][0]))
    final = [final[k] for k in final_order]
    strength = [strength[k] for k in final_order]
    return Analysis(N, T, delta, sp, R, L, final, loads, strength)
