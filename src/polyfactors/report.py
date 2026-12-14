"""Human-readable report and polykelly export."""
from __future__ import annotations


def _q(scan, i, n=58):
    return scan["markets"][i]["question"][:n]


def format_report(scan: dict, top_clusters: int = 10, top_links: int = 12) -> str:
    m, s, sp = scan["meta"], scan["summary"], scan["spectrum"]
    L = [f"{m['N']} markets, {m['T']} x {m['bucket']} intervals ({m['days']:g} days)",
         f"biggest factor explains {sp['share'][0]:.1%} of moves  |  {sp['n_factors']} factors above the "
         f"random-matrix noise edge ({sp['edge']:.2f})",
         f"cross-event mean |r| {s['mean_abs_r_cross_event']:.3f} (pure noise would be {s['null_mean_abs_r']:.3f})"
         f"  |  {s['n_links_cross_event']} real cross-event links out of {s['n_pairs']:,} pairs (FDR {m['fdr']:.0%})",
         f"{s['markets_in_clusters']} of {m['N']} markets sit in a correlated cluster", ""]
    L.append("FACTORS")
    for f in scan["factors"][:6]:
        names = ", ".join(("+" if t["w"] > 0 else "-") + _q(scan, t["id"], 34) for t in f["top"][:3])
        L.append(f"  F{f['k']}  {f['share']:.1%}  {names}")
    L.append("")
    L.append("CLUSTERS (loading = exposure to the cluster's factor)")
    for c in scan["clusters"][:top_clusters]:
        L.append(f"  [{c['id']}] {c['label']}  ({len(c['members'])} markets, factor explains {c['strength']:.0%})")
        for mem in sorted(c["members"], key=lambda x: -abs(x["loading"]))[:5]:
            L.append(f"      {mem['loading']:+.2f}  {_q(scan, mem['id'])}")
    L.append("")
    L.append("STRONGEST CROSS-EVENT LINKS")
    for l in [l for l in scan["links"] if not l["same_event"]][:top_links]:
        L.append(f"  {l['r']:+.2f}  {_q(scan, l['a'], 42)}  <>  {_q(scan, l['b'], 42)}")
    if scan["duplicates"]:
        L.append("")
        L.append("SAME SUBJECT, DIFFERENT EVENTS (check the prices are consistent)")
        for d in scan["duplicates"][:10]:
            L.append(f"  r {d['r']:+.2f}  {d['price_a']:.0%} vs {d['price_b']:.0%}  "
                     f"{_q(scan, d['a'], 40)}  <>  {_q(scan, d['b'], 40)}")
    return "\n".join(L)


def apply_to_book(scan: dict, book: dict) -> tuple[dict, int]:
    """Write factor names and loadings from a scan into a polykelly book.

    Matches binary events by YES token id or condition id. Markets that are
    not in any cluster stay independent (loading 0). Multi-outcome events are
    left alone: one latent factor can't express a categorical outcome well.
    """
    by_token, by_cond = {}, {}
    for c in scan["clusters"]:
        for mem in c["members"]:
            m = scan["markets"][mem["id"]]
            val = (f"pf{c['id']}:{c['label'][:30]}", mem["loading"])
            by_token[str(m["token_id"])] = val
            if m.get("condition_id"):
                by_cond[m["condition_id"]] = val
    n = 0
    for e in book.get("events", []):
        if len(e.get("outcomes", [])) != 2:
            continue
        hit = by_token.get(str(e.get("token_id"))) or by_cond.get(e.get("condition_id"))
        if hit:
            e["factor"], e["loading"] = hit[0], round(hit[1], 4)
            n += 1
    book.setdefault("notes", []).append(
        f"loadings from polyfactors scan {scan['meta'].get('generated', '')}: {n} events matched")
    return book, n
