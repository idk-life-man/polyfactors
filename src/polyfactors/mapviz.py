"""Interactive correlation map: one self-contained HTML file."""
from __future__ import annotations

import html
import json

PALETTE = ["#338ced", "#e5734a", "#3bb08f", "#b06bd6", "#d6a51f", "#e0558b",
           "#4fb3c9", "#8f9c3a", "#c4734f", "#7a86e0"]


def render(scan: dict, title: str = "polyfactors: what moves together on Polymarket") -> str:
    color = {}
    for c in scan["clusters"]:
        for m in c["members"]:
            color[m["id"]] = PALETTE[c["id"]] if c["id"] < len(PALETTE) else "#8a8a8a"
    in_graph = {l["a"] for l in scan["links"]} | {l["b"] for l in scan["links"]}
    vmax = max([m["volume"] for m in scan["markets"]] + [1])
    nodes = []
    for i, m in enumerate(scan["markets"]):
        if i not in in_graph:
            continue
        nodes.append({"id": i, "label": m["question"][:34], "color": color.get(i, "#5a5a5a"),
                      "value": 4 + 26 * (m["volume"] / vmax) ** 0.5,
                      "title": f"{m['question']}\n{m['event']}\nprice {m['price']:.0%}"})
    edges = [{"from": l["a"], "to": l["b"], "value": abs(l["r"]),
              "color": {"color": "#338ced" if l["r"] > 0 else "#e5734a", "opacity": 0.25 + 0.6 * abs(l["r"])},
              "title": f"r = {l['r']:+.2f}" + ("  (same event)" if l["same_event"] else ""),
              "dashes": l["same_event"]} for l in scan["links"]]
    sp, s, meta = scan["spectrum"], scan["summary"], scan["meta"]
    legend = "".join(
        f'<div class="c"><span style="background:{PALETTE[c["id"]] if c["id"] < len(PALETTE) else "#8a8a8a"}"></span>'
        f'{html.escape(c["label"])} <em>{len(c["members"])}</em></div>' for c in scan["clusters"][:12])
    stats_html = (f"<b>{meta['N']}</b> markets, {meta['days']:g} days of {meta['bucket']} moves<br>"
                  f"biggest factor: <b>{sp['share'][0]:.1%}</b> of variance<br>"
                  f"factors above noise: <b>{sp['n_factors']}</b><br>"
                  f"real cross-event links: <b>{s['n_links_cross_event']}</b> / {s['n_pairs']:,} pairs")
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
html,body{{margin:0;height:100%;background:#111;color:#efefef;font:14px system-ui,sans-serif}}
#net{{position:absolute;top:0;bottom:0;left:360px;right:0}}
#panel{{position:absolute;top:16px;left:16px;width:310px;background:rgba(25,25,25,.92);padding:14px 16px;border-radius:10px;line-height:1.5}}
h1{{font-size:17px;margin:0 0 8px}} .c{{font-size:12.5px;color:#cfcfcf}} .c span{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
.c em{{color:#8a8a8a;font-style:normal}} .k{{font-size:12px;color:#9c9c9c;margin-top:8px}}
</style></head><body><div id="net"></div>
<div id="panel"><h1>{html.escape(title)}</h1>{stats_html}<div style="margin-top:10px">{legend}</div>
<div class="k">blue = move together, orange = move opposite, dashed = same event. size = volume. hover for details.</div></div>
<script>
const nodes = new vis.DataSet({json.dumps(nodes)});
const edges = new vis.DataSet({json.dumps(edges)});
new vis.Network(document.getElementById('net'), {{nodes, edges}}, {{
  nodes: {{shape: 'dot', font: {{color: '#cfcfcf', size: 11}}, borderWidth: 0}},
  edges: {{smooth: false, scaling: {{min: 0.5, max: 5}}}},
  physics: {{solver: 'forceAtlas2Based', forceAtlas2Based: {{gravitationalConstant: -40, springLength: 70}},
            stabilization: {{iterations: 400}}}},
  interaction: {{hover: true, tooltipDelay: 80}}
}});
</script></body></html>"""
