"""Render a self-contained dashboard from a scale_study JSON report."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from math import cos, pi, sin
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import PercentFormatter


INK = "#183044"
MUTED = "#516571"
PAPER = "#f7faf8"
TEAL = "#177b70"
GOLD = "#b36828"
GRID = "#dce6e0"
ARM_LABELS = {
    "wired": "Wired network",
    "isolated_no_channel": "Isolated, no channel",
    "isolated_no_production": "Native packets, no production",
    "isolated_native": "Native packets",
    "isolated_legacy": "Native packets, legacy intake",
    "isolated_long_lived": "Longer packet lifetime",
    "isolated_funded_long_lived": "Longer lifetime + funded sender",
}


def image_data(fig) -> str:
    with BytesIO() as buf:
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor=PAPER)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def topology_plot(study: dict) -> str:
    size = study["nodes"]
    worked = study["example_topology"]
    coordinates = [(cos(pi / 2 + 2 * pi * n / size), sin(pi / 2 + 2 * pi * n / size)) for n in range(size)]
    links = worked["edges"]
    half = size // 2
    local = [(coordinates[a], coordinates[b]) for a, b in links if (a < half) == (b < half)]
    crossing = [(coordinates[a], coordinates[b]) for a, b in links if (a < half) != (b < half)]
    fig, ax = plt.subplots(figsize=(5.0, 4.55), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.add_collection(LineCollection(local, colors=TEAL, alpha=0.23, linewidths=0.48))
    ax.add_collection(LineCollection(crossing, colors=GOLD, alpha=0.63, linewidths=0.8))
    for sl, color, label in ((slice(0, half), TEAL, "Region 1"), (slice(half, size), "#416a9d", "Region 2")):
        x, y = zip(*coordinates[sl], strict=True)
        ax.scatter(x, y, s=4 if size >= 128 else 17, color=color, label=label, zorder=3)
    ax.plot([], [], color=GOLD, linewidth=1.2, label="Cross-region wire")
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.1, 1.08), aspect="equal")
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.11), frameon=False, ncol=3, fontsize=8)
    return image_data(fig)


def diagnosis_plot(study: dict) -> str:
    order = ("wired", "packet_option", "local_only", "local_only_no_production")
    labels = ("Wired", "Packets allowed", "Local probes", "Local probes, no production")
    colors = ("#4c7091", TEAL, "#788b7b", "#b5a19a")
    diagnostics = study["diagnosis"]
    fig, axes = plt.subplots(1, len(diagnostics), figsize=(9.0, 3.0), facecolor=PAPER, squeeze=False)
    for column, (profile, arms) in enumerate(diagnostics.items()):
        ax = axes[0, column]
        values = [arms[name]["recovered_by_deadline"] for name in order]
        ax.set_facecolor(PAPER)
        ax.barh(labels, values, color=colors, height=0.55, zorder=2)
        for y, value in enumerate(values):
            ax.text(value + 0.018, y, f"{value:.1%}", va="center", color=INK, fontsize=9)
        ax.set_title("Near cases" if profile == "near" else "Wide cases", color=INK, loc="left", weight="bold", fontsize=11)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set(xlim=(0, 1.04), xticks=(0, 0.25, 0.5, 0.75, 1))
        ax.grid(axis="x", color=GRID)
        ax.tick_params(length=0, labelsize=8, colors=MUTED, labelleft=column == 0)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    fig.tight_layout(pad=1.0, w_pad=2.0)
    return image_data(fig)


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Proto-consciousness at 512 nodes</title>
<style>
:root{color-scheme:light;--ink:#183044;--muted:#516571;--edge:#dce6e0;--accent:#177b70;--panel:#fff;--paper:#f7faf8}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:40px 28px 60px}
header{padding:6px 0 26px;border-bottom:1px solid var(--edge)}
h1{font-family:Georgia,serif;font-size:clamp(2.35rem,5vw,4.2rem);letter-spacing:-.045em;line-height:1;margin:0 0 15px}
header p{margin:.1em 0;max-width:72ch;color:var(--muted)}h2{font-size:1.25rem;margin:0 0 6px;letter-spacing:-.02em}
h3{font-size:1.1rem;margin:.75em 0 .35em}p{margin:0 0 12px}.small{font-size:.88rem;color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0 20px}
.card{padding:17px 18px;background:#e9f3ee;border:1px solid #d9e8df;border-radius:12px}
.card strong{font-size:1.9rem;line-height:1.1;display:block;font-variant-numeric:tabular-nums;padding-bottom:5px}
.card span{font-size:.86rem;color:var(--muted)}
.layout{display:grid;grid-template-columns:1.36fr 1fr;gap:16px}
.panel{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:20px;margin-bottom:16px;min-width:0}
label{display:flex;flex-direction:column;font-size:.8rem;font-weight:650;gap:3px}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
select{max-width:100%;padding:.38rem .5rem;background:#f7faf8;color:var(--ink);border:1px solid #a9beb4;border-radius:6px;font:inherit}
select:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tablebox{overflow-x:auto}
table{width:100%;border-spacing:3px;font-size:.86rem;font-variant-numeric:tabular-nums}
th{font-size:.82rem;text-align:center;color:var(--muted);padding:.36rem .2rem;line-height:1.25}
td{text-align:center;border-radius:5px;padding:.4rem .28rem;font-weight:750;min-width:42px}
.legend{font-size:.77rem;color:var(--muted);margin:10px 0 0;min-height:2em}
.topology,.diagnosis{width:100%;height:auto;border-radius:7px;display:block;margin-top:10px}
summary{color:var(--accent);cursor:pointer;font-weight:650;margin:.35em 0}
details p{max-width:76ch}
.seeds th,.seeds td{text-align:left;padding:.33em .45em;border-bottom:1px solid var(--edge);font-weight:500}
.seeds th{font-weight:650}
@media(max-width:850px){.layout{grid-template-columns:1fr}.cards{gap:8px}.card{padding:12px}.card strong{font-size:1.6rem}}
@media(max-width:540px){main{padding:25px 13px}.panel{padding:14px}.card span{font-size:.76rem}.cards{grid-template-columns:1fr}.card{display:flex;align-items:center;gap:12px}.card strong{min-width:4.2rem;padding:0}}
</style>
</head>
<body>
<main>
<header>
<h1>Proto-consciousness at 512 nodes</h1>
<p>Four independently acquired bodies tested whether warnings could cross a growing gap and whether cells could pay for a repair before the deadline.</p>
</header>
<div class="cards" id="cards" aria-label="Key measurements"></div>
<div class="layout">
<section class="panel">
<h2>Warning reach</h2>
<p class="small">Every cell shows the share of true-load trials. Change the body, packet settings, or outcome.</p>
<div class="controls">
<label>Body size<select id="size"></select></label>
<label>Channel<select id="arm"></select></label>
<label>Outcome<select id="metric"></select></label>
</div>
<div class="tablebox"><table id="heatmap" aria-label="Warning outcomes by distance and lead time"></table></div>
<p class="legend" id="readout" aria-live="polite"></p>
</section>
<section class="panel">
<h2>One learned body</h2>
<p class="small" id="topology-description"></p>
<img class="topology" src="data:image/png;base64,@@TOPOLOGY@@" alt="Actual 512-node learned ring. Two groups of nodes have local chords and orange wires between groups.">
</section>
</div>
<section class="panel">
<h2>Motion restored by deadline</h2>
<p class="small">512 nodes. Near witnesses were 4–12 nodes away. Wide witnesses were 32–128 nodes away.</p>
<img class="diagnosis" src="data:image/png;base64,@@DIAGNOSIS@@" alt="Grouped horizontal bars showing the fraction of diagnostic episodes with motion restored by deadline for four policies at near and wide distances.">
<details><summary>Read exact rates and per-seed topology</summary><div class="tablebox" id="seed-table"></div></details>
</section>
<section class="panel">
<h2>How to read the experiment</h2>
<details open><summary>Controls and timing</summary>
<p>Cells kept the same per-cell energy and metabolism parameters at both sizes. Distances use the original node spacing. A packet encountered by the load had reached the recipient, which could still refuse it. Protection means the recipient served the load and stayed above its reserve floor.</p>
<p>A longer lifetime changes expiration from 9 to 64 ticks and keeps the same travel speed and distance-dependent loss. The funded-sender control moves existing reserve into the release site while preserving the regional total.</p>
</details>
</section>
</main>
<script id="data" type="application/json">@@DATA@@</script>
<script>
const doc=JSON.parse(document.getElementById("data").textContent);
const data=doc.studies, arms=doc.arms, controls=["size","arm","metric"].map(id=>document.getElementById(id));
const [size,arm,metric]=controls;
const metrics={
 packets_encountered_before_load:["Encountered by the load","This includes parcels the recipient refused."],
 received:["Warning opened in time","The recipient opened an envelope before the preparation window closed."],
 protected_at_shock:["Protected through the load","The site served the load and stayed above the alarm floor."],
 packets_sent:["Packet launched","The donor could pay to package and launch the parcel."],
 packets_expired_before_load:["Expired by the load","The parcel's lifetime ended before its encounter."]
};
const fmt=x=>Number.isFinite(x)?(100*x).toFixed(1)+"%":"—";
function option(input,value,label){const o=document.createElement("option");o.value=value;o.textContent=label;input.append(o);}
Object.keys(data).forEach(k=>option(size,k,k+" nodes"));
size.value="512";
Object.entries(arms).forEach(([k,v])=>option(arm,k,v));
arm.value="isolated_native";
function supports(m){return !m.startsWith("packets_") || !["wired","isolated_no_channel"].includes(arm.value);}
function render(){
 const previous=metric.value || "packets_encountered_before_load";
 metric.textContent="";
 Object.entries(metrics).filter(([k])=>supports(k)).forEach(([k,v])=>option(metric,k,v[0]));
 if(supports(previous))metric.value=previous;
 const grid=data[size.value].warning_grid;
 const spans=Object.keys(grid), leads=Object.keys(grid[spans[0]]);
 const make=(tag,text)=>{const x=document.createElement(tag);x.textContent=text;return x;};
 const table=document.getElementById("heatmap");
 table.replaceChildren();
 const head=table.createTHead().insertRow();
 head.append(make("th","Lead ↓ / distance →"),...spans.map(x=>make("th",x)));
 const tbody=table.createTBody();
 for(const lead of leads){
  const row=tbody.insertRow(); row.append(make("th",lead+" ticks"));
  for(const span of spans){
   const record=grid[span][lead][arm.value], value=record[metric.value];
   const cell=make("td",fmt(value));
   if(Number.isFinite(value)){
    const lightness=value<.66 ? 97-50*value : 48-45*(value-.66);
    cell.style.backgroundColor="hsl(160 38% "+lightness+"%)";
    if(value>=.66)cell.style.color="white";
    cell.title=record.true_episodes+" true-load trials";
    cell.setAttribute("aria-label",fmt(value)+" of "+record.true_episodes+" trials");
   }
   row.append(cell);
  }
 }
 const n=grid[spans[0]][leads[0]][arm.value].true_episodes;
 document.getElementById("readout").textContent=metrics[metric.value][1]+" "+n+" trials per cell.";
}
controls.forEach(select=>select.addEventListener("change",render));
const large=data["512"], a=large.warning_grid;
const summary=[
 ["Native at distance 8",fmt(a["8"]["12"].isolated_native.packets_encountered_before_load),"Encountered, 12 ticks of lead"],
 ["Native at distance 32",fmt(a["32"]["48"].isolated_native.packets_encountered_before_load),"Encountered, 48 ticks of lead"],
 ["Extended lifetime at 32",fmt(a["32"]["48"].isolated_long_lived.packets_encountered_before_load),"Encountered, same speed and loss"]
];
for(const [label,value,note] of summary){
 const item=document.createElement("div");item.className="card";
 const big=document.createElement("strong");big.textContent=value;
 const text=document.createElement("span");text.textContent=label+" · "+note;
 item.append(big,text);document.getElementById("cards").append(item);
}
const topo=large.seeds[0].topology;
document.getElementById("topology-description").textContent=
 "Seed "+large.example_topology.seed+" grew to "+topo.links.toLocaleString()+" wires, with "+topo.interregion_links+
 " between regions. The isolated controls remove those cross-region wires.";
const seeds=document.createElement("table");seeds.className="seeds";
const head=seeds.createTHead().insertRow();
for(const label of ["Seed","Wires","Cross-region","Near, wired","Near, packet option","Wide, wired","Wide, packet option"]){
 const th=document.createElement("th");th.textContent=label;head.append(th);
}
for(const s of large.seeds){
 const row=seeds.createTBody().insertRow();
 for(const value of [s.seed,s.topology.links,s.topology.interregion_links,
  fmt(s.diagnosis.near.wired.recovered_by_deadline),fmt(s.diagnosis.near.packet_option.recovered_by_deadline),
  fmt(s.diagnosis.wide.wired.recovered_by_deadline),fmt(s.diagnosis.wide.packet_option.recovered_by_deadline)]){
  row.insertCell().textContent=value;
 }
}
document.getElementById("seed-table").append(seeds);
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.results.read_text(encoding="utf-8"))
    large = result["studies"]["512"]
    html_data = {
        "arms": ARM_LABELS,
        "studies": {
            size: {key: study[key] for key in ("warning_grid", "example_topology", "seeds") if size == "512" or key == "warning_grid"}
            for size, study in result["studies"].items()
        },
    }
    html_data["studies"]["512"]["example_topology"] = {"seed": large["example_topology"]["seed"]}
    html_data["studies"]["512"]["seeds"] = [
        {key: row[key] for key in ("seed", "topology", "diagnosis")} for row in large["seeds"]
    ]
    output = HTML.replace("@@TOPOLOGY@@", topology_plot(large)).replace("@@DIAGNOSIS@@", diagnosis_plot(large))
    output = output.replace("@@DATA@@", json.dumps(html_data, separators=(",", ":")).replace("<", "\\u003c"))
    output = output.replace("Four independently acquired", f"{result['config']['seeds']} independently acquired")
    args.output.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
