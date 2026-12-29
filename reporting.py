"""Generate results, charts and an offline validation-threshold explorer."""
from pathlib import Path
import html
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from network_prediction import TARGET, compare_policies, score_warnings, split_summary

BLUE = "#2879ad"
GREEN = "#248462"
ORANGE = "#c46b28"
RED = "#b65053"
INK = "#203449"
GRID = "#dde4ed"


def create_charts(test, scores, cutoff, metrics, out):
    """Use actual held-out predictions. A scatter avoids joining missing seconds."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": GRID})
    methods = ["No alerts", "Signal\nrule", "Logistic\nmodel", "Joint\nrule", "Stricter\nmodel"]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for col, offset, color, label in [("hits", -.18, GREEN, "Correct warnings"),
                                       ("missed", .18, RED, "Missed positives")]:
        bars = axes[0].bar(x+offset, metrics[col], .34, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.0f", padding=3)
    axes[0].set_title("Did the warning catch the change?", loc="left", fontweight="bold")
    axes[0].set_xticks(x, methods)
    axes[0].set_ylim(0, metrics[["hits","missed"]].max().max()*1.3+1)
    axes[0].set_ylabel("Prediction points")
    axes[0].legend(frameon=False, loc="upper right")
    bars = axes[1].bar(x, metrics["false_alarms"], .58, color=["#8799ad", ORANGE, BLUE, "#8463a4", GREEN])
    axes[1].bar_label(bars, fmt="%.0f", padding=4)
    axes[1].set_xticks(x, methods)
    axes[1].set_ylim(0, metrics["false_alarms"].max()*1.25+1)
    axes[1].set_title("How often did it warn unnecessarily?", loc="left", fontweight="bold")
    axes[1].set_ylabel("False warnings")
    for ax in axes:
        ax.grid(axis="y", color=GRID, alpha=.7)
        ax.set_axisbelow(True)
    fig.savefig(out/"comparison.png", dpi=180, facecolor="white")
    plt.close(fig)

    replay = test.copy()
    replay["risk"] = scores
    replay["warning"] = replay["risk"] > cutoff
    groups = list(replay.groupby(level="drive", sort=True))
    # Pick the earliest later drive that shows both correct and false warnings.
    drive, one = next(((name, group) for name, group in groups
                      if (group.warning & group[TARGET].eq(1)).any()
                      and (group.warning & group[TARGET].eq(0)).any()), groups[0])
    time = one.index.get_level_values("time")
    seconds = (time-time.min()).total_seconds()
    positive = one[TARGET].eq(1).to_numpy()
    warned = one.warning.to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    for mask, color, label, size in [
        (~warned & ~positive, "#8799ad", "Correctly quiet", 8),
        (warned & ~positive, ORANGE, "False warning", 15),
        (warned & positive, GREEN, "Correct warning", 24),
        (~warned & positive, RED, "Missed change", 24),
    ]:
        ax.scatter(seconds[mask], one.risk.to_numpy()[mask], color=color, label=label, s=size, alpha=.83)
    ax.axhline(cutoff, color=INK, linestyle="--", linewidth=1.2, label=f"Fixed cutoff {cutoff:.3f}")
    ax.set_ylim(-.03, 1.03)
    ax.set_xlabel("Seconds since first eligible measurement")
    ax.set_ylabel("Model risk score")
    ax.set_title(f"Recorded drive replay • {drive[2:12].replace('.', '-')}", loc="left", fontweight="bold")
    ax.grid(color=GRID, alpha=.65)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    fig.savefig(out/"drive_replay.png", dpi=180, facecolor="white")
    plt.close(fig)
    # Summaries only. No raw trajectory coordinates or individual GPS records.
    return str(drive), score_warnings(one[TARGET], one.warning)


def render_dashboard(out, summary, table, validation, cutoff, budget, ap, drive, policy):
    """The interactive slider changes only retrospective validation metrics."""
    row = table.loc["Stricter model"]
    comparison = table[["hits", "false_alarms", "missed", "precision_pct", "recall_pct"]].copy()
    for col in ["hits","false_alarms","missed"]:
        comparison[col] = comparison[col].astype(int)
    # Ensure no NaN JavaScript literals are written.
    thresholds = json.loads(validation.to_json(orient="records"))
    best_index = next(i for i, t in enumerate(thresholds) if abs(t["cutoff"]-policy["strict"])<1e-8)
    ui_data = json.dumps(thresholds, allow_nan=False)
    summary_html = summary.to_html(classes="data", border=0)
    results_html = comparison.rename(columns={"hits":"Correct warnings","false_alarms":"False warnings",
                                                "missed":"Missed changes","precision_pct":"Precision (%)",
                                                "recall_pct":"Recall (%)"}).to_html(classes="data", border=0, float_format=lambda x:f"{x:.1f}", na_rep="n/a")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>5G network prediction | Results</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f2f5f8;color:#203449;font:15px/1.55 system-ui,sans-serif}} main{{max-width:1120px;margin:auto;padding:36px 22px 60px}} header{{border-bottom:1px solid #d5dee7;padding-bottom:24px;margin-bottom:24px}} h1{{font-size:clamp(29px,4vw,42px);line-height:1.13;letter-spacing:-.035em;margin:10px 0}} h2{{font-size:21px;margin:0 0 12px}} p{{margin:7px 0 15px}} .eyebrow{{font-size:12px;letter-spacing:.11em;text-transform:uppercase;font-weight:700;color:#276b89}} .muted{{color:#526579}} .cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0}} .kpi,.panel{{background:white;border:1px solid #d9e2ea;border-radius:12px;padding:20px}} .kpi strong{{display:block;font-size:30px;font-weight:650;font-variant-numeric:tabular-nums}} .panel{{margin:14px 0}} .scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}} th,td{{padding:11px 9px;border-bottom:1px solid #e1e7ee;text-align:right;white-space:nowrap}} th:first-child{{text-align:left}} thead{{font-size:12px;color:#526579}} img{{width:100%;height:auto;display:block;margin:10px auto}} label{{display:block;font-weight:650}} input{{width:100%;accent-color:#2879ad;margin:12px 0}} button{{border:1px solid #b2c2d1;background:white;color:#203449;border-radius:8px;padding:8px 12px;cursor:pointer;font:inherit}} button:focus-visible,input:focus-visible{{outline:3px solid #2879ad;outline-offset:3px}} .status{{padding:10px 13px;border-radius:8px;background:#eef5fa}} .status.over{{background:#fff0df}} footer{{color:#526579;font-size:13px}} @media(max-width:650px){{.cards{{grid-template-columns:1fr}} main{{padding:20px 14px}}.panel{{padding:15px}}}}
</style></head>
<body><main><header><div class="eyebrow">Offline experiment · Recorded network measurements</div>
<h1>5G network mode prediction</h1><p class="muted">Estimate whether a device currently reporting 5G will report another mode five seconds later.</p>
<p>Stricter model cutoff <b>{policy["strict"]:.3f}</b> • Test points <b>{int(summary.loc["Test","points"]):,}</b> • Average precision <b>{ap:.3f}</b></p></header>
<div class="cards">
<div class="kpi"><span class="muted">Correct alerts · test</span><strong>{int(row.hits)}</strong></div>
<div class="kpi"><span class="muted">False alerts · test</span><strong>{int(row.false_alarms)}</strong></div>
<div class="kpi"><span class="muted">Recall · test</span><strong>{row.recall_pct:.1f}%</strong></div></div>
<section class="panel"><h2>Five policies on the later drives</h2><p class="muted">The cards show the stricter model. The original model uses {cutoff:.3f}. The joint rule requires RSRP ≤ {policy["power"]} dBm and RSRQ ≤ {policy["quality"]} dB. All five policies use the same test timestamps.</p>
<p>The stricter cutoff removes {int(table.at["Logistic model","false_alarms"]-row.false_alarms)} false alerts and loses {int(table.at["Logistic model","hits"]-row.hits)} correct alerts relative to the original model. This follow-up uses previously reviewed recordings. A new dataset is needed to confirm the result.</p>
<div class="scroll">{results_html}</div><img src="comparison.png" alt="Correct warnings, missed changes and false alarms for all five policies"></section>
<section class="panel"><h2>Validation threshold explorer</h2><p>Move the cutoff to see the trade-off on validation drives only. Higher cutoffs send fewer warnings. The original validation false-alert budget is {budget}.</p>
<label for="cutoff">Risk cutoff <output id="cutoffLabel">{policy["strict"]:.3f}</output></label>
<input id="cutoff" aria-label="Validation risk cutoff" type="range" min="0" max="{len(thresholds)-1}" value="{best_index}" step="1">
<div class="cards"><div class="kpi"><span class="muted">Correct alerts</span><strong id="hits"></strong></div>
<div class="kpi"><span class="muted">False alerts</span><strong id="false"></strong></div>
<div class="kpi"><span class="muted">Precision / recall</span><strong id="pr" style="font-size:23px"></strong></div></div>
<p class="status" id="budgetStatus" aria-live="polite"></p><button id="reset">Restore selected cutoff</button></section>
<section class="panel"><h2>Stricter model on one test drive</h2><p class="muted">Earliest test drive with both correct and false warnings, if available. The score is a relative warning score; it is not a calibrated probability or live radio measurement.</p>
<img src="drive_replay.png" alt="Risk score over a test drive with correct warnings, false alarms, missed positives and fixed cutoff"><p>Recording: {html.escape(drive)}</p></section>
<section class="panel"><h2>Data split</h2><div class="scroll">{summary_html}</div>
<p class="muted">Each point is a 5G observation with a known mode five seconds later. Nearby points may describe one transition. The archive is from 2019–2020; new recordings are needed for a fully blind evaluation.</p></section>
<footer>Source: University College Cork, <a href="https://github.com/uccmisl/5Gdataset">5G measurement dataset</a>. Data from an Irish operator, independent of Ericsson. This is a retrospective case study, not a deployed monitoring or handover system.</footer></main>
<script>
const data={ui_data}; const base={best_index}; const budget={budget};
const el=id=>document.getElementById(id);
const fmt=x=>x===null?'n/a':x.toFixed(1)+'%';
function update(){{
 const r=data[Number(el('cutoff').value)];
 el('cutoffLabel').textContent=r.cutoff.toFixed(3);
 el('hits').textContent=r.hits;
 el('false').textContent=r.false_alarms;
 el('pr').textContent=fmt(r.precision_pct)+' / '+fmt(r.recall_pct);
 const box=el('budgetStatus'), over=r.false_alarms>budget;
 box.textContent=over?'Above the validation false-alert budget.':'Within the validation false-alert budget.';
 box.classList.toggle('over',over);
}}
el('cutoff').addEventListener('input',update);
el('reset').addEventListener('click',()=>{{el('cutoff').value=base;update();}});
update();
</script></body></html>"""
    (out/"dashboard.html").write_text(page, encoding="utf-8")


def save_report(training, val, test, scores, policy, validation_table, grid, validation_scores, folder="results"):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    cutoff, budget = policy["cutoff"], policy["budget"]
    table, flags = compare_policies(test, scores, policy)
    val_metrics, _ = compare_policies(val, validation_scores, policy)
    val_metrics.to_csv(out/"validation_metrics.csv", float_format="%.8f")
    grid.to_csv(out/"joint_grid.csv", index=False, float_format="%.8f")
    summary = split_summary(training, val, test)
    ap = float(average_precision_score(test[TARGET], scores))
    drive, drive_stats = create_charts(test, scores, policy["strict"], table, out)
    summary.to_csv(out/"split.csv")
    table.to_csv(out/"test_metrics.csv", float_format="%.8f")
    validation_table.to_csv(out/"validation_thresholds.csv", index=False, float_format="%.8f")
    per_drive = []
    for name in test.index.get_level_values("drive").unique():
        mask = test.index.get_level_values("drive") == name
        for method, warned in flags.items():
            per_drive.append({"drive": name, "method": method,
                              **score_warnings(test.loc[mask, TARGET], warned[mask])})
    pd.DataFrame(per_drive).to_csv(out/"per_drive.csv", index=False, float_format="%.8f")
    (out/"run_summary.json").write_text(json.dumps({"policy": policy, "validation_budget": budget,
        "test_average_precision": ap, "replay_drive": drive,
        "replay_counts": {k:int(drive_stats[k]) for k in ("hits","false_alarms","missed","true_negatives")}},
        indent=2)+"\n")
    render_dashboard(out, summary, table, validation_table, cutoff, budget, ap, drive, policy)
    return table, ap
