"""Builds every paper figure and table from the saved runs (nothing is typed in by hand)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS, FIG = HERE / "runs", HERE.parent / "paper" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
KINDS = ["single", "pair", "triple"]


def validation():
    rows = json.loads((RUNS / "validation.json").read_text())
    core = [r for r in rows if r["kind"] != "related"]
    methods = [("ES(1+1) 1/5, straight", "es_t0.1_r0.5"), ("ES(1+1) 1/5, bent", "esb_t0.1_r0.5"),
               ("Gradient, straight", "grad_t0.1_r0.5"), ("Gradient, bent", "gradb_t0.1_r0.5"),
               ("Label count", "label"), ("Top-100 clusters", "cluster")]
    lines = ["| Method | single | pair | triple | overall |", "|---|---|---|---|---|"]
    for name, key in methods:
        accs = [np.mean([r[key] == r["truth"] for r in core if r["kind"] == k]) for k in KINDS]
        lines.append(f"| {name} | " + " | ".join(f"{a:.0%}" for a in accs) + f" | {np.mean([r[key] == r['truth'] for r in core]):.0%} |")
    rel = [r for r in rows if r["kind"] == "related"]
    lines.append(f"\nLook-alike pairs counted as one job: ES straight {np.mean([r['es_t0.1_r0.5'] == 1 for r in rel]):.0%}, "
                 f"label count {np.mean([r['label'] == 1 for r in rel]):.0%} (n={len(rel)}).")
    recall = np.mean([len(set(r["es_job_digits"]) & set(r["digits"])) / r["truth"] for r in core])
    lines.append(f"Planted-digit recall among ES major jobs: {recall:.0%}.")
    # threshold sensitivity
    lines += ["", "| tau \\ rho | 0.3 | 0.5 | 0.7 |", "|---|---|---|---|"]
    for tau in (0.05, 0.1, 0.2):
        lines.append(f"| {tau} | " + " | ".join(f"{np.mean([r[f'es_t{tau}_r{rho}'] == r['truth'] for r in core]):.0%}" for rho in (0.3, 0.5, 0.7)) + " |")
    (FIG / "validation.md").write_text("\n".join(lines))
    # confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    for ax, (name, key) in zip(axes, [methods[0], methods[1], methods[4]]):
        M = np.zeros((3, 5))
        for r in core:
            M[r["truth"] - 1, min(r[key], 4)] += 1
        ax.imshow(M, cmap="Purples")
        for i in range(3):
            for j in range(5):
                if M[i, j]:
                    ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8)
        ax.set(title=name, xlabel="counted jobs", ylabel="planted jobs", xticks=range(5), yticks=range(3),
               yticklabels=[1, 2, 3], xticklabels=[0, 1, 2, 3, "4+"])
    fig.tight_layout(); fig.savefig(FIG / "validation_confusion.pdf"); plt.close(fig)


def width_sweep():
    path = RUNS / "study" / "width.json"
    if not path.exists():
        return
    rows = [r for r in json.loads(path.read_text()) if r["fires_on_data"]]
    widths = sorted({r["width"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for key, ax, title in (("jobs", axes[0], "Straight-line valleys"), ("jobs_bent", axes[1], "Bent paths allowed")):
        bottom = np.zeros(len(widths))
        for j, color in zip((1, 2, 3), ("#c8336e", "#3d4fb3", "#2f7d55")):
            frac = np.array([np.mean([(min(r[key], 3) == j) for r in rows if r["width"] == w]) for w in widths])
            ax.bar([str(w) for w in widths], frac, bottom=bottom, color=color, label=f"{j}{'+' if j == 3 else ''} job{'s' if j > 1 else ''}")
            bottom += frac
        ax.set(title=title, xlabel="hidden width (both layers)", ylabel="fraction of live layer-1 neurons", ylim=(0, 1))
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "width_sweep.pdf"); plt.close(fig)
    lines = ["| width | live neurons | 1 job | 2 jobs | 3+ jobs | mean jobs | mean jobs (bent) | mean label count | test acc |", "|---|---|---|---|---|---|---|---|---|"]
    for w in widths:
        rs = [r for r in rows if r["width"] == w]
        accs = sorted({(r["network"], r["test_acc"]) for r in rs})
        lines.append(f"| {w} | {len(rs)} | {np.mean([r['jobs'] == 1 for r in rs]):.0%} | {np.mean([r['jobs'] == 2 for r in rs]):.0%} | "
                     f"{np.mean([r['jobs'] >= 3 for r in rs]):.0%} | {np.mean([r['jobs'] for r in rs]):.2f} | "
                     f"{np.mean([r['jobs_bent'] for r in rs]):.2f} | {np.mean([r['label'] for r in rs]):.2f} | {np.mean([a for _, a in accs]):.3f} |")
    allr = rows
    lines.append(f"\nAll widths: label count exceeds probe count for {np.mean([r['label'] > r['jobs'] for r in allr]):.0%} of neurons, "
                 f"equals it for {np.mean([r['label'] == r['jobs'] for r in allr]):.0%}, is below it for {np.mean([r['label'] < r['jobs'] for r in allr]):.0%}.")
    (FIG / "width_sweep.md").write_text("\n".join(lines))


def hpo():
    path = RUNS / "hpo" / "results.json"
    if not path.exists():
        return
    import pandas as pd
    df = pd.DataFrame(json.loads(path.read_text()))
    s = df.groupby("method", sort=False).agg(test_acc=("test_acc", "mean"), sd=("test_acc", "std"), params=("params", "mean"),
                                             fitness=("fitness", "mean"), infer_us=("infer_us", "mean"), evals=("evals", "mean"),
                                             wall_min=("wall_s", lambda x: x.mean() / 60))
    (FIG / "hpo_table.md").write_text(s.round(4).to_markdown())
    hp = RUNS / "study" / "hpo.json"
    if hp.exists():
        rows = [r for r in json.loads(hp.read_text()) if r["fires_on_data"]]
        lines = ["| network | live neurons | mean jobs | mean jobs (bent) | multi-job share | mean label count |", "|---|---|---|---|---|---|"]
        for net in sorted({r["network"] for r in rows}):
            rs = [r for r in rows if r["network"] == net]
            lines.append(f"| {net} | {len(rs)} | {np.mean([r['jobs'] for r in rs]):.2f} | {np.mean([r['jobs_bent'] for r in rs]):.2f} | "
                         f"{np.mean([r['jobs'] > 1 for r in rs]):.0%} | {np.mean([r['label'] for r in rs]):.2f} |")
        (FIG / "hpo_probe.md").write_text("\n".join(lines))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    validation(); width_sweep(); hpo()
    for f in sorted(FIG.glob("*.md")):
        print(f"===== {f.name}\n{f.read_text()}\n")


# ---------------------------------------------------------------- LaTeX tables for paper/main.tex
def pct(x):
    return f"{100 * x:.0f}\\%"


def tex_tables():
    rows = json.loads((RUNS / "validation.json").read_text())
    core = [r for r in rows if r["kind"] != "related"]
    methods = [("ES(1+1) 1/5, straight path", "es_t0.1_r0.5"), ("ES(1+1) 1/5, bent path", "esb_t0.1_r0.5"),
               ("Gradient ascent, straight path", "grad_t0.1_r0.5"), ("Gradient ascent, bent path", "gradb_t0.1_r0.5"),
               ("Label count", "label"), ("Top-100 $k$-means", "cluster")]
    body = [f"{name} & " + " & ".join(pct(np.mean([r[key] == r['truth'] for r in core if r['kind'] == k])) for k in KINDS)
            + f" & {pct(np.mean([r[key] == r['truth'] for r in core]))} \\\\" for name, key in methods]
    (FIG / "tab_validation.tex").write_text("\n".join(body))
    body = [f"{tau:.2f} & " + " & ".join(pct(np.mean([r[f'es_t{tau}_r{rho}'] == r['truth'] for r in core])) for rho in (0.3, 0.5, 0.7)) + " \\\\"
            for tau in (0.05, 0.1, 0.2)]
    (FIG / "tab_threshold.tex").write_text("\n".join(body))

    def width_rows(rows, keyf, label):
        out = []
        for key in sorted({keyf(r) for r in rows}, key=lambda k: tuple(-v for v in k)):
            rs = [r for r in rows if keyf(r) == key]
            out.append(f"{label(key)} & {len(rs)} & {pct(np.mean([r['jobs'] == 1 for r in rs]))} & {pct(np.mean([r['jobs'] > 1 for r in rs]))} & "
                       f"{np.mean([r['jobs'] for r in rs]):.2f} & {np.mean([r['jobs_bent'] for r in rs]):.2f} & "
                       f"{np.mean([r['label'] for r in rs]):.2f} & {100 * np.mean(sorted({r['test_acc'] for r in rs})):.1f} \\\\")
        return out
    w = [r for r in json.loads((RUNS / "study" / "width.json").read_text()) if r["fires_on_data"]]
    (FIG / "tab_width.tex").write_text("\n".join(width_rows(w, lambda r: (r["width"],), lambda k: f"{k[0]}--{k[0]}")))
    c = [r for r in json.loads((RUNS / "study" / "control.json").read_text()) if r["fires_on_data"]]
    (FIG / "tab_control_w0.tex").write_text("\n".join(width_rows([r for r in c if r["w1"] == 32], lambda r: (r["w0"], r["w1"]), lambda k: f"{k[0]}--{k[1]}")))
    (FIG / "tab_control_w1.tex").write_text("\n".join(width_rows([r for r in c if r["w0"] == 64 and r["w1"] != 32], lambda r: (r["w0"], r["w1"]), lambda k: f"{k[0]}--{k[1]}")))
    allw = w
    (FIG / "num_label_over.tex").write_text(pct(np.mean([r["label"] > r["jobs"] for r in allw])))

    import pandas as pd
    df = pd.DataFrame(json.loads((RUNS / "hpo" / "results.json").read_text()))
    s = df.groupby("method", sort=False).agg(acc=("test_acc", "mean"), sd=("test_acc", "std"), params=("params", "mean"),
                                             fit=("fitness", "mean"), infer=("infer_us", "mean"), evals=("evals", "mean"),
                                             wall=("wall_s", lambda x: x.mean() / 60))
    body = [f"{m.replace('KT ', 'KerasTuner ')} & {100 * r.acc:.2f} $\\pm$ {100 * (r.sd if r.sd == r.sd else 0):.2f} & {r.params:,.0f} & {r.fit:.4f} & "
            f"{r.infer:.2f} & {r.evals:.0f} & {r.wall:.1f} \\\\" for m, r in s.iterrows()]
    (FIG / "tab_hpo.tex").write_text("\n".join(body))
    hp = RUNS / "study" / "hpo.json"
    if hp.exists():
        rows = [r for r in json.loads(hp.read_text()) if r["fires_on_data"]]
        def method_of(net):
            return net.rsplit("_s", 1)[0]
        body = []
        order = ["Baseline_64_64", "KT_Random", "KT_Hyperband", "KT_Bayesian", "ES_1_1__1_5", "GA__binary"]
        for m in sorted(dict.fromkeys(method_of(r["network"]) for r in rows), key=lambda m: order.index(m) if m in order else 99):
            rs = [r for r in rows if method_of(r["network"]) == m]
            nice = {"Baseline_64_64": "Baseline 64-64", "KT_Random": "KerasTuner Random", "KT_Hyperband": "KerasTuner Hyperband",
                    "KT_Bayesian": "KerasTuner Bayesian", "ES_1_1__1_5": "ES(1+1) 1/5", "GA__binary": "GA (binary)"}.get(m, m)
            body.append(f"{nice} & {len(rs)} & {pct(np.mean([r['jobs'] > 1 for r in rs]))} & {np.mean([r['jobs'] for r in rs]):.2f} & "
                        f"{np.mean([r['jobs_bent'] for r in rs]):.2f} & {np.mean([r['label'] for r in rs]):.2f} \\\\")
        (FIG / "tab_hpo_probe.tex").write_text("\n".join(body))


if __name__ == "__main__":
    tex_tables()
    print("tex tables:", sorted(p.name for p in FIG.glob("*.tex")))
