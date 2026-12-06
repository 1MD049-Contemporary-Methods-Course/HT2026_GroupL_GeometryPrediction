"""Figures for E2 (scaling with views) and E3 (DVLT loop count). Env geo.

  python plot_results.py e2 --exp <runs/e2> --out <png>
  python plot_results.py e3 --runs <task3/runs> --out <png>
Static PNGs for the slides: one measure per panel (no dual axes), fixed colour per model, direct labels at
line ends plus distinct markers, so identity never depends on colour alone.
"""

import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

# Fixed categorical order (validated: CVD dE >= 11.8 between neighbours); markers as second encoding.
STYLE = {
    "pi3": ("π3 (global attention)", "#257de0", "o"),
    "dvlt": ("DVLT (looped)", "#f47230", "s"),
    "zipmap": ("ZipMap (test-time training)", "#00b894", "^"),
    "lingbot": ("LingBot-Map (streaming)", "#f2a600", "D"),
}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def e2(args):
    rows = [r for r in read_rows(f"{args.exp}/metrics_per_seq.csv") if r["dataset"] == "e2"]
    oom = {}
    for m in STYLE:
        for tf in glob.glob(f"{args.exp}/{m}/timing_*.json"):
            for c in json.load(open(tf))["clips"]:
                if c["status"] == "oom":
                    oom[m] = min(oom.get(m, 10**9), c["n"])
    panels = [("infer_s", "Runtime", "seconds (log)", True),
              ("peak_mem_gb", "Peak GPU memory", "GB (log)", True),
              ("auc30", "Pose accuracy", "AUC@30° (higher is better)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (key, title, ylabel, logy) in zip(axes, panels):
        style_axes(ax, title, ylabel)
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
            ticks = [0.1, 1, 10, 100] if key == "infer_s" else [2, 5, 10, 20, 50]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        for m, (label, color, marker) in STYLE.items():
            pts = sorted((int(r["n"]), float(r[key])) for r in rows if r["model"] == m and r.get(key))
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            tail = f" OOM at {oom[m]}" if m in oom else ""
            ax.annotate(label.split(" (")[0] + tail, (xs[-1], ys[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ns = sorted({int(r["n"]) for r in rows})
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("number of input views", color=INK2, fontsize=9)
        ax.set_xlim(ns[0] / 1.3, ns[-1] * 2.2)
    handles = [plt.Line2D([], [], color=c, marker=mk, linewidth=2, markersize=7, markeredgecolor="white",
                          label=l) for l, c, mk in STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(args.title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(args.out, dpi=200)
    print("wrote", args.out)


def e3(args):
    data = {}  # (dataset) -> list of (K, metrics)
    for d in sorted(glob.glob(f"{args.runs}/e3_k*")):
        k = int(os.path.basename(d)[4:])
        f = f"{d}/metrics_summary.csv"
        if not os.path.exists(f):
            continue
        for r in read_rows(f):
            data.setdefault(r["dataset"], []).append((k, r))
    panels = [("auc3", "Pose accuracy", "AUC@3° (higher is better)"),
              ("pts_inlier3", "Point-map accuracy", "inlier ratio @3% (higher is better)"),
              ("infer_s", "Runtime", "seconds per sequence (T4)")]
    ds_style = {"eth3d": ("ETH3D", "#257de0", "o"), "7scenes": ("7-Scenes", "#f47230", "s")}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (key, title, ylabel) in zip(axes, panels):
        style_axes(ax, title, ylabel)
        ax.axvspan(8, 16, color="#f3f3f3", zorder=0)
        ax.text(12, 0.03, "trained range", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8, color=INK2)
        for ds, (label, color, marker) in ds_style.items():
            pts = sorted((k, float(r[key])) for k, r in data.get(ds, []))
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
        ax.set_xlabel("loop steps K", color=INK2, fontsize=9)
        ax.set_xticks(sorted({k for v in data.values() for k, _ in v}))
        ax.set_xlim(1, max(19, max(k for v in data.values() for k, _ in v) * 1.12))
    handles = [plt.Line2D([], [], color=c, marker=mk, linewidth=2, markersize=7, markeredgecolor="white",
                          label=l) for l, c, mk in ds_style.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(args.title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(args.out, dpi=200)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["e2", "e3"])
    ap.add_argument("--exp", default="")
    ap.add_argument("--runs", default="/proj/uppmax2026-1-299/jimcai/task3/runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    if not args.title:
        args.title = ("Scaling with the number of views (7-Scenes office/seq-09, H100)" if args.what == "e2"
                      else "DVLT: accuracy and runtime vs loop steps K (same weights, set at inference)")
    e2(args) if args.what == "e2" else e3(args)


if __name__ == "__main__":
    main()
