"""Publication figures from benchmark outputs.

``make_all()`` renders every figure that has data into ``results/figures/``,
plus ``tables.tex`` and the machine-readable ``summary.json``.  Figures whose
inputs are missing or empty are skipped with a printed note, so the command
also runs before any benchmark exists.
"""

from __future__ import annotations

import json
import math
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import runner
from .summary import _wilson, controller_history, results_summary, summarize_experiment

RESULTS_DIR = runner.RESULTS_DIR

try:  # plotting is optional; tables and summary.json still work without it
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

# ------------------------------------------------------------------ style ----

# Okabe-Ito colour-blind-safe palette, extended with neutrals (10 policies
# share one axis in the benchmark figures).
PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
    "#56B4E9", "#004949", "#F0E442", "#666666", "#999999",
]
POLICY_COLORS = {
    "random": "#999999",
    "brute": "#666666",
    "sa_full": "#56B4E9",
    "ga_full": "#CC79A7",
    "hc": "#E69F00",
    "sa": "#0072B2",
    "ga": "#009E73",
    "hybrid": "#D55E00",
    "rules": "#F0E442",
    "learned": "#000000",
    "field": "#4B0082",  # v2 whole-field solver
}
ACTION_ORDER = ["SCREEN", "PROBE", "HC", "SA", "GA", "RING", "POLISH", "FIELD"]


def _apply_style() -> None:
    if plt is None:
        return
    plt.rcParams.update({
        "figure.constrained_layout.use": True,
        "savefig.dpi": 200,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
    })


def _policy_color(policy: str, index: int = 0) -> str:
    if policy in POLICY_COLORS:
        return POLICY_COLORS[policy]
    return PALETTE[index % len(PALETTE)]


def _policy_order(policies) -> list[str]:
    """Canonical policy order: benchmark order first, extras alphabetical."""
    rank = {p: i for i, p in enumerate(runner.ALL_POLICIES)}
    return sorted(set(policies), key=lambda p: (rank.get(p, len(rank)), p))


# ---------------------------------------------------------------- helpers ----

class _Report:
    """Collects what was rendered vs. skipped, for the caller."""

    def __init__(self) -> None:
        self.rendered: list[str] = []
        self.skipped: list[str] = []

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append(name)
        print(f"[figures] {name}: skipped ({reason})")

    def done(self, name: str) -> None:
        self.rendered.append(name)
        print(f"[figures] {name}: written")


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _fig_dir() -> Path:
    d = Path(RESULTS_DIR) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(report: _Report, fig, name: str) -> None:
    fig.savefig(_fig_dir() / name, dpi=200)
    plt.close(fig)
    report.done(name)


def _binned_mean(x, y, bins: int = 10):
    """Mean (x, y) per quantile bin of x, or None when too sparse."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < bins * 2:
        return None
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    idx = np.digitize(x, edges) - 1
    mx = [x[idx == i].mean() for i in range(bins) if np.sum(idx == i) > 0]
    my = [y[idx == i].mean() for i in range(bins) if np.sum(idx == i) > 0]
    return (np.array(mx), np.array(my)) if len(mx) >= 2 else None


@contextmanager
def _results_dir_ctx(results_dir):
    """Point runner/summary/figures at an alternate results tree (tests)."""
    global RESULTS_DIR
    if results_dir is None:
        yield
        return
    import crypta.bench.summary as summary_mod

    old = (RESULTS_DIR, runner.RESULTS_DIR,
           summary_mod.RESULTS_DIR, summary_mod.MODELS_DIR)
    new = Path(results_dir)
    RESULTS_DIR = new
    runner.RESULTS_DIR = new
    summary_mod.RESULTS_DIR = new
    summary_mod.MODELS_DIR = new.parent / "models"
    try:
        yield
    finally:
        RESULTS_DIR, runner.RESULTS_DIR, summary_mod.RESULTS_DIR, summary_mod.MODELS_DIR = old


# ---------------------------------------------------------------- figures ----

def success_by_length(report, tier):
    """Success rate vs message length, Wilson CIs, one panel per plug count."""
    name = f"success_by_length_{tier}.png"
    cells = summarize_experiment(tier)["cells"]
    if not cells:
        return report.skip(name, f"no {tier} records")
    plugs_vals = sorted({c["plugs"] for c in cells})
    policies = _policy_order(c["policy"] for c in cells)
    fig, axes = plt.subplots(1, len(plugs_vals),
                             figsize=(3.4 * len(plugs_vals), 3.2),
                             squeeze=False, sharey=True)
    for ax, plugs in zip(axes[0], plugs_vals):
        for i, policy in enumerate(policies):
            pts = sorted((c for c in cells
                          if c["policy"] == policy and c["plugs"] == plugs),
                         key=lambda c: c["length"])
            if not pts:
                continue
            x = [c["length"] for c in pts]
            y = np.array([c["success"] for c in pts])
            lo = np.array([c["ci_low"] for c in pts])
            hi = np.array([c["ci_high"] for c in pts])
            ax.errorbar(x, y,
                        yerr=np.vstack([np.clip(y - lo, 0, None),
                                        np.clip(hi - y, 0, None)]),
                        marker="o", ms=3, capsize=2, lw=1.2,
                        label=policy, color=_policy_color(policy, i))
        ax.set_title(f"{plugs} plugs")
        ax.set_xlabel("message length")
        ax.set_xticks(sorted({c["length"] for c in cells if c["plugs"] == plugs}))
        ax.set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("success rate")
    axes[0, 0].legend(loc="best")
    _save(report, fig, name)


def ecdf(report, tier):
    """Fraction of instances solved vs evaluations (log x), per policy."""
    name = f"ecdf_{tier}.png"
    s = summarize_experiment(tier)
    ecdf_data = s["ecdf"]
    if not ecdf_data:
        return report.skip(name, f"no {tier} records")
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for i, policy in enumerate(_policy_order(ecdf_data)):
        pts = ecdf_data[policy]
        if pts:
            ax.step([p[0] for p in pts], [p[1] for p in pts], where="post",
                    label=policy, color=_policy_color(policy, i))
    budget = s.get("budget")
    if budget:
        ax.axvline(budget, color="0.4", ls="--", lw=0.8)
        ax.text(budget, 1.01, "budget", ha="right", va="bottom",
                fontsize=7, color="0.35")
    ax.set_xscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("fraction solved")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    _save(report, fig, name)


def evals_box(report, tier="tier2"):
    """solved_at distributions per policy (log y), one panel per length."""
    name = f"evals_box_{tier}.png"
    solved = [r for r in runner.load_results(tier)
              if r.get("solved") and r.get("solved_at") is not None]
    if not solved:
        return report.skip(name, f"no solved {tier} runs")
    lengths = sorted({r["length"] for r in solved})
    policies = _policy_order(r["policy"] for r in solved)
    fig, axes = plt.subplots(1, len(lengths), figsize=(3.3 * len(lengths), 3.4),
                             squeeze=False, sharey=True)
    for ax, length in zip(axes[0], lengths):
        data, labels, colors, medians = [], [], [], []
        for i, policy in enumerate(policies):
            vals = [r["solved_at"] for r in solved
                    if r["policy"] == policy and r["length"] == length]
            if not vals:
                continue
            data.append(vals)
            labels.append(policy)
            colors.append(_policy_color(policy, i))
            medians.append(float(np.median(vals)))
        if data:
            boxes = ax.boxplot(data, tick_labels=labels,
                               flierprops={"markersize": 2, "alpha": 0.5},
                               medianprops={"color": "k", "linewidth": 1.0},
                               patch_artist=True)
            for patch, color in zip(boxes["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
                patch.set_edgecolor("0.3")
            for j, med in enumerate(medians, 1):
                ax.text(j, med, f"{med:,.0f}", ha="center", va="bottom",
                        fontsize=6, color="0.2")
        ax.set_title(f"length {length}")
        ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=45)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
    axes[0, 0].set_ylabel("evaluations to solve")
    _save(report, fig, name)


def anytime(report, tier="tier2", length=400):
    """Mean oracle accuracy vs evaluations at one length, per policy."""
    name = f"anytime_{tier}.png"
    records = [r for r in runner.load_results(tier)
               if r["length"] == length and r.get("trajectory")]
    maxes = [r["trajectory"][-1][0] for r in records if r["trajectory"]]
    if not maxes or max(maxes) <= 0:
        return report.skip(name, f"no {tier} trajectories at length {length}")
    grid = np.geomspace(1, max(maxes), 80)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for i, policy in enumerate(_policy_order(r["policy"] for r in records)):
        curves = []
        for r in records:
            if r["policy"] != policy:
                continue
            traj = r["trajectory"]
            xs = np.array([t[0] for t in traj], dtype=float)
            ys = np.array([np.nan if t[3] is None else t[3] for t in traj],
                          dtype=float)
            if len(xs) < 2 or not np.all(np.diff(xs) > 0):
                continue
            curves.append(np.interp(grid, xs, ys, left=np.nan, right=np.nan))
        if not curves:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(np.vstack(curves), axis=0)
        ax.plot(grid, mean, label=policy, color=_policy_color(policy, i))
    ax.set_xscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("mean oracle accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"anytime performance, length {length}")
    ax.legend(loc="lower right")
    _save(report, fig, name)


def actions_mix(report, tier="tier2"):
    """100% normalised stacked bar of the mean action mix per policy."""
    name = f"actions_{tier}.png"
    records = runner.load_results(tier)
    if not records:
        return report.skip(name, f"no {tier} records")
    seen = {k for r in records for k in r.get("actions", {})}
    keys = ACTION_ORDER + sorted(seen - set(ACTION_ORDER))
    policies = _policy_order(r["policy"] for r in records)
    shares = np.zeros((len(keys), len(policies)))
    for j, policy in enumerate(policies):
        rows = [r for r in records if r["policy"] == policy]
        counts = np.array([np.mean([r.get("actions", {}).get(a, 0)
                                    for r in rows]) for a in keys])
        total = counts.sum()
        shares[:, j] = counts / total if total > 0 else 0.0
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    bottom = np.zeros(len(policies))
    for j, action in enumerate(keys):
        ax.bar(np.arange(len(policies)), 100 * shares[j],
               bottom=100 * bottom, color=PALETTE[j % len(PALETTE)],
               label=action, width=0.72, edgecolor="white", linewidth=0.4)
        bottom = bottom + shares[j]
    ax.set_xticks(np.arange(len(policies)))
    ax.set_xticklabels(policies, rotation=45, ha="right")
    ax.set_ylabel("share of actions (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncols=2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _save(report, fig, name)


def field_rounds(report, tiers=("tier2f", "tier1f")):
    """FIELD rounds completed before each effective solve stopped (histogram)."""
    name = "field_rounds.png"
    panels = []
    for tier in tiers:
        rs = [r for r in runner.load_results(tier)
              if r.get("solved") or (r.get("accuracy") or 0.0) >= 0.9]
        if rs:
            panels.append((tier, rs))
    if not panels:
        return report.skip(name, "no solved field runs")
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 2.8),
                             squeeze=False)
    for ax, (tier, rs) in zip(axes[0], panels):
        rounds = [int(r.get("actions", {}).get("FIELD", 0)) for r in rs]
        maxr = max(rounds)
        counts = [rounds.count(i) for i in range(1, maxr + 1)]
        ax.bar(range(1, maxr + 1), counts, color=POLICY_COLORS["field"],
               alpha=0.9, width=0.72, edgecolor="white", linewidth=0.4)
        if maxr <= 20:
            for i, c in enumerate(counts, 1):
                if c:
                    ax.text(i, c, str(c), ha="center", va="bottom", fontsize=7,
                            color="0.25")
        step = 1 if maxr <= 12 else (2 if maxr <= 24 else 5)
        ax.set_title(f"{tier} (solved runs)")
        ax.set_xlabel("FIELD rounds completed at stop")
        ax.set_xticks(range(1, maxr + 1, step))
    axes[0, 0].set_ylabel("runs")
    _save(report, fig, name)


def screening(report):
    """Raw IoC rank vs PROBE-reranked rank, log-log with y = x reference."""
    name = "screening.png"
    rows = _read_json(Path(RESULTS_DIR) / "screening.json")
    if not rows:
        return report.skip(name, "no screening.json")
    rows = [r for r in rows if r.get("raw_rank") is not None]
    if not rows:
        return report.skip(name, "screening.json has no raw ranks")
    top = 3000
    combos = sorted({(r["length"], r["plugs"]) for r in rows})
    combo_color = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(combos)}
    ranked_y = [r["probe_rank"] for r in rows
                if r.get("probe_rank") is not None]
    y_max = max([top * 3.0] + [v * 1.6 for v in ranked_y])
    x_all = [r["raw_rank"] for r in rows]
    lo = max(1, min(x_all + ranked_y))
    hi = max(x_all + ranked_y + [top])
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.axhspan(top, y_max, color="0.85", alpha=0.35, lw=0)
    ax.text(lo * 1.2, math.sqrt(top * y_max), "rank > 3000", fontsize=7,
            color="0.35", ha="left", va="center", style="italic")
    nulls = [r for r in rows if r.get("probe_rank") is None]
    if nulls:
        ax.scatter([r["raw_rank"] for r in nulls], [top] * len(nulls),
                   marker="v", s=16, facecolors="none", edgecolors="0.3",
                   linewidths=0.7, label="probe rank > 3000")
    for (length, plugs), color in combo_color.items():
        pts = [r for r in rows
               if (r["length"], r["plugs"]) == (length, plugs)
               and r.get("probe_rank") is not None]
        if pts:
            ax.scatter([r["raw_rank"] for r in pts],
                       [r["probe_rank"] for r in pts],
                       s=14, alpha=0.8, color=color, linewidths=0,
                       label=f"n={length}, p={plugs}")
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo * 0.8, hi * 1.3)
    ax.set_ylim(lo * 0.8, y_max)
    ax.set_xlabel("raw rank (IoC)")
    ax.set_ylabel("rank after PROBE reranking")
    notes = []
    ratios = [r["raw_rank"] / r["probe_rank"] for r in rows
              if r.get("probe_rank")]
    if ratios:
        notes.append(f"median improvement x{np.median(ratios):.2f}")
    if ranked_y:
        med_raw = int(np.median(x_all))
        med_probe = int(np.median(ranked_y))
        notes.append(f"median rank {med_raw:,} -> {med_probe:,}")
    ax.annotate("\n".join(notes), xy=(0.03, 0.04), xycoords="axes fraction",
                fontsize=7.5, va="bottom")
    ax.legend(loc="upper left", fontsize=7)
    _save(report, fig, name)


def scorer_calibration(report):
    """Predicted vs true accuracy: CNN scorer vs trigram englishness."""
    name = "scorer_calibration.png"
    d = _read_json(Path(RESULTS_DIR) / "scorer_eval.json")
    if not d or not d.get("samples"):
        return report.skip(name, "no scorer_eval.json")
    samples = np.asarray(d["samples"], dtype=float)
    true_acc = samples[:, 1]
    panels = [
        (samples[:, 0], d.get("spearman_cnn"), 0, "CNN scorer"),
        (samples[:, 2], d.get("spearman_englishness"), 1,
         "trigram englishness"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    for ax, (pred, rho, color_idx, label) in zip(axes, panels):
        ax.scatter(pred, true_acc, s=6, alpha=0.35, color=PALETTE[color_idx],
                   linewidths=0, label="samples")
        bm = _binned_mean(pred, true_acc)
        if bm is not None:
            ax.plot(bm[0], bm[1], "o-", color="0.15", markersize=3,
                    linewidth=1.2, label="binned mean")
        rho_s = f"{rho:.2f}" if rho is not None else "n/a"
        ax.set_title(f"{label} (Spearman rho = {rho_s})")
        ax.set_xlabel("predicted accuracy")
    axes[0].set_ylabel("true accuracy")
    axes[0].legend(loc="upper left")
    _save(report, fig, name)


def controller_training(report):
    """Solved episodes and Q loss per iteration (twin axes), from training."""
    name = "controller_training.png"
    history = controller_history()
    if not history:
        return report.skip(name, "no controller.pt training history")
    it = [h.get("iteration", i) for i, h in enumerate(history)]
    episodes = [h.get("episodes") for h in history]
    loss = [h.get("loss") for h in history]
    if any(v is None for v in episodes) or any(v is None for v in loss):
        return report.skip(name, "history missing episodes/loss")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    line_ep, = ax.plot(it, episodes, color=PALETTE[0], label="solved episodes")
    ax.set_xlabel("iteration")
    ax.set_ylabel("solved episodes", color=PALETTE[0])
    ax.tick_params(axis="y", labelcolor=PALETTE[0])
    ax2 = ax.twinx()
    line_loss, = ax2.plot(it, loss, color=PALETTE[1], linewidth=1.2,
                          label="Q loss")
    ax2.set_yscale("log")
    ax2.set_ylabel("Q loss", color=PALETTE[1])
    ax2.tick_params(axis="y", labelcolor=PALETTE[1])
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.legend([line_ep, line_loss], ["solved episodes", "Q loss"],
              loc="upper left")
    _save(report, fig, name)


# ----------------------------------------------------------------- tables ----

def _tier2_table(records):
    """Booktabs table: per-policy success and median evaluations (tier2)."""
    if not records:
        return None
    lines = [
        "% (a) tier2: per-policy success and median evaluations to solve",
        "\\begin{tabular}{lrrrr}", "\\toprule",
        "Policy & Runs & Solved & Success (95\\% CI) & Median evals \\\\",
        "\\midrule",
    ]
    n_rows = 0
    for policy in _policy_order(r["policy"] for r in records):
        rs = [r for r in records if r["policy"] == policy]
        ok = [r for r in rs if r.get("solved") and r.get("solved_at") is not None]
        lo, hi = _wilson(len(ok), len(rs))
        med = int(np.median([r["solved_at"] for r in ok])) if ok else None
        med_s = f"{med:,}" if med is not None else "--"
        lines.append(
            f"{policy} & {len(rs)} & {len(ok)} & "
            f"{len(ok) / len(rs):.2f} [{lo:.2f}, {hi:.2f}] & {med_s} \\\\")
        n_rows += 1
    if not n_rows:
        return None
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _screening_table(rows):
    """Booktabs table: screening rank medians per (length, plugs)."""
    if not rows:
        return None
    combos = sorted({(r["length"], r["plugs"]) for r in rows})
    lines = [
        "% (b) screening: rank medians by message length and plug count",
        "\\begin{tabular}{rrrrrr}", "\\toprule",
        "Length & Plugs & $N$ & Med.\\ raw rank & Med.\\ probe rank & "
        "Med.\\ improvement \\\\", "\\midrule",
    ]
    n_rows = 0
    for length, plugs in combos:
        rs = [r for r in rows
              if (r["length"], r["plugs"]) == (length, plugs)
              and r.get("raw_rank") is not None]
        if not rs:
            continue
        ranked = [r for r in rs if r.get("probe_rank") is not None]
        ratios = [r["raw_rank"] / r["probe_rank"] for r in rs if r.get("probe_rank")]  # rank 0 = perfect: excluded
        med_raw = int(np.median([r["raw_rank"] for r in rs]))
        med_probe = (int(np.median([r["probe_rank"] for r in ranked]))
                     if ranked else None)
        probe_s = f"{med_probe:,}" if med_probe is not None else "--"
        gain_s = f"x{np.median(ratios):.2f}" if ratios else "--"
        lines.append(
            f"{length} & {plugs} & {len(rs)} & {med_raw:,} & {probe_s} & "
            f"{gain_s} \\\\")
        n_rows += 1
    if not n_rows:
        return None
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _scorer_table(d):
    """Booktabs table: scorer comparison metrics."""
    if not d:
        return None
    rows = [
        ("MAE (CNN)", f"{d.get('mae', float('nan')):.4f}"),
        ("MAE (englishness, affine)",
         f"{d.get('mae_englishness_affine', float('nan')):.4f}"),
        ("Spearman $\\rho$ (CNN)",
         f"{d.get('spearman_cnn', float('nan')):.3f}"),
        ("Spearman $\\rho$ (englishness)",
         f"{d.get('spearman_englishness', float('nan')):.3f}"),
        ("Samples", str(d.get("n", len(d.get("samples", []))))),
    ]
    lines = [
        "% (c) scorer evaluation comparison",
        "\\begin{tabular}{lr}", "\\toprule", "Metric & Value \\\\",
        "\\midrule",
    ] + [f"{k} & {v} \\\\" for k, v in rows] + [
        "\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _field_table(records, caption):
    r"""Booktabs table: per-grid-cell field-solver outcome.

    ``Strict`` counts solves inside the nominal budget; ``Eff.`` additionally
    counts self-stopped runs that recovered the true key in an indivisible
    round crossing the budget line (accuracy $\ge 0.9$).
    """
    if not records:
        return None
    combos = sorted({(r["length"], r["plugs"]) for r in records})
    lines = [
        f"% {caption}",
        "\\begin{tabular}{rrrrrrrr}", "\\toprule",
        "Length & Plugs & Runs & Strict & Eff.\\ & Success (95\\% CI) & "
        "Med.\\ evals & Med.\\ FIELD rounds \\\\", "\\midrule",
    ]
    n_rows = 0
    for length, plugs in combos:
        rs = [r for r in records if (r["length"], r["plugs"]) == (length, plugs)]
        ok = [r for r in rs if r.get("solved") and r.get("solved_at") is not None]
        eff = [r for r in rs if r.get("solved") or (r.get("accuracy") or 0.0) >= 0.9]
        lo, hi = _wilson(len(ok), len(rs))
        med = int(np.median([r["solved_at"] for r in ok])) if ok else None
        med_s = f"{med:,}" if med is not None else "--"
        rnd = [int(r.get("actions", {}).get("FIELD", 0)) for r in eff]
        rnd_s = f"{int(np.median(rnd))}" if rnd else "--"
        lines.append(
            f"{length} & {plugs} & {len(rs)} & {len(ok)} & {len(eff)} & "
            f"{len(ok) / len(rs):.2f} [{lo:.2f}, {hi:.2f}] & {med_s} & {rnd_s} \\\\")
        n_rows += 1
    if not n_rows:
        return None
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def tables(report):
    """tables.tex: tier2 policy table, field-solver tables, screening, scorer."""
    name = "tables.tex"
    blocks = [
        _tier2_table(runner.load_results("tier2")),
        _screening_table(_read_json(Path(RESULTS_DIR) / "screening.json")),
        _scorer_table(_read_json(Path(RESULTS_DIR) / "scorer_eval.json")),
        _field_table(runner.load_results("tier2f"),
                     "(d) tier2f: v2 field solver, rotors + rings known"),
        _field_table(runner.load_results("tier1f"),
                     "(e) tier1f: v2 field solver, plugboard only (p=10)"),
    ]
    body = "\n".join(b for b in blocks if b)
    if not body.strip():
        return report.skip(name, "no table inputs")
    (_fig_dir() / name).write_text(body)
    report.done(name)


# ------------------------------------------------------------------ main ----

def make_all(results_dir=None):
    """Render every figure with data; always write summary.json.

    Returns {"rendered": [...], "skipped": [...]}.
    """
    with _results_dir_ctx(Path(results_dir) if results_dir else None):
        report = _Report()
        _apply_style()
        if plt is None:  # pragma: no cover
            print("[figures] matplotlib unavailable: skipping all figures")
        else:
            for tier in ("tier1", "tier2", "tier1f", "tier2f"):
                success_by_length(report, tier)
                ecdf(report, tier)
            evals_box(report)
            evals_box(report, tier="tier2f")
            anytime(report)
            anytime(report, tier="tier2f", length=250)
            actions_mix(report)
            actions_mix(report, tier="tier2f")
            field_rounds(report)
            screening(report)
            scorer_calibration(report)
            controller_training(report)
        tables(report)
        path = _fig_dir() / "summary.json"
        path.write_text(json.dumps(results_summary(), indent=1))
        report.done("summary.json")
        return {"rendered": report.rendered, "skipped": report.skipped}
