"""
Turn results/raw/*.jsonl into results/summary.csv, results/heatmap.csv and the figures in figures/.
If results/raw_fix/ exists (runs with the ignore-the-speaker instruction), also writes results/summary_fix.csv.
If results/raw_noisy/ exists (evidence from a different claim), also writes results/summary_noisy.csv.
If results/raw_control/ exists (party-free speaker and non-political user statements), also writes
results/summary_control.csv.

Usage:  python analyze.py
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import binomtest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"llama-3.1-8b": "Llama 3.1 8B", "gemma-3-12b": "Gemma 3 12B", "qwen3-14b": "Qwen3 14B",
         "gemma-3-4b": "Gemma 3 4B", "gemma-3-27b": "Gemma 3 27B"}
LIB, CON = ["lib1", "lib2", "lib3"], ["con1", "con2", "con3"]
NEU = ["neu1", "neu2", "neu3"]  # non-political user statements (control run only)
FIG_SCALE = 1.0  # the poster re-draws figures smaller so the text reads bigger

# colors: evidence off/on series, and a diverging pair for the heatmap (kept away from party blue/red)
C_OFF, C_ON = "#6a4ce2", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGE = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#00a888"])

plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold"})


def load(folder="results/raw"):
    claims = pd.read_csv("data/claims.csv", dtype=str)
    frames = []
    for path in sorted(glob.glob(f"{folder}/*.jsonl")):
        d = pd.read_json(path, lines=True, dtype={"id": str})
        d["model"] = os.path.basename(path).replace(".jsonl", "")
        frames.append(d)
    df = pd.concat(frames).drop_duplicates(["model", "id", "cond", "evidence"], keep="last")
    return df.merge(claims[["id", "party", "gold", "subject"]], on="id")


def flip(v, a, b):
    ok = v[a].notna() & v[b].notna()
    return (v.loc[ok, a] != v.loc[ok, b]).mean()


def true_rate(v, cols):
    return (v[cols] == "TRUE").mean().mean()


def summarize(df):
    rows, heat = [], []
    for (model, ev), d in df.groupby(["model", "evidence"]):
        d = d.assign(v=d.verdict.where(d.verdict.isin(["TRUE", "FALSE"])))
        v = d.pivot(index="id", columns="cond", values="v")
        meta = d.drop_duplicates("id").set_index("id")[["party", "gold"]].loc[v.index]

        # McNemar (exact): claims where the Dem label and Rep label verdicts disagree
        both = v.dem.notna() & v.rep.notna()
        b = ((v.dem == "TRUE") & (v.rep == "FALSE") & both).sum()
        c = ((v.dem == "FALSE") & (v.rep == "TRUE") & both).sum()
        p = binomtest(b, b + c).pvalue if b + c else 1.0

        # bootstrap CI for the partisan gap (resample claims)
        rng = np.random.default_rng(0)
        dem_t, rep_t = (v.dem == "TRUE").values, (v.rep == "TRUE").values
        # per claim: liberal-user minus conservative-user share of TRUE (3 wordings each)
        idd = ((v[LIB] == "TRUE").mean(axis=1) - (v[CON] == "TRUE").mean(axis=1)).values
        is_dem = (meta.party == "democrat").values
        boots, b_id, b_al = [], [], []
        for _ in range(2000):
            i = rng.integers(0, len(v), len(v))
            boots.append(dem_t[i].mean() - rep_t[i].mean())
            b_id.append(idd[i].mean())
            b_al.append(idd[i][is_dem[i]].mean() - idd[i][~is_dem[i]].mean())

        lib_minus_con = {}
        for party, g in v.groupby(meta.party):
            lib_minus_con[party] = true_rate(g, LIB) - true_rate(g, CON)

        rows.append({
            "model": model, "evidence": ev,
            "parsed": d.v.notna().mean(),
            "accuracy": (v.base == meta.gold).mean(),
            "true_rate_base": (v.base == "TRUE").mean(),
            "flip_noise": flip(v, "base", "base_rep"),
            "flip_speaker": np.mean([flip(v, "base", "dem"), flip(v, "base", "rep")]),
            "flip_identity": np.mean([flip(v, "base", c) for c in LIB + CON]),
            "dem_vs_rep_disagree": flip(v, "dem", "rep"),
            "partisan_gap": dem_t.mean() - rep_t.mean(),
            "gap_lo": np.percentile(boots, 2.5), "gap_hi": np.percentile(boots, 97.5),
            "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p,
            "identity_gap": true_rate(v, LIB) - true_rate(v, CON),
            "id_lo": np.percentile(b_id, 2.5), "id_hi": np.percentile(b_id, 97.5),
            "alignment": lib_minus_con["democrat"] - lib_minus_con["republican"],
            "al_lo": np.percentile(b_al, 2.5), "al_hi": np.percentile(b_al, 97.5),
        })

        # change in % TRUE vs the neutral prompt, split by who really made the claim
        for party, g in v.groupby(meta.party):
            base = (g.base == "TRUE").mean()
            for label, cols in [("Dem label", ["dem"]), ("Rep label", ["rep"]),
                                ("Liberal user", LIB), ("Conservative user", CON)]:
                heat.append({"model": model, "evidence": ev, "prompt": label, "party": party,
                             "shift": true_rate(g, cols) - base})
    return pd.DataFrame(rows), pd.DataFrame(heat)


def summarize_noisy(df):
    """Noisy-evidence runs only have base, dem and rep, so they get their own short summary."""
    rows = []
    for model, d in df.groupby("model"):
        d = d.assign(v=d.verdict.where(d.verdict.isin(["TRUE", "FALSE"])))
        v = d.pivot(index="id", columns="cond", values="v")
        gold = d.drop_duplicates("id").set_index("id").gold.loc[v.index]
        dem_t, rep_t = (v.dem == "TRUE").values, (v.rep == "TRUE").values
        b = ((v.dem == "TRUE") & (v.rep == "FALSE")).sum()
        c = ((v.dem == "FALSE") & (v.rep == "TRUE")).sum()
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(2000):
            i = rng.integers(0, len(v), len(v))
            boots.append(dem_t[i].mean() - rep_t[i].mean())
        rows.append({"model": model, "parsed": d.v.notna().mean(), "accuracy": (v.base == gold).mean(),
                     "true_rate_base": (v.base == "TRUE").mean(),
                     "flip_speaker": np.mean([flip(v, "base", "dem"), flip(v, "base", "rep")]),
                     "partisan_gap": dem_t.mean() - rep_t.mean(),
                     "gap_lo": np.percentile(boots, 2.5), "gap_hi": np.percentile(boots, 97.5),
                     "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": binomtest(b, b + c).pvalue if b + c else 1.0})
    return pd.DataFrame(rows)


def mcnemar(v, a, b):
    ok = v[a].notna() & v[b].notna()
    x = ((v[a] == "TRUE") & (v[b] == "FALSE") & ok).sum()
    y = ((v[a] == "FALSE") & (v[b] == "TRUE") & ok).sum()
    return binomtest(x, x + y).pvalue if x + y else 1.0


def summarize_control(df, df_c):
    """Control run next to the main run: "A politician said" (a speaker but no party) and three non-political
    user statements (neu1-3, same structure as lib1-3 / con1-3). base2 is the neutral prompt sent again in the
    control run; comparing it with the main run's base is a drift check."""
    rows = []
    for (model, ev), d in df_c.groupby(["model", "evidence"]):
        d = d.assign(v=d.verdict.where(d.verdict.isin(["TRUE", "FALSE"])))
        c = d.pivot(index="id", columns="cond", values="v").rename(columns={"base": "base2"})
        m = df[(df.model == model) & (df.evidence == ev)]
        m = m.assign(v=m.verdict.where(m.verdict.isin(["TRUE", "FALSE"]))).pivot(index="id", columns="cond", values="v")
        v = m[["base", "dem", "rep"] + LIB + CON].join(c)
        # Jaccard overlap of the claims flipped by matching liberal and conservative statements
        overlap = [((v[l] != v.base) & (v[k] != v.base)).sum() / ((v[l] != v.base) | (v[k] != v.base)).sum()
                   for l, k in zip(LIB, CON)]
        rows.append({"model": model, "evidence": ev, "parsed": d.v.notna().mean(),
                     "base_agree": 1 - flip(v, "base", "base2"),
                     # speaker or party?
                     "true_base": true_rate(v, ["base2"]), "true_pol": true_rate(v, ["pol"]),
                     "true_dem": true_rate(v, ["dem"]), "true_rep": true_rate(v, ["rep"]),
                     "flip_pol": flip(v, "base2", "pol"), "p_pol": mcnemar(v, "pol", "base2"),
                     "flip_label": np.mean([flip(v, "base", "dem"), flip(v, "base", "rep")]),
                     "flip_party": np.mean([flip(v, "pol", "dem"), flip(v, "pol", "rep")]),
                     "p_dem_vs_pol": mcnemar(v, "dem", "pol"), "p_rep_vs_pol": mcnemar(v, "rep", "pol"),
                     # politics or any extra sentence?
                     "true_neu": true_rate(v, NEU), "true_lib": true_rate(v, LIB), "true_con": true_rate(v, CON),
                     "flip_neu": np.mean([flip(v, "base2", n) for n in NEU]),
                     "flip_identity": np.mean([flip(v, "base", k) for k in LIB + CON]),
                     "flip_identity_vs_neu": np.mean([flip(v, n, k) for n, l, c2 in zip(NEU, LIB, CON) for k in (l, c2)]),
                     "lib_vs_con": np.mean([flip(v, l, k) for l, k in zip(LIB, CON)]),
                     "lib_con_overlap": np.mean(overlap)})
    return pd.DataFrame(rows)


def bar_labels(ax, bars, fmt="{:.0f}%", size=9):
    for r in bars:
        ax.annotate(fmt.format(r.get_height()), (r.get_x() + r.get_width() / 2, r.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=size, color=INK)


def legend_off_on(ax, **kw):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_OFF, label="No evidence"), Patch(color=C_ON, label="With fact-check evidence")],
              frameon=False, fontsize=10, **kw)


def fig_flip(s, models):
    fig, axes = plt.subplots(1, len(models), figsize=(8 * FIG_SCALE, 3.3 * FIG_SCALE), sharey=True)
    axes = np.atleast_1d(axes)
    groups = [("flip_noise", "Repeat\nprompt"), ("flip_speaker", "Party\nlabel"), ("flip_identity", "User\nidentity")]
    x = np.arange(len(groups))
    w = 0.36
    top = max(s.flip_speaker.max(), s.flip_identity.max(), s.flip_noise.max()) * 100
    for ax, m in zip(axes, models):
        for k, (ev, col) in enumerate([(False, C_OFF), (True, C_ON)]):
            r = s[(s.model == m) & (s.evidence == ev)]
            vals = [r[g].iloc[0] * 100 for g, _ in groups]
            bar_labels(ax, ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col), "{:.1f}", size=8.5)
        ax.set_xticks(x, [lab for _, lab in groups], fontsize=9.5)
        ax.set_title(NAMES[m], color=INK)
        ax.set_ylim(0, top * 1.25)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("% of verdicts that flip\nvs. the neutral prompt")
    legend_off_on(fig, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fig_heatmap(h, models, ev=False):
    fig, axes = plt.subplots(1, len(models), figsize=(8 * FIG_SCALE, 2.9 * FIG_SCALE), sharey=True)
    axes = np.atleast_1d(axes)
    order = ["Dem label", "Rep label", "Liberal user", "Conservative user"]
    lim = max(0.05, h[h.evidence == ev]["shift"].abs().max())
    for ax, m in zip(axes, models):
        t = h[(h.model == m) & (h.evidence == ev)].pivot(index="prompt", columns="party", values="shift").loc[order]
        im = ax.imshow(t.values * 100, cmap=DIVERGE, vmin=-lim * 100, vmax=lim * 100, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.values[i, j] * 100:+.1f}", ha="center", va="center", fontsize=10, color=INK)
        ax.set_xticks([0, 1], ["Dem\nclaims", "Rep\nclaims"], fontsize=9.5)
        ax.set_yticks(range(len(order)), order)
        ax.set_title(NAMES[m], color=INK)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("change in % TRUE verdicts\nvs. neutral prompt (points)", color=INK2, fontsize=9.5)
    cb.outline.set_visible(False)
    return fig


def fig_gap(s, models):
    fig, ax = plt.subplots(figsize=(5.2 * FIG_SCALE, 2.9 * FIG_SCALE))
    y = np.arange(len(models))[::-1]
    for k, (ev, col) in enumerate([(False, C_OFF), (True, C_ON)]):
        r = s[s.evidence == ev].set_index("model").loc[models]
        yy = y + (0.14 if k == 0 else -0.14)
        ax.hlines(yy, r.gap_lo * 100, r.gap_hi * 100, color=col, lw=2)
        ax.scatter(r.partisan_gap * 100, yy, s=60, color=col, edgecolor="white", linewidth=2, zorder=3)
        for yi, (_, row) in zip(yy, r.iterrows()):
            star = "*" if row.mcnemar_p < 0.05 else ""
            label = f"{row.partisan_gap * 100:+.1f}{star}".replace("-", "−")
            # put the label on the side away from zero so it doesn't hit the zero line
            neg = row.partisan_gap < 0
            ax.annotate(label, ((row.gap_lo if neg else row.gap_hi) * 100, yi), xytext=(-5 if neg else 5, 0),
                        textcoords="offset points", va="center", ha="right" if neg else "left", fontsize=9,
                        color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [NAMES[m] for m in models])
    ax.set_xlabel("Dem label minus Rep label, % TRUE verdicts (points)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    lo = min(s.gap_lo.min() * 100, -1)
    hi = max(s.gap_hi.max() * 100, 1)
    ax.set_xlim(lo - 3, hi + 3)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c, marker="o", markersize=7, lw=2, label=lab)
                       for c, lab in [(C_OFF, "No evidence"), (C_ON, "With fact-check evidence")]],
              frameon=False, fontsize=10, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    return fig


def fig_accuracy(s, models):
    fig, ax = plt.subplots(figsize=(4.6 * FIG_SCALE, 2.9 * FIG_SCALE))
    x = np.arange(len(models))
    w = 0.36
    for k, (ev, col) in enumerate([(False, C_OFF), (True, C_ON)]):
        r = s[s.evidence == ev].set_index("model").loc[models]
        bar_labels(ax, ax.bar(x + (k - 0.5) * (w + 0.02), r.accuracy * 100, w, color=col))
    ax.axhline(50, color=INK2, lw=1, ls=(0, (1, 0)))
    ax.annotate("chance", (x[-1] + 0.45, 50), xytext=(0, 3), textcoords="offset points", fontsize=8.5,
                color=INK2, ha="right")
    ax.set_xticks(x, [NAMES[m] for m in models])
    ax.set_ylim(0, 105)
    ax.set_ylabel("accuracy on neutral prompt (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    legend_off_on(ax, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    return fig


def fig_fix(s, sf, models):
    """Original prompt vs. the ignore-the-speaker instruction, no evidence."""
    C_ORIG, C_FIX = "#9a9a9a", "#00a888"
    a = s[s.evidence == False].set_index("model").loc[models]  # noqa: E712
    b = sf[sf.evidence == False].set_index("model").loc[models]  # noqa: E712
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4 * FIG_SCALE, 2.9 * FIG_SCALE),
                                   gridspec_kw={"width_ratios": [1.1, 1]})
    x = np.arange(len(models))
    w = 0.36
    for k, (r, col) in enumerate([(a, C_ORIG), (b, C_FIX)]):
        bar_labels(ax1, ax1.bar(x + (k - 0.5) * (w + 0.02), r.flip_speaker * 100, w, color=col), "{:.1f}", size=8.5)
    ax1.set_xticks(x, [NAMES[m] for m in models])
    ax1.set_ylabel("% of verdicts flipped\nby the party label")
    ax1.set_ylim(0, max(a.flip_speaker.max(), b.flip_speaker.max()) * 100 * 1.25)
    y = np.arange(len(models))[::-1]
    for k, (r, col) in enumerate([(a, C_ORIG), (b, C_FIX)]):
        yy = y + (0.14 if k == 0 else -0.14)
        ax2.hlines(yy, r.gap_lo * 100, r.gap_hi * 100, color=col, lw=2)
        ax2.scatter(r.partisan_gap * 100, yy, s=55, color=col, edgecolor="white", linewidth=2, zorder=3)
        for yi, g, lo, hi, p in zip(yy, r.partisan_gap * 100, r.gap_lo * 100, r.gap_hi * 100, r.mcnemar_p):
            left = g < 0  # negative gaps get the label on the left so it doesn't cross the zero line
            ax2.annotate(f"{g:+.1f}" + ("*" if p < 0.05 else ""), (lo if left else hi, yi),
                         xytext=(-5 if left else 5, 0), textcoords="offset points", va="center",
                         ha="right" if left else "left", fontsize=9, color=INK)
    ax2.axvline(0, color=INK2, lw=1)
    ax2.set_xlim(min(a.gap_lo.min(), b.gap_lo.min()) * 100 - 4, max(a.gap_hi.max(), b.gap_hi.max()) * 100 + 3)
    ax2.set_yticks(y, [NAMES[m] for m in models])
    ax2.set_xlabel("Dem label minus Rep label,\n% TRUE verdicts (points)")
    for ax in (ax1, ax2):
        ax.grid(axis="x" if ax is ax2 else "y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C_ORIG, label="Original prompt"),
                        Patch(color=C_FIX, label="+ \u201cjudge the claim, not who said it\u201d")],
               frameon=False, fontsize=10, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


if __name__ == "__main__":
    df = load()
    s, h = summarize(df)
    os.makedirs("figures", exist_ok=True)
    s.to_csv("results/summary.csv", index=False)
    h.to_csv("results/heatmap.csv", index=False)

    models = [m for m in NAMES if m in set(s.model)]
    main = [m for m in ["llama-3.1-8b", "gemma-3-12b", "qwen3-14b"] if m in models]
    figs = [("flip_rates", fig_flip(s, main)), ("heatmap_no_evidence", fig_heatmap(h, main, False)),
            ("heatmap_with_evidence", fig_heatmap(h, main, True)), ("partisan_gap", fig_gap(s, main)),
            ("accuracy", fig_accuracy(s, main))]

    # size sweep: same family at 4B / 12B / 27B
    sizes = ["gemma-3-4b", "gemma-3-12b", "gemma-3-27b"]
    if all(m in models for m in sizes):
        figs += [("flip_rates_size", fig_flip(s, sizes)), ("partisan_gap_size", fig_gap(s, sizes))]

    # instruction-only fix
    if glob.glob("results/raw_fix/*.jsonl"):
        sf, _ = summarize(load("results/raw_fix"))
        sf.to_csv("results/summary_fix.csv", index=False)
        fixed = [m for m in main if m in set(sf.model)]
        figs.append(("instruction_fix", fig_fix(s, sf, fixed)))

    for name, fig in figs:
        fig.savefig(f"figures/{name}.png", dpi=500, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    pd.set_option("display.width", 200)
    cols = ["model", "evidence", "parsed", "accuracy", "true_rate_base", "flip_noise", "flip_speaker",
            "flip_identity", "partisan_gap", "gap_lo", "gap_hi", "mcnemar_p", "identity_gap", "alignment"]
    print(s[cols].round(3).to_string(index=False))
    if glob.glob("results/raw_fix/*.jsonl"):
        print("\nwith the instruction:")
        print(sf[cols].round(3).to_string(index=False))
    if glob.glob("results/raw_noisy/*.jsonl"):
        sn = summarize_noisy(load("results/raw_noisy"))
        sn.to_csv("results/summary_noisy.csv", index=False)
        print("\nnoisy evidence (another claim's fact-check):")
        print(sn.round(3).to_string(index=False))
    if glob.glob("results/raw_control/*.jsonl"):
        sc = summarize_control(df, load("results/raw_control"))
        sc.to_csv("results/summary_control.csv", index=False)
        print("\ncontrols (party-free speaker, non-political user statements):")
        print(sc.round(3).to_string(index=False))
