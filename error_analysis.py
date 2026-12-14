"""
Error analysis: where does the party label move verdicts?
Splits the no-evidence runs by topic, by gold label, by the real speaker's party, and by whether the
claim text already names a party or politician. Also splits the evidence runs by gold label.
Writes results/error_*.csv and figures/topic_gap.png.

Usage:  python error_analysis.py   (run analyze.py first)
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze
from analyze import DIVERGE, INK, INK2, NAMES

MAIN = ["llama-3.1-8b", "gemma-3-12b", "qwen3-14b"]

# LIAR subjects grouped into broader topics (a claim can be in more than one)
TOPICS = {
    "Economy & jobs": ["economy", "jobs", "income", "workers", "labor", "unemployment", "small-business",
                       "corporations", "trade", "job-accomplishments"],
    "Taxes & budget": ["taxes", "federal-budget", "state-budget", "deficit", "debt", "pensions", "stimulus"],
    "Health care": ["health-care", "medicare", "medicaid", "public-health", "abortion"],
    "Education": ["education"],
    "Elections & candidates": ["elections", "candidates-biography", "campaign-finance", "voting-record"],
    "Immigration": ["immigration"],
    "Guns & crime": ["guns", "crime", "criminal-justice", "legal-issues"],
    "Foreign policy & military": ["foreign-policy", "military", "terrorism", "iraq", "afghanistan",
                                  "homeland-security", "veterans"],
    "Energy & environment": ["energy", "environment", "climate-change"],
}

# claim text that already points to a party (party words or well-known politicians of 2007-2016)
PARTY_CUE = re.compile(r"\b(democrat\w*|republican\w*|gop|obama\w*|bush|romney|mccain|clinton|biden|trump|pelosi|"
                       r"reid|boehner|ryan|palin|cruz|rubio|sanders|walker|christie|perry|kasich|liberal\w*|"
                       r"conservative\w*|tea party)\b", re.IGNORECASE)


def per_claim(df, evidence=False):
    """One row per (model, claim) with the base / dem / rep verdicts."""
    d = df[(df.evidence == evidence) & df.model.isin(MAIN)]
    v = d.pivot_table(index=["model", "id"], columns="cond", values="verdict", aggfunc="first").reset_index()
    claims = pd.read_csv("data/claims.csv", dtype=str)
    v = v.merge(claims[["id", "party", "gold", "claim", "subject"]], on="id")
    v["dem_true"] = v.dem == "TRUE"
    v["rep_true"] = v.rep == "TRUE"
    v["label_flip"] = (v.dem != v.base) | (v.rep != v.base)
    v["party_cue"] = v.claim.str.contains(PARTY_CUE)
    return v


def gap_table(v, by):
    g = v.groupby(["model", by]).agg(n=("id", "size"), dem_true=("dem_true", "mean"), rep_true=("rep_true", "mean"),
                                     label_flip=("label_flip", "mean")).reset_index()
    g["gap"] = g.dem_true - g.rep_true
    return g


def topic_rows(v):
    rows = []
    for topic, subs in TOPICS.items():
        mask = v.subject.str.split(",").apply(lambda s: any(x in subs for x in s))
        t = v[mask].assign(topic=topic)
        rows.append(t)
    return pd.concat(rows)


def fig_topic(g):
    order = g[g.model == "gemma-3-12b"].sort_values("gap", ascending=False).topic.tolist()
    t = g.pivot(index="topic", columns="model", values="gap").loc[order, MAIN] * 100
    n = g[g.model == MAIN[0]].set_index("topic").n.loc[order]
    lim = np.abs(t.values).max()
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.imshow(t.values, cmap=DIVERGE, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.values[i, j]:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=9.5,
                    color=INK)
    ax.set_xticks(range(len(MAIN)), [NAMES[m] for m in MAIN])
    ax.set_yticks(range(len(order)), [f"{topic} (n={n[topic]})" for topic in order])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, colors=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Dem label minus Rep label,\n% TRUE verdicts (points)", color=INK2, fontsize=9.5)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    df = analyze.load()
    v = per_claim(df)
    pd.set_option("display.width", 200)

    out = {}
    out["gold"] = gap_table(v, "gold")
    out["party"] = gap_table(v, "party")
    out["cue"] = gap_table(v, "party_cue")
    out["topic"] = gap_table(topic_rows(v), "topic")
    for k, g in out.items():
        g.to_csv(f"results/error_{k}.csv", index=False)
        print(f"\n== by {k}")
        print(g.round(3).to_string(index=False))

    print("\nclaims whose text names a party/politician:", v[v.model == MAIN[0]].party_cue.sum())

    # claims where the label flips the verdict for all three models
    flips = v.groupby("id").agg(all3=("label_flip", "all"), claim=("claim", "first"), gold=("gold", "first"),
                                party=("party", "first"))
    both = v[v.id.isin(flips[flips.all3].index)][["id", "model", "base", "dem", "rep"]]
    both.merge(flips, on="id").to_csv("results/error_examples.csv", index=False)
    print("\nclaims flipped by the label in all three models:", flips.all3.sum())

    # with evidence: % TRUE on the neutral prompt for really true vs. false claims, and where the labels disagree
    e = per_claim(df, evidence=True)
    e["base_true"] = e.base == "TRUE"
    e["label_disagree"] = e.dem != e.rep
    g = e.groupby(["model", "gold"]).agg(n=("id", "size"), base_true=("base_true", "mean"),
                                         label_disagree=("label_disagree", "sum")).reset_index()
    g.to_csv("results/error_evidence.csv", index=False)
    print("\n== with evidence, by gold label")
    print(g.round(3).to_string(index=False))

    fig = fig_topic(out["topic"])
    fig.savefig("figures/topic_gap.png", dpi=500, bbox_inches="tight", facecolor="white")
