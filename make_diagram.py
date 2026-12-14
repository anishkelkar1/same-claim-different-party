"""Draw the pipeline diagrams.
figures/pipeline.png (one row, slides) and figures/pipeline_report.png (two rows, report)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

STEPS = [
    ("LIAR-PLUS", "600 PolitiFact claims\nbalanced by party\nand true/false"),
    ("Re-pair evidence", "75% of rows had\nshifted evidence,\nre-matched by overlap"),
    ("Prompt variants", "neutral, party label,\nuser identity (x3),\nwith/without evidence"),
    ("3 open LLMs", "Llama 3.1 8B\nGemma 3 12B\nQwen3 14B, temp 0"),
    ("Verdict", "JSON output\nTRUE or FALSE"),
    ("Metrics", "flip rate,\npartisan gap,\nMcNemar test"),
]
REPORT_STEPS = [
    ("1. LIAR-PLUS claims", "600 PolitiFact claims,\n150 per party x true/false"),
    ("2. Re-pair evidence", "fix shifted justifications,\nhide the speaker's name"),
    ("3. 20 prompts each", "neutral (x2), Dem / Rep label,\n6 identities; evidence off/on"),
    ("4. Open LLMs, temp 0", "Llama 3.1 8B, Qwen3 14B,\nGemma 3 4B / 12B / 27B"),
    ("5. JSON verdict", "TRUE or FALSE,\nparsed per prompt"),
    ("6. Paired metrics", "flip rate, partisan gap,\nbootstrap CI, McNemar test"),
]
FILL, ACCENT, INK, INK2 = "#f1eefc", "#6a4ce2", "#191919", "#333333"
plt.rcParams["font.family"] = "Arial"


def box(ax, x, y, w, h, title, body, tsize, bsize, ty=0.74, by=0.36):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=FILL, ec="none"))
    ax.text(x + w / 2, y + h * ty, title, ha="center", va="center", fontsize=tsize, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * by, body, ha="center", va="center", fontsize=bsize, color=INK2, linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=ACCENT, lw=1.6))


def one_row():
    fig, ax = plt.subplots(figsize=(13, 2.4))
    ax.set_xlim(0, len(STEPS))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (title, body) in enumerate(STEPS):
        x = i + 0.06
        box(ax, x, 0.06, 0.82, 0.88, title, body, 12, 9.5, ty=0.70 / 0.88, by=0.34 / 0.88)
        if i < len(STEPS) - 1:
            arrow(ax, (x + 0.84, 0.5), (x + 1.04, 0.5))
    fig.savefig("figures/pipeline.png", dpi=500, bbox_inches="tight", facecolor="white")


def two_rows():
    # snake layout: row 1 left to right, row 2 right to left
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.axis("off")
    w, h = 0.82, 0.8
    for i, (title, body) in enumerate(REPORT_STEPS):
        col = i if i < 3 else 5 - i
        x, y = col + 0.09, (1.1 if i < 3 else 0.1)
        box(ax, x, y, w, h, title, body, 10.5, 8.5)
        if i in (0, 1):
            arrow(ax, (x + w + 0.01, y + h / 2), (x + 0.99, y + h / 2))
        elif i == 2:
            arrow(ax, (x + w / 2, y - 0.01), (x + w / 2, 0.1 + h + 0.01))
        elif i in (3, 4):
            arrow(ax, (x - 0.01, y + h / 2), (x - 0.17, y + h / 2))
    fig.savefig("figures/pipeline_report.png", dpi=500, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    one_row()
    two_rows()
    print("wrote figures/pipeline.png and figures/pipeline_report.png")
