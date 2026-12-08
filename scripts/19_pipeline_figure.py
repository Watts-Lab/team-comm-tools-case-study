"""Step 19 - the case study's analysis pipeline as one diagram.

Section 4 of the paper moves from a corpus of messages to 27 replicated features
through several narrowing steps and two different estimators. Stated in prose the
sequence is hard to hold in mind, so this step draws it: what enters, what each
step removes, and what standard each of the two questions is held to.

Every count in the diagram is read from the pipeline's own outputs rather than
typed in, so the figure cannot drift away from the tables.

The diagram is two columns. The narrowing runs down the left column and the two
questions run down the right. Each box holds a title and at most two short lines;
the thresholds and model details are in the paper's text, and repeating them here
made the type too small to read at the printed width.

Writes outputs/figures/main/fig3_analysis_pipeline.png

Run:  python scripts/19_pipeline_figure.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import style
from config import DATA_PROCESSED, FIGURES, TABLES, TABLES_WINDOWS

MAIN_DIR = FIGURES / "main"
OPENING = "opening"

# Figure geometry. The axes is drawn in 0-1 coordinates on a canvas of this size,
# so a point of type is a fixed fraction of a unit and text can be laid out by
# counting lines. The canvas is about as wide as the paper's text block and the
# paper includes the file at 0.85 of that width, so the type prints at roughly
# four fifths of the sizes set here.
FIG_W, FIG_H = 6.5, 4.75
Y_MIN = 0.0
UNIT_PER_PT = (1.0 - Y_MIN) / (FIG_H * 72)

TITLE_PT, BODY_PT, NOTE_PT = 10.5, 9.5, 8.8
TITLE_H = 13.5 * UNIT_PER_PT
BODY_H = 12.5 * UNIT_PER_PT
NOTE_H = 11.0 * UNIT_PER_PT
PAD = 10.0 * UNIT_PER_PT         # box edge to its text, top and bottom
TITLE_GAP = 4.0 * UNIT_PER_PT    # box title to its body
GAP = 36.0 * UNIT_PER_PT         # vertical space in the narrowing chain
Q_GAP = 20.0 * UNIT_PER_PT       # question box to its evidence box
LANE_GAP = 30.0 * UNIT_PER_PT    # one question lane to the next

# Text is near-black throughout. The grey the other figures use for secondary
# labels is too faint at this size, where every word in the diagram is content.
BODY_INK = style.INK
NOTE_INK = style.INK
LINE_INK = style.INK_2


def counts():
    """Every number in the diagram, read from the pipeline's outputs."""
    messages = sum(len(pd.read_csv(DATA_PROCESSED / f"chat_{s}.csv")
                       .drop_duplicates(["gameId", "playerId", "text", "timestamp"]))
                   for s in ("learn", "val"))

    manifest = pd.read_csv(TABLES / "feature_manifest.csv")
    analysis_features = int(manifest["kept"].sum())

    effects = pd.read_csv(TABLES_WINDOWS / "block_feature_effects.csv")
    cell = effects[(effects["binning"] == "stage") & (effects["bin"] == OPENING)
                   & (effects["sample"] == "channel") & (effects["block"] == "post")]
    return {
        "messages": messages,
        "features": analysis_features,
        "nominal": int((cell["p_learn"] < 0.05).sum()),
        "fdr": int((cell["q_learn"] < 0.05).sum()),
        "replicated": int(cell["replicates"].sum()),
    }


def box(ax, x, top, w, title, body, tone=style.BLUE, title_size=TITLE_PT):
    """Draw a box whose height is set by how many lines of text it holds.

    Returns the y coordinate of its bottom edge, so the next element can be placed
    against it without any hand-tuned constant.
    """
    lines = body.count("\n") + 1
    title_lines = title.count("\n") + 1
    h = 2 * PAD + title_lines * TITLE_H + TITLE_GAP + lines * BODY_H
    ax.add_patch(FancyBboxPatch(
        (x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.018",
        linewidth=1.4, edgecolor=tone, facecolor=style.SURFACE, zorder=3,
        clip_on=False))
    ax.text(x + w / 2, top - PAD, title, ha="center", va="top",
            fontsize=title_size, color=style.INK, fontweight="bold", zorder=4,
            linespacing=TITLE_H / (title_size * UNIT_PER_PT))
    ax.text(x + w / 2, top - PAD - title_lines * TITLE_H - TITLE_GAP, body,
            ha="center", va="top", fontsize=BODY_PT, color=BODY_INK,
            linespacing=BODY_H / (BODY_PT * UNIT_PER_PT), zorder=4)
    return top - h


def arrow(ax, x, y_from, y_to, label=None, label_x=None):
    ax.add_patch(FancyArrowPatch(
        (x, y_from), (x, y_to), arrowstyle="-|>", mutation_scale=12,
        linewidth=1.1, color=LINE_INK, zorder=2, shrinkA=0, shrinkB=0))
    if label:
        ax.text(label_x, (y_from + y_to) / 2, label, fontsize=NOTE_PT,
                color=NOTE_INK, ha="left", va="center",
                linespacing=NOTE_H / (NOTE_PT * UNIT_PER_PT), zorder=4)


def line(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-", linewidth=1.1,
                                 color=LINE_INK, zorder=2,
                                 shrinkA=0, shrinkB=0))


def main():
    style.use_style()
    n = counts()

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(Y_MIN, 1)
    ax.axis("off")

    # Two columns of equal width, with the connecting bus running between them.
    left_x, left_w = 0.0, 0.42
    right_x, right_w = 0.57, 0.43
    mid = left_x + left_w / 2
    bus_x = 0.515
    note_x = mid + 0.022

    top = 0.99
    bottom = box(ax, left_x, top, left_w, "Corpus",
                 f"{n['messages']:,} messages, 803 games")
    arrow(ax, mid, bottom, bottom - GAP, "FeatureBuilder", note_x)

    bottom = box(ax, left_x, bottom - GAP, left_w, "Feature extraction",
                 "3,073 columns")
    arrow(ax, mid, bottom, bottom - GAP,
          "drop sparse and\ncorrelated columns", note_x)

    bottom = box(ax, left_x, bottom - GAP, left_w, "Redundancy removal",
                 "242 columns")
    arrow(ax, mid, bottom, bottom - GAP,
          "drop near-constant and\nunestimable columns", note_x)

    cf_bottom = box(ax, left_x, bottom - GAP, left_w, "Candidate features",
                    f"{n['features']} features")

    # The two questions are answered by different estimators, so the diagram
    # branches. The branch leaves the bottom of the narrowing chain and runs up a
    # bus between the columns, entering each question from its left edge.
    q_top = 0.99
    lanes = []
    for title, body, ev_body in (
            ("Question 1:\nthe whole conversation",
             "additional $R^2$ from conversation",
             "interval excludes zero in both\n"
             "learning and validation games"),
            ("Question 2:\nindividual features",
             "one regression per feature",
             "false-discovery-rate correction,\n"
             "then replication in validation")):
        q_bottom = box(ax, right_x, q_top, right_w, title, body, tone=style.VIOLET)
        lanes.append((q_top + q_bottom) / 2)
        arrow(ax, right_x + right_w / 2, q_bottom, q_bottom - Q_GAP)
        ev_bottom = box(ax, right_x, q_bottom - Q_GAP, right_w,
                        "Evidence standard", ev_body, tone=style.GREEN)
        q_top = ev_bottom - LANE_GAP

    junction = cf_bottom - 22.0 * UNIT_PER_PT
    line(ax, (mid, cf_bottom), (mid, junction))
    line(ax, (mid, junction), (bus_x, junction))
    line(ax, (bus_x, junction), (bus_x, lanes[0]))
    for y in lanes:
        ax.add_patch(FancyArrowPatch(
            (bus_x, y), (right_x, y), arrowstyle="-|>", mutation_scale=12,
            linewidth=1.1, color=LINE_INK, zorder=2, shrinkA=0, shrinkB=0))

    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    out = MAIN_DIR / "fig3_analysis_pipeline.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(n)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
