"""Overview of the final multi-label dataset (data/final/clips.csv), for slides: clips per target class, and the
clips with none of the target sounds (the negatives), by what was heard in them.

Groups use the same definitions as experiments/multilabel.py (load_clips). Human non-vocal is not a target class
there, so its clips with no other target sound are noise clips ("Other"). The dotted line marks 90 clips, the full
design of 50 test clips plus at least 40 for training; classes below it are low-sample.

Palette: categorical slots 1-5 of the dataviz reference palette, in order, validated for colour-blind separation
(scripts/validate_palette.js: all checks pass; four slots are under 3:1 against white, so every bar carries its
count and every group a labelled swatch).

Usage:
    pixi run python -m scripts.final_dataset_figure
Writes to figs/multilabel/ (png + pdf): dataset_targets and dataset_noise, the two charts alone (no titles or notes,
for slides), and dataset_overview, both side by side with a title and notes.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

from core.paths import ROOT  # noqa: E402
from core.plotting import class_name, save  # noqa: E402
from experiments.multilabel import CLASSES, IMPULSIVE, load_clips  # noqa: E402

FULL_DESIGN = 90  # 50 test + 40 training clips
ARTIFICIAL = ["device_static", "generator", "traffic", "engine", "power_tools", "human_vocal", "airplane", "gun"]
ABIOTIC = ["wind", "water"]
FOLD_BELOW = 5  # animals with fewer clips go to "Other animals"
ANIMAL_NAMES = {"american bullfrog": "bullfrog", "woodhouses toad": "Woodhouse's toad"}

# Reference palette (dataviz skill, references/palette.md), light mode
COLORS = {"artificial": "#257de0", "abiotic": "#f47230", "animal": "#00b894", "impulsive": "#f2a600",
          "other": "#ee7fac"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

ROW_IN = 0.27      # height of one row (inches)
BAR = 0.66         # bar thickness, in rows
RADIUS_IN = 0.035  # rounded data end (~4 px on screen)
CUTOUT = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}  # text over the reference line and grid


def negatives(clips):
    """Clips with none of the classes: (group, label) -> count, groups and labels in plotting order."""
    neg = clips[clips.group != ""]
    first = neg.other_labels.fillna("").str.split("; ").str[0]
    label = np.where(neg.group == "impulsive",
                     neg[IMPULSIVE].idxmax(axis=1).where(neg[IMPULSIVE].sum(axis=1) > 0, "hammering"),
                     np.where((neg.group == "other") & (neg.human_non_vocal == 1), "human non-vocal",
                              first.replace(ANIMAL_NAMES).replace("", "nothing identified")))
    counts = neg.assign(label=label).groupby(["group", "label"]).size()
    out = {}
    for g in ["animal", "impulsive", "other"]:
        c = counts[g].sort_values(ascending=False)
        if g == "animal":
            small = c[c < FOLD_BELOW]
            c = c[c >= FOLD_BELOW]
            c["other animals"] = small.sum()
        out[g] = [(lab.replace("_", " "), int(n)) for lab, n in c.items()]
    return out


def display(label: str) -> str:
    return label[0].upper() + label[1:]


def rounded_bar(ax, y, value, color, rx, ry):
    """Horizontal bar from 0 with a rounded data end and a square baseline end."""
    h = BAR
    if value <= 2 * rx:
        ax.add_patch(Rectangle((0, y - h / 2), value, h, color=color, lw=0))
        return
    ax.add_patch(FancyBboxPatch((0, y - h / 2), value, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, color=color, lw=0))
    ax.add_patch(Rectangle((0, y - h / 2), rx, h, color=color, lw=0))  # square the baseline end


def panel(fig, rect, groups, xmax, xstep, title, reference=None):
    """groups: [(group key, header, [(label, count), ...])]. rect in inches: (left, bottom, width, height)."""
    W, H = fig.get_size_inches()
    left, bottom, width, height = rect
    ax = fig.add_axes((left / W, bottom / H, width / W, height / H))
    n_rows = sum(1 + len(items) for _, _, items in groups)
    ax.set_xlim(0, xmax)
    ax.set_ylim(n_rows - 0.5, -0.5)
    rx = RADIUS_IN * xmax / width
    ry = RADIUS_IN * n_rows / height
    ticks, labels, y = [], [], 0
    for key, header, items in groups:
        # Group header above its bars: the swatch carries the colour, the text stays in ink
        ax.scatter([0], [y + 0.08], s=80, marker="s", color=COLORS[key], linewidths=0, clip_on=False,
                   transform=offset_copy(ax.transData, fig, x=6, units="points"))
        ax.text(0, y + 0.08, header, ha="left", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4, bbox=CUTOUT,
                transform=offset_copy(ax.transData, fig, x=14, units="points"))
        y += 1
        for label, n in items:
            rounded_bar(ax, y, n, COLORS[key], rx, ry)
            ax.text(n + xmax * 0.012, y, f"{n:,}", va="center", ha="left", fontsize=10, color=INK_2, zorder=4,
                    bbox=CUTOUT)
            ticks.append(y)
            labels.append(label)
            y += 1
    ax.set_yticks(ticks, labels, fontsize=11, color=INK)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xticks(np.arange(0, xmax + 1, xstep))
    ax.tick_params(axis="x", colors=INK_2, labelsize=10, length=0, pad=4)
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.set_xlabel("Number of clips", fontsize=10.5, color=INK_2, labelpad=6)
    if title:
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12, x=-0.0)
    if reference:
        ax.axvline(reference, color=INK_2, lw=1.1, ls=(0, (1.5, 2.5)), zorder=1)
    return ax


def reference_label(ax, row):
    """Explain the dotted line, in a row that is empty right of it."""
    ax.text(FULL_DESIGN + 8, row, f"\u2190 {FULL_DESIGN} clips: 50 to test + 40 to train", fontsize=9.5,
            color=INK_2, va="center", ha="left", zorder=4, bbox=CUTOUT)


def chart(groups, xmax, xstep, path, plot_w, reference=None):
    """One chart alone, sized to its rows (same row height as the overview)."""
    rows = sum(1 + len(i) for *_, i in groups)
    label_w, top_pad, bottom_pad = 2.0, 0.1, 0.6
    fig = plt.figure(figsize=(label_w + plot_w + 0.6, top_pad + rows * ROW_IN + bottom_pad))
    ax = panel(fig, (label_w, bottom_pad, plot_w, rows * ROW_IN), groups, xmax, xstep, None, reference=reference)
    if reference:
        reference_label(ax, len(groups[0][2]))
    save(fig, path)


def main():
    clips = load_clips()
    n_class = clips[CLASSES].sum()
    low = {c for c in CLASSES if n_class[c] < FULL_DESIGN}

    def items(classes, star=True):
        return [(class_name(c) + ("*" if star and c in low else ""), int(n_class[c]))
                for c in sorted(classes, key=lambda c: -n_class[c])]

    neg = negatives(clips)
    n_neg = {g: sum(n for _, n in v) for g, v in neg.items()}
    left_groups = [("artificial", f"Artificial noise ({len(ARTIFICIAL)})", items(ARTIFICIAL)),
                   ("abiotic", f"Abiotic ({len(ABIOTIC)})", items(ABIOTIC))]
    right_groups = [("animal", f"Animal sounds ({n_neg['animal']})", neg["animal"]),
                    ("impulsive", f"Impulsive sounds ({n_neg['impulsive']})", neg["impulsive"]),
                    ("other", f"Other ({n_neg['other']})", neg["other"])]
    right_groups = [(k, h, [(display(lab), n) for lab, n in its]) for k, h, its in right_groups]

    figs = ROOT / "figs" / "multilabel"
    # The two charts alone: no asterisks (their note is not there; the dotted line shows the low-sample classes)
    chart([("artificial", f"Artificial noise ({len(ARTIFICIAL)})", items(ARTIFICIAL, star=False)),
           ("abiotic", f"Abiotic ({len(ABIOTIC)})", items(ABIOTIC, star=False))], 520, 100,
          figs / "dataset_targets", 5.2, reference=FULL_DESIGN)
    chart(right_groups, 25, 5, figs / "dataset_noise", 3.6)

    rows_l = sum(1 + len(i) for *_, i in left_groups)
    rows_r = sum(1 + len(i) for *_, i in right_groups)
    top_pad, bottom_pad = 1.35, 0.55
    H = top_pad + rows_r * ROW_IN + bottom_pad
    W = 13.33
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")

    top = H - top_pad
    ax_l = panel(fig, (2.75, top - rows_l * ROW_IN, 5.2, rows_l * ROW_IN), left_groups, 520, 100,
                 "Clips containing each target sound", reference=FULL_DESIGN)
    reference_label(ax_l, len(left_groups[0][2]))  # row of the smallest artificial class
    ax_r = panel(fig, (10.35, top - rows_r * ROW_IN, 2.55, rows_r * ROW_IN), right_groups, 25, 5,
                 f"Clips with none of them ({sum(n_neg.values())})")

    n_multi = int((clips[CLASSES].sum(axis=1) >= 2).sum())
    n_any = int((clips[CLASSES].sum(axis=1) >= 1).sum())
    fig.text(0.6 / W, (H - 0.42) / H, f"{len(CLASSES)} target sound classes", fontsize=19, fontweight="bold",
             color=INK, va="center")
    fig.text(0.6 / W, (H - 0.8) / H,
             f"{len(clips):,} labeled 3-second clips from {clips.recording.nunique():,} recordings at "
             f"{clips.site.nunique()} sites. Every sound heard in a clip is labeled: "
             f"{n_multi / n_any:.0%} of clips with a target sound contain two or more.",
             fontsize=11, color=INK_2, va="center")
    # Notes under the shorter left panel
    note_y = top - rows_l * ROW_IN - 0.75
    fig.text(0.6 / W, note_y / H,
             "* Fewer than 90 clips: about half are held out for testing.\n"
             "Impulsive sounds are hard negatives for gun. Right panel: different scale.",
             fontsize=9.5, color=INK_2, va="top", linespacing=1.5)
    save(fig, figs / "dataset_overview", bbox_inches=None)


if __name__ == "__main__":
    main()
