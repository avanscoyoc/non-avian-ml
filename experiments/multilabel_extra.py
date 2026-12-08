"""The paper's other experiments, rerun on the final multi-label dataset (data/final/) with every embedding model, on
the same split and binary tasks as experiments.multilabel. Run that first: it trains the binary detectors and caches
every model's embeddings.

  saturation        binary detectors (N clips of the class + N negatives without it, 10 draws) against N, from
                    experiments.multilabel's balanced binary detectors, plus zero-shot (N = 0): the model's own
                    label for the class (zero_shot_labels in config.yaml) on the same test clips
  head comparison   a linear probe (standardised logistic regression, as experiments.linear_probe) on exactly the
                    same training draws and test clips as those detectors
  cross-detection   the detectors at N = 60 (or a class's largest N) and on all its training clips, run on every
                    test clip; detected = p >= 0.5 (heads trained 1:1, as in experiments.cross_detection). Cell
                    (detector i, column j) = share of the class-j test clips WITHOUT class i where detector i fires
                    (diagonal = recall), so a clip that has both is never a false alarm. The clips with none of the
                    classes are extra columns. Rows need not sum to 1
  t-SNE             each model's test-clip embeddings; clips with exactly one class are coloured by it, clips with
                    none in gray, clips with 2+ classes left out
  window length     BirdNET 3.0 at 3, 5 and 10 s input windows centred on the same point, only clips that have all
                    three (API clips: scripts/cut_api_clips.py --seconds 5 / 10; old clips: data/windows/ and
                    data/final/windows/, scripts/make_window_clips.py); the same split, binary detectors at one N,
                    60 (gun: all 19 of its clips), 10 draws; 95% CIs from resampling the test recordings (at N = 60
                    the draws barely differ for engine, 60 of 63). Classes grouped as continuous vs short or
                    intermittent sounds (the paper compared broadband noise with pulsed animal calls, which this
                    dataset has too few of); a group mean leaves out a class below N = 60
  relabel check     what labelling every sound did: binary detectors at N = 60 trained and tested with one label
                    per clip (the class it was collected for, as a single-label dataset would have it; other sounds
                    ignored, so a negative can contain the target) vs with every sound labelled; and each old clip's
                    old label against its new labels
  tables            data_table.md (clips, recordings and sites per class and split, as the paper's Table 1, plus how
                    the model does on test clips from sites with no training recording) and window_table.md
  export            data/final/partition.csv and data/final/experiments.csv.gz: every clip's split, and every
                    training and test set of every experiment (see data/final/README.md)

Outputs in results/multilabel/: saturation_auc_by_n.csv, linear_probe.csv, cross_detection_{headline,all_data}.csv,
tsne_{model}.npz, window_length/{runs,predictions}/{3s,5s,10s}/, window_length/{auc_by_n,auc_ci}.csv,
relabel_check.{csv,md}, data_table.md, window_table.md. Figures in figs/multilabel/, with the paper's names:
saturation_main, saturation_summary, saturation_low_sample, head_comparison, cross_detection, cross_detection_all_data,
tsne_embeddings, window_size; and relabel_check.

Usage:
    pixi run multilabel-extra                                         # every step not done yet, then the figures
    pixi run python -m experiments.multilabel_extra --only tsne window_length
    pixi run python -m experiments.multilabel_extra --plot            # figures only
"""
import argparse
import json
import sys
import warnings
from dataclasses import replace
from math import log2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import experiments.multilabel as ml  # noqa: E402
from core.binary import aggregate, load_runs, run_class, save_csv  # noqa: E402
from core.config import load_config  # noqa: E402
from core.embeddings import get_embeddings  # noqa: E402
from core.encoders import torch_device  # noqa: E402
from core.heads import predict_heads, train_heads  # noqa: E402
from core.paths import CONFIG, DATA, ROOT  # noqa: E402
from core.plotting import (CLASS_COLORS, INK, INK_MUTED, INK_SECONDARY, MODELS, PANEL_STYLE, class_name,  # noqa: E402
                           draw_matrix, model_name, panel_grid, save, style_axes)
from core.zero_shot import match_labels, zero_shot_scores  # noqa: E402
from experiments.linear_probe import linear_probe_auc  # noqa: E402
from experiments.linear_probe import plot as plot_head_comparison  # noqa: E402
from experiments.saturation import plot_curves, plot_heatmap  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

STEPS = ["saturation", "head_comparison", "cross_detection", "tsne", "window_length", "relabel_check", "tables",
         "export"]
THRESHOLD = 0.5            # cross-detection: the natural cut-off for heads trained on 1:1 balanced sets
CROSS_VERSIONS = {"headline": False, "all_data": True}  # results/multilabel/cross_detection_{name}.csv -> all clips?
WINDOW_MODEL = "birdnet3"  # the only model here that takes longer inputs (as in experiments.window_length)
WINDOWS = {"3s": 3.0, "5s": 5.0, "10s": 10.0}
WINDOW_N = ml.HEADLINE_N  # one training size (a class with fewer clips: all of them)
WINDOW_GROUPS = {"continuous": ["device_static", "generator", "traffic", "engine", "airplane", "wind", "water"],
                 "short or intermittent": ["power_tools", "human_vocal", "gun"]}
GROUP_NAMES = {"impulsive": "Impulsive", "animal": "Animal sounds", "other": "Other / none"}
FINAL = DATA / "final"
N_BOOT = ml.N_BOOT
PAIR = ("#315CA0", "#D19846")  # two conditions in one panel: Perch 2.0's and Perch v8's validated colours


def models_of(cfg) -> list[str]:
    return [m for m in MODELS if m in cfg.models]


def pairs(clips, files) -> list[tuple[str, str]]:
    """(folder, file name) of each clip, for core.embeddings.get_embeddings with data_path = ROOT."""
    return [(clips.at[f, "audio_dir"], f) for f in files]


# ── Saturation and head comparison ────────────────────────────────────────────

def saturation(cfg, d, out):
    """experiments.multilabel's binary detectors (N = 5-160) plus zero-shot AUC on each class's binary test set."""
    path = out / "saturation_auc_by_n.csv"  # rebuilt every time: the binary detectors may have new sizes
    auc = pd.read_csv(out / "binary_auc_by_n.csv")
    rows = []
    for model in models_of(cfg):
        wanted = {c: w for c in ml.CLASSES if (w := cfg.zero_shot_labels.get(c, {}).get(model))}
        if not wanted:
            continue
        files = sorted({f for c in wanted for f in d["splits"][c].test_files})
        table = get_embeddings(model, pairs(d["clips"], files), ROOT, cfg.embeddings_path)
        if not table.labels:
            continue
        for c, labels in wanted.items():
            s = d["splits"][c]
            scores = zero_shot_scores(np.asarray(table.scores)[table.rows(s.test_files)],
                                      match_labels(table.labels, labels))
            rows.append({"class": c, "model": model, "training_size": 0, "test_size_per_class": len(s.test_pos),
                         "low_sample": c in d["partition"].low_sample, "test_auc_n": 1,
                         "test_auc_mean": round(roc_auc_score(s.test_labels, scores), 4)})
            print(f"  zero-shot {model:9s} {c:14s} ({', '.join(labels)}): AUC {rows[-1]['test_auc_mean']:.3f}")
    pd.concat([auc, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
    print(f"Written: {path}")


def head_comparison(cfg, d, out):
    """Linear probe on the binary detectors' exact draws and test clips (experiments.linear_probe's method)."""
    path = out / "linear_probe.csv"
    saved = pd.read_csv(path) if path.exists() else None
    done = set() if saved is None else set(zip(saved["class"], saved.model, saved.training_size))
    todo = [(m, c, n) for m in models_of(cfg) for c, s in d["splits"].items() for n in cfg.training_sizes
            if n <= s.max_n and (c, m, n) not in done]
    if not todo:
        print(f"head comparison: done (delete {path.name} to rerun)")
        return
    auc = pd.read_csv(out / "binary_auc_by_n.csv")
    files = sorted({f for s in d["splits"].values() for f in s.files})
    rows = [] if saved is None else saved.to_dict("records")
    for model in sorted({m for m, _, _ in todo}, key=list(MODELS).index):
        table = get_embeddings(model, pairs(d["clips"], files), ROOT, cfg.embeddings_path)
        E = np.ascontiguousarray(table.emb)
        for c, s in d["splits"].items():
            mlp = auc[(auc["class"] == c) & (auc.model == model)].set_index("training_size")
            test_rows = table.rows(s.test_files)
            for n in cfg.training_sizes:
                if (model, c, n) not in todo:
                    continue
                aucs = [linear_probe_auc(E, table.rows(f), lab, test_rows, s.test_labels)
                        for f, lab in s.draws(n, cfg.random_seeds)]
                rows.append({"class": c, "model": model, "training_size": n,
                             "low_sample": c in d["partition"].low_sample, "linear_auc_mean": np.mean(aucs),
                             "linear_ci_95": 1.96 * np.std(aucs, ddof=1) / np.sqrt(len(aucs)),
                             "mlp_auc_mean": mlp.loc[n, "test_auc_mean"], "mlp_ci_95": mlp.loc[n, "test_auc_ci_95"]})
        print(f"[{model}] linear probe done", flush=True)
    pd.DataFrame(rows).sort_values(["class", "model", "training_size"]).round(4).to_csv(path, index=False)
    print(f"Written: {path}")


# ── Cross-detection ───────────────────────────────────────────────────────────

def cross_sizes(cfg, d, all_data: bool) -> dict:
    """Training clips per class: all of them, or headline_n (or the largest training size the class reaches)."""
    if all_data:
        return {c: s.max_n for c, s in d["splits"].items()}
    return {c: min(cfg.headline_n, max([n for n in cfg.training_sizes if n <= s.max_n], default=0))
            for c, s in d["splits"].items()}


def cross_detection(cfg, d, out, all_data: bool):
    name = "all_data" if all_data else "headline"
    path = out / f"cross_detection_{name}.csv"
    sizes = cross_sizes(cfg, d, all_data)
    if path.exists():
        saved = pd.read_csv(path).drop_duplicates("detector").set_index("detector").detector_n.to_dict()
        if saved == sizes:
            print(f"cross-detection ({name}): done (delete {path.name} to rerun)")
            return
        print(f"cross-detection ({name}): training sizes changed, rerunning")
    clips, test = d["clips"], d["test_files"]
    y = d["labels"].loc[test, ml.CLASSES].to_numpy()
    groups = clips.loc[test, "group"].to_numpy()
    draws = {c: d["splits"][c].draws(sizes[c], cfg.random_seeds) for c in ml.CLASSES}
    files = sorted(set(test) | {f for dr in draws.values() for fs, _ in dr for f in fs})
    rows = []
    for model in models_of(cfg):
        table, X = ml.embed(model, clips, files, cfg)
        test_rows = table.rows(test)
        for i, c in enumerate(ml.CLASSES):
            dr = draws[c]
            heads = train_heads(X, [table.rows(f) for f, _ in dr], [lab for _, lab in dr],
                                batch_size=cfg.batch_size, n_epochs=cfg.n_epochs, seed=sizes[c])
            fired = predict_heads(heads, X, test_rows)[:, :, 1] >= THRESHOLD  # seeds x test clips
            columns = [(t, (y[:, j] == 1) & ((y[:, i] == 0) | (i == j))) for j, t in enumerate(ml.CLASSES)]
            columns += [(g, groups == g) for g in ml.NOISE_GROUPS]
            for t, cols in columns:
                rows.append({"model": model, "detector": c, "detector_n": sizes[c], "test_class": t,
                             "test_n": int(cols.sum()),
                             "detection_rate": float(fired[:, cols].mean()) if cols.any() else np.nan})
        del X
        print(f"[{model}] cross-detection ({name}) done", flush=True)
    pd.DataFrame(rows).round(4).to_csv(path, index=False)
    print(f"Written: {path}")


def plot_cross_detection(cfg, out, figs, all_data: bool):
    name = "all_data" if all_data else "headline"
    path = out / f"cross_detection_{name}.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    models = [m for m in MODELS if m in set(df.model)]
    columns = ml.CLASSES + ml.NOISE_GROUPS
    diag = df[df.detector == df.test_class].drop_duplicates("test_class").set_index("test_class").test_n
    groups_n = df[df.test_class.isin(ml.NOISE_GROUPS)].drop_duplicates("test_class").set_index("test_class").test_n
    det_n = df.drop_duplicates("detector").set_index("detector").detector_n
    info = json.loads((out / "classes.json").read_text())
    low = set(info["low_sample"])
    names = [class_name(c) + ("*" if c in low else "") for c in ml.CLASSES]
    xlabels = [f"{nm} ({diag[c]})" for nm, c in zip(names, ml.CLASSES)] + \
              [f"{GROUP_NAMES[g]} ({groups_n[g]})" for g in ml.NOISE_GROUPS]
    ylabels = [f"{nm} (N={det_n[c]})" if all_data or det_n[c] != cfg.headline_n else nm
               for nm, c in zip(names, ml.CLASSES)]
    n_cols = min(3, len(models))
    with plt.rc_context(PANEL_STYLE):
        fig, axes = panel_grid(len(models), 5.8, 5.3)
        n_rows = -(-len(models) // n_cols)
        for k, (ax, model) in enumerate(zip(axes, models)):
            m = df[df.model == model].pivot(index="detector", columns="test_class", values="detection_rate")
            im = draw_matrix(ax, m.reindex(index=ml.CLASSES, columns=columns).to_numpy(), fontsize=5, diagonal_lw=1.5)
            ax.axvline(len(ml.CLASSES) - 0.5, color="white", lw=3)
            ax.set_xticks(range(len(columns)), xlabels, rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(ml.CLASSES)), ylabels if k % n_cols == 0 else [""] * len(ml.CLASSES),
                          fontsize=6.5)
            if k % n_cols == 0:
                ax.set_ylabel("Binary detector" + (" (training clips per class)" if all_data else ""), fontsize=8)
            if k // n_cols == n_rows - 1:
                ax.set_xlabel("Test clips of (n)", fontsize=8)
            ax.set_title(model_name(model), fontsize=9, fontweight="bold")
        trained = "all training clips per class" if all_data else f"N = {cfg.headline_n} training clips per class"
        fig.suptitle(f"Binary cross-detection, final dataset ({trained}; detected = p \u2265 {THRESHOLD})\nOff the "
                     "diagonal, only test clips without the detector's class count" + ("; * fewer than 90 clips"
                                                                                        if low else ""), fontsize=9.5)
        fig.colorbar(im, ax=axes[:len(models)].tolist(), shrink=0.5,
                     label="Proportion detected; diagonal = recall, mean of 10 draws")
        save(fig, figs / ("cross_detection_all_data" if all_data else "cross_detection"))


# ── t-SNE ─────────────────────────────────────────────────────────────────────

def tsne(cfg, d, out, perplexity: int = 30, seed: int = 0):
    """2-D t-SNE of each model's test-clip embeddings (clips with one class or none), as experiments.multiclass."""
    test = d["test_files"]
    n_cls = d["labels"].loc[test, ml.CLASSES].sum(axis=1).to_numpy()
    keep = [f for f, k in zip(test, n_cls) if k <= 1]
    for model in models_of(cfg):
        path = out / f"tsne_{model}.npz"
        if path.exists():
            continue
        table = get_embeddings(model, pairs(d["clips"], keep), ROOT, cfg.embeddings_path)
        emb = np.asarray(table.emb)[table.rows(keep)]
        xy = TSNE(n_components=2, perplexity=min(perplexity, len(emb) - 1), random_state=seed,
                  max_iter=1000).fit_transform(emb)
        lab = d["labels"].loc[keep, ml.CLASSES].to_numpy()
        np.savez(path, xy=xy, files=np.array(keep), cls=np.where(lab.any(axis=1), lab.argmax(axis=1), -1))
        print(f"  t-SNE {model}: {len(keep)} test clips")


def plot_tsne(out, figs):
    models = [m for m in MODELS if (out / f"tsne_{m}.npz").exists()]
    if not models:
        return
    with plt.rc_context(PANEL_STYLE):
        fig, axes = panel_grid(len(models), 3.4, 3.4)
        for ax, model in zip(axes, models):
            z = np.load(out / f"tsne_{model}.npz")
            xy, cls = z["xy"], z["cls"]
            ax.scatter(*xy[cls == -1].T, color="#c4c4c4", s=8, linewidths=0, label="None of the classes")
            for i, c in enumerate(ml.CLASSES):
                pts = xy[cls == i]
                if len(pts):
                    ax.scatter(*pts.T, color=CLASS_COLORS[i], s=10, alpha=0.75, linewidths=0, label=class_name(c))
                    ax.scatter(*pts.mean(axis=0), color=CLASS_COLORS[i], marker="*", s=140, edgecolors="white",
                               linewidths=0.8, zorder=5)
            ax.set_title(model_name(model), fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, markerscale=2,
                   title="Test clips with exactly one class (coloured) or none (gray); clips with 2+ classes not "
                         "shown. ★ = class centroid", title_fontsize=8)
        save(fig, figs / "tsne_embeddings")


# ── Window length ─────────────────────────────────────────────────────────────

def window_clips(clips) -> dict:
    """{clip_id: {window: (folder, file name)}} for the clips that have all three windows: API clips (3 s clip +
    data/final/windows/{5s,10s}/) and old clips (data/final/windows/{w}/{class}/, else the paper's data/windows/)."""
    old = {}
    for root in (DATA / "windows", FINAL / "windows"):  # the final dataset's own cut wins
        if (root / "manifest.csv").exists():
            for r in pd.read_csv(root / "manifest.csv").itertuples():
                old[r.clip_id + ".wav"] = {w: (str((root / w / r.common_name).relative_to(ROOT)), r.clip_id + ".wav")
                                           for w in WINDOWS}
    found = {}
    for f, r in clips.iterrows():
        if r.source == "api":
            paths = {"3s": (r.audio_dir, f), **{w: (f"data/final/windows/{w}", f) for w in ("5s", "10s")}}
        elif f in old:
            paths = old[f]
        else:
            continue
        if all((ROOT / a / b).is_file() for a, b in paths.values()):
            found[f] = paths
    return found


def window_design(cfg, d, available: set) -> dict:
    """Binary splits on the shared partition, restricted to clips with all three windows."""
    labels, part = d["labels"], d["partition"]
    rarest_first = sorted(ml.CLASSES, key=lambda c: (labels[c].sum(), c))
    classes_of = {f: [c for c in rarest_first if row[c]] for f, row in labels.iterrows()}
    keep = lambda lists: {c: [f for f in fs if f in available] for c, fs in lists.items()}  # noqa: E731
    wpart = replace(part, test_clips=keep(part.test_clips), train_clips=keep(part.train_clips))
    return {c: ml.ml_binary_split(wpart, c, labels, classes_of, cfg.split_seed) for c in ml.CLASSES
            if wpart.test_clips.get(c) and wpart.train_clips.get(c)}


def window_n(split) -> int:
    """The window experiment's one training size: WINDOW_N, or all of a smaller class's training clips."""
    return min(WINDOW_N, split.max_n)


def window_length(cfg, d, out):
    found = window_clips(d["clips"])
    api_5 = len(list((FINAL / "windows" / "10s").glob("api_*.wav")))
    if not api_5:
        print("window length: no API windows yet (pixi run -e annotate python -m scripts.cut_api_clips --seconds "
              "5, then --seconds 10); skipped")
        return
    splits = window_design(cfg, d, set(found))
    group_of = {c: g for g, cs in WINDOW_GROUPS.items() for c in cs}
    print(f"window length: {len(found)} clips with all three windows; per class test / training clips (N): "
          + ", ".join(f"{c} {len(s.test_pos)}/{len(s.train_pos)} ({window_n(s)})" for c, s in splits.items()))
    needed = set()
    for s in splits.values():
        needed |= set(s.test_files) | {f for files, _ in s.draws(window_n(s), cfg.random_seeds) for f in files}
    needed = sorted(needed)
    wout = out / "window_length"
    for w, seconds in WINDOWS.items():
        # a class is (re)run when its saved runs are not exactly its one training size
        todo = [c for c in splits if (r := load_runs(wout / "runs" / w, c)) is None
                or set(r.training_size) != {window_n(splits[c])}]
        if not todo:
            print(f"[{w}] done")
            continue
        print(f"\n[{w}] {seconds:g} s windows, {len(needed)} clips")
        table = get_embeddings(WINDOW_MODEL, [found[f][w] for f in needed], ROOT,
                               cfg.embeddings_path / "windows_final" / w, clip_seconds=seconds)
        X = torch.from_numpy(np.ascontiguousarray(table.emb)).to(torch_device())
        for c in todo:
            rows, preds = run_class(c, WINDOW_MODEL, X, table, splits[c], [window_n(splits[c])], cfg,
                                    low_sample=c in d["partition"].low_sample)
            save_csv(preds, wout / "predictions" / w / f"{c}_{WINDOW_MODEL}.csv.gz")
            save_csv(rows, wout / "runs" / w / f"{c}_{WINDOW_MODEL}.csv")
        del X
    frames = [aggregate(runs).assign(window=w, group=group_of[c])
              for w in WINDOWS for c in splits if (runs := load_runs(wout / "runs" / w, c)) is not None]
    pd.concat(frames).to_csv(wout / "auc_by_n.csv", index=False)
    window_ci(d, splits, wout)
    print(f"Written: {wout / 'auc_by_n.csv'}, {wout / 'auc_ci.csv'}")


def window_ci(d, splits, wout, seed: int = 0):
    """95% CIs for the window figure by resampling test recordings (N_BOOT times): per class and window, the AUC
    averaged over the 10 draws in each resample; per group, the mean over its classes at N = WINDOW_N (each class's
    recordings resampled on their own). The draws barely differ when N is close to a class's training clips, so
    their spread would understate the uncertainty."""
    recording = d["clips"].recording
    rows, boot = [], {}
    for w in WINDOWS:
        for c, s in splits.items():
            pred = pd.read_csv(wout / "predictions" / w / f"{c}_{WINDOW_MODEL}.csv.gz")
            P = pred.pivot(index="random_seed", columns="filename", values="score")[s.test_files].to_numpy()
            y = np.array(s.test_labels)
            recs = recording.loc[s.test_files].to_numpy()
            members = [np.flatnonzero(recs == r) for r in np.unique(recs)]
            rng = np.random.default_rng([seed, list(WINDOWS).index(w), ml.CLASSES.index(c)])
            b = np.empty(N_BOOT)
            for i in range(N_BOOT):
                idx = np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))])
                b[i] = np.nanmean([ml._auc(y[idx], p[idx]) for p in P])
            boot[w, c] = b
            point = np.mean([ml._auc(y, p) for p in P])
            rows.append({"name": c, "kind": "class", "window": w, "n": window_n(s), "test_n": len(s.test_pos),
                         "auc": point, "lo": np.nanpercentile(b, 2.5), "hi": np.nanpercentile(b, 97.5)})
        for g, cs in WINDOW_GROUPS.items():
            members_ = [c for c in cs if c in splits and window_n(splits[c]) == WINDOW_N]
            b = np.mean([boot[w, c] for c in members_], axis=0)
            point = np.mean([r["auc"] for r in rows if r["window"] == w and r["name"] in members_])
            rows.append({"name": g, "kind": "group", "window": w, "n": WINDOW_N, "test_n": len(members_),
                         "auc": point, "lo": np.nanpercentile(b, 2.5), "hi": np.nanpercentile(b, 97.5)})
    pd.DataFrame(rows).round(4).to_csv(wout / "auc_ci.csv", index=False)


def plot_window_length(out, figs):
    path = out / "window_length" / "auc_ci.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    secs = list(WINDOWS.values())
    color = "#104281"  # one condition per panel: the blue ramp's dark step
    panels = []
    for group, classes in WINDOW_GROUPS.items():
        present = [c for c in classes if c in set(df.name)]
        for c in present:
            r = df[df.name == c]
            n, test_n = int(r.n.iloc[0]), int(r.test_n.iloc[0])
            panels.append((f"{class_name(c)} (test n={test_n}" + (f", N = {n})" if n != WINDOW_N else ")"), r, False))
        g = df[df.name == group]
        k = int(g.test_n.iloc[0])
        left_out = [class_name(c) for c in present if int(df[df.name == c].n.iloc[0]) != WINDOW_N]
        panels.append((f"{group.capitalize()}: mean of {k}" + (f" (not {', '.join(left_out)})" if left_out else ""),
                       g, True))
    n_cols = 4
    n_rows = -(-len(panels) // n_cols)
    with plt.rc_context(PANEL_STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 2.8 * n_rows), sharey=True,
                                 constrained_layout=True, squeeze=False)
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
        for ax, (title, r, is_mean) in zip(axes.flat, panels):
            r = r.set_index("window").reindex(list(WINDOWS))
            ax.fill_between(secs, r.lo, r.hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(secs, r.auc, marker="o", color=color, linewidth=2, markeredgecolor="white")
            ax.set_title(title, color=INK, fontweight="bold" if is_mean else "semibold", fontsize=9)
            ax.set_xticks(secs, [f"{s:g} s" for s in secs])
            ax.axhline(0.5, color=INK_MUTED, linestyle=":", linewidth=1)
            style_axes(ax)
        for row in axes:
            row[0].set_ylabel("Test ROC-AUC", color=INK)
        fig.suptitle(f"{model_name(WINDOW_MODEL)} input window, final dataset: test AUC by window length (binary "
                     f"detectors, N = {WINDOW_N} clips per class, mean of 10 draws; shaded = 95% CI from resampling "
                     "test recordings)", color=INK, fontweight="semibold", fontsize=9.5)
        save(fig, figs / "window_size", facecolor="white")


# ── Relabelling check ─────────────────────────────────────────────────────────

ONE_LABEL, ALL_LABELS = "one label per clip", "every sound labelled"


def one_label(d) -> pd.Series:
    """Each clip's single label, as a single-label dataset would have it: the class it was collected for (the class
    searched for in the API, or the old dataset's label) when the clip has it, else its rarest class; 'noise' if it
    has none. Other sounds in the clip are ignored."""
    clips, labels = d["clips"], d["labels"]
    rarest_first = sorted(ml.CLASSES, key=lambda c: (labels[c].sum(), c))
    out = {}
    for f, row in labels.iterrows():
        have = [c for c in rarest_first if row[c]]
        collected = clips.at[f, "detected_label"]
        out[f] = collected if collected in have else (have[0] if have else "noise")
    return pd.Series(out)


def one_label_splits(cfg, d, primary: pd.Series) -> dict:
    """Binary splits with one label per clip, on the same test and training recordings: positives = clips labelled
    the class, negatives = clips labelled something else (they may contain the class)."""
    test_set = set(d["test_files"])
    names = [*ml.CLASSES, "noise"]
    lists = {test: {c: sorted(f for f in primary.index[primary == c] if (f in test_set) == test) for c in names}
             for test in (True, False)}
    part = replace(d["partition"], test_clips=lists[True], train_clips=lists[False])
    labels = pd.DataFrame({c: (primary == c).astype(int) for c in ml.CLASSES})
    classes_of = {f: ([c] if c != "noise" else []) for f, c in primary.items()}
    return {c: ml.ml_binary_split(part, c, labels, classes_of, cfg.split_seed) for c in ml.CLASSES}


def relabel_check(cfg, d, out):
    """Binary detectors at N = HEADLINE_N trained with each labelling and tested with each: per class and model, the
    AUC (mean and 95% CI over the 10 draws), and how many negatives actually contain the class."""
    path = out / "relabel_check.csv"
    if path.exists():
        print(f"relabel check: done (delete {path.name} to rerun)")
        return
    labels = d["labels"]
    one = one_label_splits(cfg, d, one_label(d))
    splits = {ALL_LABELS: d["splits"], ONE_LABEL: one}
    sizes = {c: min(cfg.headline_n, d["splits"][c].max_n, one[c].max_n) for c in ml.CLASSES}
    draws = {k: {c: sp[c].draws(sizes[c], cfg.random_seeds) for c in ml.CLASSES} for k, sp in splits.items()}
    files = sorted({f for sp in splits.values() for s in sp.values() for f in s.test_files}
                   | {f for dr in draws.values() for cd in dr.values() for fs, _ in cd for f in fs})
    rows = []
    for model in models_of(cfg):
        table, X = ml.embed(model, d["clips"], files, cfg)
        for c in ml.CLASSES:
            for train_name, dr in draws.items():
                heads = train_heads(X, [table.rows(f) for f, _ in dr[c]], [lab for _, lab in dr[c]],
                                    batch_size=cfg.batch_size, n_epochs=cfg.n_epochs, seed=sizes[c])
                leaked = np.mean([labels.loc[[f for f, l in zip(fs, lab) if l == 0], c].mean() for fs, lab in dr[c]])
                for test_name, sp in splits.items():
                    s = sp[c]
                    scores = predict_heads(heads, X, table.rows(s.test_files))[:, :, 1]
                    aucs = [roc_auc_score(s.test_labels, p) for p in scores]
                    neg = [f for f, l in zip(s.test_files, s.test_labels) if l == 0]
                    rows.append({"model": model, "class": c, "n": sizes[c], "training": train_name, "test": test_name,
                                 "auc_mean": np.mean(aucs), "auc_ci_95": 1.96 * np.std(aucs, ddof=1) / np.sqrt(len(aucs)),
                                 "test_pos": len(s.test_pos), "test_neg": len(neg),
                                 "test_neg_with_class": float(labels.loc[neg, c].mean()),
                                 "train_neg_with_class": float(leaked)})
        del X
        print(f"[{model}] relabel check done", flush=True)
    df = pd.DataFrame(rows).round(4)
    df.to_csv(path, index=False)
    relabel_report(d, df, out)
    print(f"Written: {path}, {out / 'relabel_check.md'}")


def relabel_report(d, df, out):
    """relabel_check.md: the AUC table (mean over models) and each old clip's old label against its new labels."""
    m = df.groupby(["class", "training", "test"]).auc_mean.mean().unstack(["training", "test"])
    leak = df[df.training == ONE_LABEL].groupby("class")[["train_neg_with_class"]].mean()
    test_leak = df[df.test == ONE_LABEL].groupby("class").test_neg_with_class.first()
    lines = ["### What labelling every sound did (binary detectors, N = 60 clips per class; gun: all its clips)", "",
             "Mean AUC over the 6 embedding models (10 draws each). *One label per clip*: each clip keeps only the class "
             "it was collected for (the class searched for in the API, or the old dataset's label), so a clip of "
             "another class with this class in the background can be a negative, as in a single-label dataset. "
             "*Every sound labelled*: the final dataset; negatives never contain the class.", "",
             "| Class | Trained and tested with every sound labelled | Trained with one label, tested with every sound "
             "labelled | Trained and tested with one label | One-label training negatives that contain the class | "
             "One-label test negatives that contain the class |", "|---|---|---|---|---|---|"]
    for c in [*ml.CLASSES, "mean"]:
        if c == "mean":
            r, lk, tl, name = m.mean(), leak.train_neg_with_class.mean(), test_leak.mean(), "**Mean**"
        else:
            r, lk, tl, name = m.loc[c], leak.at[c, "train_neg_with_class"], test_leak[c], class_name(c)
        lines.append(f"| {name} | {r[(ALL_LABELS, ALL_LABELS)]:.3f} | {r[(ONE_LABEL, ALL_LABELS)]:.3f} | "
                     f"{r[(ONE_LABEL, ONE_LABEL)]:.3f} | {lk:.0%} | {tl:.0%} |")
    by_model = df.groupby(["model", "training", "test"]).auc_mean.mean().unstack(["training", "test"])
    lines += ["", "By embedding model (mean over classes):", "",
              "| Model | Every sound labelled | One label, tested with every sound labelled | One label, tested with "
              "one label |", "|---|---|---|---|"]
    for model in [mm for mm in MODELS if mm in by_model.index]:
        r = by_model.loc[model]
        lines.append(f"| {model_name(model)} | {r[(ALL_LABELS, ALL_LABELS)]:.3f} | {r[(ONE_LABEL, ALL_LABELS)]:.3f} | "
                     f"{r[(ONE_LABEL, ONE_LABEL)]:.3f} |")
    # Old clips: old label -> new labels
    clips, labels = d["clips"], d["labels"]
    old = clips[clips.source == "old"]
    lines += ["", "### The old clips: old label against the labels after relabelling", "",
              f"{len(old)} old clips are in the final dataset (the rest of the 6,547 were left out by the sampling caps "
              "before relabelling). Every sound heard in them was labelled.", "",
              "| Old label | Clips kept | Still have it | Also have another class | Lost it: now |", "|---|---|---|---|---|"]
    for lab, g in sorted(old.groupby("detected_label"), key=lambda kv: -len(kv[1])):
        if lab not in ml.CLASSES:
            continue
        lab_rows = labels.loc[g.index]
        still = lab_rows[lab] == 1
        other = lab_rows.drop(columns=lab).sum(axis=1) > 0
        lost = lab_rows[~still]
        now = pd.Series([";".join(class_name(c) for c in ml.CLASSES if r[c]) or "none of the classes"
                         for _, r in lost.iterrows()], dtype=object).value_counts()
        lines.append(f"| {class_name(lab)} | {len(g)} | {int(still.sum())} | {int((still & other).sum())} | "
                     + (", ".join(f"{k} {v}" for k, v in now.items()) or "–") + " |")
    animals = old[~old.detected_label.isin(ml.CLASSES)]
    gained = int((labels.loc[animals.index].sum(axis=1) > 0).sum())
    lines += ["", f"Other old clips (animals and dropped noise classes): {len(animals)}, of which {gained} turned out "
              "to contain one of the classes."]
    (out / "relabel_check.md").write_text("\n".join(lines) + "\n")


def plot_relabel_check(out, figs):
    path = out / "relabel_check.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    m = df.groupby(["class", "training", "test"]).auc_mean.mean()
    classes = [c for c in ml.CLASSES if c in set(df["class"])]
    y = np.arange(len(classes))[::-1]
    panels = [("Does labelling every sound help?\nSame test (every sound labelled), two trainings",
               [(ALL_LABELS, ALL_LABELS, "Trained with every sound labelled"),
                (ONE_LABEL, ALL_LABELS, "Trained with one label per clip")]),
              ("Does one label per clip misjudge a detector?\nSame training (one label per clip), two tests",
               [(ONE_LABEL, ALL_LABELS, "Tested with every sound labelled"),
                (ONE_LABEL, ONE_LABEL, "Tested with one label per clip")])]
    with plt.rc_context(PANEL_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True, constrained_layout=True)
        for ax, (title, pair) in zip(axes, panels):
            a = [m[c, pair[0][0], pair[0][1]] for c in classes]
            b = [m[c, pair[1][0], pair[1][1]] for c in classes]
            ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#c4c4c4", lw=2, zorder=1)
            for vals, (_, _, label), color in zip((a, b), pair, PAIR):
                ax.scatter(vals, y, s=46, color=color, edgecolors="white", linewidths=0.8, zorder=3, label=label)
            ax.set_yticks(y, [class_name(c) for c in classes])
            ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
            ax.set_xlabel("Test ROC-AUC, mean of the 6 embedding models")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5, frameon=False)
            style_axes(ax)
        fig.suptitle(f"Binary detectors at N = {ml.HEADLINE_N} clips per class: one label per clip (the class it was "
                     "collected for; other sounds ignored) vs every sound labelled", fontsize=9.5, color=INK)
        save(fig, figs / "relabel_check")


# ── Tables ────────────────────────────────────────────────────────────────────

def tables(cfg, d, out):
    """data_table.md (as the paper's Table 1, plus sites) and window_table.md (as Table S3)."""
    clips, labels, part = d["clips"], d["labels"], d["partition"]
    test = clips.index.isin(d["test_files"])
    lines = ["### Clips, recordings and sites per class (final multi-label dataset)", "",
             "A clip counts for every class heard in it. Each recording is a test or a training recording, never both. "
             "Max N is the largest training size the class supports (N clips of the class + N negatives) on the grid "
             f"{', '.join(map(str, cfg.training_sizes))}. * fewer than 90 clips (low sample).", "",
             "| Class | Clips | Recordings | Sites | Test recordings / clips | Training recordings / clips | "
             "Training sites | Max N |", "|---|---|---|---|---|---|---|---|"]

    def row(name, mask, max_n=""):
        t, r = clips[mask & test], clips[mask & ~test]
        return (f"| {name} | {int(mask.sum()):,} | {clips[mask].recording.nunique():,} | {clips[mask].site.nunique()} | "
                f"{t.recording.nunique():,} / {len(t):,} | {r.recording.nunique():,} / {len(r):,} | {r.site.nunique()} | {max_n} |")

    for c in ml.CLASSES:
        s = d["splits"][c]
        max_n = max([n for n in cfg.training_sizes if n <= s.max_n], default=0)
        lines.append(row(class_name(c) + ("*" if c in part.low_sample else ""), (labels[c] == 1).to_numpy(), max_n))
    none = (labels.sum(axis=1) == 0).to_numpy()
    lines.append(row("None of the classes (negatives only)", none))
    lines.append(row("**All clips**", np.ones(len(clips), bool)))
    # Sites: test clips from sites with no training recording
    train_sites = set(clips.loc[~test, "site"])
    tclips = clips.loc[d["test_files"]]
    new_site = ~tclips.site.isin(train_sites).to_numpy()
    shared = len(set(clips.loc[test, "site"]) & train_sites)
    lines += ["", f"Sites: {clips.site.nunique()} in all; {shared} have both test and training recordings (different "
              f"recordings). {int(new_site.sum())} of the {len(tclips)} test clips come from a site with no training "
              "recording."]
    z_path = out / "predictions_birdnet_all.npz"
    if z_path.exists():
        z = np.load(z_path)
        assert list(z["files"]) == list(d["test_files"])
        y, P = z["labels"], z["scores"]

        def pooled(mask):
            yy = y[mask].ravel()
            return np.mean([ml._auc(yy, p[mask].ravel()) for p in P]), np.mean([ml._ap(yy, p[mask].ravel()) for p in P])

        a_new, p_new = pooled(new_site)
        a_old, p_old = pooled(~new_site)
        lines.append(f"BirdNET 2.4 multi-label model (all data), every class's output pooled: AUC {a_new:.2f} and AP "
                     f"{p_new:.2f} on the {int(new_site.sum())} test clips from new sites vs AUC {a_old:.2f} and AP "
                     f"{p_old:.2f} on the {int((~new_site).sum())} from sites with training recordings (too few clips "
                     "for a per-class comparison).")
    (out / "data_table.md").write_text("\n".join(lines) + "\n")

    found = window_clips(clips)
    if found:
        splits = window_design(cfg, d, set(found))
        group_of = {c: g for g, cs in WINDOW_GROUPS.items() for c in cs}
        w_lines = ["### Clips with all three windows (3, 5 and 10 s), window-length experiment", "",
                   "| Class | Group | Clips (recordings) | Test clips | Training clips | N |", "|---|---|---|---|---|---|"]
        for c, s in splits.items():
            fs = [f for f in found if labels.at[f, c]]
            w_lines.append(f"| {class_name(c)} | {group_of[c]} | {len(fs)} ({clips.loc[fs, 'recording'].nunique()}) | "
                           f"{len(s.test_pos)} | {len(s.train_pos)} | {window_n(s)} |")
        w_lines.append(f"| **All** | | {len(found):,} ({clips.loc[list(found), 'recording'].nunique():,}) | | | |")
        (out / "window_table.md").write_text("\n".join(w_lines) + "\n")
    print(f"Written: {out / 'data_table.md'}" + (f", {out / 'window_table.md'}" if found else ""))


def heatmap_summary(df) -> pd.DataFrame:
    """What experiments.saturation.plot_heatmap needs per class x model: low sample, built-in label, zero-shot AUC."""
    zs = df[df.training_size == 0].set_index(["class", "model"]).test_auc_mean
    out = df[df.training_size > 0].drop_duplicates(["class", "model"])[["class", "model", "low_sample"]].copy()
    out["low_sample"] = out.low_sample.astype(bool)
    out["zero_shot_auc"] = [zs.get((c, m), np.nan) for c, m in zip(out["class"], out.model)]
    out["label_status"] = np.where(out.zero_shot_auc.notna(), "known", "new")
    return out


# ── Export for reproduction ───────────────────────────────────────────────────

def export(cfg, d, out):
    """data/final/partition.csv (every clip) and data/final/experiments.csv.gz (every training and test set)."""
    clips, labels = d["clips"], d["labels"]
    folds = dict(zip(d["train_files"], d["folds"]))
    test_set = set(d["test_files"])
    pd.DataFrame({
        "clip_id": clips.index, "audio_path": [f"{a}/{f}" for a, f in zip(clips.audio_dir, clips.index)],
        "source": clips.source, "site": clips.site, "recording": clips.recording,
        "split": ["test" if f in test_set else "train" for f in clips.index],
        "cv_fold": [folds.get(f, "") for f in clips.index],
        "classes": [";".join(c for c in ml.CLASSES if labels.at[f, c]) for f in clips.index],
        "no_class_group": clips.group,
    }).to_csv(FINAL / "partition.csv", index=False)

    rows = []

    def add(experiment, set_, files, target="", n="", seed="", labels_=None):
        rows.extend({"experiment": experiment, "target": target, "n": n, "seed": seed, "set": set_, "clip_id": f,
                     "label": "" if labels_ is None else lab}
                    for f, lab in zip(files, labels_ if labels_ is not None else [None] * len(files)))

    # The multi-label model: one test set (every clip in the test recordings), training sets per size and seed
    add("multilabel", "test", d["test_files"])
    add("multilabel", "train", d["training"]["all"][0], n="all")
    for n in ml.SIZES:
        for seed, files in zip(cfg.random_seeds, d["training"][str(n)]):
            add("multilabel", "train", files, n=n, seed=seed)
    # Binary detectors (saturation, head comparison, cross-detection at N = 60): per class, its test set and draws
    for c, s in d["splits"].items():
        add("binary", "test", s.test_files, target=c, labels_=s.test_labels)
        for n in cfg.training_sizes:
            if n <= s.max_n:
                for seed, (files, lab) in zip(cfg.random_seeds, s.draws(n, cfg.random_seeds)):
                    add("binary", "train", files, target=c, n=n, seed=seed, labels_=lab)
        n_all = s.max_n  # cross-detection, all data (test set: the multi-label test set)
        for seed, (files, lab) in zip(cfg.random_seeds, s.draws(n_all, cfg.random_seeds)):
            add("cross_detection_all_data", "train", files, target=c, n=n_all, seed=seed, labels_=lab)
    # Window length: its own binary tasks on the clips with all three windows
    found = window_clips(clips)
    if (out / "window_length" / "auc_by_n.csv").exists():
        for c, s in window_design(cfg, d, set(found)).items():
            add("window_length", "test", s.test_files, target=c, labels_=s.test_labels)
            n = window_n(s)
            for seed, (files, lab) in zip(cfg.random_seeds, s.draws(n, cfg.random_seeds)):
                add("window_length", "train", files, target=c, n=n, seed=seed, labels_=lab)
        pd.DataFrame([{"clip_id": f, **{f"path_{w}": f"{a}/{b}" for w, (a, b) in p.items()}}
                      for f, p in sorted(found.items())]).to_csv(FINAL / "window_clips.csv", index=False)
    save_csv(rows, FINAL / "experiments.csv.gz")
    print(f"Written: {FINAL / 'partition.csv'}, {FINAL / 'experiments.csv.gz'} ({len(rows):,} rows)"
          + (f", {FINAL / 'window_clips.csv'}" if found else ""))


# ── Main ──────────────────────────────────────────────────────────────────────

def plot(cfg, out, figs):
    path = out / "saturation_auc_by_n.csv"
    if path.exists():
        df = pd.read_csv(path)
        low = set(df.loc[df.low_sample.astype(bool), "class"])
        main = [c for c in ml.CLASSES if c not in low]
        plot_curves(df, main, figs / "saturation_main", cfg.zero_shot_labels, highlight_n=cfg.headline_n)
        plot_heatmap(replace(cfg, classes=ml.CLASSES, figs_path=figs), df, heatmap_summary(df))
        if low:
            # No suptitle: the panel title already gives the class and its test n, and plot_curves places the
            # suptitle for a multi-row grid, where one panel's subtitle would collide with it
            # only the low-sample rows, so the x axis stops at the largest N these classes reach
            plot_curves(df[df["class"].isin(low)], [c for c in ml.CLASSES if c in low], figs / "saturation_low_sample",
                        cfg.zero_shot_labels)
    if (out / "linear_probe.csv").exists():
        # Only the classes that reach every N, so each point averages the same classes (the paper's plot averages
        # whichever well-sampled classes reach each N; here only 5 of the 10 reach 160)
        lp = pd.read_csv(out / "linear_probe.csv")
        full = lp.groupby("class").training_size.max() == max(cfg.training_sizes)
        plot_head_comparison(replace(cfg, figs_path=figs), lp[lp["class"].isin(full[full].index)])
    for all_data in CROSS_VERSIONS.values():
        plot_cross_detection(cfg, out, figs, all_data)
    plot_tsne(out, figs)
    plot_window_length(out, figs)
    plot_relabel_check(out, figs)


def main():
    parser = argparse.ArgumentParser(description="The paper's other experiments on the final multi-label dataset.")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--only", nargs="+", choices=STEPS, help="run only these steps (default: all)")
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from saved results")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cfg = ml.settings(load_config(args.config))
    out = cfg.results_path / ml.RESULTS
    figs = cfg.figs_path / ml.RESULTS
    if not (out / "binary_auc_by_n.csv").exists():
        sys.exit("Run experiments.multilabel first (pixi run multilabel --models ...)")
    if not args.plot:
        d = ml.design(cfg)
        steps = args.only or STEPS
        if "saturation" in steps:
            saturation(cfg, d, out)
        if "head_comparison" in steps:
            head_comparison(cfg, d, out)
        if "cross_detection" in steps:
            for all_data in CROSS_VERSIONS.values():
                cross_detection(cfg, d, out, all_data)
        if "tsne" in steps:
            tsne(cfg, d, out)
        if "window_length" in steps:
            window_length(cfg, d, out)
        if "relabel_check" in steps:
            relabel_check(cfg, d, out)
        if "tables" in steps:
            tables(cfg, d, out)
        if "export" in steps:
            export(cfg, d, out)
    plot(cfg, out, figs)


if __name__ == "__main__":
    main()
