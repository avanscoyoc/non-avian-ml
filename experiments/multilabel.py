"""Multi-label classifier on the final dataset (data/final/clips.csv from scripts/build_final_dataset.py): one MLP
head with a yes/no (sigmoid) output per class on frozen embeddings (BirdNET 2.4 by default). Clips can have several
classes or none. Decisions are in notes/final_dataset_plan.md (git-ignored).

Classes: the 10 in CLASSES (human non-vocal is labeled in the dataset but not a class here: DROPPED). Every clip is a
negative for each class it doesn't have. Clips with none of them (animals; impulsive sounds such as metal clanging,
thud, hammering, thunder and fireworks; trains, human non-vocal sounds, nothing heard) are negatives for all; their
group is reported separately (NOISE_GROUPS).

Split: whole recordings are held out, as core.data.make_partition does for the old data: 50 test clips per class,
>= 40 left for training, about half for classes with fewer than 90 clips (low sample), ~20% of the clips with no
class. The model is tested on every clip in the test recordings, so common classes get more than 50 test clips
(they ride along in recordings held out for other classes).

Training, per random seed (10):
  model, N = SIZES     about N clips of every class (20, 40, 60, 80, 160), counting every class in a clip (rarest class first, preferring
                       clips whose other classes are still short), plus N clips with none, from the training
                       recordings; all of a class's clips if it has fewer
  model, all           every clip in the training recordings
  Each output's positives are weighted by negatives / positives (pos_weight), so every class counts equally.

Evaluation (standard for detectors of rare sounds):
  threshold-free       average precision (area under the precision-recall curve; chance = the share of test clips
                       with the class) and AUC, per class and averaged over classes (mAP)
  operating points     two cut-offs per class (OPERATING_POINTS), chosen on held-out training clips: balanced (the
                       best F1: misses and false alarms weighed equally) and a precision goal (the lowest cut-off reaching
                       70% precision; below the balanced cut-off for classes whose best F1 is already above 70%
                       precision, so not always the stricter of the two). Held-out = 5-fold cross-validation by recording within the training recordings
                       (out-of-fold scores on every training-recording clip, at their natural mix). The test clips
                       never choose a cut-off; precision and recall at the cut-offs are then measured on them. No
                       fixed score cut-off (0.5, 0.7): pos_weight shifts the scores, so a fixed score means
                       different things for different classes
  uncertainty          95% CI by resampling the test recordings (N_BOOT), for the all-data model; 10 seeds for the
                       training draws
Headline N (HEADLINE_N = 60): every figure that compares models, classes or classifiers fairly uses the same N,
  the largest that all 9 well-sampled classes reach (engine has 65 training clips); gun (20) is the low-sample class,
  at its largest N. It is added to config.yaml's training sizes for this dataset only (settings()).
Comparisons:
  binary 1:1           the saturation experiment's balanced detectors (training_sizes + HEADLINE_N): N clips of the
                       class + N without it, equally from each other class and the clips with none
  separate detectors   one single-output head per class on the same "all" training set and weighting: the only
                       difference from the model is that the model shares one network across classes

Outputs in results/multilabel/:
  split.csv                          every clip: test or training recording, classes, no-class group
  {model}.csv                        the model, per training (SIZES, all) x seed x class: AUC on the class's binary
                                     test set and on all test clips, AP, cut-offs and test precision/recall at
                                     each precision target
  separate_{model}.csv               the separate detectors (AUC and AP)
  predictions_{model}_{training}.npz test scores (seeds x clips x classes), cut-offs, labels, file names
  detection_{model}_{training}.npz   detection matrix counts per seed at each operating point (hits_<op>, totals_<op>)
  bootstrap_{model}.csv              95% CIs (test recordings resampled) for the all-data model
  binary_runs_{model}.csv, binary_predictions_{model}.csv.gz, binary_auc_by_n.csv   balanced binary detectors
  summary.csv                        mean and SD over seeds per model x training x class (+ "mean" rows)
  precision_recall.md                the all-data model per class: AP, AUC, precision and recall at the cut-offs
  classes.json
Figures in figs/multilabel/ (the paper's names where the paper has the figure):
  precision_recall_curves    per class: each embedding's precision-recall curve at N = 60 (mean of seeds), chance
  binary_vs_multiclass_auc   paper Figure 6: binary detector at N = 60 vs the multi-label model at N = 60, AUC on
                             the same test clips
  confusion_matrices         paper Figure 4: each embedding's multi-label model at N = 60, detection matrix at the
                             balanced cut-off: rows are true classes and the no-class groups, columns the outputs;
                             off the diagonal only clips without the column's class count, so a clip that has both
                             is never an error
  annotations_per_class      rule of thumb, every model: the model trained on 20, 40, 60, 80 or 160 annotations
                             per class; a class is shown only at sizes it has enough training clips for
  The final model (all data), for sharing:
  final_model_confusion_matrix      BirdNET 2.4 trained on all training recordings: the detection matrix plus each
                                    output's precision (table: precision_recall.md)
  precision_recall_curves_all_data  as precision_recall_curves, every embedding trained on all training recordings
  separate_vs_multilabel_all_data   separate detectors vs the model (both all data): AUC on the same test clips

Usage:
    pixi run python -m experiments.multilabel --dry-run    # split audit only (no audio needed)
    pixi run multilabel                                    # train what's missing (BirdNET 2.4), then plot
    pixi run python -m experiments.multilabel --plot
"""
import argparse
import json
import math
import random
import sys
import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from core.binary import aggregate, run_class, save_csv
from core.config import load_config
from core.data import Split, _balanced_sample, make_partition, print_split_audit
from core.embeddings import get_embeddings
from core.encoders import MODEL_NAMES, torch_device
from core.heads import predict_heads, train_heads
from core.paths import CONFIG, DATA, ROOT
from core.plotting import (CLASS_COLORS, INK, INK_MUTED, INK_SECONDARY, MODELS, PANEL_STYLE, class_name, draw_matrix,
                           model_name, panel_grid, save, style_axes)

DATASET = DATA / "final" / "clips.csv"
CLASSES = ["device_static", "generator", "traffic", "engine", "power_tools", "human_vocal", "airplane", "gun",
           "wind", "water"]  # the paper's order
DROPPED = ["human_non_vocal"]  # labeled in the dataset, not a class here (decision 27): its clips count as clips of
                               # their other classes, or as clips with none
IMPULSIVE = ["metal_clanging", "thud", "fireworks", "siren", "thunder"]  # dropped classes: impulsive negatives
IMPULSIVE_NOTES = ["hammering"]
NOISE_GROUPS = ["impulsive", "animal", "other"]  # clips with none of the classes, reported separately
HEADLINE_N = 60  # every fair comparison: the largest N all 9 well-sampled classes reach (engine has 65 training
                 # clips); gun (20) is the low-sample class, at its largest N
SIZES = [20, 40, HEADLINE_N, 80, 160]  # rule of thumb: annotated clips per class
TRAINING = [*map(str, SIZES), "all"]
OPERATING_POINTS = {"f1": "balanced (best F1)",  # per-class cut-offs chosen on held-out training clips: misses
                    "p70": "70% precision"}       # and false alarms weighed equally; or a precision goal
                                                  # (for maps of where noise occurs)
CV_FOLDS = 5                   # cross-validation by recording within the training recordings, for the cut-offs
N_BOOT = 1000                  # test-recording resamples for the 95% CIs
MODEL_DEFAULT = ["birdnet"]
RESULTS = "multilabel"
OP_KEYS = list(OPERATING_POINTS)
METRICS = ["auc_binary_set", "auc_all", "ap_all", "prevalence",
           *[f"{m}_{k}" for k in OP_KEYS for m in ("cutoff", "precision", "recall")]]


def settings(cfg):
    """config.yaml's settings with this dataset's headline N, which also joins the binary training sizes (config.yaml
    itself stays as the paper's)."""
    return replace(cfg, headline_n=HEADLINE_N, training_sizes=sorted({*cfg.training_sizes, HEADLINE_N}))


# ── Data and split ────────────────────────────────────────────────────────────

def load_clips() -> pd.DataFrame:
    """The final dataset indexed by clip_id, with each no-class clip's group (impulsive, animal or other)."""
    clips = pd.read_csv(DATASET).set_index("clip_id")
    others = clips.other_labels.fillna("")
    impulsive = (clips[IMPULSIVE].sum(axis=1) > 0) | others.str.contains("|".join(IMPULSIVE_NOTES))
    clips["group"] = np.where(impulsive, "impulsive", np.where(clips.negative_group == "animal", "animal", "other"))
    clips.loc[clips[CLASSES].sum(axis=1) > 0, "group"] = ""
    print(f"{DATASET.relative_to(ROOT)}: {len(clips)} clips, {int((clips.group != '').sum())} with none of the "
          f"{len(CLASSES)} classes, {int((~clips.reviewed).sum())} not reviewed")
    return clips


def manifest(clips: pd.DataFrame) -> pd.DataFrame:
    """One row per clip x class it has; clips with none are one negative pool, 'noise'."""
    rows = [pd.DataFrame({"cls": c, "filename": clips.index[clips[c] == 1]}) for c in CLASSES]
    rows.append(pd.DataFrame({"cls": "noise", "filename": clips.index[clips.group != ""]}))
    m = pd.concat(rows, ignore_index=True)
    return m.assign(source=clips.loc[m.filename, "recording"].to_numpy())


def negative_pools(lists: dict, target: str, classes_of: dict) -> dict:
    """Clips in `lists` (class -> clips) without the target, each in one pool: its rarest other class, or 'noise'.
    `classes_of`: each clip's classes, rarest first."""
    pools = {}
    for f in sorted({f for d, fs in lists.items() if d != target for f in fs}):
        if target not in classes_of[f]:
            others = [c for c in classes_of[f] if c != target]
            pools.setdefault(others[0] if others else "noise", []).append(f)
    return pools


def ml_binary_split(partition, target, labels, classes_of, seed) -> Split:
    """core.data.binary_split for multi-label clips: negatives never contain the target."""
    rng = random.Random(f"{seed}-{target}")
    test_pos, train_pos = partition.test_clips[target], partition.train_clips[target]
    test_neg = _balanced_sample(negative_pools(partition.test_clips, target, classes_of), len(test_pos), rng)
    train_neg = _balanced_sample(negative_pools(partition.train_clips, target, classes_of), len(train_pos), rng)
    assert not labels.loc[test_neg + train_neg, target].any(), f"{target}: a negative contains the class"
    test_recs = {partition.source[f] for f in test_pos + test_neg}
    assert not test_recs & {partition.source[f] for f in train_pos + train_neg}, f"{target}: recording overlap"
    assert not test_recs - partition.test_recordings, f"{target}: test clip outside the test recordings"
    return Split(target, train_pos, train_neg, test_pos, test_neg, len(test_recs))


def quota_draw(pool: list[str], clips, classes_of: dict, rarest_first: list[str], n: int, seed: int) -> list[str]:
    """About n clips of every class from `pool`, counting every class in a clip, plus n clips with none (spread
    equally over the no-class groups). Rarest class first; among its clips, those whose other classes have fewest
    already at n come first (random order otherwise), so common classes overshoot as little as possible."""
    rng = random.Random(f"{seed}-{n}")
    order = list(pool)
    rng.shuffle(order)
    count, chosen = dict.fromkeys(CLASSES, 0), set()
    for c in rarest_first:
        cands = [f for f in order if c in classes_of[f]]
        quota = min(n, len(cands))
        while count[c] < quota:
            f = min((f for f in cands if f not in chosen),
                    key=lambda f: sum(count[o] >= n for o in classes_of[f] if o != c))
            chosen.add(f)
            for o in classes_of[f]:
                count[o] += 1
    groups = clips.loc[pool, "group"]
    pools = {g: sorted(groups.index[groups == g]) for g in NOISE_GROUPS if (groups == g).any()}
    chosen |= set(_balanced_sample(pools, min(n, sum(map(len, pools.values()))), rng))
    return sorted(chosen)


def cv_folds(files: list[str], clips, seed: int) -> np.ndarray:
    """Fold (0..CV_FOLDS-1) of each clip: whole recordings, shuffled once."""
    recs = sorted(clips.loc[files, "recording"].unique())
    random.Random(f"folds-{seed}").shuffle(recs)
    fold = {r: i % CV_FOLDS for i, r in enumerate(recs)}
    return np.array([fold[r] for r in clips.loc[files, "recording"]])


def design(cfg) -> dict:
    """Clips, split, binary splits per class, test clips and the training sets per training size and seed."""
    clips = load_clips()
    labels = clips[CLASSES].astype(int)
    rarest_first = sorted(CLASSES, key=lambda c: (labels[c].sum(), c))
    classes_of = {f: [c for c in rarest_first if row[c]] for f, row in labels.iterrows()}
    partition = make_partition(manifest(clips), CLASSES, cfg.test_size_per_class, cfg.split_seed,
                               cfg.max_test_recording_clips, cfg.min_train_clips, cfg.negative_test_fraction,
                               cfg.low_sample_test_fraction)
    splits = {c: ml_binary_split(partition, c, labels, classes_of, cfg.split_seed) for c in CLASSES}
    in_test = clips.recording.isin(partition.test_recordings)
    test_files, train_files = sorted(clips.index[in_test]), sorted(clips.index[~in_test])
    training = {"all": [train_files] * len(cfg.random_seeds)}
    for n in SIZES:
        training[str(n)] = [quota_draw(train_files, clips, classes_of, rarest_first, n, seed)
                            for seed in cfg.random_seeds]
    return {"clips": clips, "labels": labels, "partition": partition, "splits": splits, "test_files": test_files,
            "train_files": train_files, "folds": cv_folds(train_files, clips, cfg.split_seed), "training": training}


def audit(d: dict, cfg) -> None:
    clips, labels, partition = d["clips"], d["labels"], d["partition"]
    print_split_audit(partition, d["splits"], cfg.training_sizes)
    print(f"Low sample (provisional): {', '.join(sorted(partition.low_sample)) or 'none'}")
    t = labels.loc[d["test_files"]]
    groups = clips.loc[d["test_files"], "group"].value_counts().drop("", errors="ignore")
    print(f"Model test set: every clip in the test recordings, {len(t)} clips: {int((t.sum(axis=1) >= 2).sum())} "
          f"with 2+ classes, none of them: " + ", ".join(f"{g} {groups.get(g, 0)}" for g in NOISE_GROUPS))
    for name, sets in d["training"].items():
        sizes = [len(s) for s in sets]
        pos = labels.loc[sets[0]].sum()
        none = int((clips.loc[sets[0], "group"] != "").sum())
        print(f"Model training, {name:>3s}: {min(sizes)}-{max(sizes)} clips; class clips (seed 1) "
              + ", ".join(f"{c} {int(pos[c])}" for c in CLASSES) + f", none {none}")


# ── Training and evaluation ───────────────────────────────────────────────────

def embed(model, clips, files, cfg):
    """Embeddings of these clips (cached by file name, shared with the other experiments) on the training device."""
    missing = [f for f in files if not (ROOT / clips.at[f, "audio_dir"] / f).is_file()]
    if missing:
        sys.exit(f"{len(missing)} clips have no audio yet, e.g. {missing[:3]}: run "
                 "pixi run -e annotate python -m scripts.cut_api_clips")
    table = get_embeddings(model, [(clips.at[f, "audio_dir"], f) for f in files], ROOT, cfg.embeddings_path)
    return table, torch.from_numpy(np.ascontiguousarray(table.emb)).to(torch_device())


def evaluate(p: np.ndarray, y: np.ndarray, classes: list[str], d: dict, cut: np.ndarray | None = None) -> list[dict]:
    """Per class: AUC on its binary test set (the same clips as its detector) and on all test clips, average
    precision, the share of test clips with the class (AP of chance), and with `cut` (targets x classes) the cut-off
    and test precision / recall at each precision target (precision NaN where the output never fires)."""
    at = {f: i for i, f in enumerate(d["test_files"])}
    rows = []
    for i, c in enumerate(classes):
        s = d["splits"][c]
        idx = [at[f] for f in s.test_files]
        both = 0 < y[:, i].sum() < len(y)
        r = {"class": c, "test_n": int(y[:, i].sum()), "prevalence": y[:, i].mean(),
             "auc_binary_set": roc_auc_score(s.test_labels, p[idx, i]),
             "auc_all": roc_auc_score(y[:, i], p[:, i]) if both else np.nan,
             "ap_all": average_precision_score(y[:, i], p[:, i]) if both else np.nan}
        for t, key in enumerate(OP_KEYS):
            if cut is None:
                continue
            fired = p[:, i] >= cut[t, i]
            tp = int((fired & (y[:, i] == 1)).sum())
            r.update({f"cutoff_{key}": cut[t, i], f"precision_{key}": tp / fired.sum() if fired.any() else np.nan,
                      f"recall_{key}": tp / max(y[:, i].sum(), 1)})
        rows.append(r)
    return rows


def detection_counts(y: np.ndarray, fired: np.ndarray, groups: np.ndarray):
    """Detection matrix counts: rows = classes, then the no-class groups; columns = outputs. Row i, column j counts
    the class-i clips (without class j, off the diagonal) and how many of them made output j fire."""
    n = y.shape[1]
    total, hits = np.zeros((n + len(NOISE_GROUPS), n)), np.zeros((n + len(NOISE_GROUPS), n))
    for i in range(n):
        for j in range(n):
            rows = (y[:, i] == 1) & ((y[:, j] == 0) | (i == j))
            total[i, j], hits[i, j] = rows.sum(), fired[rows, j].sum()
    for k, g in enumerate(NOISE_GROUPS):
        rows = groups == g
        total[n + k], hits[n + k] = rows.sum(), fired[rows].sum(axis=0)
    return hits, total


def train_weighted(X, rows_per_seed, y_per_seed, seeds, cfg) -> np.ndarray:
    """One weighted multi-label head per seed; batched when every seed has the same training clips."""
    def weight(y):
        pos = y.sum(axis=0)
        return (len(y) - pos) / np.maximum(pos, 1)
    if all(r == rows_per_seed[0] for r in rows_per_seed):
        return train_heads(X, rows_per_seed, [y.tolist() for y in y_per_seed], n_classes=y_per_seed[0].shape[1],
                           batch_size=cfg.batch_size, n_epochs=cfg.n_epochs, seed=0, multilabel=True,
                           pos_weight=weight(y_per_seed[0]))
    return [train_heads(X, [r], [y.tolist()], n_classes=y.shape[1], batch_size=cfg.batch_size,
                        n_epochs=cfg.n_epochs, seed=s, multilabel=True, pos_weight=weight(y))
            for r, y, s in zip(rows_per_seed, y_per_seed, seeds)]


def predict(heads, X, rows) -> np.ndarray:
    """(seeds, clips, outputs) from a batched ensemble or a list of single heads."""
    if isinstance(heads, list):
        return np.concatenate([predict_heads(h, X, rows, multilabel=True) for h in heads])
    return predict_heads(heads, X, rows, multilabel=True)


def cutoffs(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(operating points x classes), from these clips' scores, per class: 'f1' the cut-off with the best F1; 'pNN' the
    lowest cut-off whose precision reaches NN%, so recall is as high as it can be at that precision (inf, never
    fires, if none does)."""
    out = np.full((len(OP_KEYS), y.shape[1]), np.inf)
    for j in range(y.shape[1]):
        if not y[:, j].any():
            continue
        precision, recall, thresholds = precision_recall_curve(y[:, j], scores[:, j])
        precision, recall = precision[:-1], recall[:-1]  # one per threshold (ascending)
        for t, key in enumerate(OP_KEYS):
            if key == "f1":
                f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
                out[t, j] = thresholds[np.argmax(f1)]
            else:
                ok = np.flatnonzero(precision >= int(key[1:]) / 100)
                if len(ok):
                    out[t, j] = thresholds[ok[0]]
    return out

def fit_and_calibrate(X, table, d, sets, cfg):
    """Per seed: the head trained on its whole training set, and its per-class cut-offs (seeds x targets x classes)
    from cross-validation by recording: for each fold of the training recordings, a head trained on the seed's
    training clips outside the fold scores every clip in the fold, so every training-recording clip gets an
    out-of-fold score at the natural mix of classes (also for the SIZES sets, whose other clips are just unused)."""
    pool, folds, labels = np.array(d["train_files"]), d["folds"], d["labels"]
    seeds = cfg.random_seeds

    def fit(file_sets):
        return train_weighted(X, [table.rows(list(f)) for f in file_sets],
                              [labels.loc[list(f), CLASSES].to_numpy() for f in file_sets], seeds, cfg)

    in_set = [np.isin(pool, s) for s in sets]
    oof = np.zeros((len(seeds), len(pool), len(CLASSES)))
    for k in range(CV_FOLDS):
        held = folds == k
        heads = fit([pool[m & ~held] for m in in_set])
        oof[:, held] = predict(heads, X, table.rows(list(pool[held])))
    y_pool = labels.loc[list(pool), CLASSES].to_numpy()
    cut = np.stack([cutoffs(o, y_pool) for o in oof])
    return fit(sets), cut


def run_model_head(model, X, table, d, cfg, out):
    """The multi-label model for every training set in TRAINING not saved yet (each is fitted on its own, with fixed
    draws and seeds, so adding a training size leaves the saved ones unchanged)."""
    path = out / f"{model}.csv"
    saved = pd.read_csv(path, dtype={"training": str}) if path.exists() else None
    todo = [n for n in TRAINING if saved is None or n not in set(saved.training)]
    if not todo:
        print(f"  multi-label model: done (delete {path.name} to rerun)")
        return
    y = d["labels"].loc[d["test_files"], CLASSES].to_numpy()
    groups = d["clips"].loc[d["test_files"], "group"].to_numpy()
    test_rows, rows = table.rows(d["test_files"]), [] if saved is None else saved.to_dict("records")
    for name in todo:
        heads, cut = fit_and_calibrate(X, table, d, d["training"][name], cfg)
        P = predict(heads, X, test_rows)
        np.savez(out / f"predictions_{model}_{name}.npz", scores=P, cutoffs=cut, labels=y,
                 files=np.array(d["test_files"]))
        counts = {k: [] for k in OP_KEYS}
        for s, (seed, p) in enumerate(zip(cfg.random_seeds, P)):
            rows += [{"model": model, "training": name, "seed": seed, **r} for r in evaluate(p, y, CLASSES, d, cut[s])]
            for t, k in enumerate(OP_KEYS):
                counts[k].append(detection_counts(y, p >= cut[s, t][None, :], groups))
        np.savez(out / f"detection_{model}_{name}.npz",
                 **{f"hits_{k}": np.stack([h for h, _ in c]) for k, c in counts.items()},
                 **{f"totals_{k}": np.stack([t for _, t in c]) for k, c in counts.items()})
        df = pd.DataFrame(rows)
        df = df[df.training == name]
        print(f"  multi-label model, {name:>3s} annotations: AUC {df.auc_all.mean():.3f}, mAP {df.ap_all.mean():.3f}; "
              + "; ".join(f"{OPERATING_POINTS[k]}: precision {df[f'precision_{k}'].mean():.3f}, recall "
                          f"{df[f'recall_{k}'].mean():.3f}" for k in OP_KEYS))
    order = {n: i for i, n in enumerate(TRAINING)}
    pd.DataFrame(rows).sort_values("training", key=lambda t: t.map(order), kind="stable").to_csv(path, index=False)

def run_separate(model, X, table, d, cfg, out):
    """One single-output head per class on the model's 'all' training set, with the same weighting."""
    path = out / f"separate_{model}.csv"
    if path.exists():
        print(f"  separate detectors: done (delete {path.name} to rerun)")
        return
    train = d["training"]["all"][0]
    test_rows, rows = table.rows(d["test_files"]), []
    for c in CLASSES:
        y_train = d["labels"].loc[train, [c]].to_numpy()
        heads = train_weighted(X, [table.rows(train)] * len(cfg.random_seeds), [y_train] * len(cfg.random_seeds),
                               cfg.random_seeds, cfg)
        y = d["labels"].loc[d["test_files"], [c]].to_numpy()
        for seed, p in zip(cfg.random_seeds, predict(heads, X, test_rows)):
            rows += [{"model": model, "training": "all", "seed": seed, **r} for r in evaluate(p, y, [c], d)]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"  separate detectors, all annotations: AUC {df.auc_all.mean():.3f}, mAP {df.ap_all.mean():.3f}")


def run_binary(model, X, table, d, cfg, out):
    """The saturation experiment's balanced 1:1 detectors on this split, at the training sizes not saved yet (each
    size is trained on its own, seeded by N, so adding one leaves the saved ones unchanged)."""
    path, pred_path = out / f"binary_runs_{model}.csv", out / f"binary_predictions_{model}.csv.gz"
    saved = pd.read_csv(path) if path.exists() else None
    sizes = [n for n in cfg.training_sizes if saved is None or n not in set(saved.training_size)]
    sizes = [n for n in sizes if any(n <= s.max_n for s in d["splits"].values())]
    if not sizes:
        print(f"  balanced binary detectors: done (delete {path.name} to rerun)")
        return
    rows, preds = [], []
    for c, split in d["splits"].items():
        r, p = run_class(c, model, X, table, split, sizes, cfg, low_sample=c in d["partition"].low_sample)
        rows += r
        preds += p
    if saved is not None:
        rows, preds = saved.to_dict("records") + rows, pd.read_csv(pred_path).to_dict("records") + preds
    keys = ["class", "training_size", "random_seed"]
    save_csv(pd.DataFrame(preds).sort_values(keys, kind="stable"), pred_path)
    save_csv(pd.DataFrame(rows).sort_values(keys, kind="stable"), path)


def _ap(y, s):
    """Average precision (as sklearn's when scores have no ties)."""
    y = y[np.argsort(-s, kind="mergesort")]
    hits = np.flatnonzero(y)
    return np.mean(np.arange(1, len(hits) + 1) / (hits + 1)) if len(hits) else np.nan


def _auc(y, s):
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def bootstrap(model, d, out):
    """95% CIs for the all-data model: the test recordings resampled with replacement N_BOOT times; each resample
    scores every seed and takes the mean over seeds (and over classes for 'mean')."""
    path = out / f"bootstrap_{model}.csv"
    if path.exists():
        return
    z = np.load(out / f"predictions_{model}_all.npz")
    P, cut, y = z["scores"], z["cutoffs"], z["labels"]
    recs = d["clips"].loc[list(z["files"]), "recording"].to_numpy()
    members = [np.flatnonzero(recs == r) for r in np.unique(recs)]
    rng = np.random.default_rng(0)
    names = ["ap_all", "auc_all", *[f"{m}_{k}" for k in OP_KEYS for m in ("precision", "recall")]]
    stats = np.full((N_BOOT, len(names), len(CLASSES)), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty slices: resamples without a class
        for b in range(N_BOOT):
            idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
            yb = y[idx]
            per_seed = np.full((len(P), len(names), len(CLASSES)), np.nan)
            for s, p in enumerate(P[:, idx]):
                for j in range(len(CLASSES)):
                    per_seed[s, 0, j] = _ap(yb[:, j], p[:, j])
                    per_seed[s, 1, j] = _auc(yb[:, j], p[:, j])
                    for t in range(len(OP_KEYS)):
                        fired = p[:, j] >= cut[s, t, j]
                        tp = (fired & (yb[:, j] == 1)).sum()
                        per_seed[s, 2 + 2 * t, j] = tp / fired.sum() if fired.any() else np.nan
                        per_seed[s, 3 + 2 * t, j] = tp / yb[:, j].sum() if yb[:, j].any() else np.nan
            stats[b] = np.nanmean(per_seed, axis=0)
        means = np.nanmean(stats, axis=2, keepdims=True)
        stats = np.concatenate([stats, means], axis=2)
        lo, hi = np.nanpercentile(stats, [2.5, 97.5], axis=0)
    rows = [{"model": model, "class": c, "metric": m, "lo": lo[i, j], "hi": hi[i, j]}
            for i, m in enumerate(names) for j, c in enumerate([*CLASSES, "mean"])]
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  bootstrap: {N_BOOT} resamples of {len(members)} test recordings -> {path.name}")


def summarise(out):
    """Mean and SD over seeds per model x training x class, plus per-seed class means ('mean' rows)."""
    frames = []
    for f in sorted(out.glob("*.csv")):
        if f.stem in MODEL_NAMES or f.stem.startswith("separate_"):
            frames.append(pd.read_csv(f, dtype={"training": str}).assign(kind="separate" if f.stem.startswith("separate_") else "model"))
    runs = pd.concat(frames)
    means = runs.groupby(["kind", "model", "training", "seed"])[METRICS].mean().reset_index().assign(**{"class": "mean"})
    runs = pd.concat([runs, means])
    agg = runs.groupby(["kind", "model", "training", "class"])[METRICS].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(out / "summary.csv", index=False)
    return agg


def precision_recall_table(agg, info, out):
    """The all-data model's per-class results as a markdown table, for slides and notes."""
    lines = []
    for model in sorted(set(agg.model)):
        a = agg[(agg.kind == "model") & (agg.model == model) & (agg.training == "all")].set_index("class")
        path = out / f"bootstrap_{model}.csv"
        ci = pd.read_csv(path).set_index(["class", "metric"]) if path.exists() else None

        def cell(c, metric):
            v = a.at[c, f"{metric}_mean"]
            if np.isnan(v):
                return "–"
            if ci is not None and (c, metric) in ci.index:
                lo, hi = ci.loc[(c, metric), ["lo", "hi"]]
                return f"{v:.2f} ({lo:.2f}–{hi:.2f})"
            return f"{v:.2f}"

        heads = " | ".join(f"{op_title(k)} cut-off: precision | recall" for k in OP_KEYS)
        lines += [f"### {model_name(model)}, trained on all annotations", "",
                  "Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on "
                  "held-out training recordings (never the test clips): balanced = the best F1 (misses and false "
                  "alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps "
                  "of where noise occurs. Chance AP = the share of test clips with the class.", "",
                  f"| Class | Test clips | Chance AP | AP | AUC | {heads} |", "|---" * (5 + 2 * len(OP_KEYS)) + "|"]
        for c, n in [*zip(info["classes"], info["test_n"]), ("mean", "")]:
            name = "**Mean**" if c == "mean" else class_name(c) + ("*" if c in info["low_sample"] else "")
            ops = " | ".join(f"{cell(c, f'precision_{k}')} | {cell(c, f'recall_{k}')}" for k in OP_KEYS)
            lines.append(f"| {name} | {n} | {a.at[c, 'prevalence_mean']:.2f} | {cell(c, 'ap_all')} | "
                         f"{a.at[c, 'auc_all_mean']:.2f} | {ops} |")
        lines += ["", "\\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.", ""]
    (out / "precision_recall.md").write_text("\n".join(lines))

def run(cfg, models, out):
    d = design(cfg)
    audit(d, cfg)
    out.mkdir(parents=True, exist_ok=True)
    clips, labels = d["clips"], d["labels"]
    pd.DataFrame({"clip_id": clips.index, "recording": clips.recording,
                  "split": np.where(clips.recording.isin(d["partition"].test_recordings), "test", "train"),
                  "classes": [";".join(c for c in CLASSES if labels.at[f, c]) for f in clips.index],
                  "group": clips.group}).to_csv(out / "split.csv", index=False)
    test_groups = clips.loc[d["test_files"], "group"]
    info = {"classes": CLASSES, "test_n": [int(labels.loc[d["test_files"], c].sum()) for c in CLASSES],
            "group_n": [int((test_groups == g).sum()) for g in NOISE_GROUPS],
            "train_n": [int(labels.loc[d["training"]["all"][0], c].sum()) for c in CLASSES],
            "low_sample": sorted(d["partition"].low_sample),
            "n_test_clips": len(d["test_files"]), "n_train_clips": len(d["train_files"])}
    (out / "classes.json").write_text(json.dumps(info))
    for model in models:
        print(f"\n[{model}]")
        table, X = embed(model, clips, list(clips.index), cfg)
        run_binary(model, X, table, d, cfg, out)
        run_separate(model, X, table, d, cfg, out)
        run_model_head(model, X, table, d, cfg, out)
        bootstrap(model, d, out)
        del X
    aggregate(pd.concat([pd.read_csv(f) for f in sorted(out.glob("binary_runs_*.csv"))])).to_csv(
        out / "binary_auc_by_n.csv", index=False)
    precision_recall_table(summarise(out), info, out)
    print(f"\nWritten: {out}/summary.csv, precision_recall.md, binary_auc_by_n.csv")


# ── Figures ───────────────────────────────────────────────────────────────────

def _scatter_panels(both, xcol, ycol, xlabel, ylabel, legend_title, path, info):
    """One panel per embedding model: a point per class (hollow = low sample), the line of equal AUC."""
    models = [m for m in MODELS if m in set(both.model)]
    lo = math.floor((min(both[xcol].min(), both[ycol].min()) - 0.01) * 20) / 20  # a margin so no point sits on the axis
    low = set(info["low_sample"])
    with plt.rc_context(PANEL_STYLE):
        fig, axes = panel_grid(len(models), 3.6, 3.6)
        for ax, model in zip(axes, models):
            m = both[both.model == model]
            ax.plot([lo, 1], [lo, 1], "--", color="#bbbbbb", lw=0.9, zorder=0)
            for i, c in enumerate(info["classes"]):
                r = m[m["class"] == c]
                hollow = c in low
                ax.scatter(r[xcol], r[ycol], s=44, zorder=3, clip_on=False,
                           color="white" if hollow else CLASS_COLORS[i], linewidths=1.4 if hollow else 0.6,
                           edgecolors=CLASS_COLORS[i] if hollow else "white",
                           label=class_name(c) + ("*" if hollow else ""))
            ax.set_xlim(lo, 1.005); ax.set_ylim(lo, 1.005); ax.set_aspect("equal")
            ax.set_title(model_name(model), fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.text(0.97, 0.04, "above the line:\nthe multi-label model does better", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7, color=INK_SECONDARY)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
                   title=legend_title + ("; * fewer than 90 clips" if low else ""), title_fontsize=8)
        save(fig, path)


def fig_binary_vs_multiclass(out, figs, info, n=HEADLINE_N):
    """Paper Figure 6 on this dataset: each class's balanced binary detector at N (x) vs the multi-label model trained
    on about N clips of every class (y), AUC on the same binary test clips (the detector's), mean of 10 draws. A
    class with fewer training clips is at its largest N (binary) and all its clips (the model)."""
    agg = pd.read_csv(out / "summary.csv", dtype={"training": str})
    model = agg[(agg.kind == "model") & (agg.training == str(n)) & (agg["class"] != "mean")]
    binary = pd.read_csv(out / "binary_auc_by_n.csv")
    binary = binary[(binary.training_size > 0) & (binary.training_size <= n)]
    binary = binary.sort_values("training_size").groupby(["model", "class"]).tail(1)  # N, or the class's largest
    both = binary.merge(model[["model", "class", "auc_binary_set_mean"]], on=["model", "class"])
    if both.empty:
        return
    short = both[both.training_size < n].drop_duplicates("class")
    note = "".join(f" ({class_name(c)}: {k})" for c, k in zip(short["class"], short.training_size))
    _scatter_panels(both, "test_auc_mean", "auc_binary_set_mean", f"Binary detector, N = {n} (AUC)",
                    f"Multi-label model, N = {n} (AUC)",
                    f"Both trained on N = {n} clips per class{note}, mean of 10 draws; AUC on the same test clips",
                    figs / "binary_vs_multiclass_auc", info)


def fig_separate_vs_multilabel(out, figs, info):
    """Separate detectors vs the multi-label model, both trained on all annotations with the same weighting: AUC on
    the same test clips (only "one shared network vs one per class" differs)."""
    agg = pd.read_csv(out / "summary.csv", dtype={"training": str})
    agg = agg[(agg.training == "all") & (agg["class"] != "mean")]
    both = agg[agg.kind == "separate"].merge(agg[agg.kind == "model"], on=["model", "class"], suffixes=("_sep", "_ml"))
    _scatter_panels(both, "auc_binary_set_mean_sep", "auc_binary_set_mean_ml", "Separate detector per class (AUC)",
                    "One multi-label model (AUC)", "Both trained on all annotations, same weighting, same test clips",
                    figs / "separate_vs_multilabel_all_data", info)


def op_title(key):
    """'balanced (best F1)' -> 'Balanced (best F1)' (str.capitalize would lowercase F1)."""
    label = OPERATING_POINTS[key]
    return label[0].upper() + label[1:]


MATRIX_COLORBAR = ("Share of the row's test clips where the output says yes\n"
                   "diagonal = recall; off it, only clips without that class count")


def matrix_labels(info):
    """Column names (the outputs) and row names (the classes, then the clips with none of them)."""
    names = [class_name(c) + ("*" if c in info["low_sample"] else "") for c in info["classes"]]
    rows = [f"{nm} (n={t})" for nm, t in zip(names, info["test_n"])] + \
           [f"{g.capitalize()} sounds (n={n})" if g != "other" else f"Other / none (n={n})"
            for g, n in zip(NOISE_GROUPS, info["group_n"])]
    return names, rows


def detection_panel(ax, out, model, key, names, rows, first_col, training="all", extra=None):
    """One detection matrix: the model trained on `training`, at operating point key, the 10 seeds pooled; `extra`
    (label, values per output) adds a row below a separator."""
    d = np.load(out / f"detection_{model}_{training}.npz")
    hits, totals = d[f"hits_{key}"].sum(axis=0), d[f"totals_{key}"].sum(axis=0)
    frac = np.divide(hits, totals, out=np.full(hits.shape, np.nan), where=totals > 0)
    if extra is not None:
        frac, rows = np.vstack([frac, extra[1]]), [*rows, extra[0]]
    im = draw_matrix(ax, frac, fontsize=6.5, diagonal_lw=1.8)
    ax.axhline(len(names) - 0.5, color="white", lw=3)
    if extra is not None:
        ax.axhline(len(rows) - 1.5, color="white", lw=3)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(rows)), rows if first_col else [""] * len(rows), fontsize=7.5)
    ax.set_xlabel("Model output says yes", fontsize=8)
    if first_col:
        ax.set_ylabel("What is in the test clip", fontsize=8)
    return im


def output_precision(out, model, key, training="all") -> np.ndarray:
    """Each output's precision on all test clips at operating point key: the clips it says yes to that have the class,
    out of all it says yes to; the mean over the 10 seeds, as in precision_recall.md (the precision to expect from one
    fit; pooling would weight a seed by how often it fires)."""
    z = np.load(out / f"predictions_{model}_{training}.npz")
    t = OP_KEYS.index(key)
    fired = z["scores"] >= z["cutoffs"][:, t][:, None, :]  # seeds x clips x outputs
    right = (fired & (z["labels"][None] == 1)).sum(axis=1)
    n = fired.sum(axis=1)  # seeds x outputs
    per_seed = np.divide(right, n, out=np.full(n.shape, np.nan), where=n > 0)
    with np.errstate(all="ignore"):
        return np.nanmean(per_seed, axis=0)


def fig_final_model(out, figs, info, model="birdnet", key="f1"):
    """The final model, for sharing: BirdNET 2.4's multi-label model trained on every clip in the training recordings,
    its detection matrix at the balanced cut-off (10 seeds pooled) plus a precision row (mean over seeds).
    Table: precision_recall.md."""
    if not (out / f"detection_{model}_all.npz").exists():
        return
    names, rows = matrix_labels(info)
    precision = ("Precision: of the clips it\nsays yes to, share with the class", output_precision(out, model, key))
    with plt.rc_context(PANEL_STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 7.6), constrained_layout=True)
        im = detection_panel(ax, out, model, key, names, rows, first_col=True, extra=precision)
        fig.suptitle(f"{model_name(model)} multi-label model (final model), {OPERATING_POINTS[key]} cut-off",
                     fontsize=10, fontweight="bold")
        n_train, n_test = info.get("n_train_clips"), info.get("n_test_clips")
        trained = f"Trained on all {n_train:,} clips from training recordings" if n_train else "Trained on all annotations"
        tested = f"; tested on {n_test} clips from held-out recordings" if n_test else ""
        ax.set_title(f"{trained}{tested};\neach class's cut-off chosen by cross-validation on training recordings; "
                     "10 seeds pooled", fontsize=7.5, color=INK_SECONDARY)
        fig.colorbar(im, ax=ax, shrink=0.6, label=MATRIX_COLORBAR + "\nbottom row: precision")
        save(fig, figs / "final_model_confusion_matrix")


def fig_confusion_matrices(out, figs, info, n=HEADLINE_N, key="f1"):
    """Paper Figure 4 on this dataset: one detection matrix per embedding model, each the multi-label model trained on
    about N clips of every class, at the balanced cut-off, the 10 seeds pooled. (The 70% precision cut-off is not
    drawn: for some classes it sits below the balanced one; its precision and recall are in precision_recall.md.)"""
    models = [m for m in MODELS if (out / f"detection_{m}_{n}.npz").exists()]
    if not models:
        return
    names, rows = matrix_labels(info)
    short = [f"{class_name(c)}: all {k}" for c, k in zip(info["classes"], info["train_n"]) if k < n]
    with plt.rc_context(PANEL_STYLE):
        fig, axes = panel_grid(len(models), 4.8, 5.4)
        for i, (ax, model) in enumerate(zip(axes, models)):
            im = detection_panel(ax, out, model, key, names, rows, first_col=i % 3 == 0, training=str(n))
            ax.set_title(model_name(model), fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=axes[:len(models)].tolist(), shrink=0.55, label=MATRIX_COLORBAR)
        fig.suptitle(f"Multi-label model on each embedding, trained on N = {n} clips per class"
                     + (f" ({', '.join(short)})" if short else "") + f"; {OPERATING_POINTS[key]} cut-off per class, "
                     "chosen on held-out training recordings; 10 draws pooled", fontsize=8.5, color=INK_SECONDARY)
        save(fig, figs / "confusion_matrices")


def fig_annotations(out, figs, info):
    """Rule of thumb, every embedding model (laid out like the saturation figure): the multi-label model trained on
    20, 40, 80 or 160 annotated clips per class. One panel per class: average precision on all test clips, mean and
    95% CI over the 10 draws; a class is shown only at the sizes it has that many training clips for (the model
    still has every output, smaller classes with all their clips). Last panel: the mean over the classes that reach
    every size, so each point averages the same classes."""
    runs = pd.concat([pd.read_csv(out / f"{m}.csv", dtype={"training": str}) for m in MODEL_NAMES
                      if (out / f"{m}.csv").exists()])
    models = [m for m in MODELS if m in set(runs.model)]
    runs = runs[runs.training.isin(map(str, SIZES))].assign(n=lambda r: r.training.astype(int))
    available = dict(zip(info["classes"], info["train_n"]))
    runs = runs[runs.n <= runs["class"].map(available)]  # only sizes the class has enough clips for
    full = [c for c in info["classes"] if available[c] >= max(SIZES)]
    chance = runs.groupby("class").prevalence.first()
    low = set(info["low_sample"])

    def ci(v):
        return 1.96 * v.std(ddof=1) / math.sqrt(len(v))

    panels = [(c, runs[runs["class"] == c]) for c in info["classes"]]
    panels.append(("mean", runs[runs["class"].isin(full)].groupby(["model", "n", "seed"], as_index=False).ap_all.mean()))
    n_cols = 4
    n_rows = math.ceil(len(panels) / n_cols)
    with plt.rc_context(PANEL_STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.6 * n_rows + 0.9), sharex=True,
                                 sharey=True, constrained_layout=True, squeeze=False)
        flat = axes.flatten()
        bottom = list(flat[-n_cols:])
        for j in range(len(panels), len(flat)):
            flat[j].set_visible(False)
            flat[j - n_cols].xaxis.set_tick_params(labelbottom=True)  # the panel above an empty slot keeps x labels
            bottom.append(flat[j - n_cols])
        for ax, (c, r) in zip(flat, panels):
            for model in models:
                name, color, marker = MODELS[model]
                m = r[r.model == model].groupby("n").ap_all.agg(["mean", ci])
                ax.errorbar(m.index, m["mean"], yerr=m["ci"], color=color, marker=marker, ms=4, lw=1.5,
                            elinewidth=1, capsize=2, label=name)
            if c == "mean":
                title = f"Mean of the {len(full)} classes with \u2265 {max(SIZES)} training clips"
                ax.axhline(chance[full].mean(), color=INK_MUTED, ls="--", lw=0.9, label="Chance")
            else:
                title = f"{class_name(c)}{'*' if c in low else ''} ({available[c]} training clips)"
                ax.axhline(chance[c], color=INK_MUTED, ls="--", lw=0.9, label="Chance")
            ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left")
            style_axes(ax)
            ax.set_xscale("log", base=2)
            ax.set_xticks(SIZES, [str(n) for n in SIZES])
            ax.minorticks_off()
            ax.set_xlim(SIZES[0] / 1.3, SIZES[-1] * 1.3)
            ax.set_ylim(0, 1)
        for row in axes:
            row[0].set_ylabel("Average precision")
        for ax in bottom:
            if ax.get_visible():
                ax.set_xlabel("Annotated clips per class")
        handles, labels = flat[0].get_legend_handles_labels()
        order = [i for i, lab in enumerate(labels) if lab != "Chance"] + [labels.index("Chance")]
        handles, labels = [handles[i] for i in order], [labels[i] for i in order]
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False,
                   title="Multi-label model per embedding; 10 random draws per size, bars = 95% CI of the mean. "
                         "(n training clips): a class stops at the largest size it has"
                         + ("; * fewer than 90 clips" if low else ""), title_fontsize=8)
        save(fig, figs / "annotations_per_class")


def pr_curve(y, s, grid):
    """Best precision at >= each recall on grid (interpolated), without sklearn's (recall 0, precision 1) point."""
    precision, recall, _ = precision_recall_curve(y, s)
    precision, recall = precision[:-1], recall[:-1]
    order = np.argsort(recall, kind="mergesort")
    r, best = recall[order], np.maximum.accumulate(precision[order][::-1])[::-1]
    return np.append(best, 0)[np.searchsorted(r, grid, side="left")]


def fig_pr_curves(out, figs, info, training=str(HEADLINE_N)):
    """Per class: the precision-recall curve of each embedding's multi-label model trained on `training` (N clips per
    class, or "all"), mean of the 10 seeds, and chance (the share of test clips with the class)."""
    models = [m for m in MODELS if (out / f"predictions_{m}_{training}.npz").exists()]
    if not models:
        return
    z = {m: np.load(out / f"predictions_{m}_{training}.npz") for m in models}
    y = z[models[0]]["labels"]
    assert all((z[m]["labels"] == y).all() for m in models), "models scored on different test clips"
    runs = pd.concat([pd.read_csv(out / f"{m}.csv", dtype={"training": str}) for m in models])
    ap = runs[runs.training == training].groupby(["model", "class"]).ap_all.mean()
    grid = np.linspace(0, 1, 201)
    low = set(info["low_sample"])
    n_cols = 5
    n_rows = math.ceil(len(info["classes"]) / n_cols)
    with plt.rc_context(PANEL_STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows + 0.8), sharex=True,
                                 sharey=True, constrained_layout=True, squeeze=False)
        for j, (ax, c) in enumerate(zip(axes.flat, info["classes"])):
            for m in models:
                curve = np.mean([pr_curve(y[:, j], p[:, j], grid) for p in z[m]["scores"]], axis=0)
                ax.plot(grid, curve, color=MODELS[m][1], lw=1.5, label=model_name(m))
            ax.axhline(y[:, j].mean(), color=INK_MUTED, ls="--", lw=0.9, label="Chance (share of test clips with it)")
            best = ap.xs(c, level="class").idxmax()
            ax.set_title(f"{class_name(c)}{'*' if c in low else ''}", fontsize=8.5, loc="left", fontweight="bold")
            ax.text(0.03, 0.04, f"best AP {ap[best, c]:.2f}: {model_name(best)}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=6.5, color=INK_SECONDARY, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            style_axes(ax)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
        for ax in axes.flat[len(info["classes"]):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Recall")
        for ax in axes[:, 0]:
            ax.set_ylabel("Precision")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if training == "all":
            n_train, n_test = info.get("n_train_clips"), info.get("n_test_clips")
            trained = (f"trained on all {n_train:,} clips from training recordings, tested on {n_test} clips from "
                       "held-out recordings" if n_train else "trained on all annotations")
            what, name = (f"{trained}; mean of 10 seeds.\nEvery model's AP and its precision and recall at the "
                          "cut-offs: precision_recall.md"), "precision_recall_curves_all_data"
        else:
            short = [f"{class_name(c)}: all {k}" for c, k in zip(info["classes"], info["train_n"]) if k < int(training)]
            what = (f"trained on N = {training} clips per class" + (f" ({', '.join(short)})" if short else "")
                    + "; mean of 10 draws")
            name = "precision_recall_curves"
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7.5, frameon=False,
                   title=f"Multi-label model per embedding, {what}" + ("; * fewer than 90 clips" if low else ""),
                   title_fontsize=8)
        save(fig, figs / name)


def plot(cfg, out):
    info = json.loads((out / "classes.json").read_text())
    figs = cfg.figs_path / RESULTS
    # The paper's figures, at the headline N
    fig_pr_curves(out, figs, info, str(HEADLINE_N))
    fig_binary_vs_multiclass(out, figs, info)
    fig_confusion_matrices(out, figs, info)
    fig_annotations(out, figs, info)
    # The final model (all data), for sharing
    fig_final_model(out, figs, info)
    fig_pr_curves(out, figs, info, "all")
    fig_separate_vs_multilabel(out, figs, info)


def main():
    parser = argparse.ArgumentParser(description="Multi-label model vs separate detectors on the final dataset.")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_DEFAULT)
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from saved results")
    parser.add_argument("--dry-run", action="store_true", help="print the split audit and stop")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cfg = settings(load_config(args.config))
    out = cfg.results_path / RESULTS
    if args.dry_run:
        audit(design(cfg), cfg)
        return
    if not args.plot:
        run(cfg, args.models, out)
    plot(cfg, out)


if __name__ == "__main__":
    main()
