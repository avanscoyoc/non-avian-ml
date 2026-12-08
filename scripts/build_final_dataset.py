"""Builds the final multi-label dataset (decisions in notes/final_dataset_plan.md, which git ignores): every clip
the experiments on the new data can use, old and API, with every class heard in it, at the caps.

Writes data/final/clips.csv, one row per clip:
  clip_id          file name: old clips keep theirs (engine_12.wav), API clips are api_<id>.wav
  audio_dir        folder of its 3 s wav: data/clips/<old class>, or data/final/clips (scripts/cut_api_clips.py)
  source           old or api
  reviewed         labeled in the annotator (False only for old clips with --provisional)
  site, recording  old recording names matched to the API's (STV2_2024_20240529_220000 = STV2/20240529_220000)
  start_time       the clip's start in its recording (blank if unknown: the old device-static excerpts)
  <class>          0/1 per class: the 13 noise classes, metal_clanging, thunder, thud
  other_labels     other sounds, ';'-separated: note items and old animal labels (dog; mourning dove; nutria)
  negative_group   animal, other or none, from other_labels: for clips with none of an experiment's classes
  detected_label   what the clip was sampled as (API: the BirdNET class searched; old: its old label)
  s3_path          API clips: the recording on S3

Labels: API clips from data/annotation/noise_labels.csv, old clips from data/annotation/review_labels.csv (the
review playlists of scripts/review_playlists.py). Each clip's notes are split on commas: metal clanging, thunder and
thud go to their columns, other items to other_labels. Clips flagged unsure or unusable are left out, and so are
clips not labeled yet; with --provisional, old clips not reviewed yet keep their old label instead (to test the
pipeline before the review is done).

Caps, per class over all clips: <= 5 per recording and <= 10 per site. The old clips already follow the 60 s rule
and the caps against the API clips (scripts/review_playlists.py), but classes heard while labeling can still push
a class over (traffic heard in engine clips). Excess clips are dropped: old before API, then those with fewer
classes, then at random (seeded).

Usage:
    pixi run python -m scripts.build_final_dataset [--provisional]
    pixi run -e annotate python -m scripts.cut_api_clips     # then cut the API clips' audio
"""
import argparse
import re

import numpy as np
import pandas as pd

from core.paths import DATA, ROOT
from scripts.noise_model_metadata import MAX_PER_RECORDING, MAX_PER_SITE
from scripts.review_playlists import ANIMALS, API_CLASSES, placed

NOTE_COLUMNS = {"metal_clanging": r"metal\s*clang", "thunder": r"thunder", "thud": r"\bthud"}
CLASSES = API_CLASSES + list(NOTE_COLUMNS)
ANIMAL_WORDS = {a.replace("_", " ") for a in ANIMALS if a != "branches"} | {
    "dog", "mourning dove", "cow", "bullfrog", "sheep", "owl", "coyote", "rooster", "cat", "bird", "horse",
    "frog", "toad", "cricket", "insect", "goose", "duck", "crow", "chicken", "turkey", "elk", "deer"}
ANNOTATION = DATA / "annotation"
OUT = DATA / "final"
API_AUDIO = "data/final/clips"
COLUMNS = ["clip_id", "audio_dir", "source", "reviewed", "site", "recording", "start_time", *CLASSES,
           "other_labels", "negative_group", "detected_label", "s3_path"]


def note_items(notes) -> list[str]:
    """'Dog, metal clanging and train' -> ['dog', 'metal clanging', 'train']."""
    if not isinstance(notes, str):
        return []
    return [i for i in (s.strip().lower() for s in re.split(r"[,;/]|\band\b", notes)) if i]


def apply_notes(labels: pd.DataFrame) -> pd.DataFrame:
    """Note items to the metal_clanging / thunder / thud columns (or-ed with any button) and other_labels."""
    labels = labels.copy()
    items = labels.notes.map(note_items)
    for col, pattern in NOTE_COLUMNS.items():
        hit = items.map(lambda xs: any(re.search(pattern, x) for x in xs)).astype(int)
        labels[col] = np.maximum(labels[col].fillna(0).astype(int), hit) if col in labels else hit
    labels["other_labels"] = items.map(
        lambda xs: [x for x in xs if not any(re.search(p, x) for p in NOTE_COLUMNS.values())])
    return labels


def latest_labels(path) -> pd.DataFrame:
    """The last answer per clip, without flagged clips; empty if nothing is labeled yet."""
    if not path.exists():
        return pd.DataFrame(columns=["id", *CLASSES, "unsure", "unusable", "notes"])
    labels = pd.read_csv(path).drop_duplicates("id", keep="last")
    print(f"{path.name}: {len(labels)} clips labeled, {int((labels.unsure == 1).sum())} unsure and "
          f"{int((labels.unusable == 1).sum())} unusable left out")
    return labels[(labels.unsure != 1) & (labels.unusable != 1)]


def api_rows() -> pd.DataFrame:
    clips = pd.read_csv(ANNOTATION / "noise_clips.csv")
    labels = apply_notes(latest_labels(ANNOTATION / "noise_labels.csv"))
    lab = clips.merge(labels[["id", *CLASSES, "other_labels"]], on="id")
    print(f"API: {len(lab)} labeled clips used ({len(clips) - len(lab)} not labeled yet or flagged)")
    return pd.DataFrame({
        "clip_id": "api_" + lab.id + ".wav", "audio_dir": API_AUDIO, "source": "api", "reviewed": True,
        "site": lab.site, "recording": lab.recording_name, "start_time": lab.start_time,
        **{c: lab[c].fillna(0).astype(int) for c in CLASSES}, "other_labels": lab.other_labels,
        "detected_label": lab.detected_label, "s3_path": lab.path})


def old_rows(provisional: bool) -> pd.DataFrame:
    playlist = pd.concat([pd.read_csv(ANNOTATION / f"{p}.csv") for p in ("review_old_noise", "review_animals")])
    meta = pd.read_csv(DATA / "metadata.csv", float_precision="round_trip")
    clips = placed(meta[meta.filename.isin(set(playlist.id))]).reset_index(drop=True)
    reviewed_all = pd.read_csv(ANNOTATION / "review_labels.csv").id if (ANNOTATION / "review_labels.csv").exists() \
        else pd.Series(dtype=str)
    labels = apply_notes(latest_labels(ANNOTATION / "review_labels.csv"))
    clips = clips.merge(labels[["id", *CLASSES, "other_labels"]], left_on="filename", right_on="id", how="left")
    reviewed = clips.id.notna()
    flagged = clips.filename.isin(reviewed_all) & ~reviewed
    pending = ~reviewed & ~flagged
    print(f"Old: {len(clips)} clips in the review playlists, {int(reviewed.sum())} reviewed, "
          f"{int(flagged.sum())} flagged, {int(pending.sum())} not reviewed yet"
          + (" (kept with their old label: --provisional)" if provisional else " (left out)"))
    for c in CLASSES:  # not reviewed: the old label only
        clips[c] = np.where(reviewed, clips[c].fillna(0), (clips.common_name == c).astype(int)).astype(int)
    animal = clips.common_name.isin(ANIMALS)
    clips["other_labels"] = [(o if isinstance(o, list) else []) + ([n.replace("_", " ")] if a else [])
                             for o, n, a in zip(clips.other_labels, clips.common_name, animal)]
    keep = reviewed | (pending & provisional)
    clips = clips[keep]
    known_time = ~clips.source_audio_path.str.contains("samples_devicestatic")  # 30 s excerpts, offset unknown
    return pd.DataFrame({
        "clip_id": clips.filename, "audio_dir": "data/clips/" + clips.common_name, "source": "old",
        "reviewed": reviewed[keep].to_numpy(), "site": clips.site, "recording": clips.rec,
        "start_time": clips.t.where(known_time), **{c: clips[c] for c in CLASSES},
        "other_labels": clips.other_labels, "detected_label": clips.common_name, "s3_path": ""})


def negative_group(others: list[str]) -> str:
    if not others:
        return "none"
    return "animal" if any(o in ANIMAL_WORDS for o in others) else "other"


def apply_caps(clips: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop clips until every class has <= MAX_PER_RECORDING per recording and <= MAX_PER_SITE per site."""
    rng = np.random.default_rng(seed)
    clips = clips.assign(old=(clips.source == "old").astype(int), fewer=-clips[CLASSES].sum(axis=1),
                         r=rng.random(len(clips)))
    dropped = []
    for c in CLASSES:
        pos = clips[clips[c] == 1].sort_values(["old", "fewer", "r"])  # kept first: API, more classes
        k = pos.groupby("recording").cumcount()
        over_rec = pos.index[k >= MAX_PER_RECORDING]
        pos = pos.loc[k < MAX_PER_RECORDING].assign(k=k[k < MAX_PER_RECORDING])
        j = pos.sort_values(["k", "old", "fewer", "r"]).groupby("site").cumcount()  # spread over recordings
        over_site = j.index[j >= MAX_PER_SITE]
        for idx, why in [(over_rec, "recording"), (over_site, "site")]:
            dropped.append(clips.loc[idx].assign(dropped_for=f"{c}: {why} cap"))
        clips = clips.drop(index=over_rec.union(over_site))
    return clips.drop(columns=["old", "fewer", "r"]), pd.concat(dropped)


def main():
    parser = argparse.ArgumentParser(description="The final multi-label dataset: data/final/clips.csv.")
    parser.add_argument("--provisional", action="store_true",
                        help="keep old clips not reviewed yet, with their old label (to test the pipeline)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    clips = pd.concat([api_rows(), old_rows(args.provisional)], ignore_index=True)
    assert not clips.clip_id.duplicated().any(), "clip ids collide"
    clips, dropped = apply_caps(clips, args.seed)
    clips["negative_group"] = clips.other_labels.map(negative_group)
    unknown = sorted({o for os_ in clips.other_labels for o in os_} - ANIMAL_WORDS)
    clips["other_labels"] = clips.other_labels.map("; ".join)
    clips = clips.sort_values(["source", "site", "recording", "start_time", "clip_id"])[COLUMNS]

    OUT.mkdir(parents=True, exist_ok=True)
    clips.to_csv(OUT / "clips.csv", index=False)
    if len(dropped):
        print(f"Dropped for the caps: {len(dropped)} clips ({int((dropped.source == 'old').sum())} old): "
              + ", ".join(f"{n} {w}" for w, n in dropped.dropped_for.value_counts().items()))
    print(f"Other labels counted as 'other' (not animals): {', '.join(unknown) or 'none'}")
    pos = clips.melt(id_vars=["source", "site", "recording"], value_vars=CLASSES, var_name="class")
    pos = pos[pos.value == 1]
    summary = pos.groupby("class").agg(clips=("site", "size"), sites=("site", "nunique"),
                                       recordings=("recording", "nunique"),
                                       old=("source", lambda s: int((s == "old").sum())))
    print(summary.reindex(CLASSES).fillna(0).astype(int).sort_values("clips", ascending=False).to_string())
    n_none = int((clips[CLASSES].sum(axis=1) == 0).sum())
    cut = clips[clips.source == "api"].clip_id.map(lambda f: (ROOT / API_AUDIO / f).is_file()).sum()
    print(f"\nWritten: {OUT / 'clips.csv'}: {len(clips)} clips ({int((clips.source == 'old').sum())} old, "
          f"{int((clips.source == 'api').sum())} API; {n_none} with no class; "
          f"{int((~clips.reviewed).sum())} not reviewed). API audio cut: {cut} of {int((clips.source == 'api').sum())}")


if __name__ == "__main__":
    main()
