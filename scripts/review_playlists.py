"""Writes the two playlists for the multi-label review of the old clips (data/metadata.csv), so they can join the
labeled API clips in one multi-label dataset (decisions in notes/, which git ignores).

  data/annotation/review_old_noise.csv   the old noise clips the dataset keeps: data/metadata_noise_model.csv (634,
                                         already capped) plus metal_clanging and thunder with the same caps
  data/annotation/review_animals.csv     up to 20 old clips per negative-only class (animals, branches), spread
                                         over recordings

Old clips follow the same rules as the API clips, and where the two sets conflict the old clip is dropped:

  - 1 clip per event (the 3 s window nearest the event's centre)
  - >= 60 s from every API clip in data/annotation/noise_clips.csv from the same recording (any class), and from
    every other old clip kept from it; rarer classes are kept first
  - <= 5 per recording and <= 10 per site per class, counting the API clips labeled with the class first (labels
    in noise_labels.csv, not flagged unsure or unusable; metal clanging and thunder from the notes)

Old and API recordings are matched by name: an old CODE_YEAR_DATE_TIME (STV2_2024_20240529_220000) is the API's
SITE/DATE_TIME (STV2/20240529_220000). The old samples_{fireworks,gun} excerpts are 15 s cut from those
recordings, and their file names give where (..._25674_25689.flac = 25,674-25,689 s), so their clips are placed on
the recording's time line. Other old clips are timed within their own file. Animal folders with no site rule
(audio/nutria, audio/yellow-legged-frog-*) use the folder as the site.

Open them with annotator_config/projects/review_old_noise.yaml and review_animals.yaml; both save to
data/annotation/review_labels.csv.

Usage:
    pixi run python -m scripts.review_playlists
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from core.paths import DATA
from scripts.noise_model_metadata import MAX_PER_RECORDING, MAX_PER_SITE, select, site_and_recording

EXTRA_NOISE = ["metal_clanging", "thunder"]  # in the review, not in metadata_noise_model.csv
ANIMALS = ["american_bullfrog", "coyote", "field_cricket", "nutria", "pacific_chorus_frog", "woodhouses_toad",
           "yellow_legged_frog", "dog", "branches"]
API_CLASSES = ["engine", "fireworks", "gun", "power_tools", "siren", "human_vocal", "human_non_vocal",
               "generator", "traffic", "airplane", "device_static", "wind", "water"]
NOTE_CLASSES = {"metal_clanging": "metal clang", "thunder": "thunder"}  # written in the API labels' notes
PER_ANIMAL_CLASS = 20
MIN_GAP_SECONDS = 60
COLUMNS = ["id", "site", "recording_name", "detected_label", "start_time", "end_time", "path"]
OUT = DATA / "annotation"
CLIPS = OUT / "noise_clips.csv"
LABELS = OUT / "noise_labels.csv"

API_NAME = re.compile(r"([A-Za-z]+\d*[a-z]?)_\d{4}_(\d{8}_\d{6})")
EXCERPT = re.compile(r"samples_(?:fireworks|gun)\w*/.*_\d{8}_\d{6}_(\d+)_(\d+)\.\w+")


def site_or_folder(path: str) -> tuple[str, str]:
    """noise_model_metadata's site rules, else the folder as the site: audio/nutria/clip_1.wav -> nutria."""
    try:
        return site_and_recording(path)
    except ValueError:
        p = Path(path)
        return p.parent.name, f"{p.parent.name}/{p.stem}"


def placed(clips: pd.DataFrame) -> pd.DataFrame:
    """Site, recording (the API's name where it has one), and each clip's time line (`base`) and start on it."""
    clips = clips.copy()
    clips[["site", "recording_name"]] = clips.source_audio_path.map(site_or_folder).tolist()
    api = clips.recording_name.str.fullmatch(API_NAME.pattern)
    clips["rec"] = clips.recording_name.where(~api, clips.recording_name.str.replace(API_NAME, r"\1/\2", regex=True))
    offset = clips.source_audio_path.str.extract(EXCERPT)[0].astype(float)
    clips["base"] = clips.rec.where(offset.notna(), clips.source_audio_path)  # no offset: its own file only
    clips["t"] = clips.start_time_3s + offset.fillna(0)
    return clips


def one_per_event(clips: pd.DataFrame, rng) -> pd.DataFrame:
    """The 3 s window nearest each event's centre, as in noise_model_metadata.select."""
    off = (clips.start_time_3s + 1.5 - (clips.start_time + clips.end_time) / 2).abs()
    clips = clips.assign(off=off, r=rng.random(len(clips)))
    event = ["common_name", "source_audio_path", "start_time", "end_time"]
    return clips.sort_values(["off", "r"]).groupby(event).head(1).drop(columns=["off", "r"])


def api_clips() -> tuple[dict, pd.DataFrame]:
    """Start times of every API clip per recording, and the API positives (class, site, recording) that count."""
    clips = pd.read_csv(CLIPS)
    taken = clips.groupby("recording_name").start_time.agg(list).to_dict()
    labels = pd.read_csv(LABELS).drop_duplicates("id", keep="last")
    labels = labels[(labels.unsure != 1) & (labels.unusable != 1)]
    for cls, text in NOTE_CLASSES.items():
        labels[cls] = labels.notes.fillna("").str.lower().str.contains(text).astype(int)
    lab = clips.merge(labels, on="id")
    pos = lab.melt(id_vars=["site", "recording_name"], value_vars=API_CLASSES + list(NOTE_CLASSES),
                   var_name="common_name", value_name="label")
    pos = pos[pos.label == 1].rename(columns={"recording_name": "rec"})[["common_name", "site", "rec"]]
    return taken, pos


def space_out(clips: pd.DataFrame, taken: dict, kept: dict, rng) -> tuple[pd.DataFrame, pd.Series]:
    """Keep clips >= MIN_GAP_SECONDS from every API clip and kept old clip on the same time line, rarest class first.
    `kept` (old clips kept so far, per time line) is updated. Returns the kept clips and each dropped clip's reason."""
    rarity = clips.common_name.map(clips.common_name.value_counts())
    order = clips.assign(rarity=rarity, r=rng.random(len(clips))).sort_values(["rarity", "r"]).index
    keep, why = [], {}
    for i in order:
        c = clips.loc[i]
        api_times = taken.get(c.base, []) if c.base == c.rec else []  # API times only line up with excerpts
        if any(abs(c.t - s) < MIN_GAP_SECONDS for s in api_times):
            why[i] = "< 60 s from an API clip"
        elif any(abs(c.t - s) < MIN_GAP_SECONDS for s in kept.get(c.base, [])):
            why[i] = "< 60 s from another old clip"
        else:
            kept.setdefault(c.base, []).append(c.t)
            keep.append(i)
    return clips.loc[sorted(keep)], pd.Series(why, dtype=str)


def cap(clips: pd.DataFrame, api_pos: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.Series]:
    """<= MAX_PER_RECORDING per recording and <= MAX_PER_SITE per site per class, the API positives counted first."""
    rec_n = api_pos.groupby(["common_name", "site", "rec"]).size().clip(upper=MAX_PER_RECORDING)
    per_rec = rec_n.droplevel("site")
    per_site = rec_n.groupby(["common_name", "site"]).sum().clip(upper=MAX_PER_SITE)
    clips = clips.assign(r=rng.random(len(clips)))
    clips["k"] = clips.sort_values("r").groupby(["common_name", "rec"]).cumcount()
    rec_room = MAX_PER_RECORDING - pd.Series([per_rec.get((c, r), 0) for c, r in zip(clips.common_name, clips.rec)],
                                             index=clips.index)
    ok_rec = clips.k < rec_room
    clips = clips.sort_values(["k", "r"])  # one per recording before a second from any
    j = clips[ok_rec[clips.index]].groupby(["common_name", "site"]).cumcount()
    site_room = MAX_PER_SITE - pd.Series([per_site.get((c, s), 0) for c, s in zip(clips.common_name, clips.site)],
                                         index=clips.index)
    ok_site = pd.Series(False, index=clips.index)
    ok_site[j.index] = j < site_room[j.index]
    why = pd.Series("recording cap (5) with API clips", index=clips.index[~ok_rec[clips.index]], dtype=str)
    why = pd.concat([why, pd.Series("site cap (10) with API clips", index=j.index[~ok_site[j.index]], dtype=str)])
    return clips[ok_site].drop(columns=["r", "k"]).sort_index(), why


def playlist(clips: pd.DataFrame) -> pd.DataFrame:
    """The annotator's columns: each 3 s clip file whole, by its file name."""
    out = pd.DataFrame({"id": clips.filename, "site": clips.site, "recording_name": clips.recording_name,
                        "detected_label": clips.common_name, "start_time": 0.0, "end_time": 3.0,
                        "path": "data/clips/" + clips.common_name + "/" + clips.filename})
    missing = [p for p in out.path if not Path(p).is_file()]
    assert not missing, f"{len(missing)} clip files missing, e.g. {missing[:3]}"
    return out.sort_values(["detected_label", "site", "recording_name", "id"])[COLUMNS]


def report(name: str, before: pd.DataFrame, after: pd.DataFrame, why: pd.Series) -> None:
    print(f"\n{OUT / name}.csv: {len(after)} clips ({len(before)} before the rules)")
    if len(why):
        print("Dropped: " + ", ".join(f"{n} {r}" for r, n in why.value_counts().items()))
    summary = pd.DataFrame({"before": before.common_name.value_counts(), "clips": after.common_name.value_counts(),
                            "recordings": after.groupby("common_name").rec.nunique(),
                            "sites": after.groupby("common_name").site.nunique()}).fillna(0).astype(int)
    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser(description="Playlists for the multi-label review of the old clips.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assert (MAX_PER_RECORDING, MAX_PER_SITE) == (5, 10)
    rng = np.random.default_rng(args.seed)

    meta = pd.read_csv(DATA / "metadata.csv", float_precision="round_trip")
    taken, api_pos = api_clips()
    kept = {}  # old clips kept, per time line: noise first, then animals

    noise_ids = set(pd.read_csv(DATA / "metadata_noise_model.csv").filename)
    extra = meta[meta.common_name.isin(EXTRA_NOISE)].copy()
    extra[["site", "recording_name"]] = extra.source_audio_path.map(site_and_recording).tolist()
    noise_ids |= set(select(extra, args.seed).filename)
    noise = placed(meta[meta.filename.isin(noise_ids)])
    spaced, why_space = space_out(noise, taken, kept, rng)
    capped, why_cap = cap(spaced, api_pos, rng)
    for i in spaced.index.difference(capped.index):  # capped out: free their time again
        kept[spaced.base[i]].remove(spaced.t[i])
    report("review_old_noise", noise, capped, pd.concat([why_space, why_cap]))
    playlist(capped).to_csv(OUT / "review_old_noise.csv", index=False)

    animals = placed(one_per_event(meta[meta.common_name.isin(ANIMALS)], rng))
    spaced, why_space = space_out(animals, taken, kept, rng)
    capped, _ = cap(spaced, api_pos.iloc[:0], rng)
    capped = capped.assign(r=rng.random(len(capped)))
    capped["k"] = capped.sort_values("r").groupby(["common_name", "rec"]).cumcount()
    chosen = capped.sort_values(["k", "r"]).groupby("common_name").head(PER_ANIMAL_CLASS)
    report("review_animals", animals, chosen, why_space[why_space.str.contains("API")])
    playlist(chosen).to_csv(OUT / "review_animals.csv", index=False)


if __name__ == "__main__":
    main()
