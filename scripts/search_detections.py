"""Searches many sites at once for one noise class's detections in the Wildlife Soundhub API and adds a sample of
them to the annotation clip list, with the same rules as step 3 of notebooks/noise_annotation.ipynb:

  - at most 5 clips per recording, each >= 60 s from every clip already in the clip list from that recording
  - at most 10 clips per site, from recordings spread over the site's dates (seeded per site, as in the notebook)

Clips the class already has count toward those caps: data/metadata_noise_model.csv (per site only: its recording
names don't match API recordings), clips labeled with the class, and clips sampled for it but not labeled yet.
So sites that already have the class are topped up, not skipped.

The search asks the API for the class's detections 50 recordings per call (one call per deployment times out on the
largest ones), a few calls at a time, and saves each call's result in cache/detections/. Rerunning skips what is
already saved, so a run can be stopped and resumed, and a site is only sampled once all of its calls have succeeded.

Writes:
  data/annotation/noise_clips.csv          the new clips are added (detected_label = the class)
  data/annotation/<class>_to_label.csv     the class's clips with no label yet: open it with
                                           annotator_config/projects/noise_<class>.yaml

Needs API_TOKEN in .env, as the notebook does.

Usage:
    pixi run -e annotate python -m scripts.search_detections --class gun --min-confidence 0.65 --fraction 0.5
    pixi run -e annotate python -m scripts.search_detections --class gun --min-confidence 0.65 --fraction 1
    pixi run -e annotate python -m scripts.search_detections --class gun --sites HOUS2 IWA2 --dry-run
    # a light sample: 1 clip per site, only recordings not in the clip list yet, 150 clips at most
    pixi run -e annotate python -m scripts.search_detections --class engine --min-confidence 0.8 --fraction 0.5 \\
        --max-per-site 1 --new-recordings --max-clips 150
"""
import argparse
import math
import os
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from core.paths import DATA, ROOT

CLASSES = ["engine", "fireworks", "gun", "power_tools", "siren", "human_vocal", "human_non_vocal",
           "generator", "traffic", "airplane", "device_static", "wind", "water"]
TARGETS = {"clips": 200, "sites": 20, "recordings": 40}
MAX_PER_RECORDING, MAX_PER_SITE = 5, 10
MIN_GAP_SECONDS = 60
SEED = 0
BATCH = 50  # recordings per API call: the most /detections/ accepts

DATASET = DATA / "metadata_noise_model.csv"
CLIPS = DATA / "annotation" / "noise_clips.csv"
LABELS = DATA / "annotation" / "noise_labels.csv"
CACHE = ROOT / "cache" / "detections"
CLIP_COLUMNS = ["id", "site", "recording_id", "recording_name", "detected_label", "confidence",
                "start_time", "end_time", "path", "sampled_on"]
DETECTION_COLUMNS = ["recording_id", "common_name", "confidence", "start_time", "end_time"]

API_URL = "https://api.wildlifesoundhub.org"
RETRY_STATUS = {502, 503, 504}


def query_api(cookies, path, timeout=120, tries=4, **params):
    """GET `{API_URL}{path}?{params}` and return the JSON body. Gateway errors and timeouts are retried after 10, 20
    and 40 s; the last failure is raised."""
    for attempt in range(tries):
        last = attempt == tries - 1
        try:
            r = requests.get(f"{API_URL}{path}", params=params, cookies=cookies, timeout=timeout)
            if r.status_code not in RETRY_STATUS or last:
                r.raise_for_status()
                return r.json()
        except requests.Timeout:
            if last:
                raise
        time.sleep(10 * 2 ** attempt)


def norm(name):
    """A species name as a class name: 'Power tools' -> 'power_tools', 'Human non-vocal' -> 'human_non_vocal'."""
    return re.sub(r"[\s_-]+", "_", str(name).strip().lower())


def api_names(cookies, cls):
    """The API's common name(s) for a class, e.g. gun -> ['Gun'] (BirdNET's Gun_Gun is stored as Gun / Gun)."""
    species = query_api(cookies, "/species/", q=cls.split("_")[0])
    names = sorted({s["common_name"] for s in species if norm(s["common_name"]) == cls})
    if not names:
        raise SystemExit(f"No species in the API matches {cls!r}")
    return names


def load_recordings(cookies):
    """Every API recording with its site, start time (from the file name) and name, as in the notebook."""
    deployments = pd.DataFrame(query_api(cookies, "/deployments/")).rename(
        columns={"id": "deployment_id", "placename": "site"})
    recordings = pd.DataFrame(query_api(cookies, "/recordings/")).merge(
        deployments[["deployment_id", "site"]], on="deployment_id")
    recordings["time"] = pd.to_datetime(recordings.path.str.extract(r"(\d{8}_\d{6})")[0],
                                        format="%Y%m%d_%H%M%S", errors="coerce")
    recordings["recording_name"] = recordings.site + "/" + recordings.path.map(lambda p: Path(p).stem)
    return recordings


def batches(recordings, sites):
    """(site, cache file, recording ids) per API call: each site's recordings in groups of BATCH. The cache file is
    named after the ids it covers, so new recordings on the API make new calls instead of reusing a stale result."""
    out = []
    for site in sites:
        ids = sorted(recordings.id[recordings.site == site].tolist())
        for i in range(0, len(ids), BATCH):
            chunk = ids[i:i + BATCH]
            key = zlib.crc32(",".join(map(str, chunk)).encode())
            out.append((site, f"{re.sub(r'[^\w.-]', '_', site)}_{key:08x}.csv", chunk))
    return out


def search(cookies, todo, names, min_confidence, cache_dir, workers):
    """Run the API calls not yet in the cache, `workers` at a time. Returns the sites with a failed call."""
    def run(job):
        site, file, ids = job
        rows = [d for name in names for d in query_api(cookies, "/detections/", recording=ids,
                                                         confidence=min_confidence, common_name=name)]
        pd.DataFrame(rows, columns=DETECTION_COLUMNS).to_csv(cache_dir / file, index=False)

    todo = [job for job in todo if not (cache_dir / job[1]).exists()]
    failed, start, shown = set(), time.time(), 0
    print(f"{len(todo)} API calls to make ({workers} at a time)")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, job): job for job in todo}
        for done, future in enumerate(as_completed(futures), 1):
            site = futures[future][0]
            try:
                future.result()
            except requests.RequestException as e:
                failed.add(site)
                print(f"  {site}: failed ({e})")
            if done == len(todo) or time.time() - shown > 30:
                shown = time.time()
                elapsed = shown - start
                print(f"  {done}/{len(todo)} calls, {elapsed / 60:.1f} min, "
                      f"~{elapsed / done * (len(todo) - done) / 60:.0f} min left", flush=True)
    return failed


def existing_clips(cls):
    """Clips that use up the class's caps. Returns (per-site counts, per-recording counts, start times per recording
    of every clip in the clip list). Counts are capped like progress() in the notebook: <= 5 per recording,
    <= 10 per site."""
    ds = pd.read_csv(DATASET)
    rows = [ds.loc[ds.common_name == cls, ["site", "recording_name"]]]
    clips = pd.read_csv(CLIPS) if CLIPS.exists() else pd.DataFrame(columns=CLIP_COLUMNS)
    labels = pd.read_csv(LABELS).drop_duplicates("id", keep="last") if LABELS.exists() else pd.DataFrame(
        columns=["id", cls, "unsure", "unusable"])
    good = labels[(labels.unsure != 1) & (labels.unusable != 1)]
    positive = clips.id.isin(good.id[good[cls] == 1])                                 # labeled: class present
    pending = (clips.detected_label == cls) & ~clips.id.isin(labels.id)               # sampled for it, not labeled
    rows.append(clips.loc[positive | pending, ["site", "recording_name"]])
    rows = pd.concat(rows, ignore_index=True)
    per_rec = rows.groupby(["site", "recording_name"]).size().clip(upper=MAX_PER_RECORDING)
    per_site = per_rec.groupby("site").sum().clip(upper=MAX_PER_SITE)
    taken = clips.groupby("recording_id").start_time.agg(list).to_dict()  # any class, for the 60 s spacing
    return per_site, per_rec.droplevel("site"), taken


def spread(items, k, rng):
    """k items spread over an ordered list: split it into k equal groups and pick one at random from each."""
    return [items[rng.choice(group)] for group in np.array_split(np.arange(len(items)), k)]


def far_apart(dets, taken, n, rng):
    """Up to n detections in random order, each >= MIN_GAP_SECONDS from the others and from `taken` (start times)."""
    starts, rows = list(taken), []
    for i in rng.permutation(len(dets)):
        if len(rows) == n:
            break
        t = dets.start_time.iloc[i]
        if all(abs(t - s) >= MIN_GAP_SECONDS for s in starts):
            starts.append(t)
            rows.append(i)
    return dets.iloc[rows]


def sample_site(dets, taken, site_room, rec_room, rng):
    """Up to `site_room` clips at one site: recordings spread over its dates, each with at most rec_room(rec) clips.
    The notebook's sample_site, with room left by clips the site and its recordings already have."""
    recs = [r for r in dets.sort_values(["time", "recording_id"]).recording_id.unique() if rec_room(r) > 0]
    picks, n = [dets.iloc[:0]], 0
    while recs and n < site_room:
        k = min(len(recs), -(-(site_room - n) // MAX_PER_RECORDING))  # recordings still needed
        for rec in spread(recs, k, rng):
            clips = far_apart(dets[dets.recording_id == rec], taken.get(rec, []),
                              min(rec_room(rec), site_room - n), rng)
            picks.append(clips)
            n += len(clips)
            recs.remove(rec)
    return pd.concat(picks)


def write_project(cls, to_label):
    """annotator_config/projects/noise_<class>.yaml: noise.yaml with the data pointing at the class's list."""
    base = ROOT / "annotator_config" / "projects" / "noise.yaml"
    path = base.with_name(f"noise_{cls}.yaml")
    text = base.read_text().replace("data/annotation/noise_clips.csv", to_label.relative_to(ROOT).as_posix())
    text = re.sub(r"^project_name: .*$", f"project_name: Noise model clips ({cls})", text, flags=re.M)
    path.write_text(f"# Made by scripts/search_detections.py: only the {cls} clips with no label yet.\n{text}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Search many sites for a class's detections and sample clips.")
    parser.add_argument("--class", dest="cls", required=True, choices=CLASSES)
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="share of the API's sites to search, picked at random with --seed (default all)")
    parser.add_argument("--sites", nargs="+", help="search these sites instead")
    parser.add_argument("--workers", type=int, default=3, help="API calls at a time (more makes the API time out)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-per-site", type=int, default=MAX_PER_SITE,
                        help=f"clips to sample per site this run (default {MAX_PER_SITE}; the site cap still applies)")
    parser.add_argument("--new-recordings", action="store_true",
                        help="skip recordings that already have a clip of any class in the clip list")
    parser.add_argument("--new-sites", action="store_true", help="only sample sites that don't have the class yet")
    parser.add_argument("--max-clips", type=int, help="sample at most this many clips, from sites picked at random")
    parser.add_argument("--dry-run", action="store_true", help="search, then print the sample without writing it")
    args = parser.parse_args()
    cls = args.cls

    load_dotenv(ROOT / ".env", override=True)
    cookies = {"__Secure-authjs.session-token": os.environ["API_TOKEN"]}
    query_api(cookies, "/users/me")  # a 401 error here means API_TOKEN in .env has expired
    names = api_names(cookies, cls)
    recordings = load_recordings(cookies)
    all_sites = sorted(recordings.site.unique())
    if args.sites:
        unknown = set(args.sites) - set(all_sites)
        assert not unknown, f"Not sites on the API: {', '.join(sorted(unknown))}"
        sites = args.sites
    else:
        order = np.random.default_rng(args.seed).permutation(all_sites)
        sites = sorted(order[:math.ceil(args.fraction * len(order))])
    print(f"{cls} (API name {', '.join(names)}) at confidence >= {args.min_confidence}: "
          f"searching {len(sites)} of {len(all_sites)} sites, "
          f"{recordings.site.isin(sites).sum():,} recordings")

    cache_dir = CACHE / f"{cls}_{args.min_confidence:g}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = batches(recordings, sites)
    failed = search(cookies, jobs, names, args.min_confidence, cache_dir, args.workers)

    # Detections of the sites whose calls all succeeded
    found = [pd.read_csv(cache_dir / file).assign(site=site) for site, file, _ in jobs
             if site not in failed and (cache_dir / file).exists()]
    hits = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=[*DETECTION_COLUMNS, "site"])
    hits = hits.merge(recordings[["id", "path", "time", "recording_name"]].rename(columns={"id": "recording_id"}),
                      on="recording_id")
    hits["start_time"] = hits.start_time.astype(float)  # ids look like 13888_12.0, as in the notebook
    hits = hits.drop_duplicates(["recording_id", "start_time"])
    print(f"{len(hits):,} detections in {hits.recording_id.nunique():,} recordings at {hits.site.nunique()} sites")

    per_site, per_rec, taken = existing_clips(cls)
    if args.new_recordings:
        hits = hits[~hits.recording_id.isin(taken)]  # `taken` holds every recording in the clip list
    if args.new_sites:
        hits = hits[~hits.site.isin(per_site.index)]  # sites with a clip of the class, labeled or not
    rec_name = recordings.set_index("id").recording_name
    picks = []
    for site, dets in hits.groupby("site"):
        rng = np.random.default_rng([SEED, zlib.crc32(f"{cls}|{site}".encode())])  # the notebook's seed per site
        picks.append(sample_site(dets, taken, min(args.max_per_site, MAX_PER_SITE - per_site.get(site, 0)),
                                 lambda rec: MAX_PER_RECORDING - per_rec.get(rec_name[rec], 0), rng))
    new = pd.concat(picks) if picks else hits.iloc[:0]
    if args.max_clips and len(new) > args.max_clips:  # whole sites, in a seeded random order, up to the limit
        sizes = new.groupby("site").size()
        order = np.random.default_rng(args.seed).permutation(sizes.index.to_numpy())
        keep = order[sizes[order].cumsum().to_numpy() <= args.max_clips]
        new = new[new.site.isin(keep)]
    new = new.assign(id=new.recording_id.astype(str) + "_" + new.start_time.astype(str), detected_label=cls,
                     path="s3://" + new.path, sampled_on=pd.Timestamp.today().date().isoformat())[CLIP_COLUMNS]

    summary = new.groupby("site").agg(recordings=("recording_id", "nunique"), clips=("id", "size"))
    summary["already_had"] = summary.index.map(lambda s: per_site.get(s, 0))
    if len(summary):
        print(summary.to_string())
    had = set(per_site.index)
    print(f"\nSampled {len(new)} clips from {new.recording_id.nunique()} recordings at {new.site.nunique()} sites "
          f"({len(set(new.site) - had)} sites with no {cls} yet).")
    print(f"{cls} now: {per_site.sum()} clips, {len(had)} sites, {len(per_rec)} recordings, counting clips not "
          f"labeled yet. Targets: {TARGETS['clips']} clips, {TARGETS['sites']} sites, "
          f"{TARGETS['recordings']} recordings.")
    if failed:
        print(f"Not sampled, an API call failed (rerun to retry): {', '.join(sorted(failed))}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    sampled = pd.read_csv(CLIPS) if CLIPS.exists() else pd.DataFrame(columns=CLIP_COLUMNS)
    CLIPS.parent.mkdir(parents=True, exist_ok=True)
    clips = (pd.concat([sampled, new]) if len(sampled) else new).drop_duplicates("id")
    clips.to_csv(CLIPS, index=False)
    labeled = set(pd.read_csv(LABELS).id) if LABELS.exists() else set()
    to_label = CLIPS.with_name(f"{cls}_to_label.csv")
    todo = clips[(clips.detected_label == cls) & ~clips.id.isin(labeled)]
    todo.to_csv(to_label, index=False)
    project = write_project(cls, to_label)
    print(f"Added {len(clips) - len(sampled)} clips to {CLIPS.relative_to(ROOT)}.")
    print(f"To label: {to_label.relative_to(ROOT)} ({len(todo)} clips). "
          f"Open it in step 4 with BioacousticAnnotator(project=\"{project.relative_to(ROOT)}\").")


if __name__ == "__main__":
    main()
