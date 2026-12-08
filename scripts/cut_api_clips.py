"""Cuts each API clip of data/final/clips.csv (scripts/build_final_dataset.py) to a 3 s wav from its recording on
S3, with the annotator's partial FLAC reader: data/final/clips/api_<id>.wav, mono 16-bit at the recording's
sample rate, like the old clips in data/clips/. Clips already cut are skipped, so it can be stopped and rerun.

With --seconds 5 or 10: the window-length versions instead (experiments/multilabel_extra.py, window size):
data/final/windows/{5s,10s}/api_<id>.wav, the same centre as the 3 s clip. A window that would run past either end
of its recording is not written (listed as "edge"), as in scripts/make_window_clips.py.

Needs the AWS keys in .env (as the annotator does) and the annotate environment.

Usage:
    pixi run -e annotate python -m scripts.cut_api_clips [--workers 8]
    pixi run -e annotate python -m scripts.cut_api_clips --seconds 5
    pixi run -e annotate python -m scripts.cut_api_clips --seconds 10
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import soundfile as sf
from dotenv import load_dotenv

from core.paths import DATA, ROOT

CLIP_SECONDS = 3.0


def window_dir(seconds: float):
    return ROOT / "data" / "final" / "windows" / f"{seconds:g}s"


def target(row, seconds: float):
    return ROOT / row.audio_dir / row.clip_id if seconds == CLIP_SECONDS else window_dir(seconds) / row.clip_id


def cut(row, seconds: float = CLIP_SECONDS) -> str | None:
    """Write one clip (seconds long, centred on the 3 s clip's centre); returns an error message, or None."""
    from jupyter_bioacoustic.audio.io import read_segment
    out = target(row, seconds)
    start = float(row.start_time) + (CLIP_SECONDS - seconds) / 2
    if start < 0:
        return f"{row.clip_id}: edge (window starts before the recording)"
    try:
        raw, sr = read_segment(row.s3_path, start, seconds)
        audio = raw.mean(axis=1) if raw.ndim == 2 else raw  # (samples, channels) -> mono
        if len(audio) < round(seconds * sr) - 1:
            return f"{row.clip_id}: edge (window runs past the end of the recording)"
        tmp = out.with_suffix(".tmp.wav")
        sf.write(tmp, audio, sr, subtype="PCM_16")
        tmp.replace(out)  # never a torn file
        return None
    except Exception as e:  # noqa: BLE001  (report every failure, keep going)
        return f"{row.clip_id}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Cut the API clips of the final dataset from S3.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=CLIP_SECONDS,
                        help="window length; other than 3 s writes to data/final/windows/<seconds>s/")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=True)

    clips = pd.read_csv(DATA / "final" / "clips.csv")
    api = clips[clips.source == "api"]
    todo = [r for r in api.itertuples() if not target(r, args.seconds).is_file()]
    print(f"{len(api)} API clips, {len(api) - len(todo)} already cut, {len(todo)} to cut ({args.workers} at a time)")
    if not todo:
        return
    target(todo[0], args.seconds).parent.mkdir(parents=True, exist_ok=True)
    errors, start = [], time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(cut, r, args.seconds) for r in todo]), 1):
            if (err := f.result()):
                errors.append(err)
            if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} ({time.time() - start:.0f} s)", flush=True)
    print(f"Cut {len(todo) - len(errors)} clips to {target(todo[0], args.seconds).parent}")
    for err in errors:
        print(f"  failed: {err}")


if __name__ == "__main__":
    main()
