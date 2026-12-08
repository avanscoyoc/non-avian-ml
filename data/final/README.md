# data/final

The final multi-label dataset, and exactly which clips every experiment on it trained and tested on. Use the
tables to reproduce the results, or to test your own model on the same clips without any code from this
repository.

| File | What it is | In git |
| --- | --- | --- |
| `clips.csv` | **Start here.** One row per clip: every sound heard in it (0/1 per sound), site, recording, source. | yes |
| `partition.csv` | Every clip's split (test or training recording), its classes and the cross-validation fold used to choose cut-offs. | yes |
| `experiments.csv.gz` | Every training and test set of every experiment, one row per clip per set. | yes |
| `window_clips.csv` | The window-length clips: where each clip's 3, 5 and 10 s versions are. | yes |
| `clips/` | The 1,527 clips found through the API (`api_<id>_<start>.wav`, 3 s). | no (see below) |
| `windows/` | 5 and 10 s versions of the API clips; 3, 5 and 10 s versions of old clips. | no (see below) |

The 504 old clips are the paper's clips, at `data/clips/{class}/{clip_id}` (Zenodo, see the main README).

## clips.csv

2,031 clips of 3 s: 504 old clips and 1,527 API clips, from 1,245 recordings. Every sound heard in a clip is
labelled, so a clip can have several sounds or none.

| Column | Meaning |
| --- | --- |
| `clip_id`, `audio_dir` | The audio is at `{audio_dir}/{clip_id}`. |
| `source` | `old` (the paper's clips) or `api` (found through the annotation API). |
| `reviewed` | Listened to and labelled in the review. All clips are. |
| `site`, `recording` | Where and from which recording. The split holds out whole recordings. |
| `start_time` | API clips: start of the 3 s clip in the recording (s). |
| `engine` ... `thud` | 1 if the sound was heard in the clip. The experiments use 10 of them as classes: device static, generator, traffic, engine, power tools, human vocal, airplane, gun, wind, water. Human non-vocal is labelled but not a class. |
| `other_labels` | Other sounds heard (animals, notes), `; `-separated. |
| `negative_group` | For clips with none of the classes: what they contain. |
| `detected_label` | API clips: the BirdNET label the clip was found by. |
| `s3_path` | API clips: the source recording. |

Clips with none of the 10 classes are grouped as impulsive (thud, metal clanging, fireworks, siren, thunder,
hammering), animal or other (`no_class_group` in `partition.csv`).

## partition.csv

| Column | Meaning |
| --- | --- |
| `clip_id`, `audio_path` | The clip and its audio file. |
| `split` | `test` if its recording is held out (252 recordings, 460 clips), else `train`. |
| `cv_fold` | Training clips: the fold (0-4, whole recordings) used to choose each class's cut-off. |
| `classes` | Its classes, `;`-separated (empty: none). |
| `no_class_group` | `impulsive`, `animal` or `other` for clips with none of the classes. |

## experiments.csv.gz

| Column | Meaning |
| --- | --- |
| `experiment` | `multilabel`, `binary`, `cross_detection_all_data` or `window_length` |
| `target` | The class a binary detector finds. Empty for `multilabel`. |
| `n` | Training clips per class (N); `all` = every training clip. Empty on test rows. |
| `seed` | Random training draw, 1-10. Empty on test rows and for `multilabel` with `n = all` (the same set for every seed). |
| `set` | `train` or `test` |
| `clip_id` | The clip |
| `label` | Binary experiments: 1 = has the target, 0 = a negative (never contains the target). Empty for `multilabel`: its labels are the class columns of `clips.csv`. |

| `experiment` | Code and figures | Training sets | Test set |
| --- | --- | --- | --- |
| `multilabel` | `experiments/multilabel.py`: the multi-label model, confusion matrices, precision-recall curves, rule of thumb | Per seed, N = 20, 40, 60, 80, 160 clips of every class (counting every class in a clip) plus N with none; and all training clips. N = 60 is the headline (the paper's figures); all training clips is the final model. | Every clip in the test recordings (460) |
| `binary` | `experiments/multilabel.py` (balanced detectors) and `experiments/multilabel_extra.py`: saturation, head comparison, cross-detection at N = 60 (or the class's largest N), relabelling check (its one-label-per-clip sets are not listed: they follow from `detected_label` in `clips.csv`, see `experiments/multilabel_extra.one_label`) | Per target, N = 5, 10, 20, 40, 60, 80, 160 as far as the class allows × 10 seeds: N clips of the class + N negatives. | Per target: its test clips + as many negatives |
| `cross_detection_all_data` | `experiments/multilabel_extra.py`: cross-detection on all data | Per target, all of its training clips + as many negatives × 10 seeds | The `multilabel` test set |
| `window_length` | `experiments/multilabel_extra.py`: window size (BirdNET 3.0) | Per target, N = 60 (gun: all 19 of its clips) × 10 seeds, only clips with all three windows | Per target: its test clips + as many negatives (clips with all three windows) |

The code draws the same sets from `clips.csv` and the seeds in `config.yaml`; this table is for checking them, or
for using them without the code.

```python
import pandas as pd

e = pd.read_csv("data/final/experiments.csv.gz", dtype=str)
clips = pd.read_csv("data/final/clips.csv")

# The multi-label model trained on 60 clips per class (the headline N), seed 3, and its test set
ml = e[e.experiment == "multilabel"]
train = clips[clips.clip_id.isin(ml[(ml.set == "train") & (ml.n == "60") & (ml.seed == "3")].clip_id)]
test = clips[clips.clip_id.isin(ml[ml.set == "test"].clip_id)]

# The gun detector, N = 20, seed 1
b = e[(e.experiment == "binary") & (e.target == "gun")]
train = b[(b.set == "train") & (b.n == "20") & (b.seed == "1")]
test = b[b.set == "test"]
```

## Reproducing the experiments

1. **Audio.** Old clips: `data/clips/` from Zenodo. API clips: either copy `data/final/clips/` from a shared
   copy, or cut them from S3 (needs the AWS keys for the bucket in `.env`):
   `pixi run -e annotate python -m scripts.cut_api_clips`.
2. **The multi-label model and its figures:**
   `pixi run multilabel --models birdnet birdnet3 perch perch2 cnn14 resnet`. On a machine with less than 8 GB of
   memory run one model per call (Perch v8 needs about 4 GB free).
3. **The paper's other experiments on this dataset:** `pixi run multilabel-extra`.
4. **Window length** additionally needs the longer windows: `data/windows/` from Zenodo (the paper's window set),
   the API clips' windows (`pixi run -e annotate python -m scripts.cut_api_clips --seconds 5`, then
   `--seconds 10`) and the old clips' windows, cut from the source recordings (run from the folder that contains
   `audio/`): `python3 scripts/make_window_clips.py --csv data/metadata.csv --only data/final/clips.csv
   --out data/final/windows`.

`clips.csv` itself is built from the annotation exports by `scripts/build_final_dataset.py`.
