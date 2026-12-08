### Clips, recordings and sites per class (final multi-label dataset)

A clip counts for every class heard in it. Each recording is a test or a training recording, never both. Max N is the largest training size the class supports (N clips of the class + N negatives) on the grid 5, 10, 20, 40, 60, 80, 160. * fewer than 90 clips (low sample).

| Class | Clips | Recordings | Sites | Test recordings / clips | Training recordings / clips | Training sites | Max N |
|---|---|---|---|---|---|---|---|
| Device static | 216 | 154 | 76 | 41 / 56 | 113 / 160 | 63 | 160 |
| Generator | 134 | 82 | 43 | 34 / 52 | 48 / 82 | 30 | 80 |
| Traffic | 483 | 314 | 139 | 59 / 97 | 255 / 386 | 126 | 160 |
| Engine | 128 | 106 | 76 | 55 / 63 | 51 / 65 | 45 | 60 |
| Power tools | 189 | 111 | 62 | 35 / 60 | 76 / 129 | 49 | 80 |
| Human vocal | 181 | 107 | 68 | 32 / 59 | 75 / 122 | 54 | 80 |
| Airplane | 328 | 278 | 177 | 50 / 52 | 228 / 276 | 153 | 160 |
| Gun* | 39 | 36 | 30 | 17 / 19 | 19 / 20 | 18 | 20 |
| Wind | 367 | 270 | 131 | 38 / 51 | 232 / 316 | 120 | 160 |
| Water | 238 | 171 | 100 | 42 / 54 | 129 / 184 | 84 | 160 |
| None of the classes (negatives only) | 251 | 196 | 109 | 41 / 52 | 155 / 199 | 95 |  |
| **All clips** | 2,031 | 1,245 | 408 | 252 / 460 | 993 / 1,571 | 365 |  |

Sites: 408 in all; 125 have both test and training recordings (different recordings). 71 of the 460 test clips come from a site with no training recording.
BirdNET 2.4 multi-label model (all data), every class's output pooled: AUC 0.92 and AP 0.69 on the 71 test clips from new sites vs AUC 0.89 and AP 0.62 on the 389 from sites with training recordings (too few clips for a per-class comparison).
