### What labelling every sound did (binary detectors, N = 60 clips per class; gun: all its clips)

Mean AUC over the 6 embedding models (10 draws each). *One label per clip*: each clip keeps only the class it was collected for (the class searched for in the API, or the old dataset's label), so a clip of another class with this class in the background can be a negative, as in a single-label dataset. *Every sound labelled*: the final dataset; negatives never contain the class.

| Class | Trained and tested with every sound labelled | Trained with one label, tested with every sound labelled | Trained and tested with one label | One-label training negatives that contain the class | One-label test negatives that contain the class |
|---|---|---|---|---|---|
| Device static | 0.722 | 0.712 | 0.771 | 1% | 0% |
| Generator | 0.751 | 0.689 | 0.785 | 5% | 3% |
| Traffic | 0.733 | 0.703 | 0.816 | 10% | 10% |
| Engine | 0.764 | 0.701 | 0.735 | 0% | 3% |
| Power tools | 0.957 | 0.955 | 0.950 | 0% | 0% |
| Human vocal | 0.889 | 0.892 | 0.875 | 0% | 0% |
| Airplane | 0.798 | 0.820 | 0.836 | 3% | 5% |
| Gun | 0.953 | 0.951 | 0.950 | 0% | 0% |
| Wind | 0.923 | 0.914 | 0.939 | 7% | 4% |
| Water | 0.800 | 0.807 | 0.780 | 0% | 5% |
| **Mean** | 0.829 | 0.814 | 0.844 | 3% | 3% |

By embedding model (mean over classes):

| Model | Every sound labelled | One label, tested with every sound labelled | One label, tested with one label |
|---|---|---|---|
| BirdNET 2.4 | 0.859 | 0.844 | 0.870 |
| BirdNET 3.0 | 0.767 | 0.737 | 0.792 |
| Perch v8 | 0.816 | 0.805 | 0.830 |
| Perch 2.0 | 0.848 | 0.837 | 0.865 |
| CNN14 (AudioSet) | 0.868 | 0.852 | 0.870 |
| ResNet-18 (ImageNet) | 0.815 | 0.811 | 0.836 |

### The old clips: old label against the labels after relabelling

504 old clips are in the final dataset (the rest of the 6,547 were left out by the sampling caps before relabelling). Every sound heard in them was labelled.

| Old label | Clips kept | Still have it | Also have another class | Lost it: now |
|---|---|---|---|---|
| Engine | 126 | 10 | 3 | Airplane 66, Traffic 30, none of the classes 10, Traffic;Airplane 6, Power tools 1, Airplane;Wind 1, Generator 1, Traffic;Water 1 |
| Wind | 71 | 70 | 44 | none of the classes 1 |
| Device static | 38 | 22 | 5 | Water 8, Traffic 4, Traffic;Water 3, Wind 1 |
| Traffic | 36 | 29 | 8 | Generator 4, Engine 1, Wind 1, Water 1 |
| Generator | 32 | 28 | 1 | Wind 2, Traffic 1, none of the classes 1 |
| Human vocal | 19 | 19 | 4 | – |
| Airplane | 10 | 7 | 0 | Traffic 3 |
| Power tools | 8 | 7 | 0 | Airplane 1 |
| Water | 2 | 2 | 2 | – |
| Gun | 1 | 1 | 0 | – |

Other old clips (animals and dropped noise classes): 161, of which 63 turned out to contain one of the classes.
