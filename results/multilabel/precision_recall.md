### BirdNET 2.4, trained on all annotations

Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on held-out training recordings (never the test clips): balanced = the best F1 (misses and false alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps of where noise occurs. Chance AP = the share of test clips with the class.

| Class | Test clips | Chance AP | AP | AUC | Balanced (best F1) cut-off: precision | recall | 70% precision cut-off: precision | recall |
|---|---|---|---|---|---|---|---|---|
| Device static | 56 | 0.12 | 0.46 (0.32–0.61) | 0.78 | 0.73 (0.59–0.85) | 0.33 (0.20–0.49) | 0.88 (0.73–1.00) | 0.06 (0.02–0.11) |
| Generator | 52 | 0.11 | 0.51 (0.32–0.65) | 0.84 | 0.66 (0.47–0.80) | 0.32 (0.19–0.43) | 0.82 (0.47–0.98) | 0.16 (0.06–0.26) |
| Traffic | 97 | 0.21 | 0.68 (0.58–0.76) | 0.88 | 0.50 (0.41–0.59) | 0.81 (0.73–0.89) | 0.65 (0.56–0.74) | 0.60 (0.50–0.69) |
| Engine | 63 | 0.14 | 0.26 (0.19–0.39) | 0.73 | 0.29 (0.20–0.40) | 0.42 (0.32–0.52) | – | 0.00 (0.00–0.00) |
| Power tools | 60 | 0.13 | 0.91 (0.80–0.96) | 0.98 | 0.87 (0.76–0.95) | 0.79 (0.67–0.89) | 0.78 (0.66–0.87) | 0.89 (0.81–0.96) |
| Human vocal | 59 | 0.13 | 0.74 (0.56–0.85) | 0.94 | 0.67 (0.51–0.79) | 0.68 (0.55–0.78) | 0.80 (0.64–0.91) | 0.45 (0.32–0.57) |
| Airplane | 52 | 0.11 | 0.51 (0.38–0.67) | 0.84 | 0.50 (0.37–0.66) | 0.57 (0.43–0.71) | 0.58 (0.42–0.76) | 0.46 (0.32–0.59) |
| Gun* | 19 | 0.04 | 0.77 (0.54–0.94) | 0.99 | 0.76 (0.43–0.98) | 0.44 (0.23–0.66) | 0.90 (0.17–1.00) | 0.09 (0.01–0.20) |
| Wind | 51 | 0.11 | 0.81 (0.70–0.90) | 0.95 | 0.71 (0.59–0.82) | 0.76 (0.64–0.86) | 0.57 (0.46–0.68) | 0.87 (0.77–0.95) |
| Water | 54 | 0.12 | 0.60 (0.47–0.72) | 0.86 | 0.89 (0.79–0.95) | 0.31 (0.18–0.44) | 0.72 (0.60–0.82) | 0.39 (0.27–0.52) |
| **Mean** |  | 0.12 | 0.63 (0.58–0.67) | 0.88 | 0.66 (0.61–0.70) | 0.54 (0.50–0.58) | 0.73 (0.67–0.79) | 0.40 (0.37–0.43) |

\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.

### BirdNET 3.0, trained on all annotations

Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on held-out training recordings (never the test clips): balanced = the best F1 (misses and false alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps of where noise occurs. Chance AP = the share of test clips with the class.

| Class | Test clips | Chance AP | AP | AUC | Balanced (best F1) cut-off: precision | recall | 70% precision cut-off: precision | recall |
|---|---|---|---|---|---|---|---|---|
| Device static | 56 | 0.12 | 0.38 (0.24–0.52) | 0.72 | 0.46 (0.26–0.64) | 0.26 (0.13–0.40) | 1.00 (1.00–1.00) | 0.02 (0.00–0.06) |
| Generator | 52 | 0.11 | 0.31 (0.16–0.47) | 0.70 | 0.34 (0.18–0.51) | 0.33 (0.18–0.47) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| Traffic | 97 | 0.21 | 0.38 (0.28–0.48) | 0.73 | 0.30 (0.23–0.37) | 0.80 (0.72–0.87) | – | 0.00 (0.00–0.00) |
| Engine | 63 | 0.14 | 0.19 (0.14–0.26) | 0.67 | 0.19 (0.13–0.27) | 0.40 (0.32–0.48) | – | 0.00 (0.00–0.00) |
| Power tools | 60 | 0.13 | 0.75 (0.61–0.84) | 0.92 | 0.68 (0.53–0.81) | 0.66 (0.56–0.76) | 0.74 (0.58–0.86) | 0.57 (0.46–0.69) |
| Human vocal | 59 | 0.13 | 0.35 (0.23–0.46) | 0.80 | 0.34 (0.22–0.45) | 0.61 (0.49–0.73) | – | 0.00 (0.00–0.00) |
| Airplane | 52 | 0.11 | 0.44 (0.30–0.59) | 0.79 | 0.32 (0.23–0.44) | 0.54 (0.41–0.68) | 0.93 (0.57–1.00) | 0.01 (0.00–0.03) |
| Gun* | 19 | 0.04 | 0.27 (0.08–0.52) | 0.74 | 0.39 (0.06–0.62) | 0.24 (0.05–0.48) | – | 0.00 (0.00–0.00) |
| Wind | 51 | 0.11 | 0.70 (0.56–0.80) | 0.93 | 0.57 (0.44–0.71) | 0.68 (0.55–0.79) | 0.54 (0.41–0.67) | 0.71 (0.58–0.81) |
| Water | 54 | 0.12 | 0.42 (0.30–0.55) | 0.77 | 0.48 (0.32–0.62) | 0.31 (0.19–0.43) | 0.63 (0.45–0.81) | 0.27 (0.15–0.40) |
| **Mean** |  | 0.12 | 0.42 (0.38–0.46) | 0.78 | 0.41 (0.36–0.45) | 0.48 (0.44–0.52) | 0.69 (0.56–0.82) | 0.16 (0.14–0.18) |

\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.

### CNN14 (AudioSet), trained on all annotations

Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on held-out training recordings (never the test clips): balanced = the best F1 (misses and false alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps of where noise occurs. Chance AP = the share of test clips with the class.

| Class | Test clips | Chance AP | AP | AUC | Balanced (best F1) cut-off: precision | recall | 70% precision cut-off: precision | recall |
|---|---|---|---|---|---|---|---|---|
| Device static | 56 | 0.12 | 0.39 (0.26–0.54) | 0.67 | 0.49 (0.29–0.70) | 0.30 (0.16–0.47) | – | 0.00 (0.00–0.00) |
| Generator | 52 | 0.11 | 0.45 (0.29–0.59) | 0.78 | 0.56 (0.40–0.70) | 0.35 (0.23–0.49) | 0.89 (0.37–1.00) | 0.04 (0.01–0.08) |
| Traffic | 97 | 0.21 | 0.56 (0.44–0.65) | 0.83 | 0.42 (0.33–0.50) | 0.77 (0.69–0.84) | 0.66 (0.51–0.78) | 0.21 (0.13–0.27) |
| Engine | 63 | 0.14 | 0.35 (0.25–0.47) | 0.76 | 0.42 (0.28–0.55) | 0.28 (0.19–0.38) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| Power tools | 60 | 0.13 | 0.71 (0.55–0.84) | 0.96 | 0.73 (0.58–0.85) | 0.72 (0.58–0.85) | 0.69 (0.55–0.82) | 0.80 (0.67–0.90) |
| Human vocal | 59 | 0.13 | 0.73 (0.59–0.83) | 0.93 | 0.81 (0.66–0.91) | 0.48 (0.34–0.60) | 0.76 (0.59–0.87) | 0.50 (0.36–0.63) |
| Airplane | 52 | 0.11 | 0.50 (0.37–0.64) | 0.86 | 0.35 (0.26–0.46) | 0.72 (0.61–0.82) | 0.49 (0.35–0.65) | 0.40 (0.29–0.52) |
| Gun* | 19 | 0.04 | 0.84 (0.64–0.97) | 0.98 | 0.90 (0.70–1.00) | 0.64 (0.41–0.85) | 0.90 (0.64–1.00) | 0.48 (0.26–0.70) |
| Wind | 51 | 0.11 | 0.85 (0.73–0.93) | 0.96 | 0.71 (0.56–0.84) | 0.84 (0.73–0.92) | 0.53 (0.41–0.65) | 0.92 (0.83–0.98) |
| Water | 54 | 0.12 | 0.70 (0.60–0.80) | 0.89 | 0.81 (0.69–0.91) | 0.47 (0.33–0.62) | 0.72 (0.59–0.83) | 0.52 (0.38–0.67) |
| **Mean** |  | 0.12 | 0.61 (0.57–0.64) | 0.86 | 0.62 (0.58–0.66) | 0.56 (0.52–0.60) | 0.69 (0.56–0.74) | 0.39 (0.35–0.42) |

\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.

### Perch v8, trained on all annotations

Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on held-out training recordings (never the test clips): balanced = the best F1 (misses and false alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps of where noise occurs. Chance AP = the share of test clips with the class.

| Class | Test clips | Chance AP | AP | AUC | Balanced (best F1) cut-off: precision | recall | 70% precision cut-off: precision | recall |
|---|---|---|---|---|---|---|---|---|
| Device static | 56 | 0.12 | 0.43 (0.29–0.59) | 0.76 | 0.57 (0.37–0.77) | 0.34 (0.20–0.51) | 0.53 (0.00–1.00) | 0.02 (0.00–0.06) |
| Generator | 52 | 0.11 | 0.51 (0.33–0.65) | 0.82 | 0.49 (0.32–0.65) | 0.37 (0.22–0.52) | 0.89 (0.75–0.98) | 0.15 (0.05–0.25) |
| Traffic | 97 | 0.21 | 0.62 (0.49–0.73) | 0.84 | 0.47 (0.37–0.56) | 0.78 (0.68–0.86) | 0.72 (0.60–0.81) | 0.33 (0.23–0.43) |
| Engine | 63 | 0.14 | 0.25 (0.18–0.36) | 0.70 | 0.27 (0.17–0.38) | 0.30 (0.21–0.40) | 0.50 (0.00–1.00) | 0.00 (0.00–0.00) |
| Power tools | 60 | 0.13 | 0.75 (0.58–0.87) | 0.94 | 0.77 (0.63–0.88) | 0.76 (0.64–0.87) | 0.76 (0.62–0.88) | 0.78 (0.66–0.89) |
| Human vocal | 59 | 0.13 | 0.75 (0.58–0.85) | 0.93 | 0.65 (0.49–0.78) | 0.65 (0.51–0.75) | 0.76 (0.58–0.88) | 0.52 (0.36–0.65) |
| Airplane | 52 | 0.11 | 0.53 (0.38–0.68) | 0.83 | 0.40 (0.30–0.53) | 0.60 (0.48–0.72) | 0.56 (0.42–0.73) | 0.48 (0.35–0.61) |
| Gun* | 19 | 0.04 | 0.77 (0.57–0.92) | 0.98 | 0.75 (0.56–0.92) | 0.69 (0.48–0.87) | 0.91 (0.62–1.00) | 0.07 (0.02–0.14) |
| Wind | 51 | 0.11 | 0.71 (0.56–0.83) | 0.92 | 0.60 (0.45–0.73) | 0.68 (0.53–0.81) | 0.47 (0.35–0.59) | 0.77 (0.65–0.88) |
| Water | 54 | 0.12 | 0.62 (0.49–0.75) | 0.86 | 0.82 (0.68–0.94) | 0.39 (0.27–0.54) | 0.74 (0.60–0.86) | 0.44 (0.29–0.58) |
| **Mean** |  | 0.12 | 0.59 (0.55–0.64) | 0.86 | 0.58 (0.54–0.62) | 0.56 (0.51–0.60) | 0.70 (0.58–0.78) | 0.36 (0.33–0.39) |

\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.

### Perch 2.0, trained on all annotations

Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on held-out training recordings (never the test clips): balanced = the best F1 (misses and false alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps of where noise occurs. Chance AP = the share of test clips with the class.

| Class | Test clips | Chance AP | AP | AUC | Balanced (best F1) cut-off: precision | recall | 70% precision cut-off: precision | recall |
|---|---|---|---|---|---|---|---|---|
| Device static | 56 | 0.12 | 0.58 (0.42–0.72) | 0.82 | 0.72 (0.55–0.88) | 0.36 (0.22–0.51) | 1.00 (1.00–1.00) | 0.10 (0.04–0.18) |
| Generator | 52 | 0.11 | 0.52 (0.33–0.68) | 0.85 | 0.56 (0.33–0.74) | 0.38 (0.21–0.53) | 0.82 (0.51–0.96) | 0.22 (0.07–0.36) |
| Traffic | 97 | 0.21 | 0.65 (0.53–0.75) | 0.87 | 0.58 (0.48–0.68) | 0.70 (0.59–0.80) | 0.69 (0.56–0.79) | 0.53 (0.40–0.63) |
| Engine | 63 | 0.14 | 0.37 (0.26–0.52) | 0.76 | 0.42 (0.30–0.54) | 0.45 (0.35–0.56) | 0.42 (0.00–1.00) | 0.00 (0.00–0.01) |
| Power tools | 60 | 0.13 | 0.83 (0.68–0.93) | 0.95 | 0.76 (0.62–0.85) | 0.81 (0.68–0.91) | 0.68 (0.53–0.79) | 0.84 (0.73–0.93) |
| Human vocal | 59 | 0.13 | 0.73 (0.55–0.84) | 0.93 | 0.65 (0.46–0.77) | 0.63 (0.47–0.77) | 0.69 (0.50–0.81) | 0.60 (0.44–0.74) |
| Airplane | 52 | 0.11 | 0.56 (0.40–0.71) | 0.88 | 0.46 (0.34–0.59) | 0.66 (0.53–0.79) | 0.58 (0.42–0.77) | 0.47 (0.33–0.60) |
| Gun* | 19 | 0.04 | 0.91 (0.78–0.99) | 1.00 | 0.81 (0.63–0.95) | 0.82 (0.64–0.95) | 0.90 (0.73–1.00) | 0.55 (0.34–0.75) |
| Wind | 51 | 0.11 | 0.81 (0.67–0.91) | 0.96 | 0.73 (0.58–0.85) | 0.74 (0.59–0.86) | 0.54 (0.43–0.66) | 0.94 (0.87–0.99) |
| Water | 54 | 0.12 | 0.69 (0.56–0.80) | 0.88 | 0.79 (0.69–0.89) | 0.49 (0.35–0.65) | 0.69 (0.56–0.81) | 0.54 (0.39–0.69) |
| **Mean** |  | 0.12 | 0.67 (0.62–0.71) | 0.89 | 0.65 (0.60–0.69) | 0.60 (0.56–0.64) | 0.72 (0.63–0.78) | 0.48 (0.44–0.52) |

\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.

### ResNet-18 (ImageNet), trained on all annotations

Mean of 10 seeds, with 95% CIs from resampling the test recordings. Two cut-offs per class, chosen on held-out training recordings (never the test clips): balanced = the best F1 (misses and false alarms weighed equally); 70% precision = the lowest cut-off reaching 70% precision, e.g. for maps of where noise occurs. Chance AP = the share of test clips with the class.

| Class | Test clips | Chance AP | AP | AUC | Balanced (best F1) cut-off: precision | recall | 70% precision cut-off: precision | recall |
|---|---|---|---|---|---|---|---|---|
| Device static | 56 | 0.12 | 0.42 (0.28–0.58) | 0.69 | 0.61 (0.41–0.82) | 0.33 (0.19–0.50) | 1.00 (1.00–1.00) | 0.00 (0.00–0.01) |
| Generator | 52 | 0.11 | 0.36 (0.21–0.52) | 0.79 | 0.39 (0.22–0.53) | 0.46 (0.28–0.63) | 0.51 (0.09–0.91) | 0.03 (0.00–0.06) |
| Traffic | 97 | 0.21 | 0.42 (0.32–0.53) | 0.76 | 0.36 (0.28–0.44) | 0.73 (0.62–0.81) | – | 0.00 (0.00–0.00) |
| Engine | 63 | 0.14 | 0.31 (0.22–0.41) | 0.73 | 0.26 (0.19–0.33) | 0.59 (0.48–0.70) | – | 0.00 (0.00–0.00) |
| Power tools | 60 | 0.13 | 0.69 (0.48–0.83) | 0.94 | 0.62 (0.48–0.75) | 0.74 (0.61–0.84) | 0.64 (0.49–0.77) | 0.72 (0.61–0.83) |
| Human vocal | 59 | 0.13 | 0.45 (0.27–0.61) | 0.81 | 0.38 (0.23–0.51) | 0.47 (0.33–0.60) | 0.78 (0.36–0.97) | 0.10 (0.03–0.18) |
| Airplane | 52 | 0.11 | 0.41 (0.28–0.56) | 0.81 | 0.28 (0.20–0.38) | 0.69 (0.59–0.80) | 0.86 (0.62–0.96) | 0.06 (0.02–0.10) |
| Gun* | 19 | 0.04 | 0.74 (0.52–0.90) | 0.98 | 0.75 (0.51–0.93) | 0.55 (0.32–0.76) | 1.00 (1.00–1.00) | 0.01 (0.00–0.02) |
| Wind | 51 | 0.11 | 0.82 (0.70–0.90) | 0.95 | 0.78 (0.64–0.89) | 0.75 (0.63–0.86) | 0.63 (0.50–0.74) | 0.83 (0.71–0.92) |
| Water | 54 | 0.12 | 0.45 (0.32–0.58) | 0.79 | 0.70 (0.52–0.82) | 0.26 (0.15–0.39) | 0.74 (0.56–0.87) | 0.25 (0.14–0.38) |
| **Mean** |  | 0.12 | 0.51 (0.46–0.54) | 0.82 | 0.51 (0.47–0.55) | 0.56 (0.52–0.60) | 0.71 (0.63–0.82) | 0.20 (0.18–0.22) |

\* fewer than 90 clips: provisional. – : the output never fires at that cut-off.
