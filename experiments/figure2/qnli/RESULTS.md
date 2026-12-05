# Kết quả QNLI

Số liệu từ báo cáo nhóm `figure2+3_result.md`.

### 3.1 BERT-base

| Model | Dataset | Seed | Dev Accuracy (%) | Dev F1 (%) |
| --- | --- | ---: | ---: | ---: |
| BERT-base | QNLI | 2024 | 91.43 | 91.32 |

### 3.2 MCK, Mask tuning

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Mask-Tuning | 0.9 | 91.43 | 91.29 |
| Mask-Tuning | 0.8 | 91.43 | 91.36 |
| Mask-Tuning | 0.7 | 90.98 | 90.98 |
| Mask-Tuning | 0.6 | 90.30 | 90.27 |
| Mask-Tuning | 0.5 | 88.45 | 88.22 |
| Mask-Tuning | 0.4 | 83.84 | 82.58 |
| Mask-Tuning | 0.3 | 75.95 | 78.68 |
| Mask-Tuning | 0.2 | 64.52 | 72.23 |
| KCM | 0.9 | 90.15 | 89.81 |
| KCM | 0.8 | 87.81 | 86.95 |
| KCM | 0.7 | 86.93 | 85.98 |
| KCM | 0.6 | 85.32 | 85.04 |
| KCM | 0.5 | 82.56 | 82.69 |
| KCM | 0.4 | 70.75 | 62.58 |
| KCM + head pruning | 0.3 | 50.58 | 67.16 |
| KCM + head pruning | 0.2 | 50.54 | 67.14 |


### 3.3 Dual-CP

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Dual-CP | 0.9 | 91.31 | 91.41 |
| Dual-CP | 0.8 | 90.96 | 91.03 |
| Dual-CP | 0.7 | 89.99 | 89.90 |
| Dual-CP | 0.6 | 89.57 | 89.59 |
| Dual-CP | 0.5 | 88.67 | 88.72 |
| Dual-CP | 0.4 | 87.10 | 87.34 |
| Dual-CP | 0.3 | 85.28 | 85.20 |
| Dual-CP | 0.2 | 83.87 | 83.29 |
