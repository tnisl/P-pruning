# Kết quả SST-2

Số liệu từ báo cáo nhóm `figure2+3_result.md`.

### 2.1 BERT-base

| Model | Dataset | Seed | Dev Accuracy (%) | Dev F1 (%) |
| --- | --- | ---: | ---: | ---: |
| BERT-base | SST-2 | 2024 | 92.78 | 92.93 |

### 2.2 MCK, Mask tuning

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Mask-Tuning | 0.9 | 92.78 | 92.93 |
| Mask-Tuning | 0.8 | 92.78 | 92.93 |
| Mask-Tuning | 0.7 | 93.12 | 93.24 |
| Mask-Tuning | 0.6 | 91.86 | 91.90 |
| Mask-Tuning | 0.5 | 91.28 | 91.30 |
| Mask-Tuning | 0.4 | 89.68 | 89.49 |
| Mask-Tuning | 0.3 | 62.04 | 40.57 |
| Mask-Tuning | 0.2 | 49.08 | 0.00 |
| KCM | 0.9 | 92.32 | 92.46 |
| KCM | 0.8 | 92.09 | 92.24 |
| KCM | 0.7 | 87.61 | 86.70 |
| KCM | 0.6 | 83.49 | 81.73 |
| KCM | 0.5 | 81.88 | 80.30 |
| KCM | 0.4 | 79.93 | 80.62 |
| KCM | 0.3 | 54.01 | 17.66 |
| KCM | 0.2 | 49.08 | 0.00 |

### 2.3 Dual-CP

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Dual-CP | 0.9 | 92.66 | 92.95 |
| Dual-CP | 0.8 | 92.32 | 92.40 |
| Dual-CP | 0.7 | 92.20 | 92.53 |
| Dual-CP | 0.6 | 92.32 | 92.56 |
| Dual-CP | 0.5 | 91.28 | 91.52 |
| Dual-CP | 0.4 | 89.33 | 89.72 |
| Dual-CP | 0.3 | 87.27 | 87.73 |
| Dual-CP | 0.2 | 87.27 | 87.40 |
