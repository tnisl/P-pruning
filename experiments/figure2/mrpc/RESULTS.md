# Kết quả MRPC

Số liệu từ báo cáo nhóm `figure2+3_result.md`.

### 1.1 BERT-base

| Model | Dataset | Seed | Dev Accuracy (%) | Dev F1 (%) | Test Accuracy (%) | Test F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BERT-base | MRPC | 2024 | 87.50 | 91.10 | 84.52 | 88.80 |

### 1.2 Mask-Tuning và KCM — BERT-base, MRPC test, seed 2024

| Phương pháp | FLOPs | Dev Accuracy (%) | Test Accuracy (%) | Test F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Mask-Tuning | 0.9 | 86.52 | 84.46 | 88.76 |
| Mask-Tuning | 0.8 | 85.29 | 84.00 | 88.47 |
| Mask-Tuning | 0.7 | 85.29 | 83.30 | 88.19 |
| Mask-Tuning | 0.6 | 82.60 | 81.10 | 87.03 |
| Mask-Tuning | 0.5 | 79.41 | 79.48 | 86.11 |
| Mask-Tuning | 0.4 | 82.11 | 78.55 | 84.45 |
| Mask-Tuning | 0.3 | 70.83 | 69.91 | 81.35 |
| Mask-Tuning | 0.2 | 31.62 | 33.51 | 0.00 |
| KCM | 0.9 | 85.05 | 83.59 | 88.00 |
| KCM | 0.8 | 86.03 | 82.55 | 87.26 |
| KCM | 0.7 | 86.27 | 81.28 | 86.08 |
| KCM | 0.6 | 77.45 | 71.25 | 74.87 |
| KCM | 0.5 | 66.42 | 64.70 | 65.77 |
| KCM | 0.4 | 49.75 | 49.97 | 41.96 |
| KCM | 0.3 | 31.62 | 33.51 | 0.00 |
| KCM | 0.2 | 31.62 | 33.51 | 0.00 |


### 1.3 Dual-CP — BERT-base, MRPC, seed 2024

| FLOPs | Dev Accuracy (%) | Test Accuracy (%) | Test F1 (%) |
| ---: | ---: | ---: | ---: |
| 0.9 | 85.54 | 81.57 | 86.80 |
| 0.8 | 87.25 | 83.30 | 87.82 |
| 0.7 | 84.31 | 79.36 | 84.72 |
| 0.6 | 85.78 | 79.94 | 85.71 |
| 0.5 | 83.58 | 78.38 | 83.55 |
| 0.4 | 82.11 | 78.61 | 84.96 |
| 0.3 | 79.41 | 77.22 | 83.07 |
| 0.2 | 72.30 | 71.01 | 80.31 |

Dev là tập validation. Mức 20% dùng phân bổ ngân sách đã điều chỉnh (`proportional_retention_fallback`).

---
