# Kết quả PTB

Số liệu từ báo cáo nhóm `figure2+3_result.md`.

### 1.1 Baseline

| Model | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: |
| GPT-2 | 20.12 | 18.52 |

### 1.2 KCM, Mask-Tuning

| Phương pháp | FLOPs | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: | ---: |
| KCM | 0.9 | 25.64 | 23.41 |
| KCM | 0.8 | 92.82 | 81.43 |
| KCM | 0.7 | 701.83 | 556.66 |
| KCM | 0.6 | 1301.39 | 1086.13 |
| KCM | 0.5 | 1473.52 | 1414.13 |
| Mask-Tuning | 0.9 | 22.54 | 20.66 |
| Mask-Tuning | 0.8 | 30.56 | 27.66 |
| Mask-Tuning | 0.7 | 50.40 | 43.14 |
| Mask-Tuning | 0.6 | 149.22 | 124.49 |
| Mask-Tuning | 0.5 | 596.18 | 509.82 |

### 1.3 Dual-CP

| FLOPs | Dev Perplexity | Test Perplexity |
| ---: | ---: | ---: |
| 0.9 | 21.26 | 19.57 |
| 0.8 | 22.98 | 21.02 |
| 0.7 | 25.25 | 23.12 |
| 0.6 | 28.57 | 26.05 |
| 0.5 | 33.88 | 30.73 |
