# Kết quả Wikitext-2

Số liệu từ báo cáo nhóm `figure2+3_result.md`.

### 1.1 Baseline

| Model | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: |
| GPT-2 | 15.56 | 14.87 |

### 1.2 KCM, Mask-Tuning

| Phương pháp | FLOPs | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: | ---: |
| KCM | 0.9 | 19.27 | 18.20 |
| KCM | 0.8 | 34.23 | 31.86 |
| KCM | 0.7 | 128.81 | 116.33 |
| KCM | 0.6 | 790.36 | 697.93 |
| KCM | 0.5 | 1056.94 | 1019.21 |
| Mask-Tuning | 0.9 | 17.40 | 16.56 |
| Mask-Tuning | 0.8 | 22.98 | 21.68 |
| Mask-Tuning | 0.7 | 61.01 | 56.80 |
| Mask-Tuning | 0.6 | 129.47 | 115.65 |
| Mask-Tuning | 0.5 | 492.65 | 466.29 |

### 1.3 Dual-CP

| FLOPs | Dev Perplexity | Test Perplexity |
| ---: | ---: | ---: |
| 0.9 | 16.48 | 15.72 |
| 0.8 | 17.89 | 16.92 |
| 0.7 | 20.06 | 18.75 |
| 0.6 | 23.25 | 21.54 |
| 0.5 | 27.43 | 25.36 |
