# I. Kết quả thực nghiệm Figure 2

<a id="report-figure2-mrpc"></a>

## 1. MRPC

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

<a id="report-figure2-sst2"></a>

## 2. SST-2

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

<a id="report-figure2-qnli"></a>

## 3. QNLI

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

# II. Kết quả thực nghiệm Figure 3

<a id="report-figure3-wikitext2"></a>

## 1. Wikitext-2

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

<a id="report-figure3-ptb"></a>

## 2. PTB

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

# Kết quả thực nghiệm dataset VlogQA

<a id="report-vlogqa"></a>

## 1. PhoBERT-base-v2

Số liệu từ báo cáo nhóm `figure2+3_result.md`.

| Flops | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|
| 1 | 45.15 | 68.80 | 48.49 | 70.25 |
| 0.9 | 46.05 | 67.46 | 48.02 | 69.04 |
| 0.8 | 43.34 | 66.07 | 46.70 | 67.80 |
| 0.7 | 38.94 | 60.31 | 40.40 | 60.65 |
| 0.6 | 40.04 | 61.24 | 43.03 | 63.37 |
| 0.5 | 39.14 | 60.99 | 42.00 | 61.52 |
| 0.4 | 37.44 | 59.37 | 40.02 | 60.37 |
| 0.3 | 32.13 | 53.88 | 35.59 | 54.89 |
| 0.2 | 27.83 | 48.83 | 30.98 | 49.22 |
## 2. KCM — PhoBERT-base-v2 trên VlogQA

| FLOPs mục tiêu | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|
| 0.9 | 36.34 | 59.20 | 38.70 | 59.32 |
| 0.8 | 23.82 | 44.20 | 25.33 | 45.13 |
| 0.7 | 13.51 | 31.60 | 12.81 | 30.24 |
| 0.6 | 3.50 | 12.69 | 4.24 | 13.25 |
| 0.5 | 0.50 | 5.97 | 1.04 | 7.49 |
| 0.4 | 5.81 | 21.23 | 5.46 | 17.11 |
| 0.3 | 0.10 | 1.40 | 0.00 | 1.53 |
| 0.2 | 0.10 | 1.25 | 0.09 | 1.55 |

Hai mức 0.3 và 0.2 dùng kcm_head_extension, bổ sung cắt ngẫu nhiên attention head với seed 2024. FLOPs thực tế lần lượt là 0.299993 và 0.199990.

## 3. Mask Tuning — PhoBERT-base-v2 trên VlogQA

| FLOPs mục tiêu | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|
| 0.9 | 45.05 | 68.88 | 48.21 | 70.07 |
| 0.8 | 43.74 | 67.70 | 47.74 | 69.91 |
| 0.7 | 42.94 | 67.25 | 46.33 | 68.86 |
| 0.6 | 44.84 | 68.64 | 47.36 | 68.88 |
| 0.5 | 41.54 | 64.94 | 42.75 | 65.42 |
| 0.4 | 37.14 | 60.03 | 37.76 | 60.37 |
| 0.3 | 25.93 | 49.06 | 29.10 | 49.66 |
| 0.2 | 7.51 | 19.73 | 7.16 | 18.44 |


## 4. Kết quả thực nghiệm dataset ViBidLQA-EQA — Table 2

PhoBERT-base-v2, seed 2024, learning rate 2e-5, batch train/eval 16/8, 4 epoch, max length 256 token, overlap 64 token. Train/dev/test: 4.798/500/982 mẫu; 18 mẫu test không khớp span đã được loại.

| Cấu hình | FLOPs mục tiêu | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 52.60 | 81.06 | 32.18 | 68.36 |
| Random | 0.6 | 44.00 | 75.19 | 25.87 | 60.68 |
| +MC | 0.6 | 46.40 | 75.95 | 26.99 | 61.45 |
| +CS | 0.6 | 45.20 | 77.66 | 26.07 | 62.91 |

## UIT-VSFC Sentiment — Table 2 (PhoBERT-base-v2)

### Seed 2024

| Cấu hình | FLOPs mục tiêu | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 95.45 | 87.30 | 94.09 | 83.96 |
| Random | 0.6 | 94.69 | 84.04 | 93.52 | 81.26 |
| +MC | 0.6 | 93.49 | 80.75 | 91.69 | 76.61 |
| +CS | 0.6 | 94.19 | 84.40 | 93.30 | 81.51 |

### Seed 42

| Cấu hình | FLOPs mục tiêu | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 95.33 | 87.05 | 94.35 | 83.92 |
| Random | 0.6 | 94.76 | 86.66 | 93.11 | 81.10 |
| +MC | 0.6 | 93.81 | 81.51 | 92.07 | 77.60 |
| +CS | 0.6 | 94.50 | 84.38 | 92.74 | 79.49 |

Kết quả từ log `SUMMARY`, lưu trên Kaggle tại `/kaggle/working/results/uit-vsfc-table2-seed42`.

### Seed 123

| Cấu hình | FLOPs mục tiêu | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 95.45 | 86.98 | 94.13 | 83.03 |
| Random | 0.6 | 94.57 | 86.11 | 93.56 | 82.00 |
| +MC | 0.6 | 92.61 | 79.14 | 91.03 | 75.62 |
| +CS | 0.6 | 94.31 | 85.29 | 92.14 | 78.55 |

Kết quả từ log `SUMMARY`, lưu trên Kaggle tại `/kaggle/working/results/uit-vsfc-table2-seed123`.

## UIT-VSFC — Table 2 (XLM-R-base)

Ba seed 42, 2025 và 2026; 200 token calibration, các cấu hình pruning giữ 0.6 FLOPs. Điểm tính bằng %.

| Seed | Cấu hình | Accuracy Dev | Macro-F1 Dev | Accuracy Test | Macro-F1 Test |
|---|---|---:|---:|---:|---:|
| 42 | Baseline | 94.06 | 83.52 | 92.89 | 81.92 |
| 42 | Random | 92.99 | 80.93 | 92.04 | 78.30 |
| 42 | +MC | 91.79 | 79.43 | 88.72 | 71.35 |
| 42 | +CS | 93.18 | 80.66 | 91.28 | 76.48 |
| 2025 | Baseline | 94.88 | 86.22 | 93.52 | 81.99 |
| 2025 | Random | 92.99 | 79.96 | 91.03 | 75.74 |
| 2025 | +MC | 92.67 | 80.00 | 90.18 | 74.24 |
| 2025 | +CS | 93.24 | 82.03 | 92.23 | 79.33 |
| 2026 | Baseline | 94.76 | 84.94 | 93.46 | 81.89 |
| 2026 | Random | 93.49 | 82.91 | 91.16 | 78.01 |
| 2026 | +MC | 93.24 | 80.70 | 90.18 | 74.37 |
| 2026 | +CS | 93.49 | 82.40 | 92.01 | 78.49 |

**Trung bình ba seed**

| Cấu hình | Accuracy Dev | Macro-F1 Dev | Accuracy Test | Macro-F1 Test |
|---|---:|---:|---:|---:|
| Baseline | 94.57 | 84.89 | 93.29 | 81.93 |
| Random | 93.16 | 81.27 | 91.41 | 77.35 |
| +MC | 92.57 | 80.04 | 89.69 | 73.32 |
| +CS | 93.30 | 81.70 | **91.84** | **78.10** |

Trung bình tính từ số liệu gốc của seed 42 và log SUMMARY đã làm tròn của hai seed còn lại. +CS vượt Random trung bình **0.43 điểm Accuracy** và **0.75 điểm Macro-F1** trên test, thắng ở hai trong ba seed. +MC thấp hơn Random ở cả ba seed.

## UIT-VSFC Sentiment - Figure 4 (PhoBERT-base-v2, T4)

### Hình phải: Thời gian fine-tune

| Phương pháp | FLOPs mục tiêu | Fine-tune (giây) | Speedup | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 389.87 | 1.000x | 95.45 | 87.30 | 94.09 | 83.96 |
| Ours | 0.9 | 411.74 | 0.947x | 95.07 | 85.72 | 94.41 | 84.19 |
| Ours | 0.8 | 403.27 | 0.967x | 94.63 | 85.06 | 93.52 | 81.25 |
| Ours | 0.7 | 353.92 | 1.102x | 94.88 | 84.62 | 93.11 | 79.39 |
| Ours | 0.6 | 328.95 | 1.185x | 94.19 | 84.40 | 93.30 | 81.51 |
| Ours | 0.5 | 291.25 | 1.339x | 94.25 | 84.75 | 93.21 | 79.86 |
| Ours | 0.4 | 268.05 | 1.454x | 93.87 | 82.44 | 93.18 | 79.97 |
| Ours | 0.3 | 232.65 | 1.676x | 94.44 | 84.16 | 92.67 | 79.32 |
| Ours | 0.2 | 195.32 | 1.996x | 94.00 | 82.17 | 91.98 | 77.39 |

### Hình trái: Thời gian pruning

| Phương pháp | FLOPs mục tiêu | Pruning (giây) | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|---:|
| Ours | 0.6 | 129.93 | 94.19 | 84.40 | 93.30 | 81.51 |
| Mask Tuning | 0.6 | 22.49 | 94.31 | 81.46 | 93.46 | 79.12 |
| KCM | 0.6 | 12.03 | 90.97 | 70.53 | 89.86 | 69.48 |
| Ours | 0.2 | 131.72 | 94.00 | 82.17 | 91.98 | 77.39 |
| Mask Tuning | 0.2 | 7.28 | 50.85 | 22.47 | 50.22 | 22.29 |
| KCM head extension | 0.2 | 11.30 | 51.17 | 22.99 | 50.57 | 22.90 |

Ours 0.6 lấy từ dòng `DONE FIGURE4 LEFT` và Ours 0.2 lấy từ dòng `DONE FIGURE4 RIGHT`. Hai dòng đều có đủ thời gian pruning, fine-tune và điểm dev/test. KCM tại 0.2 là bản mở rộng có cắt attention head ngẫu nhiên.

## UIT-VSFC — Figure 4 phải (XLM-R-base, T4, seed 42)

Speedup tính theo thời gian fine-tune của dense trong cùng phiên.

| Cấu hình | FLOPs | FLOPs thực tế | Fine-tune (giây) | Speedup | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1.0 | 1.0000 | 497.09 | 1.0000× | 94.06 | 83.52 | 92.89 | 81.92 |
| Dual-CP | 0.9 | 0.8982 | 521.55 | 0.9531× | 94.38 | 84.38 | 93.43 | 81.08 |
| Dual-CP | 0.8 | 0.7987 | 497.10 | 1.0000× | 93.56 | 82.93 | 92.48 | 80.12 |
| Dual-CP | 0.7 | 0.6978 | 451.51 | 1.1009× | 93.11 | 81.32 | 91.22 | 77.68 |
| Dual-CP | 0.6 | 0.5977 | 426.81 | 1.1647× | 93.18 | 80.66 | 91.28 | 76.48 |
| Dual-CP | 0.5 | 0.4950 | 393.89 | 1.2620× | 92.80 | 80.12 | 90.75 | 75.94 |
| Dual-CP | 0.4 | 0.3995 | 371.99 | 1.3363× | 92.55 | 79.22 | 90.18 | 75.08 |
| Dual-CP | 0.3 | 0.2994 | 332.96 | 1.4929× | 91.54 | 76.00 | 90.15 | 73.39 |
| Dual-CP | 0.2 | 0.1980 | 298.37 | 1.6660× | 92.23 | 77.41 | 89.26 | 73.29 |

### Figure 4 — Đối chứng đệm chiều FFN trên UIT-VSFC

PhoBERT-base-v2, seed 42, T4. Mỗi chiều FFN được làm tròn lên bội 8, giữ nguyên các neuron của mask gốc và thêm chiều khởi tạo bằng 0.

| FLOPs mục tiêu | Chiều thêm qua 12 layer | Layer 11 | Forward/backward gốc → đệm | Giảm thời gian mỗi batch |
|---|---:|---:|---:|---:|
| 0.9 | 35 | 115 → 120 | 107,30 → 93,38 ms | 13,0% |
| 0.8 | 50 | 68 → 72 | 113,41 → 96,90 ms | 14,6% |

**Fine-tune đầy đủ ở mức 0.9** · Job `uit-vsfc-figure4-padding-seed42`, 4 epoch. Hai bản 0.9 dùng cùng mask.

| Cấu hình | FLOPs mục tiêu | Fine-tune (giây) | Speedup | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|
| Dense | 1.0 | 391.66 | 1.0000× | 94.35 | 83.92 |
| Dual-CP gốc | 0.9 | 419.88 | 0.9328× | 93.81 | 82.98 |
| Dual-CP đệm FFN bội 8 | 0.9 | 370.08 | 1.0583× | 93.62 | 81.08 |

**Chiều FFN trước → sau đệm, theo layer 1–12:** 2990→2992, 2967→2968, 3008→3008, 3018→3024, 3009→3016, 3031→3032, 3036→3040, 2917→2920, 2595→2600, 2488→2488, 115→120, 2935→2936. Tổng cộng thêm **35 chiều**.

Bản đệm giảm **49,79 giây (11,86%)** so với bản 0.9 gốc. Accuracy test giảm **0,19 điểm** và Macro-F1 test giảm **1,90 điểm**. Mức 0.8 mới được đo forward/backward trên cùng batch.

### Figure 4 — Đối chứng độ dài câu calibration trên UIT-VSFC

PhoBERT-base-v2, seed 42, T4. Mỗi nhóm lấy 3.000 câu rồi chọn 200 token không padding. Đo forward/backward trên cùng batch 16 × 128 qua bốn lượt. Dense mất **100,79 ms/batch**.

| Nhóm calibration | 0.9 (ms/batch) | Speedup 0.9 | FFN layer 11 (0.9) | 0.8 (ms/batch) | Speedup 0.8 | FFN layer 11 (0.8) |
|---|---:|---:|---:|---:|---:|---:|
| Ngắn (4–8 token) | 112.89 | 0.890× | 97 | 106.23 | 0.942× | 59 |
| Vừa (9–15 token) | 109.27 | 0.916× | 103 | 103.45 | 0.968× | 60 |
| Dài (16–128 token) | 109.10 | 0.923× | 123 | 103.30 | 0.967× | 65 |

Đổi nhóm calibration làm thay đổi mask dù FLOPs thực tế gần bằng nhau ở cùng mức. Nhóm ngắn chậm nhất ở cả hai mức. Nhóm dài giảm khoảng **3% thời gian mỗi batch** so với nhóm ngắn, nhưng cả ba nhóm vẫn dưới **1×**. Kết quả cho thấy nhóm câu dùng để calibration có ảnh hưởng đến tốc độ qua mask. Mức chênh quan sát được chưa đủ để quy toàn bộ hiện tượng chậm cho câu ngắn. Speedup trong bảng đo trên batch, còn Figure 4 phải đo cả vòng fine-tune.

## ViBidLQA — Figure 4 phải (PhoBERT-base-v2, T4, seed 42)

| Cấu hình | FLOPs mục tiêu | FLOPs thực tế | Fine-tune (giây) | Speedup | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1.0 | 1.0000 | 303.52 | 1.0000× | 52.40 | 79.78 | 33.71 | 68.96 |
| Dual-CP | 0.9 | 0.8986 | 322.51 | 0.9411× | 50.80 | 78.43 | 31.87 | 67.88 |
| Dual-CP | 0.8 | 0.7972 | 301.58 | 1.0064× | 51.00 | 78.46 | 34.32 | 68.57 |

Speedup chỉ tính thời gian fine-tune. Mức 0.9 chậm hơn dense **6,3%**, còn 0.8 gần ngang dense (**1,0064×**). Xu hướng ở hai mức này tương tự UIT-VSFC.

# Báo cáo chi tiết theo thực nghiệm

- [figure2/mrpc](#report-figure2-mrpc)
- [figure2/qnli](#report-figure2-qnli)
- [figure2/sst2](#report-figure2-sst2)
- [figure3/ptb](#report-figure3-ptb)
- [figure3/uvw](#report-figure3-uvw)
- [figure3/wikitext2](#report-figure3-wikitext2)
- [figure4](#report-figure4)
- [figure5](#report-figure5)
- [limitations/phobert_vibidlqa](#report-limitations-phobert_vibidlqa)
- [limitations/phobert_vibidlqa_sampling](#report-limitations-phobert_vibidlqa_sampling)
- [vlogqa](#report-vlogqa)

---

---

---

---

<a id="report-figure3-uvw"></a>

# Kết quả GPT-2 trên UVW-2026

## Figure 3

Test PPL theo FLOPs mục tiêu, seed 2024. Bảng giữ giá trị thực. Biểu đồ giới hạn trục PPL ở 100. [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-all/output?scriptVersionId=377410272) · [Manifest baseline](figure3/uvw/results/figure3_v1/baseline_manifest.json)

| Phương pháp | 100% | 90% | 80% | 70% | 60% | 50% |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 dense | 4,91185 | — | — | — | — | — |
| Dual-CP | — | 5,04076 | 5,19556 | 5,40578 | 5,72629 | 6,13533 |
| Mask-Tuning | — | 5,12855 | 5,74557 | 6,69579 | 11,15781 | 28,64097 |
| KCM | — | 5,30483 | 6,71722 | 12,05937 | 50,08494 | 518,93598 |

![Figure 3 trên UVW-2026](figure3/uvw/figure3_uvw_ppl100.png)

## Thực nghiệm mở rộng

| Thực nghiệm | Kết quả trong repo | Nguồn |
|---|---|---|
| PPL theo nhóm bài ở 60% FLOPs | [JSON tổng thể, theo nhóm và theo bài](figure3/uvw/results/grouped_v3/results.json) | [Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-grouped-ppl/output?scriptVersionId=377751749) |
| Limitation 2, context 128/512/1.024 | [JSON](figure3/uvw/results/context_v1/results.json) | [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-context-ablation/output?scriptVersionId=377978874) |
| Phân bổ ngân sách λ = 3/5/7 | [JSON](figure3/uvw/results/lambda_v2/results.json) | [Kaggle v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-lambda-ablation/output?scriptVersionId=378119653) |
| Limitation 3, ngẫu nhiên và phân tầng gần đều | [JSON](figure3/uvw/results/calibration_v1/results.json) | [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-calibration-ablation/output?scriptVersionId=378257592) |
| Limitation 3, phân tầng nhẹ | [JSON](figure3/uvw/results/calibration_light_v3/results.json) | [Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-calibration-light/output?scriptVersionId=378399257) |

---

<a id="report-figure4"></a>

# Figure 4 trên MNLI

| Phiên | Báo cáo | CSV |
|---|---|---|
| v6, full ở 20% FLOPs | [JSON](figure4/mnli/results/v6/run_report.json) | [CSV](figure4/mnli/results/v6/plot_data.csv) |
| v13, smoke | [JSON](figure4/mnli/results/v13/run_report.json) | [CSV](figure4/mnli/results/v13/plot_data.csv) |
| v15, full ở 60% FLOPs và dense | [JSON](figure4/mnli/results/v15/run_report.json) | [CSV](figure4/mnli/results/v15/plot_data.csv) |
| v16, Dual-CP 90%–70% | [JSON](figure4/mnli/results/v16/run_report.json) | [CSV](figure4/mnli/results/v16/plot_data.csv) |
| v17, Dual-CP 50%–20% | [JSON](figure4/mnli/results/v17/run_report.json) | [CSV](figure4/mnli/results/v17/plot_data.csv) |

Các thư mục phiên lưu metadata nguồn. Bảng thời gian và đồ thị dùng trong báo cáo nằm ở [README gốc](../README.md).

---

<a id="report-figure5"></a>

# Figure 5 trên MRPC và STS-B

| Lượt | Báo cáo | CSV |
|---|---|---|
| Full seed 3407 | [JSON](figure5/results/full_seed_3407/run_report.json) | — |
| v3 seed 3407 | [JSON](figure5/results/v3/run_report.json) | [CSV](figure5/results/v3/plot_data.csv) |
| Full seed 42 | [JSON](figure5/results/full_seed_42/run_report.json) | [CSV](figure5/results/full_seed_42/plot_data.csv) |
| KCM có hiệu chỉnh, seed 3407 | [JSON](figure5/results/kcm_scaled/run_report.json) | [CSV](figure5/results/kcm_scaled/plot_data.csv) |
| KCM có hiệu chỉnh, seed 42 | [JSON](figure5/results/kcm_scaled_seed_42/run_report.json) | [CSV](figure5/results/kcm_scaled_seed_42/plot_data.csv) |

[Biểu đồ tái thực nghiệm seed 42](figure5/figure5_reproduced_seed42.png)

---

<a id="report-limitations-phobert_vibidlqa"></a>

# Limitation 2 trên PhoBERT-large và ViBidLQA

Phiên v3 đã hoàn tất với seed `2024`, mục tiêu giữ 60% FLOPs và λ = 5. Bốn cấu hình dùng cùng cửa sổ 256 token khi fine-tune và đánh giá. Bảng ghi EM/F1 sau fine-tune trên 555 câu dev và 1.000 câu test. [Kết quả Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-large-vibidlqa-context-ablation/output?scriptVersionId=378455883) · [JSON kết quả](limitations/phobert_vibidlqa/results/v3/results.json) · [Manifest](limitations/phobert_vibidlqa/results/v3/manifest.json)

| Độ dài đầu vào calibration | Token đích lấy activation | FLOPs giữ lại | Dev EM / F1 | Test EM / F1 |
|---:|---:|---:|---:|---:|
| 128 | 200 | 59,863% | 37,66 / 71,43 | 28,90 / 60,94 |
| 128 | 400 | 59,905% | 41,62 / 73,88 | 28,90 / 61,02 |
| 256 | 200 | 59,830% | 42,16 / 74,56 | **31,20** / 62,65 |
| 256 | 400 | 59,824% | **43,42 / 75,90** | 30,40 / **64,01** |

Tăng số token đích từ 200 lên 400 làm Test F1 tăng **0,08 điểm** ở đầu vào 128 token và **1,36 điểm** ở đầu vào 256 token. Ở cả hai mức số mẫu, cosine similarity trung bình của các median theo layer cũng hơi cao hơn ở 256 token cho cả attention và FFN. Trong phạm vi 128–256 token và một seed, kết quả chưa cho thấy xu hướng context dài làm giảm similarity hay làm giảm lợi ích của việc tăng số mẫu. JSON lưu cosine từng layer và Jaccard của mask so với cấu hình 128/200.

---

<a id="report-limitations-phobert_vibidlqa_sampling"></a>

# Limitation 3 trên PhoBERT-base và ViBidLQA

Tất cả điểm EM/F1 trong bảng đo sau fine-tune với cùng split và seed 2024. Sampling v5 chạy hai tiến trình trên hai Tesla T4. Dense v8 dùng một GPU. [Sampling v5](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-base-vibidlqa-sampling/output?scriptVersionId=378557738) · [Dense v8](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-base-vibidlqa-dense/output?scriptVersionId=378574524)

| Cấu hình | Token calibration | FLOPs giữ lại | Dev EM / F1 | Test EM / F1 | Báo cáo |
|---|---:|---:|---:|---:|---|
| Dense | — | 100% | 44,32 / 77,25 | 31,10 / 66,28 | [JSON](limitations/phobert_vibidlqa_sampling/results/dense_v8/results.json) |
| Ngẫu nhiên | 200 | 59,73% | 18,74 / 51,94 | 2,60 / 28,17 | [JSON](limitations/phobert_vibidlqa_sampling/results/v5/random/results.json) |
| Phân tầng nhẹ | 200 | 59,44% | 31,17 / 63,31 | 15,90 / 47,71 | [JSON](limitations/phobert_vibidlqa_sampling/results/v5/light/results.json) |
| Ngẫu nhiên | 400 | 59,70% | 15,86 / 47,81 | 1,80 / 24,21 | [JSON](limitations/phobert_vibidlqa_sampling/results/v5/random/results.json) |
| Phân tầng nhẹ | 400 | 59,69% | 20,18 / 51,67 | 6,10 / 31,21 | [JSON](limitations/phobert_vibidlqa_sampling/results/v5/light/results.json) |

## Test EM / F1 theo số cửa sổ

| Cấu hình | Token calibration | 1 cửa sổ (420 câu) | 2 cửa sổ (134 câu) | ≥3 cửa sổ (446 câu) |
|---|---:|---:|---:|---:|
| Dense | — | 29,52 / 65,81 | 24,63 / 64,76 | 34,53 / 67,19 |
| Ngẫu nhiên | 200 | 3,10 / 29,78 | 0,75 / 25,31 | 2,69 / 27,51 |
| Phân tầng nhẹ | 200 | 15,71 / 45,86 | 12,69 / 45,18 | 17,04 / 50,21 |
| Ngẫu nhiên | 400 | 1,90 / 27,74 | 2,24 / 24,73 | 1,57 / 20,74 |
| Phân tầng nhẹ | 400 | 7,38 / 34,17 | 5,97 / 32,59 | 4,93 / 28,02 |

Thư mục từng lượt có manifest, và mỗi nhánh của v5 có file runtime ghi VRAM và RAM tiến trình đỉnh. Cấu hình chia đều có kiểm tra hạn ngạch trên CPU, chưa có kết quả fine-tune để báo cáo. [Hướng dẫn và hạn ngạch](limitations/phobert_vibidlqa_sampling/README.md)
