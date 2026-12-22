# P-pruning · Tái thực nghiệm và mở rộng

Repo này tái thực nghiệm phương pháp **P-pruning** từ bài báo *Pruning before Fine-tuning* (LREC-COLING 2024) và mở rộng đánh giá trên dữ liệu tiếng Việt. Dual-CP dùng activation từ dữ liệu train để tạo mask attention head và neuron FFN, rồi fine-tune mô hình đã cắt. [Bài báo](https://aclanthology.org/2024.lrec-main.1162/) · [Mã nguồn tác giả](https://github.com/applewpj/P-pruning) · [Sơ đồ phương pháp](figure/overview.pdf)

## Chạy thực nghiệm

Nếu chưa có bản checkout, chạy `git clone https://github.com/tnisl/P-pruning.git` rồi `cd P-pruning`. Các job Kaggle cần GPU và Internet. Các runner chạy trực tiếp cần PyTorch có CUDA và bộ thư viện của từng thực nghiệm. Dùng cấu hình và phiên bản thư viện trong hướng dẫn tương ứng khi cần tái lập số liệu.

| Thực nghiệm | Hướng dẫn chạy |
|---|---|
| Figure 2 · BERT trên MRPC, SST-2 và QNLI | [Baseline, Dual-CP, KCM và Mask-Tuning](experiments/README.md#figure-2--bert-trên-glue) |
| Table 2 · BERT trên GLUE | [Script chọn tác vụ và cấu hình ablation](experiments/table2/glue/README.md) |
| Figure 3 · GPT-2 trên WikiText-2, PTB và UVW-2026 | [Đóng gói và gửi job GPT-2](experiments/README.md#figure-3--gpt-2) |
| Figure 4 · Thời gian pruning và fine-tune trên MNLI | [Script và cấu hình 60% / 20% FLOPs](experiments/README.md#figure-4--mnli) |
| VlogQA, ViBidLQA-EQA và UIT-VSFC với PhoBERT-base-v2 | [Các job mở rộng trên dữ liệu tiếng Việt](experiments/README.md#thực-nghiệm-mở-rộng-trên-dữ-liệu-tiếng-việt) |
| Limitations 1–3 và ablation λ | [Runner cho UVW-2026, ViBidLQA và UIT-VSFC](experiments/README.md#limitations-và-ablation-λ) |

### Chạy nhanh một cấu hình

Ví dụ dưới đây chạy thử Figure 4 trên một tập con MNLI với PyTorch có CUDA. Hai cấu hình là BERT dense và Dual-CP ở mức giữ **60% FLOPs**.

```bash
python -m pip install -r experiments/shared/requirements-bert.txt
python experiments/figure4/run_figure4.py --mode smoke --configs bert,ours_0.6 \
  --output_dir /tmp/p-pruning/figure4-smoke
```

Runner lưu `run_report.json` và `plot_data.csv` trong thư mục output. [Lệnh chạy đầy đủ cho từng thực nghiệm, gồm cách gửi script lên Kaggle](experiments/README.md)

## Kết quả tái thực nghiệm

### Tái thực nghiệm Figure 2

![Figure 2 tái thực nghiệm với dev accuracy trên MRPC, SST-2 và QNLI, so sánh BERT-base, Mask-Tuning, KCM và Dual-CP từ 90% xuống 20% FLOPs giữ lại.](experiments/figure2/figure2_reproduced_seed2024.png)

Kết quả với seed `2024` đo accuracy trên tập dev (`validation`) của cả ba tác vụ, theo cách mã chính thức chọn tập đánh giá. Đường ngang nét đứt là mốc BERT-base chưa cắt tỉa. Đoạn chấm trên đường KCM của QNLI đánh dấu hai cấu hình có cắt thêm attention head ở mức 30% và 20% FLOPs. [Figure 2 của bài báo](https://aclanthology.org/2024.lrec-main.1162.pdf#page=6) · [Mã nạp dữ liệu](https://github.com/applewpj/P-pruning/blob/main/src/utils/data.py#L125-L135)

### Tái thực nghiệm Table 2

Mỗi ô ghi accuracy (%) trong bài báo → accuracy khi chạy lại. Số trong ngoặc là kết quả chạy lại trừ điểm bài báo, tính theo điểm phần trăm. [Table 2 của bài báo](https://aclanthology.org/2024.lrec-main.1162.pdf#page=8)

| Tác vụ | BERTBASE | Random | +MC | +CS |
|:--|--:|--:|--:|--:|
| MRPC | 86,27 → 85,78 (−0,49) | 77,45 → 76,96 (−0,49) | 81,86 → 81,13 (−0,73) | 86,03 → 85,78 (−0,25) |
| SST-2 | 93,12 → 93,12 (0,00) | 90,83 → 91,40 (+0,57) | 91,74 → 92,43 (+0,69) | 92,32 → 91,40 (−0,92) |
| QNLI | 91,41 → 91,32 (−0,09) | 88,49 → 85,56 (−2,93) | 89,75 → 88,76 (−0,99) | 89,22 → 88,63 (−0,59) |

### Tái thực nghiệm Figure 3 trên WikiText-2 và PTB

![Test perplexity của GPT-2, Mask-Tuning, KCM và Dual-CP trên WikiText-2 và PTB ở năm mức từ 90% xuống 50% FLOPs giữ lại. Các điểm vượt 100 được hiển thị ở mức 100.](experiments/figure3/figure3_reproduced_wikitext2_ptb_ppl100.png)

Đường ngang nét đứt màu đen là mốc GPT-2 chưa cắt tỉa, với test perplexity 14,87 trên WikiText-2 và 18,52 trên PTB. Các điểm có perplexity vượt 100 được hiển thị ở mức 100 và đánh dấu rỗng, nối bằng nét đứt màu của phương pháp. [Figure 3 của bài báo](https://aclanthology.org/2024.lrec-main.1162.pdf#page=7)

### Figure 4 · Thời gian pruning trên MNLI

#### Thời gian pruning ở mức 60% FLOPs

![Accuracy theo thời gian pruning cho Ours, KCM và Mask-Tuning trên MNLI trong lần chạy Kaggle v15.](experiments/figure4/mnli/figure4_pruning_time_kaggle_v15.png)

Biểu đồ thể hiện accuracy trên MNLI matched theo thời gian pruning (thang log) ở mức khoảng 60% FLOPs. Lần chạy full v15 dùng Tesla T4, seed `3407`, learning rate `2e-5` và 3 epoch. [Kết quả MNLI v15 trên Kaggle](https://www.kaggle.com/code/cymeu4l0t/p-pruning-figure-4-mnli?scriptVersionId=372172179)

| Phương pháp | Accuracy MNLI matched | FLOPs giữ lại | Pruning (phút) | Fine-tuning (phút) | Tổng (phút) |
|:--|--:|--:|--:|--:|--:|
| BERT | 84,53% | 100,00% | 0,00 | 239,56 | 239,56 |
| Ours | 82,26% | 59,62% | 2,60 | 159,66 | 162,26 |
| KCM | 59,91% | 60,00% | 0,47 | 239,56* | 240,03 |
| Mask-Tuning | 80,95% | 60,00% | 0,61 | 239,56* | 240,17 |

\* KCM và Mask-Tuning dùng chung checkpoint BERT. Tổng thời gian của mỗi phương pháp gồm thời gian fine-tuning BERT và thời gian pruning của phương pháp đó.

#### Thời gian pruning ở mức 20% FLOPs

![Accuracy MNLI matched theo thời gian pruning ở mức 20% FLOPs cho Ours, KCM và Mask-Tuning trong lần chạy Kaggle v6.](experiments/figure4/mnli/figure4_pruning_only_kaggle_v6_20pct.png)

Lần chạy full v6 dùng `bert-base-uncased` trên Tesla T4, seed `3407`, learning rate `2e-5`, batch size 32 và 3 epoch. Biểu đồ đặt accuracy MNLI matched theo thời gian pruning trên trục log. [Kết quả MNLI v6 trên Kaggle](https://www.kaggle.com/code/lctrnnguynkhi/tnkl-p-pruning-figure4-0-2-flops?scriptVersionId=372998334)

| Phương pháp | Accuracy MNLI matched | FLOPs giữ lại | Pruning (phút) | Fine-tuning (phút) | Tổng (phút) |
|:--|--:|--:|--:|--:|--:|
| BERT | 84,55% | 100,000% | 0,00 | 250,45 | 250,45 |
| Ours | 73,76% | 19,793% | 2,82 | 73,65 | 76,47 |
| KCM | 31,82% | 19,999% | 0,52 | 250,45* | 250,97 |
| Mask-Tuning | 31,82% | 19,998% | 0,58 | 250,45* | 251,03 |

\* Hai phương pháp dùng chung checkpoint BERT dense. Tổng của mỗi dòng tính cả thời gian fine-tuning BERT và thời gian pruning của phương pháp đó.

KCM ở mức 20% dùng bản mở rộng xếp hạng và cắt thêm attention head để đạt ngân sách FLOPs. Phiên chạy hoàn tất với cảnh báo tràn số từ SciPy LSMR trong bước Mask-Tuning. Ảnh hưởng của cảnh báo lên accuracy chưa được xác định.

#### Thời gian fine-tuning theo FLOPs giữ lại

![Hệ số tăng tốc fine-tuning trên MNLI, với BERT làm mốc 1× và tám điểm Ours từ Kaggle v15–v17.](experiments/figure4/mnli/figure4_finetuning_time_kaggle_v15_v17.png)

Biểu đồ dùng các mức FLOPs mục tiêu trên trục ngang. Hệ số tăng tốc bằng thời gian fine-tuning BERT v15 chia cho thời gian fine-tuning Ours tại từng mức. Cả ba phiên đều chạy full MNLI trên Tesla T4. Bảng ghi thêm FLOPs thực tế và accuracy của từng điểm. [Kaggle v15](https://www.kaggle.com/code/cymeu4l0t/p-pruning-figure-4-mnli?scriptVersionId=372172179) · [Kaggle v16](https://www.kaggle.com/code/cymeu4l0t/p-pruning-figure-4-mnli?scriptVersionId=372621297) · [Kaggle v17](https://www.kaggle.com/code/cymeu4l0t/p-pruning-figure-4-mnli?scriptVersionId=372621541)

| Phương pháp | FLOPs mục tiêu | FLOPs giữ lại | Accuracy MNLI matched | Fine-tuning (phút) | Tăng tốc so với BERT | Phiên |
|:--|--:|--:|--:|--:|--:|:--|
| BERT | 100% | 100,00% | 84,53% | 239,56 | 1,00× | v15 |
| Ours | 90% | 89,64% | 83,72% | 208,57 | 1,15× | v16 |
| Ours | 80% | 79,62% | 83,31% | 188,32 | 1,27× | v16 |
| Ours | 70% | 69,63% | 82,89% | 170,78 | 1,40× | v16 |
| Ours | 60% | 59,62% | 82,26% | 159,66 | 1,50× | v15 |
| Ours | 50% | 49,71% | 81,42% | 140,26 | 1,71× | v17 |
| Ours | 40% | 39,78% | 80,32% | 118,18 | 2,03× | v17 |
| Ours | 30% | 29,36% | 77,86% | 94,15 | 2,54× | v17 |
| Ours | 20% | 19,79% | 73,71% | 73,52 | 3,26× | v17 |

## Kết quả mở rộng trên dữ liệu tiếng Việt

| Dữ liệu | Kết quả |
|---|---|
| UVW-2026 | [Figure 3 với GPT-2, test perplexity theo mức FLOPs](experiments/figure3/uvw/RESULTS.md#figure-3) |
| VlogQA | [EM/F1 của dense, Dual-CP, KCM và Mask-Tuning](experiments/RESULTS.md#kết-quả-thực-nghiệm-dataset-vlogqa) |
| ViBidLQA-EQA | [Table 2 với PhoBERT-base-v2](experiments/RESULTS.md#4-kết-quả-thực-nghiệm-dataset-vibidlqa-eqa--table-2) |
| UIT-VSFC | [Table 2](experiments/RESULTS.md#uit-vsfc-sentiment--table-2-phobert-base-v2) ([chẩn đoán 3 seed](experiments/table2/uit-vsfc/README.md#chẩn-đoán-lặp-3-seed-2024-2025-2026-kèm-f1-từng-lớp)) và [Figure 4](experiments/RESULTS.md#uit-vsfc-sentiment---figure-4-phobert-base-v2-t4) với PhoBERT-base-v2 |

## Thực nghiệm limitations

Các lượt Dual-CP mặc định dùng seed `2024`, mục tiêu giữ 60% FLOPs của attention và FFN, và `λ = 5` ở các lượt cố định λ. [Limitations trong bài báo, §6](https://aclanthology.org/2024.lrec-main.1162.pdf#page=9) · [Chỉ mục báo cáo và dữ liệu gốc](experiments/README.md)

### Limitation 1 — Chi phí pruning khi tăng kích thước mô hình

#### PhoBERT-base và PhoBERT-large trên ViBidLQA

PhoBERT-base và PhoBERT-large dùng cùng 200 token đích calibration trong cửa sổ 256 token trên ViBidLQA. Mỗi phiên chạy trên một Tesla T4, FP32 và bốn luồng CPU. Thời gian là trung vị của ba lượt đo từ thu activation đến khi tạo mask. Bộ nhớ là mức đỉnh ghi nhận. [Cấu hình và JSON từng lượt](experiments/limitations/phobert_vibidlqa_profile/README.md)

| Chỉ số | PhoBERT-base | PhoBERT-large |
|---|---:|---:|
| Thu activation (giây) | 3,09 | 9,22 |
| Tính cosine và ghép chiều attention head (giây) | 20,75 | 81,17 |
| Phân cụm attention head (ms) | 4,90 | 10,59 |
| Tính cosine neuron FFN (giây) | 0,68 | 2,39 |
| Phân cụm neuron FFN (giây) | 5,48 | 21,52 |
| Tìm ngưỡng và tạo mask (giây) | 5,74 | 12,42 |
| **Tổng thời gian pruning (giây)** | **35,84** | **126,83** |
| FLOPs giữ lại | 59,40% | 59,83% |
| VRAM đỉnh cấp phát / dự trữ (MiB) | 636,41 / 708 | 1.566,42 / 1.616 |
| RAM tiến trình đỉnh (MiB) | 2.544,58 | 3.365,50 |

PhoBERT-large mất **3,54 lần** thời gian tạo mask. Tính cosine FFN tăng **3,52 lần**, gần với mức tăng **3,56 lần** của số cặp neuron FFN trên toàn bộ các layer. Tính cosine và ghép chiều attention head đóng góp khoảng **60,41 giây** trong mức tăng **90,99 giây** của tổng thời gian. [PhoBERT-base v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-base-vibidlqa-profiling/output?scriptVersionId=378591502) · [PhoBERT-large v4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-large-vibidlqa-profiling/output?scriptVersionId=378593797)

#### PhoBERT-base và PhoBERT-large trên UIT-VSFC

Đo chi phí tạo mask khi tăng kích thước mô hình cho tác vụ phân loại cảm xúc. Hai mô hình dùng cùng 200 token đích, cửa sổ 256 token và Tesla T4. Thời gian là trung vị của ba lượt. [Profile từng bước và JSON](experiments/limitations/phobert_uit_vsfc/README.md#limit-1)

| Chỉ số | PhoBERT-base | PhoBERT-large |
|---|---:|---:|
| Thu activation (giây) | 2,67 | 8,99 |
| Cosine và ghép chiều attention head (giây) | 23,67 | 85,09 |
| **Tổng thời gian tạo mask (giây)** | **39,87** | **132,18** |
| FLOPs giữ lại | 59,38% | 59,86% |
| VRAM đỉnh cấp phát (MiB) | 638,66 | 1.570,42 |

PhoBERT-large mất **3,32 lần** thời gian tạo mask. Phần tính cosine và ghép chiều attention head đóng góp nhiều nhất vào chênh lệch.

### Limitation 2 — Độ dài context calibration

#### GPT-2 trên UVW-2026

Các lượt GPT-2 dưới đây fine-tune 10 epoch, learning rate `1e-4`, batch hiệu dụng 32. Fine-tuning, đánh giá và tính FLOPs dùng độ dài tham chiếu 512 token. [Mã nguồn và cấu hình GPT-2](experiments/figure3/gpt2_lm/README.md)

Ba cấu hình dùng cùng 200 token đích từ tập train. Với mỗi token đích, cửa sổ 128, 512 và 1.024 token cùng kết thúc tại token đó trong một bài viết. Các token chung giữ nguyên `position_ids`. Cột cosine là trung bình của median cosine similarity từng layer. [Kết quả Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-context-ablation/output?scriptVersionId=377978874)

| Context calibration (token) | FLOPs giữ lại | Cosine attention / FFN | Dev PPL trước fine-tune | Dev PPL sau fine-tune | Test PPL sau fine-tune |
| :-- | --: | --: | --: | --: | --: |
| 128 | 59,982% | 0,642 / 0,604 | 232,57 | 5,3437 | 5,7860 |
| 512 | 59,940% | 0,607 / 0,535 | 315,86 | 5,3765 | 5,8075 |
| 1.024 | 59,919% | 0,492 / 0,490 | 546,47 | 5,3875 | 5,8174 |

Context dài hơn đi kèm cosine thấp hơn và Dev PPL cao hơn ngay sau pruning. Giữa 128 và 1.024 token, chênh lệch Test PPL sau fine-tune là **0,0314 (0,54%)**. Thực nghiệm dùng một seed và cố định số token đích ở 200, nên tác động của việc tăng số mẫu calibration ở context dài vẫn chưa được đo.

#### PhoBERT-large trên ViBidLQA

Các cửa sổ calibration 128 và 256 token dùng cùng vị trí token đích. Mẫu 200 là 200 vị trí đầu của mẫu 400. Cả bốn cấu hình dùng cửa sổ 256 token khi fine-tune và đánh giá, với learning rate `2e-5`, batch hiệu dụng 32 và 3 epoch. Cosine là trung bình của median từng layer. [Báo cáo, cosine từng layer và Jaccard của mask](experiments/result.md#report-limitations-phobert_vibidlqa)

| Context calibration (token) | Token đích | FLOPs giữ lại | Cosine attention / FFN | Dev EM / F1 | Test EM / F1 |
|---:|---:|---:|---:|---:|---:|
| 128 | 200 | 59,863% | 0,3959 / 0,1867 | 37,66 / 71,43 | 28,90 / 60,94 |
| 128 | 400 | 59,905% | 0,3742 / 0,1747 | 41,62 / 73,88 | 28,90 / 61,02 |
| 256 | 200 | 59,830% | 0,4055 / 0,1901 | 42,16 / 74,56 | **31,20** / 62,65 |
| 256 | 400 | 59,824% | 0,3840 / 0,1781 | **43,42 / 75,90** | 30,40 / **64,01** |

Trên ViBidLQA, tăng đầu vào từ 128 lên 256 token làm cosine và Test F1 tăng ở cả hai mức số mẫu. Tăng số token đích từ 200 lên 400 cải thiện Test F1 **0,08 điểm** ở đầu vào 128 token và **1,36 điểm** ở đầu vào 256 token. Các số liệu này mô tả phạm vi 128–256 token với một seed. Mở rộng lên mốc **512 token** với `FacebookAI/xlm-roberta-large` (200 token đích) cho thấy cosine FFN giảm nhẹ (`0,3013 → 0,2940`) và Test F1 giảm nhẹ (`68,90 → 68,35 → 68,05`). [Hướng dẫn & kết quả XLM-RoBERTa-large](experiments/limitations/xlmr_vibidlqa/README.md)

#### PhoBERT-large trên UIT-VSFC

Kiểm tra ảnh hưởng của cửa sổ calibration **128/256 token** và ngân sách **200/400 token đích**. Hai cửa sổ dùng cùng vị trí token đích, còn fine-tune và đánh giá đều dùng đầu vào 256 token. [JSON và cấu hình](experiments/limitations/phobert_uit_vsfc/README.md#limit-2)

| Context calibration | Token đích | FLOPs giữ lại | Dev macro-F1 (%) | Test accuracy (%) | Test macro-F1 (%) |
|---:|---:|---:|---:|---:|---:|
| 128 | 200 | 59,57% | 84,50 | 93,78 | **83,30** |
| 128 | 400 | 59,85% | 86,08 | 93,65 | 82,27 |
| 256 | 200 | 59,86% | 85,59 | 93,59 | 82,42 |
| 256 | 400 | 59,86% | 86,11 | 93,81 | 82,55 |

Cấu hình **128/200** đạt macro-F1 test cao nhất ở seed này. Chỉ một câu calibration có thêm nội dung thực khi mở cửa sổ từ 128 lên 256 token, nên phép đo có ít dữ liệu để đánh giá tác động của context dài.

### Limitation 3 — Cách lấy mẫu calibration

#### GPT-2 trên UVW-2026

Ba chiến lược chọn 200 token từ cùng pool 3.000 block train dài 512 token. Hai mẫu phân tầng giữ cùng vị trí trong block với mẫu ngẫu nhiên. Số token theo nhóm được ghi theo thứ tự **Người / Đơn vị phân loại / Còn lại**. Mọi cột PPL trong bảng đều đo sau fine-tune. [Kaggle v1 cho ngẫu nhiên và phân tầng gần đều](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-calibration-ablation/output?scriptVersionId=378257592) · [Kaggle v3 cho phân tầng nhẹ](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-calibration-light/output?scriptVersionId=378399257)

| Lấy mẫu calibration | Số token theo nhóm | FLOPs giữ lại | Dev PPL | Test PPL | Người | Đơn vị phân loại | Còn lại |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Ngẫu nhiên | 34/20/146 | 59,974% | 5,3050 | 5,7263 | 5,8655 | 3,6272 | 6,0155 |
| Phân tầng gần đều | 67/67/66 | 59,977% | 5,3049 | 5,7430 | 5,8596 | 3,6302 | 6,0426 |
| Phân tầng nhẹ | 46/33/121 | 59,987% | **5,2881** | **5,7111** | **5,8397** | **3,6053** | **6,0056** |

Phân tầng nhẹ giảm Test PPL toàn tập **0,0152 (0,27%)** so với lấy mẫu ngẫu nhiên và giảm PPL ở cả ba nhóm. Phân tầng gần đều làm Test PPL toàn tập tăng **0,0167 (0,29%)**. Chỉ seed `2024` được fine-tune để so PPL. Seed `2025` và `2026` chỉ dùng để so độ ổn định của mask.

Có thể tạo lại hai bảng GPT-2 trên UVW từ ba file `results.json` theo thứ tự context, calibration và phân tầng nhẹ. [Script tạo bảng](experiments/figure3/gpt2_lm/report_uvw_limitations.py)

```bash
python experiments/figure3/gpt2_lm/report_uvw_limitations.py \
  /path/to/context/results.json /path/to/calibration/results.json /path/to/light/results.json
```

#### PhoBERT-base trên ViBidLQA

So sánh lấy mẫu ngẫu nhiên và phân tầng nhẹ ở mức 200 và 400 token calibration. Mỗi context train đóng góp một token đích. Phân tầng theo số cửa sổ cần để đọc hết đoạn văn, gồm một, hai hoặc ít nhất ba cửa sổ. Hai nhánh pruning chạy trên hai GPU T4 riêng. Tất cả điểm EM/F1 được đo sau fine-tune với cùng split, cửa sổ 256 token, learning rate `2e-5`, batch hiệu dụng 32 và 3 epoch. Các điểm in đậm là điểm cao nhất trong từng cột. [Báo cáo và kết quả theo nhóm](experiments/result.md#report-limitations-phobert_vibidlqa_sampling)

| Cấu hình | Token calibration | FLOPs giữ lại | Dev EM / F1 | Test EM / F1 |
|---|---:|---:|---:|---:|
| Dense | — | 100% | **44,32 / 77,25** | **31,10 / 66,28** |
| Ngẫu nhiên | 200 | 59,73% | 18,74 / 51,94 | 2,60 / 28,17 |
| Phân tầng nhẹ | 200 | 59,44% | 31,17 / 63,31 | 15,90 / 47,71 |
| Ngẫu nhiên | 400 | 59,70% | 15,86 / 47,81 | 1,80 / 24,21 |
| Phân tầng nhẹ | 400 | 59,69% | 20,18 / 51,67 | 6,10 / 31,21 |

Phân tầng nhẹ tăng Test F1 **19,54 điểm** ở mức 200 token và **7,00 điểm** ở mức 400 token so với lấy mẫu ngẫu nhiên. Trong các cấu hình pruning, phân tầng nhẹ với 200 token có Test F1 cao nhất (**47,71**), thấp hơn dense **18,57 điểm**. [Kaggle cho các cấu hình lấy mẫu](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-base-vibidlqa-sampling/output?scriptVersionId=378557738) · [Kaggle cho đối chứng dense](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-base-vibidlqa-dense/output?scriptVersionId=378574524)

Cấu hình chia đều đã kiểm tra hạn ngạch trên CPU. Điểm EM/F1 hiện có cho hai chiến lược đã fine-tune và đối chứng dense. [Hạn ngạch theo nhóm](experiments/limitations/phobert_vibidlqa_sampling/README.md)

#### PhoBERT-base trên UIT-VSFC

Kiểm tra ảnh hưởng của cách lấy mẫu và số token calibration trên tác vụ phân loại cảm xúc. Mỗi câu calibration đóng góp một token đích. Hai bảng theo ngân sách dùng seed calibration và fine-tune `2024`. [Cách chạy, F1 theo nhãn và dữ liệu gốc](experiments/limitations/phobert_uit_vsfc/README.md#kết-quả-limit-3-với-seed-2024)

##### Ngân sách 200 và 400 token

| Lấy mẫu calibration | Số câu | FLOPs giữ lại | Dev macro-F1 (%) | Test accuracy (%) | Test macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| Dense | — | 100% | 85,25 | 94,22 | 83,48 |
| Ngẫu nhiên | 200 | 59,72% | 81,67 | 92,74 | 80,34 |
| Ngẫu nhiên | 400 | 59,72% | 82,32 | 92,45 | 79,33 |
| Phân tầng nhẹ theo độ dài | 200 | 59,70% | 84,41 | **92,96** | 80,08 |
| Phân tầng nhẹ theo độ dài | 400 | 59,72% | 80,59 | 92,29 | 78,52 |
| Phân tầng đều theo chủ đề | 200 | 59,72% | 81,49 | 92,74 | 79,32 |
| Phân tầng nhẹ theo chủ đề | 200 | 59,70% | 82,34 | 92,32 | 77,88 |
| Phân tầng đều theo nhãn | 200 | 59,42% | 84,42 | 92,77 | 80,09 |
| Phân tầng nhẹ theo nhãn, 23 câu trung tính | 200 | 59,71% | **84,73** | 92,29 | 78,10 |
| Phân tầng nhẹ theo nhãn, tăng lên 32 câu trung tính | 200 | 59,75% | 83,97 | 92,89 | **80,41** |

Các giá trị in đậm là tốt nhất trong các cấu hình pruning. So với bộ 23 câu trung tính, bộ 32 câu giữ nguyên **191 câu cùng token đích** và tăng macro-F1 test **2,31 điểm phần trăm**. So với lấy ngẫu nhiên 200 câu, bộ 32 câu cao hơn **0,07 điểm macro-F1 test** và thấp hơn **0,23 điểm F1 trung tính** ở seed này. [Kaggle cho so sánh quota](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-neutral-quota-2024/output?scriptVersionId=382507503)

##### Ngân sách 100 token

Đã hoàn tất tám cấu hình. Bảy cấu hình có đối chứng ở mức 200 dùng tập con của bộ 200, giữ nguyên token đích của các câu được chọn. Cột Δ là macro-F1 test ở mức 100 trừ mức 200, tính theo điểm phần trăm. [Kaggle 100 token v6](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-100-tokens/output?scriptVersionId=382515942)

| Lấy mẫu calibration | Số câu trung tính | FLOPs giữ lại | Test accuracy (%) | Test macro-F1 (%) | Test F1 trung tính (%) | Δ so với 200 |
|---|---:|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 3 | 59,64% | 92,70 | 78,52 | 46,27 | −1,82 |
| Phân tầng đều theo độ dài | 1 | 59,47% | **93,11** | **80,44** | **51,54** | — |
| Phân tầng nhẹ theo độ dài | 1 | 59,72% | 92,96 | 79,79 | 49,81 | −0,28 |
| Phân tầng đều theo chủ đề | 13 | 59,73% | 92,83 | 79,67 | 49,62 | +0,35 |
| Phân tầng nhẹ theo chủ đề | 8 | 59,60% | 92,70 | 79,65 | 49,81 | +1,78 |
| Phân tầng đều theo nhãn | 33 | 59,71% | 92,39 | 78,92 | 48,12 | −1,17 |
| Phân tầng nhẹ theo nhãn | 11 | 59,71% | 92,77 | 79,21 | 48,28 | +1,11 |
| Quota 16 câu trung tính | 16 | 59,72% | 92,67 | 79,56 | 49,62 | −0,85 |

Phân tầng đều theo độ dài đạt macro-F1 test **80,44%**, cao hơn ngẫu nhiên 100 token **1,92 điểm**. Khi giảm từ 200 xuống 100 token, macro-F1 test tăng ở **3/7** cặp đối chứng. Trong hai cặp theo nhãn có log thời gian tương ứng, phần ngoài fine-tune giảm khoảng **8–10 giây**. Phần này bao gồm tạo mask, nạp dữ liệu và đánh giá. Thời gian tạo mask chưa được đo riêng cho phép so sánh 100/200.

##### Độ ổn định qua ba seed calibration

So sánh ngẫu nhiên với phân tầng nhẹ theo nhãn ở **200 token**. Chỉ thay seed calibration, giữ seed fine-tune `2024`. [Kaggle ba seed v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-sentiment-3-seeds/output?scriptVersionId=382491688)

| Seed calibration | Test macro-F1 ngẫu nhiên (%) | Test macro-F1 phân tầng nhẹ (%) |
|---|---:|---:|
| 2024 | **80,34** | 78,10 |
| 2025 | 79,81 | **79,88** |
| 2026 | **79,19** | 78,68 |
| Trung bình ± độ lệch chuẩn mẫu | **79,78 ± 0,58** | 78,89 ± 0,91 |

Ngẫu nhiên có macro-F1 test trung bình cao hơn **0,89 điểm** và F1 trung tính trung bình cao hơn **2,76 điểm** (**50,60% so với 47,84%**). Kết quả này áp dụng cho hai chiến lược đã lặp ở mức 200 token.

### Ablation λ — Phân bổ FLOPs trên GPT-2 và UVW-2026

Ba lượt dùng cùng thiết lập fine-tuning GPT-2 ở trên và mục tiêu giữ 60% FLOPs. PPL trong bảng đo sau fine-tune. [JSON kết quả](experiments/figure3/uvw/results/lambda_v2/results.json) · [Kaggle v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-lambda-ablation/output?scriptVersionId=378119653)

| λ | FLOPs giữ lại | Dev PPL | Test PPL |
|---:|---:|---:|---:|
| 3 | 59,896% | **5,2712** | **5,6953** |
| 5 | 59,974% | 5,3050 | 5,7263 |
| 7 | 59,636% | 5,3085 | 5,7341 |

## Trích dẫn

```bibtex
@inproceedings{wang2024pruning,
  title={Pruning before Fine-tuning: A Retraining-free Compression Framework for Pre-trained Language Models},
  author={Wang, Pingjie and Liu, Hongcheng and Wang, Yanfeng and Wang, Yu},
  booktitle={Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)},
  pages={13279--13289},
  year={2024}
}
```
