# Phân tích kết quả P-pruning

Các hình trích từ bài báo đã được cắt theo vùng trình bày và giữ nguyên dữ liệu. Bấm vào hình để xem bản đầy đủ. **FLOPs là tỷ lệ giữ lại.** [Wang và cộng sự, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.1162/) · [© 2024 ELRA, CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [Bảng kết quả và cấu hình](README.md)

## 1. Tái thực nghiệm bài báo

### Figure 2 · Phân loại trên GLUE

| Bài báo · Figure 2 | Tái thực nghiệm · MRPC, SST-2 và QNLI |
|---|---|
| [![Figure 2 gốc trên GLUE và SQuAD](figure/analysis/paper/figure-2.png)](figure/analysis/paper/figure-2.png) | [![Đường accuracy dev của ba tác vụ đã tái thực nghiệm](experiments/figure2/figure2_reproduced_seed2024.png)](experiments/figure2/figure2_reproduced_seed2024.png) |

- **So sánh.** Cả hai cho thấy Dual-CP giữ accuracy tốt hơn khi cắt sâu. Ở 20% FLOPs, Dual-CP dẫn đầu trên cả ba tác vụ đã chạy lại.
- **Khác biệt.** Tại 60% trên QNLI, Mask-Tuning nhỉnh hơn Dual-CP. Trên MRPC ở 20%, Mask-Tuning giảm sâu hơn đường gốc. Hai điểm KCM thấp nhất trên QNLI dùng thêm cắt attention head để đạt ngân sách.
- **Giả thuyết.** Ở mức cắt vừa, Mask-Tuning có thể giữ tốt hành vi của checkpoint đã fine-tune. Khi cắt sâu, việc fine-tune **sau** pruning có thể giúp các thành phần còn lại thích nghi. Khác biệt về biến thể KCM và số seed làm giảm khả năng đối chiếu từng điểm. [Paper Figure 2](https://aclanthology.org/2024.lrec-main.1162.pdf#page=6) · [Kết quả theo FLOPs](experiments/RESULTS.md) · [Cấu hình QNLI](experiments/figure2/qnli/README.md)

### Table 2 · Phân cụm và chọn đại diện

[![Table 2 gốc gồm điểm và chênh lệch với Random](figure/analysis/paper/table-2.png)](figure/analysis/paper/table-2.png)

Bảng tái thực nghiệm dùng mục tiêu giữ 60% FLOPs cho các cấu hình pruning. Số trong ngoặc là chênh lệch so với Random trên thang 0–100, tính trước khi làm tròn. Điểm in đậm là điểm cao nhất trong các cấu hình pruning của từng tác vụ.

| Tác vụ | Chỉ số | BERT-base | Random | +MC | +CS |
|---|---|---:|---:|---:|---:|
| MRPC | Accuracy (%) | 85,78 | 76,96 | 81,13 (+4,17) | **85,78 (+8,82)** |
| SST-2 | Accuracy (%) | 93,12 | 91,40 | **92,43 (+1,03)** | 91,40 (0,00) |
| QNLI | Accuracy (%) | 91,32 | 85,56 | **88,76 (+3,20)** | 88,63 (+3,08) |
| STS-B | Spearman × 100 | 87,49 | 82,51 | 84,67 (+2,16) | **86,29 (+3,79)** |
| SQuAD 1.1 | F1 (%) | 88,03 | 84,09 | 84,86 (+0,77) | **85,55 (+1,46)** |

- **So sánh.** Tác dụng của phân cụm (+MC) lặp lại trên năm tác vụ đã chạy. Chọn đại diện theo activation (+CS) cải thiện tiếp trên MRPC, STS-B và SQuAD.
- **Khác biệt.** Trên SST-2, +CS cao hơn +MC trong bài báo nhưng xếp sau +MC ở bản tái thực nghiệm. Trên QNLI, cả hai cùng cho +MC nhỉnh hơn +CS.
- **Giả thuyết.** Bộ calibration, seed và lịch fine-tune có thể thay đổi chênh lệch nhỏ. Các lượt lặp MRPC cho thấy điểm thay đổi cả khi giữ seed fine-tune và chỉ đổi mask. Một khả năng khác là activation lớn trên các mẫu đã chọn chưa luôn dự báo được thành phần hữu ích nhất sau fine-tune. [Paper Table 2](https://aclanthology.org/2024.lrec-main.1162.pdf#page=8) · [Báo cáo Table 2 và các lượt lặp](experiments/table2/glue/results/)

### Figure 3 · Mô hình ngôn ngữ GPT-2

| Bài báo · Figure 3 | Tái thực nghiệm · WikiText-2 và PTB |
|---|---|
| [![Figure 3 gốc với WikiText-2, WikiText-103 và PTB](figure/analysis/paper/figure-3.png)](figure/analysis/paper/figure-3.png) | [![Test perplexity tái thực nghiệm trên WikiText-2 và PTB](experiments/figure3/figure3_reproduced_wikitext2_ptb_ppl100.png)](experiments/figure3/figure3_reproduced_wikitext2_ptb_ppl100.png) |

- **So sánh.** Trên WikiText-2 và PTB, Dual-CP giữ test PPL thấp hơn hai đối chứng trong dải đã chạy, cùng xu hướng với bài báo. Lợi thế rõ hơn khi ngân sách FLOPs thấp.
- **Khác biệt.** Trên WikiText-2 ở 70% FLOPs, KCM đã vượt ngưỡng PPL 100 trong bản chạy lại, còn đường gốc vẫn dưới ngưỡng. Bản chạy lại có hai dataset và một seed. Các điểm được hiển thị ở 100 chỉ cho biết PPL đã vượt trục.
- **Giả thuyết.** Cách chia block, microbatch và adapter GPT-2 cho KCM/Mask-Tuning có thể làm lệch độ lớn của chênh lệch. Chi phí tái tạo đầu ra có thể tăng khi cắt sâu. Các lượt hiện có chưa cô lập từng yếu tố. [Paper Figure 3](https://aclanthology.org/2024.lrec-main.1162.pdf#page=7) · [Thiết lập GPT-2](experiments/figure3/gpt2_lm/README.md) · [WikiText-2](experiments/figure3/wikitext2/RESULTS.md) · [PTB](experiments/figure3/ptb/RESULTS.md)

### Figure 4 · Thời gian pruning và fine-tune trên MNLI

| Bài báo · Figure 4 | Tái thực nghiệm · Pruning ở 20% và 60% FLOPs, tốc độ fine-tune |
|---|---|
| [![Figure 4 gốc, thời gian pruning và tốc độ fine-tune](figure/analysis/paper/figure-4.png)](figure/analysis/paper/figure-4.png) | [![Accuracy theo thời gian pruning ở 20% trên Tesla T4, Kaggle v6](experiments/figure4/figure4_pruning_only_kaggle_v6_20pct.png)](experiments/figure4/figure4_pruning_only_kaggle_v6_20pct.png)<br>[![Accuracy theo thời gian pruning ở 60% trên Tesla T4, Kaggle v15](experiments/figure4/figure4_pruning_time_kaggle_v15.png)](experiments/figure4/figure4_pruning_time_kaggle_v15.png)<br>[![Tăng tốc fine-tune theo FLOPs trên Tesla T4](experiments/figure4/figure4_finetuning_time_kaggle_v15_v17.png)](experiments/figure4/figure4_finetuning_time_kaggle_v15_v17.png) |

- **So sánh.** Ở 20% FLOPs, accuracy của KCM và Mask-Tuning giảm mạnh, còn Dual-CP giữ lợi thế rõ hơn so với ở 60%. Xu hướng này gần với ô pruning của hình gốc hơn kết quả tái thực nghiệm ở 60%.
- **Khác biệt.** Chú thích Figure 4 và §4.3 ghi 60% FLOPs. Với thời gian fine-tune, §4.3 gắn mức tăng tốc **1,8×** với việc giảm 40% FLOPs, trong khi điểm **1,8×** trên đồ thị nằm ở mức giữ lại 20%. Bản chạy lại đạt **1,50×** ở 60% trên T4 và tăng tốc hơn nữa khi giảm FLOPs.
- **Giả thuyết.** Sự tương đồng về accuracy gợi ý ô pruning có thể ghi nhầm ngân sách FLOPs. So sánh hai phiên chạy chỉ cho thấy 20% là mốc đối chiếu phù hợp hơn về xu hướng, và chưa xác nhận cấu hình mà tác giả đã dùng. [Paper Figure 4](https://aclanthology.org/2024.lrec-main.1162.pdf#page=7) · [Paper §4.3](https://aclanthology.org/2024.lrec-main.1162.pdf#page=8) · [Kết quả MNLI v6 và v15](experiments/figure4/RESULTS.md)

### Figure 5 · Thành phần được giữ lại quan trọng thế nào?

| Bài báo · Figure 5 | Tái thực nghiệm · MRPC và STS-B |
|---|---|
| [![Figure 5 gốc, đối chiếu các cách tạo mask trước fine-tune](figure/analysis/paper/figure-5.png)](figure/analysis/paper/figure-5.png) | [![Figure 5 tái thực nghiệm trên MRPC và STS-B với seed 42](experiments/figure5/figure5_reproduced_seed42.png)](experiments/figure5/figure5_reproduced_seed42.png) |

- **So sánh.** Cấu hình Worst thường kém trên MRPC, phù hợp với nhận định rằng giữ nhiều thành phần tương tự nhau làm giảm chất lượng của mô hình đã cắt.
- **Khác biệt.** Trên STS-B, KCM nhỉnh hơn Dual-CP ở một số điểm, gồm mốc 60% ở cả hai seed đã kiểm tra. Worst giảm mạnh ở 40% so với đường gốc.
- **Giả thuyết.** Các chênh lệch nhỏ nhạy với seed và cách hiệu chỉnh KCM. Kết quả ủng hộ việc chọn phần tử giữ lại có ảnh hưởng, còn thứ hạng giữa các tiêu chí chọn thay đổi theo tác vụ. [Paper Figure 5](https://aclanthology.org/2024.lrec-main.1162.pdf#page=8) · [Kết quả hai seed và các lượt KCM hiệu chỉnh](experiments/figure5/RESULTS.md)

## 2. Thực nghiệm mở rộng trên dữ liệu tiếng Việt

### GPT-2 trên UVW-2026

| Đối chiếu · Figure 3 gốc | Mở rộng · UVW-2026 |
|---|---|
| [![Đường PPL trên ba corpus trong paper](figure/analysis/paper/figure-3.png)](figure/analysis/paper/figure-3.png) | [![Đường PPL test trên UVW-2026](experiments/figure3/uvw/figure3_uvw_ppl100.png)](experiments/figure3/uvw/figure3_uvw_ppl100.png) |

- **So sánh.** Dual-CP vẫn có PPL thấp hơn hai đối chứng ở mọi mức FLOPs đã chạy. Thứ hạng cũng giữ trong ba nhóm bài ở mốc 60%.
- **Khác biệt.** Khoảng cách PPL giữa các phương pháp thay đổi theo corpus và nhóm bài. Bỏ bài dài nhất làm PPL của KCM dịch rõ hơn Dual-CP. Ablation λ cùng activation và mức FLOPs cho λ=3 nhỉnh hơn λ=5 và λ=7 ở seed đã thử.
- **Giả thuyết.** PPL gộp nhạy với bài có nhiều token được chấm. Mức phân bổ cắt giữa attention và FFN cũng có thể phù hợp khác nhau tùy tác vụ. Bộ số liệu hiện tại chưa cô lập tác động của chủ đề hay xác lập λ tối ưu qua seed. [Figure 3, phân nhóm và ablation λ trên UVW](experiments/figure3/uvw/RESULTS.md)

### PhoBERT-base-v2 trên VlogQA và UIT-VSFC

[![VlogQA so chất lượng theo FLOPs và UIT-VSFC so tốc độ fine-tune với dense](figure/analysis/vietnamese-extensions.png)](figure/analysis/vietnamese-extensions.png)

| Thực nghiệm | So sánh với bài báo | Khác biệt và giả thuyết |
|---|---|---|
| **VlogQA · Figure 2** | Dual-CP giữ chất lượng tốt hơn hai đối chứng khi cắt mạnh. | Ở mức cắt vừa, Mask-Tuning giữ F1 cao hơn. Một khả năng là tín hiệu từ checkpoint đã fine-tune giúp giữ quyết định chọn span khi vẫn còn đủ FLOPs. |
| **UIT-VSFC · Table 2** | Qua 3 seed (`2024–2026`), +CS dẫn đầu cả accuracy lẫn macro-F1 test và có phương sai thấp nhất. | +MC thấp hơn Random chủ yếu do tụt nhất quán ở lớp thiểu số `neutral` (`44,47 ± 2,12` vs `48,91 ± 5,36`), còn `negative`/`positive` gần ngang nhau; thêm `+CS` kéo `neutral` tăng +9,36 điểm (`53,83 ± 2,41`). |
| **UIT-VSFC · Figure 4** | Fine-tune nhanh hơn khi giữ ít FLOPs, cùng hướng với MNLI ở mức cắt sâu. | Ở 90% và 80%, bản cắt chậm hơn dense. Khi giảm ít phép tính, chi phí cố định và biến động thời gian GPU có thể lấn át phần tiết kiệm. |

**Chẩn đoán Table 2 UIT-VSFC qua 3 seed (`2024, 2025, 2026`, giữ 60% FLOPs, `minhtt/phobert-base-v2@108d4528`).** Lượt seed `2024` trùng khớp 100% với bảng gốc. [JSON tổng hợp 3 seed](experiments/table2/uit-vsfc/results/3seeds_diag/summary.json) · [Phiên Kaggle 2×T4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-table2-vsfc-3seeds-diag)

| Cấu hình | Test Acc (%) | Test Macro-F1 (%) | Test Neg F1 | Test Neu F1 | Test Pos F1 |
|---|---:|---:|---:|---:|---:|
| Dense (`2024`) | 94,09 | 83,96 | 95,62 | 60,56 | 95,71 |
| Random (`n=3`) | 92,54 ± 1,45 | 79,26 ± 2,59 | 94,40 ± 1,32 | 48,91 ± 5,36 | 94,49 ± 1,12 |
| +MC (`n=3`) | 92,22 ± 0,55 | 77,61 ± 1,05 | 94,05 ± 0,67 | **44,47 ± 2,12** | 94,31 ± 0,36 |
| **+CS (`n=3`)** | **93,37 ± 0,11** | **81,35 ± 0,82** | **95,05 ± 0,14** | **53,83 ± 2,41** | **95,16 ± 0,09** |

Hình chỉ gồm các phép quét theo FLOPs. Điểm ablation Table 2 nằm trong bảng nguồn. [Kết quả VlogQA](experiments/figure2/vlogqa/RESULTS.md) · [Kết quả UIT-VSFC](experiments/RESULTS.md#uit-vsfc-sentiment--table-2-phobert-base-v2)

## 3. Đối chiếu các limitations

Các lượt Dual-CP đặt mục tiêu giữ 60% FLOPs của attention và FFN, dùng $\lambda = 5$ và seed 2024 trừ các đối chứng ghi riêng. [Paper §6](https://aclanthology.org/2024.lrec-main.1162.pdf#page=9) · [Cấu hình và báo cáo thực nghiệm](README.md#thực-nghiệm-limitations)

### Limitation 1 · Chi phí khi mô hình lớn hơn

Cả hai dataset dùng cùng thiết kế đối chứng giữa PhoBERT-base và PhoBERT-large. Hai phiên bản dùng chung 200 token đích trong cửa sổ 256 token cho từng dataset. Thời gian là trung vị của ba lượt đo trên Tesla T4.

#### ViBidLQA

| Chỉ số | PhoBERT-base | PhoBERT-large |
|---|---:|---:|
| Thu activation (giây) | 3,09 | 9,22 |
| Tính cosine và ghép chiều attention head (giây) | **20,75** | **81,17** |
| Phân cụm attention head (ms) | 4,90 | 10,59 |
| Tính cosine neuron FFN (giây) | 0,68 | 2,39 |
| Phân cụm neuron FFN (giây) | 5,48 | 21,52 |
| Tìm ngưỡng và tạo mask (giây) | 5,74 | 12,42 |
| **Tổng thời gian pruning (giây)** | **35,84** | **126,83** |
| FLOPs giữ lại | 59,40% | 59,83% |
| VRAM đỉnh cấp phát / dự trữ (MiB) | 636,41 / 708 | 1.566,42 / 1.616 |
| RAM tiến trình đỉnh (MiB) | 2.544,58 | 3.365,50 |

[Nguồn số liệu ViBidLQA](experiments/limitations/phobert_vibidlqa_profile/README.md)

#### UIT-VSFC

| Chỉ số | PhoBERT-base | PhoBERT-large |
|---|---:|---:|
| Tổng thời gian tạo mask (giây) | **39,87** | **132,18** |
| Thu activation (giây) | 2,67 | 8,99 |
| Cosine và ghép chiều attention head (giây) | **23,67** | **85,09** |
| Phân cụm attention head (ms) | 5,40 | 10,99 |
| Cosine neuron FFN (giây) | 0,74 | 2,49 |
| Phân cụm neuron FFN (giây) | 5,94 | 22,37 |
| Tìm ngưỡng và tạo mask (giây) | 6,60 | 13,52 |
| FLOPs giữ lại | 59,38% | 59,86% |
| VRAM đỉnh cấp phát (MiB) | 638,66 | 1.570,42 |

[Nguồn số liệu UIT-VSFC](experiments/limitations/phobert_uit_vsfc/README.md#limit-1)

- **So sánh và kết luận.** Hai phép đo **ủng hộ** limitation trong họ PhoBERT. Khi chuyển từ base lên large, thời gian tạo mask tăng **3,54 lần** trên ViBidLQA và **3,32 lần** trên UIT-VSFC.
- **Lý do và giới hạn.** Tính cosine và ghép chiều attention head chiếm phần lớn chênh lệch. Nhiều head hơn làm tăng số cặp cần so sánh trong mỗi tầng và nhiều tầng hơn làm lặp lại phép tính. Hai kích thước PhoBERT hiện có chưa đủ để suy ra tốc độ tăng trên các LLM lớn hơn.

### Limitation 2 · Độ dài ngữ cảnh calibration

#### GPT-2 trên UVW-2026

Ba cấu hình dùng cùng 200 token đích, với cửa sổ kết thúc ở cùng token trong mỗi bài viết. Cosine là trung bình các median theo tầng. Số liệu dưới đây đã được tái lập trùng khớp trên [phiên song song 2×T4 v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-limit2-parallel-2gpu).

| Context calibration (token) | FLOPs giữ lại | Cosine attention / FFN | Jaccard so với 512 (head / neuron) | Dev PPL trước fine-tune | Dev PPL sau fine-tune | Test PPL sau fine-tune |
| :-- | --: | --: | --: | --: | --: | --: |
| 128 | 59,982% | **0,642 / 0,604** | 0,9355 / 0,6775 | **232,57** | 5,3437 | 5,7860 |
| 512 | 59,940% | 0,607 / 0,535 | 1,0000 / 1,0000 | 315,86 | 5,3765 | 5,8075 |
| 1.024 | 59,919% | **0,492 / 0,490** | 0,8605 / 0,5158 | **546,47** | 5,3875 | 5,8174 |

[Kết quả UVW](experiments/figure3/uvw/RESULTS.md#thực-nghiệm-mở-rộng)

#### PhoBERT-large trên ViBidLQA

Hai cửa sổ dùng chung token đích. Bộ 200 là tập con của bộ 400. EM và F1 đo sau fine-tune với cửa sổ đánh giá 256 token.

| Context calibration (token) | Token đích | FLOPs giữ lại | Cosine attention / FFN | Dev EM / F1 | Test EM / F1 |
|---:|---:|---:|---:|---:|---:|
| 128 | 200 | 59,863% | 0,3959 / 0,1867 | 37,66 / 71,43 | 28,90 / 60,94 |
| 128 | 400 | 59,905% | 0,3742 / 0,1747 | 41,62 / 73,88 | 28,90 / 61,02 |
| 256 | 200 | 59,830% | 0,4055 / 0,1901 | 42,16 / 74,56 | **31,20** / 62,65 |
| 256 | 400 | 59,824% | 0,3840 / 0,1781 | **43,42 / 75,90** | 30,40 / **64,01** |

[Kết quả ViBidLQA](experiments/limitations/phobert_vibidlqa/RESULTS.md)

#### XLM-RoBERTa-large trên ViBidLQA (mở rộng lên 512 token)

Để mở rộng kiểm chứng lên mốc **512 token** trên kiến trúc encoder tiếng Việt, chạy đo calibration (RTX 3050) và fine-tune đầy đủ trên [phiên Kaggle 2×T4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-xlmr-large-vibidlqa-limit2-ft) với `FacebookAI/xlm-roberta-large` trên cùng revision ViBidLQA, seed 2024, mục tiêu giữ 60% FLOPs và $\lambda = 5$ (fine-tune & đánh giá ở cửa sổ **512 token**, 3 epoch, lr `2e-5`, batch hiệu dụng 32). Trong 200 mẫu đầu có **200/200** mẫu vượt 128 token và **133/200** mẫu vượt 256 token (400 mẫu: 360/400 > 128 và 154/400 > 256).

| Context calibration (token) | Token đích | FLOPs giữ lại | Cosine attention / FFN | Jaccard so với 512 (h / n) | Dev EM / F1 | Test EM / F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 200 | 59,91% | 0,3603 / **0,3013** | 0,8994 / 0,7537 | **48,47 / 78,73** | 35,40 / **68,90** |
| 256 | 200 | 59,75% | 0,3616 / 0,2945 | 0,9377 / 0,8468 | 47,57 / 77,82 | 35,00 / 68,35 |
| 512 | 200 | 59,78% | 0,3623 / **0,2940** | 1,0000 / 1,0000 | 44,68 / 76,79 | **35,50** / 68,05 |
| 128 | 400 | 59,71% | 0,3468 / **0,2949** | 0,9317 / 0,8093 | 44,50 / 75,39 | 34,10 / 66,12 |
| 256 | 400 | 59,81% | 0,3461 / 0,2895 | 0,9810 / 0,8976 | 45,05 / 76,76 | 33,30 / 66,61 |
| 512 | 400 | 59,91% | 0,3465 / **0,2891** | 1,0000 / 1,0000 | 45,59 / 76,16 | 31,70 / 66,63 |

[Mã nguồn và JSON XLM-RoBERTa-large trên ViBidLQA](experiments/limitations/xlmr_vibidlqa/README.md) · [JSON fine-tune 2×T4](experiments/limitations/xlmr_vibidlqa/results/kaggle_2t4_ft/combined_results.json)

#### PhoBERT-large trên UIT-VSFC

Hai cửa sổ dùng chung token đích. Đánh giá và fine-tune đều dùng đầu vào 256 token. Cosine là trung bình các median theo 24 tầng từ JSON gốc.

| Đầu vào / token đích | FLOPs giữ lại | Cosine attention / FFN | Dev accuracy | Dev macro-F1 | Test accuracy | Test macro-F1 | Fine-tune (phút:giây) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 / 200 | 59,57% | 0,3870 / 0,1945 | 94,76% | 84,50 | 93,78% | **83,30** | 21:46 |
| 128 / 400 | 59,85% | 0,3676 / 0,1858 | 95,33% | 86,08 | 93,65% | 82,27 | 21:39 |
| 256 / 200 | 59,86% | 0,3871 / 0,1944 | 94,95% | 85,59 | 93,59% | 82,42 | 21:30 |
| 256 / 400 | 59,86% | 0,3676 / 0,1858 | 95,33% | 86,11 | 93,81% | 82,55 | 21:41 |

[Kết quả UIT-VSFC](experiments/limitations/phobert_uit_vsfc/README.md#limit-2)

#### PhoBERT-base-v2 trên UIT-VSFC (mirror công khai)

Đối chứng bổ sung dùng `minhtt/phobert-base-v2` (rev `108d4528`), cùng thiết lập hai cửa sổ dùng chung token đích, seed 2024, mục tiêu giữ 60% FLOPs và $\lambda = 5$. Cosine là trung bình các median theo 12 tầng. [Phiên song song 2×T4 v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-limit2-parallel-2gpu)

| Đầu vào / token đích | FLOPs giữ lại | Cosine attention / FFN | Dev accuracy | Dev macro-F1 | Test accuracy | Test macro-F1 | Test F1 trung tính | Fine-tune (phút:giây) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 / 200 | 59,68% | 0,3235 / 0,3223 | 93,87% | 82,03 | 92,55% | 78,71 | 47,24% | 8:39 |
| 128 / 400 | 59,66% | 0,2962 / 0,3068 | 94,50% | 83,75 | **93,05%** | **79,91** | **50,00%** | 7:49 |
| 256 / 200 | 59,70% | 0,3234 / 0,3223 | 93,81% | 81,37 | 92,61% | 78,54 | 46,39% | 7:44 |
| 256 / 400 | 59,67% | 0,2964 / 0,3068 | **94,63%** | **84,35** | 92,77% | 78,95 | 47,47% | 7:54 |

- **So sánh và kết luận.** **Ủng hộ một phần.** Trên UVW, context dài làm cosine giảm và dev PPL ngay sau pruning tăng rõ, còn chênh lệch test PPL sau fine-tune chỉ **0,0314** giữa hai đầu dải. Trên ViBidLQA với PhoBERT-large, mở 128 → 256 làm tăng nhẹ cosine và cải thiện test F1 ở cả 200 lẫn 400 token đích; mở rộng tới **512 token** trên XLM-RoBERTa-large cho thấy cosine FFN giảm nhẹ nhất quán (`0,3013 → 0,2940` ở 200; `0,2949 → 0,2891` ở 400) và ở 200 token test F1 cũng giảm nhẹ (`68,90 → 68,35 → 68,05`), trong khi ở 400 token điểm 256–512 gần như đi ngang (`66,61` vs `66,63`, khớp với độ trùng mask Jaccard `0,981/0,898`). Trên UIT-VSFC, mở 128 → 256 gần như không đổi cosine ở cả PhoBERT-large lẫn PhoBERT-base-v2; với PhoBERT-large **128/200** đạt macro-F1 test cao nhất (**83,30%**), còn với PhoBERT-base-v2 **128/400** dẫn đầu (**79,91%**).
- **Lý do và giới hạn.** Trên UIT-VSFC, chỉ **một câu** calibration có thêm nội dung thật khi mở cửa sổ. Trên UVW, cửa sổ dài hơn bổ sung ngữ cảnh thật nhưng số token đích cố định, nên chưa đo được tác động của việc tăng số mẫu ở context dài.

### Limitation 3 · Cách chọn dữ liệu calibration

#### GPT-2 trên UVW-2026

Ba chiến lược chọn 200 token từ cùng 3.000 block train dài 512 token. Số token theo nhóm lần lượt là người, đơn vị phân loại và còn lại. PPL đo sau fine-tune ở seed 2024 (đã tái lập trùng khớp trong [phiên song song 2×T4 v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-limit3-parallel-2gpu)).

| Lấy mẫu calibration | Số token theo nhóm | FLOPs giữ lại | Dev PPL | Test PPL | Người | Đơn vị phân loại | Còn lại |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Ngẫu nhiên | 34/20/146 | 59,974% | 5,3050 | 5,7263 | 5,8655 | 3,6272 | 6,0155 |
| Phân tầng gần đều | 67/67/66 | 59,977% | 5,3049 | 5,7430 | 5,8596 | 3,6302 | 6,0426 |
| Phân tầng nhẹ | 46/33/121 | 59,987% | **5,2881** | **5,7111** | **5,8397** | **3,6053** | **6,0056** |

Hai seed bổ sung chỉ đo độ ổn định của mask. Mỗi ô ghi Jaccard head / neuron so với mask seed 2024 của cùng chiến lược.

| Seed calibration | Ngẫu nhiên | Phân tầng gần đều | Phân tầng nhẹ |
|---|---:|---:|---:|
| 2025 | 0,951 / 0,661 | 0,959 / 0,672 | 0,951 / 0,673 |
| 2026 | 0,935 / 0,670 | 0,935 / 0,666 | 0,967 / 0,673 |

[Kết quả UVW theo chiến lược và seed](experiments/figure3/uvw/RESULTS.md#thực-nghiệm-mở-rộng)

#### PhoBERT-base trên ViBidLQA

Phân tầng theo số cửa sổ để đọc hết đoạn văn. Cả hai chiến lược và đối chứng dense dùng seed 2024. Cấu hình phân tầng đều đã được kiểm tra hạn ngạch trên CPU.

| Cấu hình | Token calibration | FLOPs giữ lại | Dev EM / F1 | Test EM / F1 |
|---|---:|---:|---:|---:|
| Dense | — | 100% | **44,32 / 77,25** | **31,10 / 66,28** |
| Ngẫu nhiên | 200 | 59,73% | 18,74 / 51,94 | 2,60 / 28,17 |
| Phân tầng nhẹ | 200 | 59,44% | 31,17 / 63,31 | **15,90 / 47,71** |
| Ngẫu nhiên | 400 | 59,70% | 15,86 / 47,81 | 1,80 / 24,21 |
| Phân tầng nhẹ | 400 | 59,69% | 20,18 / 51,67 | **6,10 / 31,21** |

Test EM / F1 theo số cửa sổ của đoạn văn.

| Cấu hình | Token calibration | 1 cửa sổ (420 câu) | 2 cửa sổ (134 câu) | ≥3 cửa sổ (446 câu) |
|---|---:|---:|---:|---:|
| Dense | — | 29,52 / 65,81 | 24,63 / 64,76 | 34,53 / 67,19 |
| Ngẫu nhiên | 200 | 3,10 / 29,78 | 0,75 / 25,31 | 2,69 / 27,51 |
| Phân tầng nhẹ | 200 | 15,71 / 45,86 | 12,69 / 45,18 | **17,04 / 50,21** |
| Ngẫu nhiên | 400 | 1,90 / 27,74 | 2,24 / 24,73 | 1,57 / 20,74 |
| Phân tầng nhẹ | 400 | 7,38 / 34,17 | 5,97 / 32,59 | 4,93 / 28,02 |

[Kết quả ViBidLQA theo nhóm](experiments/limitations/phobert_vibidlqa_sampling/RESULTS.md)

#### PhoBERT-base trên UIT-VSFC

Mỗi câu đóng góp một token đích. Các bảng theo số câu dùng seed 2024 cho cả calibration và fine-tune.

Đối chứng dense giữ 100% FLOPs, đạt macro-F1 dev 85,25%, accuracy test 94,22% và macro-F1 test 83,48%.

##### 100 câu

Cột cuối là macro-F1 test ở mức 100 trừ mức 200, tính theo điểm phần trăm. Tám cấu hình đều có đối chứng ở mức 200.

| Lấy mẫu calibration | Số câu trung tính | FLOPs giữ lại | Test accuracy (%) | Test macro-F1 (%) | Test F1 trung tính (%) | Δ so với 200 |
|---|---:|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 3 | 59,64% | 92,70 | 78,52 | 46,27 | −1,82 |
| Phân tầng đều theo độ dài | 1 | 59,47% | **93,11** | **80,44** | **51,54** | +3,56 |
| Phân tầng nhẹ theo độ dài | 1 | 59,72% | 92,96 | 79,79 | 49,81 | −0,28 |
| Phân tầng đều theo chủ đề | 13 | 59,73% | 92,83 | 79,67 | 49,62 | +0,35 |
| Phân tầng nhẹ theo chủ đề | 8 | 59,60% | 92,70 | 79,65 | 49,81 | +1,78 |
| Phân tầng đều theo nhãn | 33 | 59,71% | 92,39 | 78,92 | 48,12 | −1,17 |
| Phân tầng nhẹ theo nhãn | 11 | 59,71% | 92,77 | 79,21 | 48,28 | +1,11 |
| Quota 16 câu trung tính | 16 | 59,72% | 92,67 | 79,56 | 49,62 | −0,85 |

[Kết quả UIT-VSFC ở 100 token](README.md#ngân-sách-100-token)

##### 200 câu

| Lấy mẫu calibration | Số câu | FLOPs giữ lại | Dev macro-F1 (%) | Test accuracy (%) | Test macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 200 | 59,72% | 81,67 | 92,74 | 80,34 |
| Phân tầng đều theo độ dài | 200 | 59,66% | 82,35 | 92,23 | 76,88 |
| Phân tầng nhẹ theo độ dài | 200 | 59,70% | 84,41 | **92,96** | 80,08 |
| Phân tầng đều theo chủ đề | 200 | 59,72% | 81,49 | 92,74 | 79,32 |
| Phân tầng nhẹ theo chủ đề | 200 | 59,70% | 82,34 | 92,32 | 77,88 |
| Phân tầng đều theo nhãn | 200 | 59,42% | 84,42 | 92,77 | 80,09 |
| Phân tầng nhẹ theo nhãn, 23 câu trung tính | 200 | 59,71% | **84,73** | 92,29 | 78,10 |
| Phân tầng nhẹ theo nhãn, tăng lên 32 câu trung tính | 200 | 59,75% | 83,97 | 92,89 | **80,41** |

Trong phép so quota ở 200 token, lượt lặp quota 23 cho cùng điểm theo nhãn. Khi tăng lên 32 câu trung tính, **191 câu giữ nguyên token đích**.

| Lấy mẫu 200 câu | Tiêu cực / Trung tính / Tích cực | Test F1 tiêu cực (%) | Test F1 trung tính (%) | Test F1 tích cực (%) | Fine-tune (phút:giây) |
|---|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 93 / 9 / 98 | 94,19 | 52,14 | 94,69 | 7:39 |
| Phân tầng đều theo nhãn | 67 / 67 / 66 | 94,47 | 51,15 | 94,65 | 8:09 |
| Phân tầng nhẹ theo nhãn | 86 / 23 / 91 | 94,25 | **45,85** | 94,20 | 8:00 |
| Quota 23 câu trung tính, chạy lại làm đối chứng | 86 / 23 / 91 | 94,25 | **45,85** | 94,20 | 7:55 |
| Quota 32 câu trung tính | 82 / 32 / 86 | 94,59 | **51,91** | 94,72 | 7:49 |

[Kết quả UIT-VSFC và dữ liệu gốc theo biến thể](experiments/limitations/phobert_uit_vsfc/README.md#kết-quả-limit-3-với-seed-2024)

**Độ ổn định qua ba seed ở 200 câu.** Chỉ thay seed calibration, giữ seed fine-tune 2024.

| Seed calibration | Test macro-F1 ngẫu nhiên (%) | Test macro-F1 phân tầng nhẹ (%) |
|---|---:|---:|
| 2024 | **80,34** | 78,10 |
| 2025 | 79,81 | **79,88** |
| 2026 | **79,19** | 78,68 |
| Trung bình ± độ lệch chuẩn mẫu | **79,78 ± 0,58** | 78,89 ± 0,91 |

[Kết quả UIT-VSFC qua ba seed](README.md#độ-ổn-định-qua-ba-seed-calibration)

##### 400 câu

| Lấy mẫu calibration | Số câu | FLOPs giữ lại | Dev macro-F1 (%) | Test accuracy (%) | Test macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 400 | 59,72% | 82,32 | **92,45** | **79,33** |
| Phân tầng đều theo độ dài | 400 | 59,42% | 81,82 | 91,72 | 76,85 |
| Phân tầng nhẹ theo độ dài | 400 | 59,72% | 80,59 | 92,29 | 78,52 |
| Phân tầng nhẹ theo nhãn | 400 | 59,76% | **83,61** | 92,14 | 77,26 |

[Kết quả UIT-VSFC ở 400 câu](experiments/limitations/phobert_uit_vsfc/results/limit3/seed_2024/length/results.json) · [Bổ sung độ dài đều 200/400](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uit-vsfc-limit3-fill-3) · [Bổ sung nhãn nhẹ 400](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uit-vsfc-limit3-sent-light-400)

#### PhoBERT-base-v2 trên UIT-VSFC (mirror công khai)

Đối chứng bổ sung dùng `minhtt/phobert-base-v2` (rev `108d4528`), cùng thiết lập seed 2024, mục tiêu giữ 60% FLOPs và $\lambda = 5$. [Phiên song song 2×T4 v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-limit3-parallel-2gpu)

| Nhóm | Lấy mẫu calibration | FLOPs giữ lại | Dev macro-F1 (%) | Test accuracy (%) | Test macro-F1 (%) | Test F1 trung tính (%) |
|---|---|---:|---:|---:|---:|---:|
| Dense | Không cắt tỉa | 100,00% | 86,85 | 93,97 | 82,85 | 57,25 |
| Độ dài | Ngẫu nhiên, 200 câu | 59,73% | 83,37 | 92,04 | 76,84 | 42,40 |
| Độ dài | Ngẫu nhiên, 400 câu | 59,76% | 83,88 | 92,92 | 80,31 | 51,54 |
| Độ dài | Phân tầng đều, 200 câu | 59,38% | 82,78 | 91,79 | 76,95 | 43,02 |
| Độ dài | Phân tầng đều, 400 câu | 59,75% | 82,33 | 91,98 | 76,92 | 42,64 |
| Độ dài | Phân tầng nhẹ, 200 câu | 59,69% | **85,45** | 92,83 | **80,57** | **52,36** |
| Độ dài | Phân tầng nhẹ, 400 câu | 59,68% | 80,89 | 92,04 | 78,12 | 46,27 |
| Chủ đề | Phân tầng đều, 200 câu | 59,65% | 83,49 | 92,32 | 77,59 | 44,02 |
| Chủ đề | Phân tầng nhẹ, 200 câu | 59,18% | 84,62 | 92,26 | 77,78 | 44,88 |
| Nhãn | Phân tầng đều, 200 câu | 59,67% | 84,54 | 92,64 | 79,78 | 50,38 |
| Nhãn | Phân tầng nhẹ, 200 câu | 59,62% | 82,93 | 92,36 | 77,95 | 45,14 |
| Nhãn | Phân tầng nhẹ, 400 câu | 59,64% | 83,39 | **93,15** | 80,52 | 51,74 |

- **So sánh và kết luận.** **Ủng hộ độ nhạy với bộ mẫu.** Phân tầng nhẹ giảm nhẹ test PPL trên UVW và tăng test F1 **19,54 điểm** trên ViBidLQA ở 200 token. Trên UIT-VSFC (PhoBERT-base), ngẫu nhiên dẫn trung bình qua ba seed ở mức 200 so với phân tầng nhẹ theo nhãn, còn phân tầng đều theo độ dài dẫn đầu ở mức 100 nhưng giảm xuống 76,88% (200) và 76,85% (400). Trên PhoBERT-base-v2, phân tầng nhẹ theo độ dài (200 câu, **80,57%**) và phân tầng nhẹ theo nhãn (400 câu, **80,52%**) dẫn đầu về macro-F1 test.
- **Khác biệt.** Trên UIT-VSFC (PhoBERT-base), tăng quota trung tính từ 23 lên 32 giúp macro-F1 test tăng **2,31 điểm**, cao hơn ngẫu nhiên **0,07 điểm** ở cùng seed. Khi giảm từ 200 xuống 100 token, macro-F1 test tăng ở **4/8** cặp có đối chứng; ngược lại tăng từ 200 lên 400 làm giảm điểm ở cả **4/4** chiến lược đã đo trên PhoBERT-base, trong khi trên PhoBERT-base-v2 mức 400 cải thiện ở ngẫu nhiên và phân tầng nhẹ theo nhãn.
- **Giả thuyết.** Phân tầng theo số cửa sổ trên ViBidLQA có thể giúp bộ calibration bao phủ các đoạn văn dài. Trên UIT-VSFC, quota theo chủ đề hoặc nhãn thay đổi tập activation dùng để tạo mask. Tác động phụ thuộc cả nhóm được lấy thêm, những câu bị thay thế và cả checkpoint nền.

### Ablation bổ sung · Phân bổ FLOPs trên GPT-2 và UVW-2026

Ba lượt dùng cùng cấu hình fine-tune và mức giữ khoảng 60% FLOPs. PPL đo sau fine-tune.

| λ | FLOPs giữ lại | Dev PPL | Test PPL |
|---:|---:|---:|---:|
| 3 | 59,896% | **5,2712** | **5,6953** |
| 5 | 59,974% | 5,3050 | 5,7263 |
| 7 | 59,636% | 5,3085 | 5,7341 |

Ở cấu hình đã đo, **$\lambda = 3$** cho test PPL thấp nhất. Kết quả cho thấy tỷ lệ phân bổ FLOPs giữa Attention và FFN đáng được kiểm tra khi chuyển dataset. [Dữ liệu ablation](experiments/figure3/uvw/results/lambda_v2/results.json)
