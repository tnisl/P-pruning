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

| Bài báo · Table 2 | Tái thực nghiệm · Mức tăng so với Random |
|---|---|
| [![Table 2 gốc gồm điểm và chênh lệch với Random](figure/analysis/paper/table-2.png)](figure/analysis/paper/table-2.png) | [![Chênh lệch giữa hai ablation và Random trên năm tác vụ đã chạy](figure/analysis/table-2-reproduced.png)](figure/analysis/table-2-reproduced.png) |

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

### PhoBERT-base-v2 trên ViBidLQA-EQA · Table 2

| Đối chiếu · Table 2 gốc, cột SQuAD 1.1 | Mở rộng · ViBidLQA-EQA |
|---|---|
| [![Table 2 gốc, F1 của các cấu hình trên SQuAD 1.1](figure/analysis/paper/table-2.png)](figure/analysis/paper/table-2.png) | [![Test EM và F1 của PhoBERT-base-v2 trên ViBidLQA-EQA](figure/analysis/vibidlqa-table-2.png)](figure/analysis/vibidlqa-table-2.png) |

- **So sánh.** Ở mức giữ lại 60% FLOPs, test F1 tăng từ Random qua +MC đến +CS, cùng thứ tự với SQuAD 1.1 trong bài báo. Mô hình dense vẫn dẫn trên ViBidLQA-EQA.
- **Khác biệt.** +CS có F1 cao nhất trong ba cấu hình cắt tỉa, còn +MC có EM cao nhất trong nhóm này. Table 2 gốc chỉ báo F1 cho SQuAD 1.1.
- **Giả thuyết.** +CS có thể giúp mô hình dự đoán các span trùng nhiều token hơn với đáp án chuẩn. EM yêu cầu khớp hoàn toàn, nên xu hướng này cần được kiểm tra thêm trên dự đoán từng câu. [Kết quả và cấu hình ViBidLQA-EQA](experiments/RESULTS.md#4-kết-quả-thực-nghiệm-dataset-vibidlqa-eqa--table-2)

### PhoBERT-base-v2 trên VlogQA và UIT-VSFC

[![VlogQA so chất lượng theo FLOPs và UIT-VSFC so tốc độ fine-tune với dense](figure/analysis/vietnamese-extensions.png)](figure/analysis/vietnamese-extensions.png)

| Thực nghiệm | So sánh với bài báo | Khác biệt và giả thuyết |
|---|---|---|
| **VlogQA · Figure 2** | Dual-CP giữ chất lượng tốt hơn hai đối chứng khi cắt mạnh. | Ở mức cắt vừa, Mask-Tuning giữ F1 cao hơn. Một khả năng là tín hiệu từ checkpoint đã fine-tune giúp giữ quyết định chọn span khi vẫn còn đủ FLOPs. |
| **UIT-VSFC · Table 2** | +CS nhỉnh hơn Random về macro-F1 test. | +MC thấp hơn Random, còn accuracy có thứ hạng khác macro-F1. Nhãn hiếm có thể ảnh hưởng đến macro-F1, nhưng bảng gộp chưa xác định được lớp tạo ra chênh lệch. |
| **UIT-VSFC · Figure 4** | Fine-tune nhanh hơn khi giữ ít FLOPs, cùng hướng với MNLI ở mức cắt sâu. | Ở 90% và 80%, bản cắt chậm hơn dense. Khi giảm ít phép tính, chi phí cố định và biến động thời gian GPU có thể lấn át phần tiết kiệm. |

Hình chỉ gồm các phép quét theo FLOPs. Điểm ablation Table 2 nằm trong bảng nguồn. [Kết quả VlogQA, ViBidLQA-EQA và UIT-VSFC](experiments/RESULTS.md#kết-quả-thực-nghiệm-dataset-vlogqa)

## 3. Đối chiếu các limitations

[![Chi phí tạo mask, cosine theo context và macro-F1 theo ngân sách calibration](figure/analysis/limitations.png)](figure/analysis/limitations.png)

¹ Ô giữa báo trung bình của median cosine attention head theo layer, với 200 token đích mỗi cấu hình. Ô phải chọn ba cặp 100/200 token có chung cách lấy mẫu để thấy các đường đi theo hai hướng khác nhau. [Paper §6](https://aclanthology.org/2024.lrec-main.1162.pdf#page=9) · [Kết quả các limitations](README.md#thực-nghiệm-limitations)

### Limitation 1 · Chi phí khi mô hình lớn hơn

- **So sánh và kết luận.** Hai phép profile **ủng hộ** limitation trong họ PhoBERT. Base → large làm thời gian tạo mask tăng hơn ba lần trên cả ViBidLQA và UIT-VSFC với cùng GPU và ngân sách calibration.
- **Lý do.** Thời gian tăng tập trung ở cosine và ghép chiều attention head. Layer rộng hơn tạo nhiều cặp cần so sánh và layer nhiều hơn làm lặp lại phép tính. Hai kích thước hiện có chưa đủ để suy ra tốc độ tăng trên LLM lớn hơn. [Profile ViBidLQA](experiments/limitations/phobert_vibidlqa_profile/README.md) · [Profile UIT-VSFC](experiments/limitations/phobert_uit_vsfc/README.md#limit-1)

### Limitation 2 · Độ dài ngữ cảnh calibration

- **So sánh và kết luận.** **Ủng hộ một phần.** Trên UVW, mở rộng context làm cosine giảm và dev PPL trước fine-tune tăng. Trên ViBidLQA, cosine lại tăng nhẹ từ 128 lên 256 token và thêm token đích vẫn cải thiện test F1. Trên UIT-VSFC, chỉ một câu thực sự có thêm nội dung khi mở cửa sổ.
- **Lý do và giới hạn.** Độ dài cửa sổ chỉ có tác dụng khi mô hình nhận thêm nội dung thật. Context đến 1.024 token trên UVW cũng đặt ra điều kiện khác với cửa sổ 128–256 trên QA. UVW giữ cố định 200 token đích, nên phần giả thuyết về hiệu quả của việc thêm mẫu ở context dài chưa được đo ở đó. [Kết quả UVW](experiments/figure3/uvw/RESULTS.md#thực-nghiệm-mở-rộng) · [ViBidLQA](experiments/limitations/phobert_vibidlqa/RESULTS.md) · [UIT-VSFC](experiments/limitations/phobert_uit_vsfc/README.md#limit-2)

### Limitation 3 · Cách chọn dữ liệu calibration

- **So sánh và kết luận.** **Ủng hộ độ nhạy với bộ mẫu.** Phân tầng nhẹ giúp rõ trên ViBidLQA và giúp nhẹ trên UVW. Trên UIT-VSFC, ngẫu nhiên dẫn trung bình qua ba seed so với phân tầng nhẹ theo nhãn ở 200 token, còn chia đều theo độ dài dẫn đầu ở 100 token.
- **Khác biệt.** Thay chín câu trong khi giữ **191 câu cùng token đích** trên UIT-VSFC đã cải thiện macro-F1 test so với bộ quota gốc. Cấu hình mới chỉ nhỉnh hơn ngẫu nhiên ở seed đó. Giảm từ 200 xuống 100 token có thể giúp hoặc làm giảm điểm tùy cách lấy mẫu, như ô bên phải.
- **Giả thuyết.** Phân tầng theo số cửa sổ trên ViBidLQA có thể tăng độ phủ của ngữ cảnh cần cho QA. Nhãn và chủ đề trên UIT-VSFC là các biến đại diện cho độ đa dạng của mẫu, nên tăng quota chưa bảo đảm giữ thêm activation hữu ích. Các phép thử cho thấy thành phần bộ mẫu đáng kiểm soát; hiệu quả riêng của từng quota cần thêm phép lặp ghép cặp. [ViBidLQA theo nhóm](experiments/limitations/phobert_vibidlqa_sampling/RESULTS.md) · [UIT-VSFC 100 token](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-100-tokens/output?scriptVersionId=382515942) · [Ba seed](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-sentiment-3-seeds/output?scriptVersionId=382491688) · [So quota](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-neutral-quota-2024/output?scriptVersionId=382507503)

#### PhoBERT-base trên ViBidLQA · Phân tầng calibration

Ở khoảng 60% FLOPs, phân tầng nhẹ theo số cửa sổ của đoạn văn cải thiện cả test EM và F1 ở hai ngân sách 200 và 400 token đích. Mức tăng F1 lớn nhất ở 200 token và thấy rõ nhất trong nhóm cần ít nhất ba cửa sổ. Trong các cấu hình đã cắt tỉa, 200 token phân tầng nhẹ đứng đầu, với test F1 47,71 so với 66,28 của dense. Kết quả này đến từ seed 2024. Cấu hình chia đều mới được kiểm tra hạn ngạch trên CPU. [Kết quả theo số cửa sổ](experiments/limitations/phobert_vibidlqa_sampling/RESULTS.md)
