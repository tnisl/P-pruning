## Slide 1 — Bối cảnh: làm gọn mô hình pretrained (0:40)

- PLM có nhiều tham số, tốn bộ nhớ và chi phí tính toán khi triển khai.
- **Structured pruning:** Loại bỏ các thành phần có cấu trúc như attention head, neuron hoặc layer; thuận lợi cho tăng tốc trên phần cứng.
- **Bài toán:** Giữ chất lượng mô hình sau khi cắt, đồng thời giảm chi phí fine-tune.

![Structured pruning loại bỏ thành phần để làm gọn mô hình](assets/intro-structured-pruning.png)

**Lời nói:** Các mô hình ngôn ngữ pretrained đạt kết quả tốt nhưng có nhiều tham số, khiến việc triển khai tốn bộ nhớ và tính toán. Có nhiều hướng nén mô hình như lượng tử hóa, xấp xỉ hạng thấp và chưng cất tri thức. Paper này tập trung vào structured pruning, tức loại bỏ cả head, neuron hoặc layer để thuận lợi cho tăng tốc phần cứng. Vấn đề đặt ra là làm gọn mô hình mà vẫn giữ chất lượng, đồng thời giảm chi phí fine-tune.

*Nguồn: Introduction; Mục 2.1–2.2 của paper.*

## Slide 2 — Related work: hạn chế của các hướng trước (1:00)

- **Retraining-based pruning:** Huấn luyện lại sau khi cắt để khôi phục chất lượng → thêm chi phí.
- **Retraining-free pruning — Mask-Tuning, KCM:** Không cần retraining, nhưng vẫn phải fine-tune mô hình đầy đủ trước khi cắt → chưa tiết kiệm thời gian fine-tune.
- **Pruning before fine-tuning — Sajjad et al. (2023):** Mới ở mức layer, thiếu hướng dẫn chọn số layer cần cắt để giữ chất lượng.
- **Khoảng trống:** Chọn head và neuron dư thừa theo tác vụ để cắt **trước khi fine-tune**.

![Ba hướng structured pruning, hạn chế và hướng giải quyết của P-pruning](assets/intro-related-work.png)

**Lời nói:** Các phương pháp structured pruning trước đây có hai hướng chính. Hướng cần retraining phải huấn luyện lại sau khi cắt để phục hồi chất lượng. Hướng không cần retraining, như Mask-Tuning và KCM, giảm được bước này nhưng vẫn yêu cầu một mô hình đã fine-tune đầy đủ. Như vậy ta đã huấn luyện cả những thành phần cuối cùng sẽ bị loại bỏ. Mask-Tuning cần nhãn để pruning, còn KCM không cần nhãn. Nghiên cứu của Sajjad và cộng sự đã thử cắt layer trước fine-tune, nhưng mới ở mức layer và chưa hướng dẫn rõ cần cắt bao nhiêu. Paper hướng tới chọn chi tiết hơn ở mức head và neuron theo từng tác vụ.

*Nguồn: Introduction; Mục 2.2–2.3. Retraining ở đây là huấn luyện phục hồi sau pruning; P-pruning vẫn có bước fine-tune sau khi cắt.*

## Slide 3 — Ba đóng góp chính (1:20)

1. **Framework — P-pruning:** Cắt thành phần dư thừa theo tác vụ **trước fine-tune** để tiết kiệm thời gian; kết hợp được với các phương pháp nén không giám sát khác.
2. **Algorithm — Dual-CP:** Thuật toán hiệu quả, không cần retraining, xác định mạng con quan trọng theo tác vụ bằng **gom cụm và chọn đại diện**.
3. **Performance:** So với pruning không cần retraining truyền thống: **GLUE, SQuAD** ít suy giảm chất lượng và giảm thời gian fine-tune; **WikiText-2, WikiText-103, PTB** có chất lượng language modeling ổn định hơn.

**Lời nói:** Paper có ba đóng góp chính. Thứ nhất là P-pruning, một framework cắt các thành phần dư thừa theo tác vụ trước khi fine-tune, nhằm tiết kiệm thời gian của bước fine-tune. Framework này còn có thể kết hợp với các phương pháp nén không giám sát khác. Thứ hai là Dual-CP, thuật toán giúp xác định mạng con quan trọng trong mô hình pretrained cho một tác vụ cụ thể. Hai bước chính là gom cụm và chọn thành phần đại diện; chi tiết sẽ được trình bày ở phần phương pháp. Thứ ba là kết quả thực nghiệm: so với các phương pháp pruning không cần retraining truyền thống, phương pháp ít làm giảm chất lượng hơn và giảm thời gian fine-tune trên GLUE, SQuAD, đồng thời cho chất lượng language modeling ổn định hơn trên WikiText-2, WikiText-103 và PTB.

*Nguồn: Ba đóng góp ở cuối Introduction. Slide này chỉ khái quát đóng góp, không dùng hình quy trình thuật toán.*

---

## Slide 4 — Tái lập Figure 2 trên MRPC, SST-2 và QNLI (0:45)

![Figure 2 — Paper và tái lập trên MRPC, SST-2, QNLI](assets/figure2-paper-vs-reproduction.png)

**Lời nói:** Nhóm em tái lập Figure 2 trên MRPC, SST-2 và QNLI. MRPC dùng Accuracy test, còn SST-2 và QNLI dùng Accuracy dev vì bảng kết quả không có điểm test. Ở 0.2 FLOPs, Dual-CP giữ Accuracy cao nhất trong ba cách pruning trên cả ba bộ.

## Slide 5 — Figure 2 mở rộng sang VlogQA (0:35)

![VlogQA — EM test theo FLOPs](assets/vlogqa.png)

**Lời nói:** Với VlogQA, nhóm em dùng PhoBERT-base-v2 và xem EM trên test. Ở 0.6 FLOPs, Mask Tuning đạt **47.36 EM**, còn Dual-CP đạt **43.03**. Khi xuống 0.2, Dual-CP giữ được **30.98 EM**, còn Mask Tuning đạt **7.16**. Như vậy phương pháp giữ chất lượng tốt hơn khi cắt mạnh trong thiết lập này.

*Ghi chú thiết lập: các điểm KCM ở 0.3 và 0.2 của VlogQA và QNLI dùng biến thể có cắt thêm attention head.*

## Slide 6 — Table 2: ablation trên UIT-VSFC (0:40)

PhoBERT-base-v2; các cấu hình pruning giữ 0.6 FLOPs. Đánh giá trên tập test.

| Cấu hình | Accuracy (%) | Δ Accuracy | Macro-F1 (%) | Δ Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline (không cắt) | 94.09 | — | 83.96 | — |
| Random | 93.52 | 0.00 | 81.26 | 0.00 |
| +MC | 91.69 | −1.83 | 76.61 | −4.65 |
| +CS (Dual-CP) | 93.30 | −0.22 | 81.51 | +0.25 |

*Δ: chênh lệch so với Random, theo điểm phần trăm, tính từ số làm tròn trong result.md. +MC: gom cụm, chọn đại diện ngẫu nhiên. +CS: thêm bước chọn đại diện của Dual-CP.*

**Nhận xét trên slide:** So với Random, +CS thấp hơn 0.22 điểm Accuracy nhưng cao hơn 0.25 điểm Macro-F1.

**Lời nói:** Nhóm áp dụng ablation sang UIT-VSFC ở mức giữ 60% FLOPs. +MC thấp hơn Random trên cả Accuracy và Macro-F1. Thêm bước chọn đại diện, +CS cải thiện cả hai chỉ số so với +MC. So với Random, +CS thấp hơn 0.22 điểm Accuracy nhưng cao hơn 0.25 điểm Macro-F1. Đây là kết quả của một seed, chưa đủ kết luận phương pháp nào tốt hơn ổn định.

## Slide 7 — Figure 4 trên UIT-VSFC với Tesla T4 (0:55)

![Figure 4 gốc — MNLI](assets/paper-figure4.png)
![UIT-VSFC — pruning ở 0.6 và 0.2 FLOPs, cùng speedup fine-tune](assets/uit-vsfc-figure4.png)

**Lời nói:** Hình trái đo riêng thời gian pruning ở 0.6 và 0.2 FLOPs và đối chiếu với Accuracy test. Ở 0.2, Dual-CP mất **131.72 giây** để cắt nhưng vẫn giữ **91.98% Accuracy**. Hình phải đo speedup fine-tune so với baseline. Ở 0.9, baseline mất **389.87 giây**, còn Dual-CP mất **411.74 giây**, nên speedup chỉ **0.947 lần**. Khi cắt mạnh hơn, tốc độ cải thiện rõ: **1.185 lần ở 0.6** và **1.996 lần ở 0.2**. Các hệ số này chỉ tính thời gian fine-tune.

*Ghi chú thiết lập: điểm KCM ở 0.2 dùng biến thể cắt thêm attention head.*

Nguồn: [Paper gốc, Figure 2–4 và Table 2](https://aclanthology.org/2024.lrec-main.1162/) · [Số liệu thực nghiệm](../../experiments/result.md).
