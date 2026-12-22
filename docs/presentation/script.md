# Kịch bản thuyết trình — Giới thiệu P-pruning

## Slide 1 — Bối cảnh và bài toán · 40 giây

Các mô hình ngôn ngữ pretrained đạt kết quả tốt trên nhiều tác vụ, nhưng thường có nhiều tham số, khiến cho việc triển khai tốn bộ nhớ và chi phí tính toán.

Có nhiều hướng nén mô hình. Paper này tập trung vào **structured pruning**, tức loại bỏ cả những thành phần có cấu trúc như attention head, neuron hoặc layer để làm mô hình gọn hơn và thuận lợi cho tăng tốc phần cứng.

Và bài toán đặt ra là vừa giữ chất lượng sau khi cắt tỉa, vừa giảm thời gian fine-tune.

## Slide 2 — Related work · 60 giây

Các nghiên cứu trước có thể chia theo ba hướng trên hình.

Hướng thứ nhất là **retraining-based pruning**. Sau khi cắt, mô hình được huấn luyện thêm để phục hồi chất lượng, nên phát sinh chi phí.

Hướng thứ hai là **retraining-free pruning**, tiêu biểu là Mask-Tuning và KCM. Hai phương pháp này bỏ được bước huấn luyện phục hồi, nhưng vẫn cần một mô hình đã fine-tune đầy đủ trước khi cắt. Như vậy, ta vẫn phải mất thời gian huấn luyện cả những thành phần mà cuối cùng bị loại bỏ.

Hướng thứ ba, Sajjad và cộng sự đã thử **cắt layer trước fine-tune** và cho thấy chất lượng không giảm nhiều trong một số trường hợp. Tuy nhiên, cắt nguyên layer còn khá thô, và chưa có hướng dẫn rõ nên cắt bao nhiêu layer để đáp ứng ngân sách tính toán mà vẫn giữ chất lượng.

Từ đó, paper đề xuất cắt trước fine-tune nhưng **chi tiết hơn ở mức head và neuron**, đồng thời lựa chọn theo từng tác vụ.

## Slide 3 — Ba đóng góp · 80 giây

Để giải quyết khoảng trống đó, paper đưa ra ba đóng góp chính.

**Thứ nhất là framework P-pruning.** Ý tưởng là đổi thứ tự: thay vì fine-tune mô hình đầy đủ rồi mới pruning, ta pruning mô hình pretrained trước, sau đó chỉ fine-tune mô hình đã cắt gọn. Mục tiêu là tiết kiệm thời gian fine-tune. Framework này cũng có thể kết hợp với các phương pháp nén không giám sát khác.

**Thứ hai là thuật toán Dual-CP.** Đây là thuật toán giúp thực hiện framework trên. Thuật toán gồm hai bước: gom cụm các head và neuron có đầu ra tương tự, rồi chọn thành phần quan trọng nhất làm đại diện cho mỗi cụm và cắt phần còn lại.

**Thứ ba là kết quả thực nghiệm.** So với các phương pháp pruning không cần retraining truyền thống, tác giả báo cáo ít suy giảm chất lượng hơn và giảm thời gian fine-tune trên GLUE, SQuAD. Trên WikiText-2, WikiText-103 và PTB, phương pháp cũng giữ chất lượng language modeling ổn định hơn.

Tiếp theo, nhóm sẽ trình bày cụ thể P-pruning và Dual-CP hoạt động như thế nào.
