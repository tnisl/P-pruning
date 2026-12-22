# UIT-VSFC: kiểm chứng nguyên nhân

Chưa xác định nguyên nhân cuối cùng của hai hiện tượng. Không sửa số liệu cũ.

## Tốc độ

Log seed 42: baseline 416.171 s, CS 0.9 450.113 s. Train và chi phí còn lại tăng 31.850 s; dev tăng 2.337 s; checkpoint không tăng. CUDA-event median forward/backward tăng 96.600 lên 129.995 ms, P90 tăng 99.763 lên 314.653 ms. CUDA events đo khoảng thời gian giữa các event, có thể gồm khoảng GPU chờ CPU; đây chưa phải tổng thời gian kernel thuần.

Từ repo root, người dùng tự push:

```powershell
.\experiments\figure4\uit-vsfc\submit.ps1 -KaggleUsername PhamThinhZoro -Seed 42 -Part benchmark
```

Không fine-tune. Giữ cùng một batch train 16x128 nằm sẵn trên GPU. Với cả 0.9 và 0.8: chạy 4 block, đảo thứ tự sáu biến thể theo seed; mỗi biến thể warmup 10 lần rồi đo 30 forward/backward. Không optimizer, không DataLoader, không đánh giá hay ghi checkpoint trong vùng đo.

- dense và pruned: kiểm tra chênh lệch có tái diễn khi loại I/O/data loader.
- attention_only và ffn_only: chỉ cắt attention hoặc chỉ cắt FFN, khoanh vùng thành phần. Không dùng làm kết quả paper.
- pad8 và pad64: thêm chiều FFN toàn số 0 đến bội 8/64; kiểm tra logits FP32 bằng allclose trước khi đo. Đây là can thiệp kích thước phép nhân mà không đổi hàm mô hình trong eval; vẫn có sai số số học. Nếu nhanh hơn nhất quán với kernel khác, có bằng chứng cho ảnh hưởng shape/alignment. Chưa đủ để gọi riêng Tensor Core là nguyên nhân khi chưa xem kernel.
- PROBE BLOCK: median/P90, wall time và nvidia-smi trước/sau; telemetry chỉ là snapshot, không loại trừ toàn bộ biến động giữa khoảng đo.
- PROBE OPERATORS và *-trace.json: thời gian CPU/device, input shapes, CUDA kernels. Các lượt profiler tách khỏi lượt tính tốc độ. Có thể mở trace local bằng Perfetto. Không cần upload token hay checkpoint.

Mỗi log PROBE SUMMARY có block medians của từng biến thể. Dựa trên tính nhất quán giữa block và trace để kết luận; nếu còn nhiễu phải báo chưa xác định, không ép một lời giải thích.

## Chất lượng

Mọi lượt Table 2 tiếp theo lưu predictions từng mẫu, classification report từng lớp, confusion matrix, mask và nhãn cụm. Random/MC/CS giữ cùng số head/neuron theo layer trong cùng calibration. Không dùng test để chọn cấu hình.

Đối chứng số token (tùy chọn; không cần chạy khi bạn đã có phép thử tương đương):

```powershell
.\experiments\table2\uit-vsfc\submit.ps1 -KaggleUsername PhamThinhZoro -Seed 42 -SamplingTokens 1000
```

T=200 mặc định; T=1000 tạo notebook riêng. T là token không padding, không phải số câu. Đổi T có thể đổi cả số phần tử giữ lại theo layer vì dựng cây/ngưỡng lại; phải đọc mask khi diễn giải. Chênh lệch CS−Random trong mỗi T là đối chiếu được khớp số phần tử. Không diễn giải một cải thiện điểm đơn lẻ là bằng chứng quyết định về nhãn trung lập.

Số liệu calibration do bạn của người dùng cung cấp: nhạy với thành phần lấy mẫu, nhưng chưa có code/config/mask/predictions để xác minh đơn vị câu/token và điều kiện đối chứng. Random 3-seed mean 79.78 so với stratified-label 78.89 không ủng hộ khẳng định phân tầng nhãn luôn tốt hơn. Quota trung tính +2.31 điểm ở seed 2024 là manh mối cần kiểm tra điểm từng lớp và những câu bị thay, chưa chứng minh lớp trung lập gây toàn bộ khoảng cách CS−Random.

Đã kiểm tra cú pháp Python trong archive, CLI/metadata hai job; CPU kiểm tra FFN padding bảo toàn logits và backward trên RoBERTa nhỏ khởi tạo ngẫu nhiên. Chưa chạy CUDA/profiler/Kaggle, chưa xác nhận tương thích thực tế GPU.
