# UIT-VSFC Table 2: vì sao +CS chưa vượt Random?

## Kết quả quan sát được

Nguồn: [result.md](../../../result.md), seed 2024, 42 và 123. Các cấu hình pruning giữ 0.6 FLOPs; chỉ xét tập test. Số trung bình dưới đây tính từ các số đã làm tròn trong bảng kết quả.

| Cấu hình | Accuracy trung bình (%) | Macro-F1 trung bình (%) |
|---|---:|---:|
| Random | 93.40 | 81.45 |
| +MC | 91.60 | 76.61 |
| +CS | 92.73 | 79.85 |

| Đối chiếu | Δ Accuracy (điểm phần trăm) | Δ Macro-F1 (điểm phần trăm) |
|---|---:|---:|
| +MC − Random | −1.80 | −4.84 |
| +CS − +MC | +1.13 | +3.24 |
| +CS − Random | −0.67 | −1.60 |

+MC thấp hơn Random ở cả hai chỉ số trong cả ba seed. +CS cao hơn +MC ở cả hai chỉ số trong cả ba seed. +CS thấp hơn Random về Accuracy ở cả ba seed, còn Macro-F1 chỉ nhỉnh hơn ở seed 2024.

## Đối chiếu triển khai

Runner: [run.py](../../../shared/uit_vsfc/run.py). Thuật toán được đóng gói từ `experiments/shared/pruning/extended/src`, không phải `src` ở thư mục gốc repo.

- Cả Random, +MC, +CS đều bắt đầu từ checkpoint pretrained, được pruning trước rồi fine-tune. Không dùng baseline đã fine-tune làm khởi tạo cho riêng một điều kiện.
- Trong cùng seed, cả ba dùng chung activation và cây phân cụm. Random giữ đúng số head/neuron mỗi layer mà cấu hình +CS giữ, nhưng chọn chỉ số ngẫu nhiên trong toàn layer.
- +MC giữ một phần tử ngẫu nhiên trong mỗi cụm. +CS giữ phần tử có mean absolute activation lớn nhất trong mỗi cụm. Như vậy khác biệt so với Random nằm ở cách chọn vị trí thành phần được giữ, không phải chủ đích cấp thêm FLOPs cho Random.
- Calibration lấy mẫu từ train, không dùng nhãn; collector loại vị trí padding và chạy eval mode.
- LR 2e-5, 4 epoch, batch 16, chiều dài 128, fp16; chọn checkpoint bằng Macro-F1 trên dev cho mọi cấu hình. Test không được dùng để chọn checkpoint. Việc chọn theo Macro-F1 khác lựa chọn Accuracy cho các tác vụ GLUE trong repo gốc, nhưng được áp dụng chung cho tất cả điều kiện UIT-VSFC.

### Paper và repo gốc có khác biệt về clustering

PDF, Mục 3.3 (trang in 13283), mô tả **average linkage**, ngưỡng tăng bước 0.001; bản đang chạy dùng average linkage trên vector khoảng cách condensed, phù hợp mô tả này.

Repo tác giả trên GitHub lại gọi `linkage(dist, method='complete', metric='chebyshev')` trực tiếp trên ma trận hai chiều. Đây không phải cùng cách tạo cây với bản hiện tại. Không thể gọi average linkage là lỗi chỉ vì nó khác repo; cũng không được coi hai cách tạo cây là tương đương.

Nguồn đối chiếu: [paper](https://aclanthology.org/2024.lrec-main.1162/), [cluster.py chính thức](https://github.com/applewpj/P-pruning/blob/main/src/mask/cluster.py), [mask.py chính thức](https://github.com/applewpj/P-pruning/blob/main/mask.py).

### Kiểm tra CPU đã thực hiện

Không train hoặc push Kaggle. Kiểm tra có mục tiêu trên dữ liệu tổng hợp:

1. Chọn đại diện đúng phần tử có mean absolute activation lớn nhất trong từng cụm, kiểm tra cả head và neuron (16 cụm).
2. Random, +MC, +CS có cùng số phần tử giữ lại mỗi layer trong kiểm tra chọn mask cho ba seed.
3. Collector tiết kiệm bộ nhớ và bước hoán vị phía caller tương đương với lấy mẫu đều từ toàn bộ token không padding, với cả ba seed.

Các kiểm tra này xác nhận các cơ chế cụ thể; không thay thế kiểm tra toàn bộ checkpoint, mask và đường cong huấn luyện thực tế của Kaggle.

## Giải thích được số liệu hỗ trợ

Trong thiết lập này, chiến lược gom cụm rồi giữ một đại diện mỗi cụm (+MC) chưa tạo ra mask tốt hơn chọn ngẫu nhiên với cùng số thành phần. Bước chọn đại diện theo độ lớn activation (+CS) có ích khi so với chọn đại diện ngẫu nhiên trong cùng các cụm, nhưng phần cải thiện chưa bù được khoảng cách giữa +MC và Random.

Điều này khoanh vùng vấn đề ở chiến lược chọn thành phần theo cụm và mức phù hợp của nó với tác vụ/mô hình mới. Chưa đủ bằng chứng để khẳng định chính xác cụm nào, head nào hay lớp nhãn nào gây ra khoảng cách.

Một cơ chế có thể giải thích là độ tương tự activation đo tương quan giữa các thành phần, còn mean absolute activation đo độ lớn; cả hai đều không trực tiếp đo đóng góp cho nhãn sentiment hoặc khả năng phục hồi sau fine-tune. Ràng buộc một đại diện mỗi cụm vì vậy có thể không phù hợp bằng một mask ngẫu nhiên cụ thể, dù số FLOPs tương đương. Đây là giả thuyết về cơ chế, chưa phải kết quả kiểm chứng riêng trên các mask UIT-VSFC.

## Muốn xác nhận nguyên nhân sâu hơn

- Ghi mask, nhãn cụm, phân bố kích thước cụm, độ tương tự nội cụm và độ lớn đại diện; thêm điểm từng lớp và confusion matrix.
- Trong cùng seed, so sánh cố định checkpoint khởi tạo, tập calibration, số head/neuron mỗi layer và quy trình fine-tune; chỉ thay cách tạo/chọn đại diện cụm.
- Nếu kiểm tra độ nhạy với average/complete linkage, phải ghi đây là hai thiết lập khác nhau; dùng dev để đánh giá lựa chọn, báo cáo các kết quả, không chọn biến thể theo điểm test thuận lợi.
- Tăng lượng token calibration hoặc đổi chiến lược lấy mẫu là ablation khác. Thay đổi từng yếu tố sẽ cho biết cách chọn cụm có nhạy với 200 token calibration hay không.

Hiện chưa chạy các phép kiểm soát bổ sung này và chưa sửa thuật toán hay kết quả gốc.

## Câu trình bày ngắn

“Trên UIT-VSFC, cấu hình gom cụm và chọn đại diện ngẫu nhiên thấp hơn Random. Thêm bước chọn đại diện của Dual-CP cải thiện trung bình 1.13 điểm Accuracy và 3.24 điểm Macro-F1, nhưng chưa vượt Random. Vì vậy, lợi ích của centroid selection có xuất hiện, còn chiến lược giữ một đại diện mỗi cụm chưa cho lợi thế trên thiết lập này. Nguyên nhân cụ thể cần kiểm chứng qua các mask và activation; chưa thể chỉ quy cho dao động seed.”
