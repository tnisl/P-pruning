# Đặc điểm UIT-VSFC và rủi ro đối với calibration của Dual-CP

Phân tích trực tiếp ba split Parquet công khai, tiền xử lý PyVi và tokenizer PhoBERT-base-v2 đang có trên máy. Không huấn luyện mô hình, không chạy Kaggle. [Script tái tạo](analyze_dataset.py); [số liệu và provenance](dataset_audit/audit.json), gồm revision dataset và SHA-256 từng shard.

## 1. Lớp trung lập ít và ngắn hơn

| Nhãn sentiment | Số train | Tỷ lệ train | Số test | Tỷ lệ test | Độ dài train trung bình (token PhoBERT, gồm BOS/EOS) |
|---|---:|---:|---:|---:|---:|
| Tiêu cực | 5,325 | 46.60% | 1,409 | 44.50% | 16.00 |
| Trung lập | 458 | 4.01% | 167 | 5.27% | 10.57 |
| Tích cực | 5,643 | 49.39% | 1,590 | 50.22% | 11.50 |

Trung lập có trọng số 1/3 trong Macro-F1, dù chỉ chiếm 4.01% số câu train. Lấy mẫu đều theo token còn ưu tiên câu dài: câu tiêu cực trung bình dài hơn câu trung lập, nên không đảm bảo mức đại diện ngang nhau giữa các lớp cho việc đo activation. Các nhãn được dùng để phân tích dữ liệu, không được cung cấp cho thuật toán pruning hiện tại.

Khác biệt có liên quan so với SST-2 là UIT-VSFC có thêm lớp trung lập hiếm; SST-2 chỉ phân biệt positive/negative. Không được kết luận chỉ cần có ba lớp là bất lợi, vì MNLI trong paper gốc cũng có ba lớp. Không được kết luận chỉ vì câu ngắn: SST-2 cũng chứa câu/ngữ đoạn ngắn.

## 2. 3.000 câu không đồng nghĩa 3.000 câu cùng đóng góp vào phân cụm

Runner lấy 3.000 câu rồi chọn 200 token không padding để đo tương tự và độ lớn activation. Mô phỏng lại đúng thứ tự lấy mẫu của code trên bản dữ liệu có revision cố định cho kết quả:

| Seed | Câu trung lập trong pool 3.000 | Token được chọn từ câu trung lập (trên 200) | Số câu trung lập thực sự đóng góp activation | Tổng số câu thực sự đóng góp activation | Token đặc biệt (trên 200) |
|---|---:|---:|---:|---:|---:|
| 2024 | 111 | 11 | 11 | 190 | 24 |
| 42 | 105 | 6 | 5 | 194 | 28 |
| 123 | 120 | 7 | 7 | 192 | 24 |

Đây là điểm yếu về tính đại diện có thể kiểm tra được: phần lớn câu trong pool không đóng góp trực tiếp một vị trí activation vào phép phân cụm; lớp trung lập chỉ được đại diện bởi rất ít câu trong mẫu token. Vì activation có chứa ngữ cảnh cả câu, không được hiểu rằng chỉ từ được chọn mới có thể chứa thông tin cảm xúc.

Các số trên là tái dựng bằng cùng code lấy mẫu, tokenizer local và dataset revision ghi trong audit. Chưa đối chiếu với `calibration.json` lưu của từng job cũ để khẳng định đây chính xác là mẫu token đã dùng trong các job đó. Không có sampling token IDs trong log kết quả đã cung cấp.

## 3. Câu rất gần nhau về từ vựng có thể mang nhãn trái ngược

Tìm được 16 cặp câu train có nhãn khác nhau và khác văn bản, nhưng trùng sau khi bỏ các từ phủ định `không/chưa/chẳng/chả`. Đây là tìm kiếm trên văn bản, không phải đo activation hay kiểm tra cặp head/neuron trong cùng cụm.

Ví dụ thật trong train:

- Tích cực: “giảng viên nhiệt tình .”
- Tiêu cực: “giảng viên không nhiệt tình .”

Ngoài ra, 20 BPE token phổ biến nhất chiếm 37.21% tổng token train không tính token đặc biệt. Các token phổ biến gồm dấu câu, từ chỉ giảng viên/sinh viên/học tập và các từ cảm xúc. Không phải tất cả token phổ biến đều không có thông tin; `không`, `rất`, `nhiệt_tình` cũng nằm trong nhóm này.

Ý nghĩa đối với phương pháp: tác vụ phụ thuộc vào sự khác biệt tinh tế về cực tính và phủ định trong cùng miền chủ đề giáo dục. Tương quan activation trên mẫu nhỏ có thể phản ánh thông tin chủ đề chung mà chưa phản ánh đầy đủ sự khác biệt cần cho nhãn sentiment. Tiêu chí mean absolute activation không trực tiếp đo mức đóng góp cho phân loại. Đây là cơ chế khả dĩ, chưa chứng minh các cụm thực tế đã gộp nhầm những thành phần phân biệt cực tính.

## 4. Những giải thích dữ liệu không được số liệu ủng hộ

- Không có bằng chứng cắt mất hàng loạt câu do max length 128: chỉ 1/11.426 câu train và 1/1.583 câu dev vượt 128 token; test không có câu vượt ngưỡng này.
- Không có trùng văn bản sau chuẩn hóa chữ thường/NFC/khoảng trắng giữa train và dev/test trong bản dữ liệu phân tích.
- Train chỉ có một nhóm câu trùng văn bản nhưng khác nhãn, gồm hai dòng. Không có căn cứ gọi dataset bị lỗi nhãn hàng loạt.
- Baseline vẫn đạt khoảng 94% Accuracy. Không thể dùng từ “data hỏng” để giải thích thứ hạng pruning.
- Chuyển BERT tiếng Anh sang PhoBERT tiếng Việt cũng thay đổi mô hình; kết quả hiện tại không tách riêng được ảnh hưởng dataset khỏi ảnh hưởng model/tokenizer.

## 5. Liên hệ với kết quả ablation

Trung bình ba seed, +MC thấp hơn Random 1.80 điểm Accuracy và 4.84 điểm Macro-F1. +CS cải thiện so với +MC 1.13 điểm Accuracy và 3.24 điểm Macro-F1, nhưng chưa vượt Random. Đây là kết quả phù hợp với giả thuyết: chọn một đại diện mỗi cụm từ calibration chưa đủ đại diện cho tác vụ mới tạo mask kém hơn một đối chứng Random có cùng số thành phần mỗi layer; chọn đại diện tốt hơn giúp phục hồi một phần.

Lệch nhãn và calibration ít đại diện là đặc điểm dữ liệu đo được, không tự chứng minh nguyên nhân toàn bộ mức giảm. Muốn xác nhận phải xem F1/recall riêng lớp trung lập và làm ablation calibration có kiểm soát, chẳng hạn T=200 so với T=1.000, giữ cùng ngân sách và quy trình fine-tune. Chưa thực hiện bước kiểm chứng nhân quả này.

## Cách trả lời khi báo cáo

“UIT-VSFC có lớp trung lập chỉ khoảng 4% tập train và các câu của lớp này ngắn hơn. Khi chọn ngẫu nhiên 200 token cho calibration, mô phỏng quy trình hiện tại chỉ thu activation từ 5 đến 7 câu trung lập ở hai seed mới. Trong khi đó, Macro-F1 coi mỗi lớp quan trọng như nhau. Vì vậy, calibration có nguy cơ chưa đại diện đủ cho việc chọn thành phần phục vụ lớp hiếm. Cùng với các câu rất giống từ vựng nhưng đảo nhãn bởi phủ định, đây là giả thuyết theo dữ liệu giải thích vì sao gom cụm chưa mang lợi ích như trên benchmark gốc. Chúng em đã đo được các đặc điểm này; để xác nhận nguyên nhân sẽ cần phân tích kết quả từng lớp và thay đổi calibration có kiểm soát.”

Nguồn công khai: [UIT-VSFC dataset](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), [paper giới thiệu corpus](https://ieeexplore.ieee.org/abstract/document/8573337), [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2). Limitation 3 của P-pruning đề cập rủi ro lấy mẫu calibration bỏ sót dữ liệu nhiều thông tin: [paper P-pruning](https://aclanthology.org/2024.lrec-main.1162/).
