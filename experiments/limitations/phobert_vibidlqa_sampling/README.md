# Limitation 3 trên PhoBERT-base và ViBidLQA

Thực nghiệm so sánh cách chọn dữ liệu calibration cho Dual-CP ở 200 và 400 token. Runner dùng checkpoint `vinai/phobert-base` và bản preview ViBidLQA cùng revision dữ liệu với thực nghiệm limitation 2.

Một context khác biệt chỉ đóng góp một token. Với context có nhiều câu hỏi, chọn một câu hỏi bằng seed 2024. Sau khi tách từ và tokenize, xếp cặp câu hỏi–context theo số cửa sổ cần để phủ hết context. Các nhóm lần lượt cần một, hai hoặc ít nhất ba cửa sổ. Mỗi cửa sổ có tối đa 256 token tính cả câu hỏi và bốn token đặc biệt, với hai điểm bắt đầu liên tiếp cách nhau 96 token. Token đích được lấy đều trong context đã chọn và nằm trong cửa sổ calibration dành cho cặp đó. Các chiến lược dùng cùng token đích khi chọn trùng context.

- `random` chọn đều trên các context trong pool train.
- `balanced` đặt hạn ngạch lý tưởng bằng nhau cho ba nhóm.
- `light` lấy 75% tỷ lệ context trong pool và 25% tỷ lệ chia đều.

Mẫu 200 là tiền tố của mẫu 400. Khi một nhóm hết context, phần hạn ngạch còn thiếu được chuyển sang nhóm còn context dựa trên độ thiếu hụt so với hạn ngạch mục tiêu. Vì vậy hai nhánh phân tầng có thể đạt cùng hạn ngạch thực tế ở mức 400. Manifest ghi cả mục tiêu và số mẫu thực tế.

Pool train có 777/49/22 context theo thứ tự một/hai/ít nhất ba cửa sổ. Với seed 2024, số token theo nhóm là:

| Chiến lược | 200 token | 400 token |
|---|---:|---:|
| Ngẫu nhiên | 178/17/5 | 369/24/7 |
| Chia đều trong giới hạn pool | 129/49/22 | 329/49/22 |
| Phân tầng nhẹ | 154/25/21 | 329/49/22 |

Mọi nhánh dùng λ = 5, mục tiêu giữ 60% FLOPs với độ dài tham chiếu 256, cùng split, lịch fine-tune và cách đánh giá. Báo cáo lưu dev EM/F1, test EM/F1 tổng thể và theo nhóm độ dài của từng cặp trên test. File `runtime.json` ghi peak VRAM do PyTorch reserve và peak RSS của tiến trình. Peak RSS này đo riêng từng job.

## Chạy

Cài các phụ thuộc trong `experiments/limitations/phobert_vibidlqa/requirements.txt` vào môi trường Linux với PyTorch 2.6 trở lên. Từ thư mục gốc repo:

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/limitations/phobert_vibidlqa_sampling/run_sampling.py \
  --strategy balanced --output /tmp/vibidlqa-balanced
python experiments/limitations/phobert_vibidlqa_sampling/parallel.py
```

Thêm `--audit-only` vào lệnh chạy một chiến lược để kiểm tra pool và số mẫu trên CPU. Launcher song song yêu cầu hai GPU nhìn thấy được, gán `random` và `light` vào hai tiến trình khác nhau và ghi riêng vào `/kaggle/working/phobert_vibidlqa_sampling/{random,light}/`. Mỗi tiến trình fine-tune lần lượt hai ngân sách calibration.
