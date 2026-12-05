# Limitation 2 trên PhoBERT-large và ViBidLQA

Bốn cấu hình Dual-CP kết hợp độ dài đầu vào 128/256 token với 200/400 token calibration. Độ dài bao gồm câu hỏi, đoạn văn và bốn token đặc biệt. Mỗi cặp cửa sổ có cùng câu hỏi và cùng token đích. Ngữ cảnh được mở rộng về hai phía quanh token đích và các token chung giữ nguyên position ID. Mẫu 200 là 200 vị trí đầu tiên của mẫu 400. Calibration chỉ dùng dữ liệu train.

Các cấu hình giữ mục tiêu 60% FLOPs attention + FFN tại độ dài tham chiếu 256, với λ = 5. Fine-tuning dùng QA head dự đoán span, seed 2024, ba epoch, learning rate 2e-5 và effective batch size 32. Dev tách từ khoảng 10% nhóm context của train. Các mẫu có context giống nhau được giữ chung trong một split train/dev. Test giữ nguyên split công bố.

Runner dùng revision cố định của bản preview công khai ViBidLQA và PhoBERT-large. PyVi tách từ trước khi dùng tokenizer của PhoBERT. Runner dùng cùng cửa sổ 256 cho mọi cấu hình khi fine-tune và đánh giá. Với mỗi câu hỏi train, runner lấy cửa sổ đầu tiên chứa đáp án đầy đủ. Khi đánh giá, runner chấm trên toàn split, chọn span có tổng start/end logits cao nhất qua các cửa sổ và báo exact match và F1 theo từ, sau khi đổi chữ thường và chuẩn hóa dấu câu. Manifest ghi số mẫu khớp đáp án, số mẫu có ít nhất một cửa sổ chứa đáp án đầy đủ và số context trùng giữa train/test. [ViBidLQA công khai](https://huggingface.co/datasets/preview/ViBidLQA) · [PhoBERT-large](https://huggingface.co/vinai/phobert-large)

Runner dùng `PhobertTokenizer` với `vocab.txt` và `bpe.codes` của checkpoint. Runner ánh xạ span đáp án qua các mảnh BPE và kiểm tra giới hạn ID của bảng embedding trước khi chạy GPU.

Từ thư mục gốc repo, dùng môi trường GPU với PyTorch 2.6 trở lên và Python có binary wheel cho các gói sau.

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt
python experiments/limitations/phobert_vibidlqa/run.py
```

Thêm `--audit-only --output /tmp/phobert-vibidlqa-audit` để kiểm tra dữ liệu và mẫu calibration trên CPU. Output mặc định nằm ở `/kaggle/working/phobert_vibidlqa/`, gồm manifest, vị trí lấy mẫu, mask và `results.json` ghi FLOPs thực tế, cosine similarity, Jaccard và EM/F1.
