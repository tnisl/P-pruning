# Limitations trên PhoBERT và UIT-VSFC

Ba thực nghiệm dùng các split train, validation và test chính thức, với nhãn cảm xúc negative, neutral và positive. Fine-tune dùng learning rate `2e-5`, batch hiệu dụng 32, 3 epoch và đầu vào 256 token. Chọn checkpoint theo macro-F1 trên validation, sau đó báo accuracy và macro-F1 trên test. Dual-CP dùng seed 2024, mục tiêu giữ 60% FLOPs và λ = 5. [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

| Thực nghiệm | Cấu hình |
|---|---|
| Limit 1 | PhoBERT-base và PhoBERT-large, 256 token đầu vào, cùng 200 token đích, 3 lượt đo sau làm nóng trên cùng GPU. |
| Limit 2 | PhoBERT-large, 128/256 token đầu vào × 200/400 token đích. Cùng vị trí calibration, ưu tiên các câu vượt 128 token rồi lấy mẫu ngẫu nhiên từ các câu còn lại. Padding được che bằng attention mask. Kiểm tra tập train với tokenizer PhoBERT cho thấy chỉ một câu vượt cửa sổ 128 token. |
| Limit 3 | PhoBERT-base, ngẫu nhiên và phân tầng nhẹ ở 200/400 token đích, cùng đối chứng dense 100% FLOPs. Ba nhóm ngắn, vừa và dài dựa trên hai phân vị độ dài BPE trong pool train. Phân tầng nhẹ pha 75% tỷ lệ thực và 25% chia đều. |

Từ thư mục gốc repo, dùng môi trường Linux có PyTorch hỗ trợ CUDA.

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt
python experiments/limitations/phobert_uit_vsfc/run_vsfc.py --output /tmp/phobert-uit-vsfc
```

Notebook chạy profiling tuần tự trên GPU đầu tiên để đo thời gian riêng từng mô hình, rồi chạy hai nhánh fine-tune song song nếu có hai GPU hoặc lần lượt nếu có một GPU. Mỗi mô hình có thư mục kết quả riêng với manifest, vị trí calibration và các chỉ số theo lượt.

Runner kiểm tra SHA-256 của trọng số tải về theo các revision VinAI dùng trong thực nghiệm ViBidLQA. Hai bản sao công khai có cùng trọng số và cấu hình với các checkpoint đó. Hai bản PhoBERT cũng dùng chung vocabulary và mã BPE. [Nguồn tải base](https://huggingface.co/QuangDuy/phobert_up/tree/8144f02e6bc7335c804a26da5e42ce01405e67f5) · [Nguồn tải large và tokenizer](https://huggingface.co/Henryy2510/phobert-large/tree/2231a676c35733e90a1c5dc29d08475c2a66c63b)
