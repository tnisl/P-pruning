# VlogQA — phobert

Checkpoint `vinai/phobert-base-v2`. Đặt ba file SQuAD `train.json`, `dev.json` và `test.json` trong cùng một thư mục rồi trỏ `VLOGQA_DATA_DIR` đến thư mục đó.

- Batch thật **16**, gradient accumulation **1**, FP16, mặc định 4 epoch, seed 2024, LR 5e-5.
- Cửa sổ 256 token, chồng 64 token. Câu hỏi giới hạn 64 subword token để dành chỗ cho context, số câu hỏi bị cắt được ghi trong label audit.
- Mỗi câu hỏi được đọc qua toàn bộ cửa sổ context. Cửa sổ âm gán CLS. Dev/test được giải mã thành span nguyên văn trong transcript gốc.
- Baseline FLOPs 1.0. Dual-CP 0.9 đến 0.2 prune độc lập từ pretrained rồi fine-tune. Calibration chỉ lấy cửa sổ train, cùng seed và cùng kết quả clustering cho các mức trong một job. KCM và Mask-Tuning có job post-pruning riêng.
- FLOPs tính theo MAC attention+FFN của repo tại chiều dài padding 256, không gồm embeddings/head QA. Ghi target và actual ratio. Dùng lambda=5, có proportional fallback được ghi rõ khi ngân sách không khả thi.
- Chấm dev mỗi epoch, chọn checkpoint có dev F1 cao nhất rồi chấm test. In START, PROGRESS (train loss mỗi 50 bước, dev loss/EM/F1 mỗi epoch), TRAIN_SUMMARY và đúng một DONE cho mỗi mức.
- Lưu summary.json, predictions dev/test, learning_curves.csv/.png, train_history.json, trainer_state.json, model/tokenizer, best_state_dict.pt, dense_config.json và masks.pt cho nhánh prune. Khôi phục checkpoint prune bằng reload_model.load_model(run_dir).

## Kaggle từ thư mục gốc dự án

```bash
export VLOGQA_DATA_DIR=/path/to/vlogqa
VLOGQA_RUNNER=experiments/figure2/vlogqa

python "$VLOGQA_RUNNER/prepare.py" --username YOUR_KAGGLE_USERNAME \
  --name vlogqa-phobert-baseline --ratios 1.0 --epochs 4
JOB="$VLOGQA_RUNNER/jobs/vlogqa-phobert-baseline"
python "$VLOGQA_RUNNER/upload_data.py" --job "$JOB"
kaggle kernels push -p "$JOB" --accelerator NvidiaTeslaT4

python "$VLOGQA_RUNNER/prepare.py" --username YOUR_KAGGLE_USERNAME \
  --name vlogqa-phobert-dual-cp --ratios 0.9 0.8 0.7 --epochs 4
JOB="$VLOGQA_RUNNER/jobs/vlogqa-phobert-dual-cp"
python "$VLOGQA_RUNNER/upload_data.py" --job "$JOB"
kaggle kernels push -p "$JOB" --accelerator NvidiaTeslaT4
```

Dùng `--ratios 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2` để chạy đủ các mức Dual-CP. `prepare.py` đóng gói cục bộ, còn `upload_data.py` tạo hoặc dùng lại bản dữ liệu riêng tư. Dùng `--name` khác để tạo job riêng. Nếu Hugging Face yêu cầu xác thực khi tải checkpoint, tài khoản chạy cần quyền truy cập checkpoint.

Để chạy KCM và Mask-Tuning, đợi baseline hoàn tất rồi tải checkpoint dense. Trỏ `VLOGQA_CHECKPOINT_DIR` đến thư mục checkpoint có `model.safetensors`.

```bash
export VLOGQA_CHECKPOINT_DIR=/path/to/vlogqa-dense
POSTPRUNE=experiments/figure2/vlogqa/postprune
python "$POSTPRUNE/prepare.py" --username YOUR_KAGGLE_USERNAME --method both --ratios 0.9 0.6
kaggle datasets create -p "$POSTPRUNE/upload"
kaggle datasets status YOUR_KAGGLE_USERNAME/vlogqa-postprune-input

# Chỉ gửi job khi dataset đã sẵn sàng.
kaggle kernels push -p "$POSTPRUNE/job" --accelerator NvidiaTeslaT4
```

Nếu dataset `vlogqa-postprune-input` đã tồn tại, dùng `kaggle datasets version -p "$POSTPRUNE/upload" -m "Update VlogQA post-pruning input"` thay cho lệnh tạo. Gói input chứa ba split dữ liệu và checkpoint dense.

Đánh giá theo độ dài context có [script riêng](evaluate_context_groups.py). Gói Kaggle cho đánh giá này cần checkpoint dense trong thư mục `phobert-vlogqa-checkpoint` và các checkpoint `flops_0.8`, `flops_0.5`, `flops_0.2` trong thư mục `phobert-pruned-checkpoints` cùng cấp. [Script đóng gói](prepare_context_kaggle.py) · [Kết quả dense và Dual-CP](RESULTS.md) · [Bảng EM/F1 tổng hợp](../../RESULTS.md#kết-quả-thực-nghiệm-dataset-vlogqa)

## Vast hoặc Linux

```bash
python -m pip install -r experiments/figure2/vlogqa/requirements.txt
export VLOGQA_DATA_DIR=/path/to/vlogqa
python experiments/figure2/vlogqa/run.py --ratios 1.0 --epochs 4 --output /tmp/vlogqa-baseline
python experiments/figure2/vlogqa/run.py --ratios 0.9 0.8 0.7 --epochs 4 --output /tmp/vlogqa-dual-cp
```

Dùng môi trường PyTorch có CUDA. Chọn thư mục output mới nếu chạy lại cùng mức FLOPs.

## PhoBERT

Tách từ bằng PyVi 0.1.1. Dùng native slow tokenizer/BPE gốc, không xây lại vocabulary hoặc resize embeddings. Ánh xạ từng ký tự sau tách từ về transcript gốc, xác nhận token ID khớp native tokenizer và từ chối nếu tách từ thay đổi ký tự ngoài khoảng trắng/dấu nối từ. Phần Dual-CP giữ thuật toán clustering, thay adapter module sang roberta.encoder. Đây là bản chuyển triển khai sang PhoBERT, chưa phải kết quả được tác giả P-pruning báo cáo.
