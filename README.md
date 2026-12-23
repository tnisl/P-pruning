# P-pruning · Tái thực nghiệm và mở rộng

Tái thực nghiệm **P-pruning (Dual-CP)** (*Pruning before Fine-tuning*, LREC-COLING 2024) và mở rộng trên dữ liệu tiếng Việt (UVW-2026, VlogQA, ViBidLQA, UIT-VSFC) cùng kiểm chứng 3 Limitations (§6).

[Bài báo](https://aclanthology.org/2024.lrec-main.1162/) · [Mã nguồn tác giả](https://github.com/applewpj/P-pruning) · [Phân tích kết quả](analysis.md) · [Bảng số liệu tổng hợp](experiments/RESULTS.md) · [Hướng dẫn chi tiết](experiments/README.md)

## 1. Cài đặt môi trường

Chạy tất cả lệnh từ **thư mục gốc repo**. Tỷ lệ FLOPs trong tham số là **phần giữ lại** (ví dụ `0.6` = giữ 60% FLOPs attention & FFN).

```bash
git clone https://github.com/tnisl/P-pruning.git && cd P-pruning
python -c "import torch; print(torch.cuda.is_available())"

# Môi trường cho các runner BERT (Table 2 GLUE, Figure 4 MNLI, Figure 5):
python -m pip install -r experiments/shared/requirements-bert.txt

# Môi trường cho các runner PhoBERT / XLM-R (Limitations & UIT-VSFC 3-seed):
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt sentencepiece protobuf scikit-learn

# Nếu gửi job lên Kaggle (cần bật GPU + Internet và cấu hình ~/.kaggle/kaggle.json):
python -m pip install kaggle
```

## 2. Chạy tái thực nghiệm bài báo gốc

### Figure 2 · BERT trên GLUE (MRPC, SST-2, QNLI)
Chạy `baseline` trước để tạo checkpoint, sau đó chạy `postprune`; `dual_cp` chạy độc lập từ BERT pretrained (ví dụ với `qnli`, thay bằng `mrpc` hoặc `sst2` cho hai tác vụ còn lại):

```bash
python experiments/figure2/qnli/baseline/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure2/qnli/baseline --accelerator NvidiaTeslaT4

# Sau khi baseline hoàn tất:
python experiments/figure2/qnli/postprune/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure2/qnli/postprune --accelerator NvidiaTeslaT4

# Chạy độc lập:
python experiments/figure2/qnli/dual_cp/prepare.py --username YOUR_KAGGLE_USERNAME --seed 2024
kaggle kernels push -p experiments/figure2/qnli/dual_cp --accelerator NvidiaTeslaT4
```

### Table 2 · BERT trên GLUE
```bash
python experiments/table2/glue/run_table2.py --mode full --tasks mrpc sst2 qnli \
  --conditions BERTBASE Random +MC +CS --output /tmp/p-pruning/table2-glue
```

### Figure 3 · GPT-2 trên WikiText-2, PTB và UVW-2026
```bash
# Đổi --dataset thành wikitext2, ptb hoặc uvw (bỏ --ratios 0.6 để chạy đủ các mức mặc định):
python experiments/figure3/gpt2_lm/prepare.py --username YOUR_KAGGLE_USERNAME \
  --dataset uvw --stage all --ratios 0.6
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-all --accelerator NvidiaTeslaT4
```

### Figure 4 · Thời gian pruning & fine-tuning trên MNLI
```bash
# Chạy thử nhanh (smoke):
python experiments/figure4/mnli/run_figure4.py --mode smoke --configs bert,ours_0.6 \
  --output_dir /tmp/p-pruning/figure4-smoke

# Chạy đầy đủ ở 60% FLOPs (20% dùng bert,ours_0.2,kcm_0.2,mask_tuning_0.2):
python experiments/figure4/mnli/run_figure4.py --mode full \
  --configs bert,ours_0.6,kcm,mask_tuning --output_dir /tmp/p-pruning/figure4-60
```

### Figure 5 · MRPC và STS-B
```bash
python experiments/figure5/run_figure5.py --mode full --tasks mrpc,stsb \
  --methods bert,random,kcm_p,ours,worst --seed 42 --output_dir /tmp/p-pruning/figure5
```

## 3. Chạy thực nghiệm mở rộng trên dữ liệu tiếng Việt

### VlogQA · Figure 2 (PhoBERT-base-v2)
Đặt `VLOGQA_DATA_DIR` trỏ đến thư mục chứa `train.json`, `dev.json`, `test.json`, rồi chạy theo [hướng dẫn VlogQA](experiments/figure2/vlogqa/README.md):
```bash
python experiments/figure2/vlogqa/run.py
```

### ViBidLQA-EQA · Table 2 và Figure 4 (PhoBERT-base-v2)
```bash
python experiments/table2/vibidlqa/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/vibidlqa/jobs/vibidlqa-eqa-table2 --accelerator NvidiaTeslaT4

python experiments/figure4/vibidlqa/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure4/vibidlqa/jobs/vibidlqa-figure4 --accelerator NvidiaTeslaT4
```

### UIT-VSFC · Table 2 và Figure 4 (PhoBERT-base-v2)
```bash
# Chạy trên Kaggle (Table 2 hoặc Figure 4):
python experiments/shared/uit_vsfc/prepare.py --experiment table2 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/uit-vsfc/jobs/phobert/uit-vsfc-table2 --accelerator NvidiaTeslaT4

python experiments/shared/uit_vsfc/prepare.py --experiment figure4 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure4/uit-vsfc/jobs/phobert/uit-vsfc-figure4 --accelerator NvidiaTeslaT4

# Chạy trực tiếp chẩn đoán Table 2 lặp 3 seed (2024–2026) trên mirror công khai:
python experiments/table2/uit-vsfc/run_3seeds.py \
  --seeds 2024 2025 2026 --output /tmp/uit-vsfc-table2-3seeds
```

## 4. Chạy kiểm chứng Limitations (§6)

### Limitation 1 · Chi phí tạo mask theo kích thước mô hình
```bash
# ViBidLQA (PhoBERT-base / PhoBERT-large):
python experiments/limitations/phobert_vibidlqa_profile/run_profile.py

# UIT-VSFC (PhoBERT-base / PhoBERT-large):
python experiments/limitations/phobert_uit_vsfc/run_vsfc.py --model base --output /tmp/vsfc-limit1
```

### Limitation 2 · Độ dài ngữ cảnh calibration
```bash
# GPT-2 trên UVW-2026 (128 / 512 / 1.024 token):
python experiments/figure3/gpt2_lm/prepare.py --username YOUR_KAGGLE_USERNAME \
  --dataset uvw --stage context_ablation --ratios 0.6

# XLM-RoBERTa-large trên ViBidLQA (128 / 256 / 512 token):
# Chỉ đo calibration (chạy được trên GPU 4 GB VRAM):
python experiments/limitations/xlmr_vibidlqa/run.py --mode calibrate --budget 200 --output /tmp/xlmr-cal
# Calibration + fine-tune 512 token (cần GPU >= 16 GB VRAM):
python experiments/limitations/xlmr_vibidlqa/run.py --mode finetune --budget 200 --output /tmp/xlmr-ft

# PhoBERT-large trên ViBidLQA (128 / 256 token):
python experiments/limitations/phobert_vibidlqa/run.py
```

### Limitation 3 · Chiến lược lấy mẫu calibration
```bash
# GPT-2 trên UVW-2026 (random / stratified / light):
python experiments/figure3/gpt2_lm/prepare.py --username YOUR_KAGGLE_USERNAME \
  --dataset uvw --stage calibration_ablation --ratios 0.6

# PhoBERT-base trên ViBidLQA:
python experiments/limitations/phobert_vibidlqa_sampling/run_sampling.py

# PhoBERT trên UIT-VSFC (--model: base | base-v2 | large; --strategy: random | balanced | light):
python experiments/limitations/phobert_uit_vsfc/run_vsfc.py \
  --model base-v2 --sentiment-sampling --strategy light --calibration-seed 2024 \
  --output /tmp/vsfc-limit3
```

## 5. Cấu trúc thư mục

- `experiments/figure2/`, `figure3/`, `figure4/`, `figure5/`, `table2/`: script, notebook và kết quả theo phép đo.
- `experiments/limitations/`: script và kết quả kiểm chứng Limitations 1–3.
- `experiments/shared/pruning/{classic,extended}/`: lõi P-pruning dùng chung.
- [`analysis.md`](analysis.md) & [`experiments/RESULTS.md`](experiments/RESULTS.md): báo cáo phân tích và toàn bộ bảng kết quả.

## Trích dẫn

```bibtex
@inproceedings{wang2024pruning,
  title={Pruning before Fine-tuning: A Retraining-free Compression Framework for Pre-trained Language Models},
  author={Wang, Pingjie and Liu, Hongcheng and Wang, Yanfeng and Wang, Yu},
  booktitle={Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)},
  pages={13279--13289},
  year={2024}
}
```
