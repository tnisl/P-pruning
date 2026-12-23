# Hướng dẫn chạy thực nghiệm P-pruning

Chạy tất cả lệnh từ **thư mục gốc repo**. Tỷ lệ FLOPs trong tham số là **phần giữ lại** (ví dụ `0.6` = giữ 60% FLOPs attention và FFN).

## 1. Chuẩn bị môi trường

- **Chạy trực tiếp trên máy có GPU (CUDA):**
  ```bash
  python -c "import torch; print(torch.cuda.is_available())"
  # Với các runner BERT (Table 2 GLUE, Figure 4 MNLI, Figure 5):
  python -m pip install -r experiments/shared/requirements-bert.txt
  # Với các runner PhoBERT / XLM-R (Limitations & UIT-VSFC 3-seed):
  python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt sentencepiece protobuf scikit-learn
  ```
- **Gửi job lên Kaggle:** Cài `python -m pip install kaggle`, cấu hình `~/.kaggle/kaggle.json`, thay `YOUR_KAGGLE_USERNAME` bằng tài khoản của bạn. `prepare.py` chỉ đóng gói cục bộ; `kaggle kernels push` gửi job và tải kết quả từ tab **Output**.

---

## 2. Tái thực nghiệm bài báo gốc

### Figure 2 · BERT trên GLUE (MRPC, SST-2, QNLI)
Chạy `baseline` trước để tạo checkpoint, sau đó chạy `postprune` (KCM & Mask-Tuning); `dual_cp` chạy độc lập từ BERT pretrained.

```bash
# Ví dụ với QNLI (tương tự cho mrpc, sst2):
python experiments/figure2/qnli/baseline/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure2/qnli/baseline --accelerator NvidiaTeslaT4

# Sau khi baseline COMPLETE:
python experiments/figure2/qnli/postprune/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure2/qnli/postprune --accelerator NvidiaTeslaT4

# Chạy độc lập:
python experiments/figure2/qnli/dual_cp/prepare.py --username YOUR_KAGGLE_USERNAME --seed 2024
kaggle kernels push -p experiments/figure2/qnli/dual_cp --accelerator NvidiaTeslaT4
```
Hướng dẫn chi tiết: [MRPC](figure2/mrpc/README.md) · [SST-2](figure2/sst2/README.md) · [QNLI](figure2/qnli/README.md) · [Kết quả tổng hợp](RESULTS.md)

### Table 2 · BERT trên GLUE
```bash
python experiments/table2/glue/run_table2.py --mode full --tasks mrpc sst2 qnli \
  --conditions BERTBASE Random +MC +CS --output /tmp/p-pruning/table2-glue
```
Tham số & notebook: [table2/glue](table2/glue/README.md) · [table2/original](table2/original/README.md)

### Figure 3 · GPT-2 trên WikiText-2, PTB và UVW-2026
```bash
# Chạy trọn một mức FLOPs trên UVW-2026 (bỏ --ratios 0.6 để chạy tất cả mức mặc định):
python experiments/figure3/gpt2_lm/prepare.py --username YOUR_KAGGLE_USERNAME \
  --dataset uvw --stage all --ratios 0.6
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-all --accelerator NvidiaTeslaT4
```
Đổi `--dataset` thành `wikitext2` hoặc `ptb` cho hai tập tiếng Anh. Chi tiết: [GPT-2 runner](figure3/gpt2_lm/README.md) · [WikiText-2](figure3/wikitext2/README.md) · [PTB](figure3/ptb/README.md) · [UVW-2026](figure3/uvw/README.md)

### Figure 4 · Thời gian pruning & fine-tuning trên MNLI
```bash
# Kiểm tra nhanh trên tập con:
python experiments/figure4/mnli/run_figure4.py --mode smoke --configs bert,ours_0.6 \
  --output_dir /tmp/p-pruning/figure4-smoke

# Chạy đầy đủ ở 60% FLOPs (đổi configs cho 20% hoặc quét 90%→20%):
python experiments/figure4/mnli/run_figure4.py --mode full \
  --configs bert,ours_0.6,kcm,mask_tuning --output_dir /tmp/p-pruning/figure4-60
```
Notebook: [figure4_mnli.ipynb](figure4/mnli/figure4_mnli.ipynb)

### Figure 5 · MRPC và STS-B
```bash
python experiments/figure5/run_figure5.py --mode full --tasks mrpc,stsb \
  --methods bert,random,kcm_p,ours,worst --seed 42 --output_dir /tmp/p-pruning/figure5
```
Notebook: [figure5_mrpc_stsb.ipynb](figure5/figure5_mrpc_stsb.ipynb)

---

## 3. Thực nghiệm mở rộng trên dữ liệu tiếng Việt

| Tác vụ | Lệnh chạy chính | Chi tiết |
|---|---|---|
| **VlogQA · Figure 2** | Đặt `VLOGQA_DATA_DIR` chứa `train/dev/test.json`, chạy `experiments/figure2/vlogqa/run.py` | [Hướng dẫn VlogQA](figure2/vlogqa/README.md) |
| **ViBidLQA-EQA · Table 2 & Figure 4** | `prepare.py` trong `table2/vibidlqa/` và `figure4/vibidlqa/` rồi `kaggle kernels push` | [Table 2](table2/vibidlqa/) · [Figure 4](figure4/vibidlqa/) |
| **UIT-VSFC · Table 2 (1 seed / Figure 4)** | `python experiments/shared/uit_vsfc/prepare.py --experiment table2\|figure4 --username YOUR_KAGGLE_USERNAME` | [Table 2](table2/uit-vsfc/README.md) · [Figure 4](figure4/uit-vsfc/README.md) · [Đối chứng](shared/uit_vsfc/ROOT_CAUSE_CHECKS.md) |
| **UIT-VSFC · Table 2 (chẩn đoán 3 seed)** | `python experiments/table2/uit-vsfc/run_3seeds.py --output /tmp/uit-vsfc-3seeds` | [Hướng dẫn 3 seed](table2/uit-vsfc/README.md#chẩn-đoán-3-seed-20242026-trên-mirror-công-khai) |
| **Phân loại độc tính (tham khảo)** | — | [ViCTSD](table2/victsd/README.md) · [ToLD-Br](table2/told-br/README.md) |

---

## 4. Kiểm chứng Limitations (§6) và ablation λ

| Phép đo | Runner / Lệnh chính | Hướng dẫn |
|---|---|---|
| **L1 · Chi phí tạo mask (PhoBERT-base/large)** | `experiments/limitations/phobert_vibidlqa_profile/run_profile.py` · `phobert_uit_vsfc/run_vsfc.py` | [ViBidLQA](limitations/phobert_vibidlqa_profile/README.md) · [UIT-VSFC](limitations/phobert_uit_vsfc/README.md) |
| **L2 · Độ dài context trên GPT-2 / UVW-2026** | `prepare.py --dataset uvw --stage context_ablation` | [GPT-2 runner](figure3/gpt2_lm/README.md) |
| **L2 · Độ dài context trên XLM-R-large / ViBidLQA (512 token)** | `python experiments/limitations/xlmr_vibidlqa/run.py --mode finetune --budget 200 --output /tmp/xlmr-ft` | [XLM-R-large ViBidLQA](limitations/xlmr_vibidlqa/README.md) |
| **L2 · Độ dài context trên PhoBERT-large / ViBidLQA (256 token)** | `python experiments/limitations/phobert_vibidlqa/run.py` | [PhoBERT-large ViBidLQA](limitations/phobert_vibidlqa/README.md) |
| **L3 · Chọn mẫu calibration trên ViBidLQA & UIT-VSFC** | `phobert_vibidlqa_sampling/run_sampling.py` · `phobert_uit_vsfc/run_vsfc.py` | [ViBidLQA](limitations/phobert_vibidlqa_sampling/README.md) · [UIT-VSFC](limitations/phobert_uit_vsfc/README.md) |

Ví dụ chạy nhanh **Limit 2 trên XLM-R-large (chỉ đo calibration, chạy được trên GPU 4 GB VRAM)** và **Limit 3 trên UIT-VSFC**:

```bash
# Limit 2 (XLM-R-large · ViBidLQA, chỉ đo cosine + Jaccard):
python experiments/limitations/xlmr_vibidlqa/run.py --mode calibrate --budget 200 \
  --output /tmp/xlmr-vibidlqa-cal

# Limit 3 (PhoBERT-base-v2 · UIT-VSFC, phân tầng theo nhãn; đổi --model thành base cho v1):
python experiments/limitations/phobert_uit_vsfc/run_vsfc.py \
  --model base-v2 --sentiment-sampling --strategy balanced --calibration-seed 2024 \
  --output /tmp/phobert-uit-vsfc-balanced
```

---

## 5. Cấu trúc thư mục

- `figure2/`, `figure3/`, `figure4/`, `figure5/`, `table2/`: runner, notebook và kết quả theo phép đo.
- `limitations/`: các phép đo kiểm chứng 3 Limitations của bài báo (§6).
- `shared/pruning/classic/` và `shared/pruning/extended/`: lõi P-pruning cho hai nhóm thực nghiệm (classic cho tái thực nghiệm & limitations; extended cho VlogQA, ViBidLQA-EQA và UIT-VSFC).
- `shared/uit_vsfc/`: script đóng gói, chạy và đối chứng (`neutral_control.py`, `speed_probe.py`) cho UIT-VSFC.
- [`RESULTS.md`](RESULTS.md) và [`../analysis.md`](../analysis.md): tổng hợp số liệu và phân tích chi tiết.
