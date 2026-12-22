# Chạy các thực nghiệm P-pruning

Chạy các lệnh từ thư mục gốc repo, trực tiếp trên máy có GPU hoặc gửi script lên Kaggle.

- **Python trên máy có GPU**. Cài PyTorch tương thích CUDA và thư viện của runner. Table 2 trên GLUE cùng các runner BERT cho Figure 4 và 5 dùng `python -m pip install -r experiments/shared/requirements-bert.txt`. Với Table 2, cài thêm TorchVision tương thích với PyTorch. Kiểm tra GPU bằng `python -c "import torch; print(torch.cuda.is_available())"`.
- **Script trên Kaggle**. Cài CLI bằng `python -m pip install kaggle` rồi cấu hình xác thực. Thay `YOUR_KAGGLE_USERNAME` bằng tên tài khoản. `prepare.py` chỉ tạo gói cục bộ. `kaggle kernels push` gửi job, còn `kaggle kernels status YOUR_KAGGLE_USERNAME/NOTEBOOK_SLUG` kiểm tra trạng thái. Tải kết quả từ tab **Output** của phiên tương ứng.

Tỷ lệ FLOPs trong lệnh là **phần giữ lại**. Ví dụ `0.6` là giữ khoảng 60% FLOPs attention và FFN. Dùng FLOPs thực tế trong kết quả để đối chiếu giữa các lượt.

## Figure 2 · BERT trên GLUE

| Tác vụ | Lệnh theo từng giai đoạn | Số liệu |
|---|---|---|
| Figure 2 trên GLUE | [MRPC](figure2/mrpc/README.md), [SST-2](figure2/sst2/README.md), [QNLI](figure2/qnli/README.md) | [MRPC](result.md#report-figure2-mrpc), [SST-2](result.md#report-figure2-sst2), [QNLI](result.md#report-figure2-qnli) |
| Table 2 | [Notebook chọn tác vụ và điều kiện ablation](table2/original/README.md) | [Báo cáo theo lượt](table2/original/results/) |
| Figure 3 trên GPT-2 | [WikiText-2](figure3/wikitext2/README.md), [PTB](figure3/ptb/README.md), [UVW-2026](figure3/uvw/README.md) | [WikiText-2](result.md#report-figure3-wikitext2), [PTB](result.md#report-figure3-ptb), [UVW-2026](result.md#report-figure3-uvw) |
| Figure 4 trên MNLI | [Runner Python](figure4/mnli/run_figure4.py), [notebook](figure4/mnli/figure4_mnli.ipynb) | [Báo cáo theo phiên](result.md#report-figure4) |
| Figure 5 trên MRPC và STS-B | [Runner Python](figure5/run_figure5.py), [notebook](figure5/figure5_mrpc_stsb.ipynb) | [Báo cáo theo phiên](result.md#report-figure5) |
| PhoBERT-base-v2 trên VlogQA | — | [Bảng EM/F1](result.md#report-vlogqa) |
| Limitations 2 và 3 trên GPT-2/UVW, cùng ablation λ | [Hướng dẫn chạy](figure3/uvw/README.md) | [Kết quả mở rộng](result.md#thực-nghiệm-mở-rộng) |
| Limitation 1 trên PhoBERT-base/large và ViBidLQA | [Runner và hướng dẫn](limitations/phobert_vibidlqa_profile/README.md) | [Số liệu từng lượt](limitations/phobert_vibidlqa_profile/results/) |
| Limitation 2 trên PhoBERT-large/ViBidLQA | [Runner và hướng dẫn](limitations/phobert_vibidlqa/README.md) | [EM/F1 và kết quả phân cụm](result.md#report-limitations-phobert_vibidlqa) |
| Limitation 3 trên PhoBERT-base/ViBidLQA và dense | [Các chiến lược lấy mẫu và launcher 2 GPU](limitations/phobert_vibidlqa_sampling/README.md) | [EM/F1, manifest và runtime](result.md#report-limitations-phobert_vibidlqa_sampling) |

Dùng Bash để đóng gói và gửi ba nhóm job. Ví dụ với QNLI, gửi baseline trước và chờ hoàn tất để job post-pruning lấy checkpoint. Dual-CP bắt đầu từ BERT pretrained nên có thể gửi độc lập.

## Thực nghiệm mở rộng

- [Kết quả tổng hợp và báo cáo từng lượt](result.md)
- UIT-VSFC — [Table 2](table2/uit-vsfc/README.md), [Figure 4](figure4/uit-vsfc/README.md), [đối chứng](shared/uit_vsfc/ROOT_CAUSE_CHECKS.md)
- ViBidLQA — [Table 2](table2/vibidlqa/), [Figure 4](figure4/vibidlqa/)
- Phân loại độc tính — [ViCTSD](table2/victsd/), [ToLD-Br](table2/told-br/)

Hai bản mã trong shared/pruning có khác biệt. Các script đóng gói chọn bản classic hoặc extended theo từng thực nghiệm.
Chạy submit.ps1 với -PrepareOnly để tạo job UIT-VSFC cục bộ.

# Chạy dòng kế tiếp sau khi baseline COMPLETE.
python experiments/figure2/qnli/postprune/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure2/qnli/postprune --accelerator NvidiaTeslaT4

python experiments/figure2/qnli/dual_cp/prepare.py --username YOUR_KAGGLE_USERNAME --seed 2024
kaggle kernels push -p experiments/figure2/qnli/dual_cp --accelerator NvidiaTeslaT4
```

Baseline cung cấp checkpoint, còn output các nhánh pruning lưu chỉ số theo mức FLOPs. Biểu đồ trong README gốc dùng accuracy trên dev.

## Table 2 · BERT trên GLUE

Chạy các điều kiện BERTBASE, Random, +MC và +CS cho ba tác vụ trong README gốc.

```bash
python experiments/table2/glue/run_table2.py --mode full --tasks mrpc sst2 qnli \
  --conditions BERTBASE Random +MC +CS --output /tmp/p-pruning/table2-glue
```

Chọn một tác vụ và một điều kiện để chạy riêng. Script lưu `run_report.json` và `summary.json`. [Tham số, chế độ kiểm tra và kết quả](table2/glue/README.md)

## Figure 3 · GPT-2

Ví dụ chạy trọn một mức FLOPs trên UVW-2026, gồm GPT-2 dense, Dual-CP, KCM và Mask-Tuning. Bỏ `--ratios 0.6` để chạy các mức mặc định.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username YOUR_KAGGLE_USERNAME \
  --dataset uvw --stage all --ratios 0.6
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-all \
  --accelerator NvidiaTeslaT4
```

Với WikiText-2 hoặc PTB, dùng `--dataset wikitext2` hoặc `--dataset ptb`. Chạy `--stage baseline` và đợi hoàn tất trước `--stage postprune --method both`. `--stage dual_cp` chạy độc lập. Chỉ chạy `prepare.py` nếu muốn kiểm tra gói cục bộ.

| Dữ liệu | Cấu hình và cách chạy | Kết quả |
|---|---|---|
| WikiText-2 | [Hướng dẫn](figure3/wikitext2/README.md) | [PPL dev và test](figure3/wikitext2/RESULTS.md) |
| PTB | [Hướng dẫn](figure3/ptb/README.md) | [PPL dev và test](figure3/ptb/RESULTS.md) |
| UVW-2026 | [Hướng dẫn và cấu hình gộp job](figure3/uvw/README.md) | [PPL dev và test](figure3/uvw/RESULTS.md) |

Output lưu theo giai đoạn dưới `/kaggle/working/results/<dataset>/`. File `results.json` giữ PPL gốc. Mức 100 trong biểu đồ chỉ là giới hạn hiển thị. [Chi tiết runner GPT-2 và các adapter](figure3/gpt2_lm/README.md)

## Figure 4 · MNLI

Chạy `--mode smoke` để kiểm tra trên tập con hoặc `--mode full` để đo trên toàn bộ MNLI. Ví dụ chạy ở mức 60% FLOPs:

```bash
python experiments/figure4/run_figure4.py --mode full \
  --configs bert,ours_0.6,kcm,mask_tuning --output_dir /tmp/p-pruning/figure4-60
```

| Phép đo | Giá trị `--configs` |
|---|---|
| 60% FLOPs | `bert,ours_0.6,kcm,mask_tuning` |
| 20% FLOPs | `bert,ours_0.2,kcm_0.2,mask_tuning_0.2` |
| Tăng tốc fine-tune theo FLOPs | `bert,ours_0.9,ours_0.8,ours_0.7,ours_0.6,ours_0.5,ours_0.4,ours_0.3,ours_0.2` |

KCM và Mask-Tuning dùng chung checkpoint dense của phiên. Dùng `--checkpoint /path/to/mnli-bert` khi đã có checkpoint BERT fine-tuned trên MNLI và muốn dùng lại cho post-pruning. Runner lưu `run_report.json` và `plot_data.csv` dưới cây output. [Kết quả từng phiên](figure4/RESULTS.md)

## Thực nghiệm mở rộng trên dữ liệu tiếng Việt

### VlogQA · Figure 2

Chuẩn bị `train.json`, `dev.json` và `test.json` theo định dạng SQuAD, rồi đặt `VLOGQA_DATA_DIR` trỏ đến thư mục chứa ba file. Chạy dense trước để lấy checkpoint cho KCM hoặc Mask-Tuning. Dual-CP chạy từ PhoBERT-base-v2 pretrained. [Lệnh chạy và cách gắn checkpoint](figure2/vlogqa/README.md) · [Bảng EM/F1](RESULTS.md#kết-quả-thực-nghiệm-dataset-vlogqa)

### ViBidLQA-EQA · Table 2 và Figure 4

Hai job dùng dữ liệu và cấu hình PhoBERT-base-v2 của các runner được merge. Dùng T4 để đối chiếu thời gian Figure 4.

```bash
python experiments/table2/vibidlqa/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/vibidlqa/jobs/vibidlqa-eqa-table2 --accelerator NvidiaTeslaT4

python experiments/figure4/vibidlqa/prepare.py --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure4/vibidlqa/jobs/vibidlqa-figure4 --accelerator NvidiaTeslaT4
```

Thêm `--smoke` khi đóng gói và hậu tố `-smoke` vào đường dẫn job khi gửi nếu muốn kiểm tra trước. Output mặc định nằm dưới `/kaggle/working/results/vibidlqa-table2` hoặc `/kaggle/working/results/vibidlqa-figure4`. Repo đã lưu [kết quả Table 2](RESULTS.md#4-kết-quả-thực-nghiệm-dataset-vibidlqa-eqa--table-2). Figure 4 có runner để chạy timing.

### UIT-VSFC · Table 2 và Figure 4

Mặc định job gắn Kaggle dataset riêng tư `phamthinhzoro/uit-vsfc-phobert-base-v2` để tải checkpoint. Tài khoản chạy cần quyền đọc dataset đó. Có thể truyền `--model-dataset OWNER/DATASET` để dùng dataset chứa cùng checkpoint mà tài khoản có quyền truy cập.

```bash
python experiments/shared/uit_vsfc/prepare.py --experiment table2 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/uit-vsfc/jobs/uit-vsfc-table2 --accelerator NvidiaTeslaT4

python experiments/shared/uit_vsfc/prepare.py --experiment figure4 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure4/uit-vsfc/jobs/uit-vsfc-figure4 --accelerator NvidiaTeslaT4
```

Các số liệu được in trong log phiên. Để chạy chẩn đoán Table 2 lặp 3 seed (`2024–2026`) kèm F1 từng lớp trên mirror công khai `minhtt/phobert-base-v2`, dùng `experiments/table2/uit-vsfc/run_3seeds.py`. [Hướng dẫn Table 2 & 3-seed](table2/uit-vsfc/README.md) · [Hướng dẫn Figure 4](figure4/uit-vsfc/README.md) · [Bảng kết quả UIT-VSFC](RESULTS.md#uit-vsfc-sentiment--table-2-phobert-base-v2)

## Limitations và ablation λ

| Phép đo | Hướng dẫn chạy | Kết quả |
|---|---|---|
| Chi phí tạo mask khi tăng kích thước PhoBERT trên ViBidLQA | [Limit 1, profile từng bước](limitations/phobert_vibidlqa_profile/README.md) | [JSON theo lượt](limitations/phobert_vibidlqa_profile/results/) |
| Độ dài context và số token calibration trên ViBidLQA | [Limit 2, PhoBERT-large](limitations/phobert_vibidlqa/README.md) · [Limit 2, XLM-RoBERTa-large (512 token)](limitations/xlmr_vibidlqa/README.md) | [Dev/test EM/F1, cosine và Jaccard](limitations/phobert_vibidlqa/RESULTS.md) · [XLM-R-large JSON](limitations/xlmr_vibidlqa/results/kaggle_2t4_ft/combined_results.json) |
| Lấy mẫu calibration trên ViBidLQA | [Limit 3, PhoBERT-base và launcher hai GPU](limitations/phobert_vibidlqa_sampling/README.md) | [EM/F1, manifest và runtime](limitations/phobert_vibidlqa_sampling/RESULTS.md) |
| Limits 1–3 trên UIT-VSFC | [Runner PhoBERT-base/large, phân tầng và quota](limitations/phobert_uit_vsfc/README.md) | [Tóm tắt và JSON gốc](limitations/phobert_uit_vsfc/results/) |
| Limits 2–3 và ablation λ trên UVW-2026 | [Các stage context, lấy mẫu và λ](figure3/gpt2_lm/README.md#độ-dài-context-hiệu-chuẩn-của-dual-cp) | [Kết quả UVW-2026 mở rộng](figure3/uvw/RESULTS.md#thực-nghiệm-mở-rộng) |

Ví dụ chạy riêng Limit 3 trên UIT-VSFC theo nhãn, với 200 token đích và seed 2024:

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt scikit-learn
CUDA_VISIBLE_DEVICES=0 python experiments/limitations/phobert_uit_vsfc/run_vsfc.py \
  --model base --sentiment-sampling --strategy balanced --calibration-seed 2024 \
  --output /tmp/phobert-uit-vsfc-balanced
```

Đổi `--strategy` thành `random` hoặc `light` để so sánh. Thêm `--neutral-32` với `light` để chạy cấu hình quota 32 câu trung tính. Output của ví dụ nằm trong `/tmp/phobert-uit-vsfc-balanced/base/`, gồm `input_manifest.json`, `calibration_anchors.json` và `results.json`.

## Cấu trúc thư mục

- `figure2/`, `figure3/`, `figure4/` và [`table2/`](table2/) nhóm runner, notebook và kết quả theo phép đo. Table 2 gồm [GLUE](table2/glue/), [ViBidLQA-EQA](table2/vibidlqa/) và [UIT-VSFC](table2/uit-vsfc/).
- [`limitations/`](limitations/) chứa cấu hình, runner và dữ liệu gốc của các phép đo bổ sung.
- [`shared/pruning_source/`](shared/pruning_source/) giữ bản mã dùng cho các job tái thực nghiệm Figure 2, Figure 3 và các phép đo limitations trên PhoBERT.
- [`shared/phobert_source/`](shared/phobert_source/) giữ bản mã của các runner VlogQA, ViBidLQA-EQA và UIT-VSFC Table 2/Figure 4.
- [`RESULTS.md`](RESULTS.md) lưu báo cáo kết quả tổng hợp đã nhập từ nhánh thực nghiệm.
- [`mask.py`](../mask.py) và [`finetune.py`](../finetune.py) là các entry point của pipeline gốc ở thư mục chính. Lệnh tái lập số liệu của từng phép đo nằm ở các mục trên.

## Figure 5 · MRPC và STS-B

```bash
python experiments/figure5/run_figure5.py --mode full --tasks mrpc,stsb \
  --methods bert,random,kcm_p,ours,worst --seed 42 --output_dir /tmp/p-pruning/figure5
```

Dùng `--mode smoke` để kiểm tra một mức FLOPs trên tập con. [Kết quả Figure 5](figure5/RESULTS.md)

## Notebook đi kèm

[Table 2](table2/glue/run_table2.ipynb) · [Figure 4](figure4/figure4_mnli.ipynb) · [Figure 5](figure5/figure5_mrpc_stsb.ipynb)
