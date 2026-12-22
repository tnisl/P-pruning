# Chạy các thực nghiệm P-pruning

| Thực nghiệm | Script hoặc hướng dẫn | Kết quả |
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

## Imported experiments

## Thực nghiệm mở rộng

- [Kết quả tổng hợp và báo cáo từng lượt](result.md)
- UIT-VSFC — [Table 2](table2/uit-vsfc/README.md), [Figure 4](figure4/uit-vsfc/README.md), [đối chứng](shared/uit_vsfc/ROOT_CAUSE_CHECKS.md)
- ViBidLQA — [Table 2](table2/vibidlqa/), [Figure 4](figure4/vibidlqa/)
- Phân loại độc tính — [ViCTSD](table2/victsd/), [ToLD-Br](table2/told-br/)

Hai bản mã trong shared/pruning có khác biệt. Các script đóng gói chọn bản classic hoặc extended theo từng thực nghiệm.
Chạy submit.ps1 với -PrepareOnly để tạo job UIT-VSFC cục bộ.

For VlogQA, set VLOGQA_DATA_DIR to the directory containing train.json,
dev.json and test.json. For post-pruning and context evaluation, set
VLOGQA_CHECKPOINT_DIR to the PhoBERT baseline checkpoint directory. The
context evaluation packager expects phobert-pruned-checkpoints next to it.
