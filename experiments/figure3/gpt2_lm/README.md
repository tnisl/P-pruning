# Figure 3 — GPT-2 trên WikiText-2, PTB và UVW-2026

Code chạy baseline, Dual-CP, KCM và bản chuyển đổi Mask-Tuning cho GPT-2.
Các script đóng gói job từ runner và adapter trong thư mục này. Các lần chạy cũ có thể đã dùng phiên bản runner hoặc adapter khác.

## Thực nghiệm tiếng Việt trên UVW-2026

Job `uvw` dùng GPT-2 gốc, seed mặc định `2024`, learning rate `1e-4`, 10 epoch, effective batch size 32 và block 512 token. Runner cố định revision của dataset lẫn mô hình. Trong từng split của UVW-2026, runner xáo trộn theo bài viết, thêm EOS và đóng gói thành 4.096 block train, 426 block validation và 480 block test. Manifest lưu số bài, số token và hash danh sách bài đã chọn. [Dataset UVW-2026](https://huggingface.co/datasets/undertheseanlp/UVW-2026)

Từ thư mục gốc repo, dùng `--stage all` để chạy GPT-2 dense, KCM, Mask-Tuning và Dual-CP trong cùng một phiên. Post-pruning dùng checkpoint dense vừa train. Dual-CP tạo mask từ GPT-2 pretrained và fine-tune riêng ở mỗi mức FLOPs. Chọn checkpoint theo validation loss và báo test perplexity gốc. Kết quả lưu theo từng giai đoạn dưới `/kaggle/working/results/uvw/`.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage all
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-all --accelerator NvidiaTeslaT4
```

Có thể dùng `--stage baseline`, `--stage postprune --method both` và `--stage dual_cp` cho các phiên riêng. `--ratios 0.9 0.6` chạy hai mức ví dụ thay cho cả sweep. Chỉ chạy `prepare.py` để tạo gói cục bộ.

### Test perplexity theo nhóm bài viết ở 60% FLOPs

Gắn output của [phiên UVW v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-all/output?scriptVersionId=377410272) vào notebook Kaggle rồi chạy lệnh dưới đây từ thư mục gốc repo. Script dùng lại GPT-2 dense và ba mô hình đã cắt ở mức 60% FLOPs. Script kiểm tra lại loss toàn tập so với kết quả v1 trước khi lưu điểm từng nhóm.

```bash
python experiments/figure3/gpt2_lm/eval_uvw_groups.py --input-root /kaggle/input --output-dir /kaggle/working/uvw_grouped
```

`results.json` ghi số bài, số token được dự đoán và perplexity cho `người`, `đơn vị phân loại` và `còn lại`. Mỗi token được gán về bài gốc trong cùng 480 block test như v1. Báo cáo cũng tính lại điểm tổng sau khi loại phần loss của bài có nhiều token được chấm nhất, với ngữ cảnh dự đoán gốc.

### Độ dài context hiệu chuẩn của Dual-CP

Job `context_ablation` chọn 200 vị trí trong phần train UVW-2026 đã dùng ở Figure 3. Mỗi vị trí có ba cửa sổ cùng kết thúc tại token đó trong cùng bài, dài 128, 512 và 1.024 token. Các token chung giữ nguyên `position_ids`, và runner lấy activation tại token cuối của mỗi cửa sổ. Context chỉ thay đổi ở bước hiệu chuẩn. Cả ba mask giữ mục tiêu 60% FLOPs theo độ dài tham chiếu 512 token và dùng cùng cấu hình fine-tuning, validation và test của UVW.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage context_ablation
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-context-ablation --accelerator NvidiaTeslaT4
```

Trong `/kaggle/working/results/uvw/context_ablation/`, `anchors.json` lưu vị trí token ghép cặp và `results.json` lưu FLOPs thực tế, cosine similarity theo layer, Jaccard so với mask 512, validation perplexity trước fine-tuning, cùng validation và test perplexity sau fine-tuning. Mặc định dùng một seed `2024`, có thể lặp bằng `--seed`.

### Phân bổ ngân sách attention và FFN

Job `lambda_ablation` so sánh `λ = 3, 5, 7` ở mục tiêu giữ lại 60% FLOPs. `λ` là tỷ lệ FLOPs cắt ở FFN trên FLOPs cắt ở attention. Cả ba mask dùng chung activation hiệu chuẩn ở context 512 và cùng cây phân cụm. Mỗi mô hình được fine-tune riêng với cùng dữ liệu, seed và lịch huấn luyện như Figure 3 trên UVW-2026.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage lambda_ablation
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-lambda-ablation --accelerator NvidiaTeslaT4
```

`/kaggle/working/results/uvw/lambda_ablation/results.json` ghi FLOPs thực tế toàn mô hình và riêng từng phần, dev perplexity trước fine-tuning, cùng dev và test perplexity sau fine-tuning. Điểm test được báo kèm ba nhóm `người`, `đơn vị phân loại` và `còn lại`.

### Lấy mẫu hiệu chuẩn theo nhóm bài viết

Job `calibration_ablation` dùng chung 3.000 block train dài 512 token, λ = 5 và mục tiêu 60% FLOPs. Mỗi nhánh lấy 200 activation theo vị trí token trong block. Nhánh ngẫu nhiên lấy đều trên các token. Nhánh phân tầng giữ cùng vị trí với nhánh ngẫu nhiên và lấy 67/67/66 token thuộc ba nhóm `người`, `đơn vị phân loại`, `còn lại`. Nhóm được xác định theo bài chứa token tương ứng, kể cả với block có nhiều bài.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage calibration_ablation
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-calibration-ablation --accelerator NvidiaTeslaT4
```

Hai nhánh seed 2024 dùng cùng cấu hình fine-tuning và các split của Figure 3 UVW. Hai seed hiệu chuẩn tiếp theo chỉ tạo mask trên cùng pool để đo Jaccard qua seed. Trong `/kaggle/working/results/uvw/calibration_ablation/`, `results.json` ghi FLOPs thực tế, số token calibration theo nhóm, Jaccard, dev PPL trước và sau fine-tune, test PPL tổng thể và theo nhóm. Các thư mục con lưu vị trí token calibration, mask và kết quả theo bài nếu đã fine-tune.

Job `calibration_light` dùng hạn ngạch 46/33/121 theo cùng thứ tự nhóm, xấp xỉ hỗn hợp 75% tỷ lệ token trong pool và 25% chia đều. Với cùng seed, vị trí token trong block khớp với đối chứng của job trước. Job chỉ tạo mask cho cấu hình mới và fine-tune seed 2024. Kết quả lưu dưới `/kaggle/working/results/uvw/calibration_light/`.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage calibration_light
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-calibration-light --accelerator NvidiaTeslaT4
```

## Nguồn đã đối chiếu

- Paper: https://aclanthology.org/2024.lrec-main.1162.pdf — mục 4, 4.2, Figure 3.
- P-pruning chính thức: https://github.com/applewpj/P-pruning
- Mask-Tuning chính thức: https://github.com/WoosukKwon/retraining-free-pruning
- Mask-Tuning vendored trong [Mask-Tuning đi kèm mã dùng chung](../../shared/pruning/classic/third_party/mask_tuning/), commit
  `806ac5a6ff53b4978e5330d45a3de692493e4d0b`; giữ thông tin nguồn đi kèm.

Không tìm được implementation công khai của chính các baseline GPT-2 trong Figure 3
qua các nguồn đã rà. Không thay bằng SparseGPT hoặc pruning ngẫu nhiên.

## Cấu hình

| Dataset | Model | LR | Epoch | Effective batch | Block |
|---|---|---:|---:|---:|---:|
| WikiText-2 (`wikitext-2-v1`) | `gpt2`, khoảng 124M | 1e-4 | 10 | 32 | 512 |
| PTB (`ptb_text_only/penn_treebank`) | `gpt2`, khoảng 124M | 1e-4 | 20 | 32 | 512 |

Theo paper, không theo bảng README upstream đang khác LR/epoch.
Một seed 2024; microbatch 2, gradient accumulation 16, FP32.
Microbatch khác batch vật lý 32 của paper, có thể khác số học và dropout.
Checkpoint chọn theo validation loss. PPL test được tính bằng exp của causal NLL
có trọng số số token dự đoán; không dùng nhãn classification.
Không cap PPL về 100 trong file kết quả.

## Ranh giới implementation

- Dual-CP: tái dùng collect/cluster/prune của repo local đã sửa; average linkage,
  delta .001, lambda 5, lấy tối đa 3000 block train và 200 token; không dùng fallback
  ngân sách. Số block train ít hơn 3000 sẽ được ghi trong calibration_indices.json.
- Mask-Tuning: tái dùng upstream Fisher-mask-search và rearrangement. GPT-2 gates,
  causal-loss gradients và reconstruction là adapter local trong gpt2_masks.py.
  Reconstruction tuần tự khớp projection + residual (v2), teacher ở sqrt(ratio),
  lấy tối đa 2048 token trải trên 32 block train. Matrix-free LSMR; bỏ hiệu chỉnh
  attention lớp đầu và dừng hiệu chỉnh nếu scale vượt ±10 theo guard upstream.
  Đây là lựa chọn triển khai được công khai, chưa xác nhận trùng Figure 3.
  Kết quả có audit stop code/iterations của solver.
- KCM: independent reimplementation local có GPT-2 support. FFN-only, có scaling;
  không thêm head-pruning ở các mức .9 đến .5. Không nhận là source của tác giả.
- Tokenize và group theo kiểu repo nhưng dùng một process; bỏ phần dư từng map batch.
  Cách này có thể khác nhóm block khi repo dùng nhiều process; cần giữ cùng cách
  tiền xử lý cho mọi phương pháp trong thí nghiệm này.
- Dataset version tải theo tên upstream, không tự động đổi sang bản raw hoặc nguồn khác.
  PTB opt-in script loader bằng datasets 2.21; lỗi tải phải xử lý trước khi train.
- FLOPs là attention+FFN MAC theo công thức repo ở seq_len 512, bỏ embedding/LM head;
  chưa phải tốc độ thực đo và chưa chứng minh trùng cách quy đổi causal FLOPs tác giả.
- Paper báo trung bình 10 seed cho KCM/Mask-Tuning; job này một seed.

## Chạy từ Bash ở thư mục gốc repo

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage baseline
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-baseline --accelerator NvidiaTeslaT4
```

Đợi baseline COMPLETE rồi chạy từng baseline pruning:

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage postprune --method mask_tuning
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-mask_tuning --accelerator NvidiaTeslaT4
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage postprune --method kcm
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-kcm --accelerator NvidiaTeslaT4
```

Dual-CP bắt đầu từ pretrained, không phụ thuộc checkpoint baseline:

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage dual_cp
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-dual-cp --accelerator NvidiaTeslaT4
```

Đổi `--dataset wikitext2` thành `--dataset ptb` cho PTB.
Mặc định chạy .9,.8,.7,.6,.5. Nên chạy mức .9 trước bằng `--ratios 0.9`.
Có thể chia từng mức để tránh giới hạn phiên; mỗi lần push cùng dataset/stage/method
tạo version mới cùng notebook. Lưu output version cũ trước khi thay phiên.
Dừng sau `prepare.py` để chỉ đóng gói cục bộ. Không bảo đảm cả sweep vừa một phiên.

## File và đầu ra

- `prepare.py`: đóng gói code nguồn và adapter, lưu hash.
- `runner.py`: load dữ liệu, train, pruning, tính validation/test PPL.
- `gpt2_masks.py`: adapter GPT-2 cho Mask-Tuning.
- `kernel-metadata.json`: metadata do `prepare.py` tạo, gắn output baseline cho post-pruning.
- `jobs/`: file tự sinh khi đóng gói; không chứa credentials.

Kaggle output có manifest, số block dữ liệu, calibration IDs, results.json theo mức,
mask/recipe, checkpoint baseline hoặc best_state_dict.pt của Dual-CP.
Trọng số Dual-CP cần áp lại đúng masks lên model gốc trước khi load state dict.

## Kiểm tra đã làm

CPU GPT-2 cấu hình nhỏ: gradient head/neuron gates, search/rearrange upstream,
sequential reconstruction, loss sau áp mask và sau structural pruning đều chạy được.
Kiểm tra cú pháp và đóng gói thành công. Chưa kiểm tra tải full datasets, GPU memory,
thời gian, hội tụ và điểm giống paper; kiểm tra CPU dùng transformers local 4.36.2,
job GPU pin transformers 4.57.3/tokenizers 0.22.1/accelerate 1.11.0 nên vẫn cần
smoke run trên Kaggle trước sweep. Đây là cập nhật tương thích Python 3.13;
tokenizers chỉ cài binary wheel, không biên dịch Rust. Giữ datasets 2.21.0 để
hỗ trợ script loader PTB. Version thư viện và Python được lưu trong manifest.

### Combined post-pruning job

Use `--stage postprune --method both` to run KCM then Mask-Tuning in one job (`p-pruning-wikitext2-gpt2-both` for WikiText-2). Each method reloads the baseline independently. Results are stored under `postprune/kcm/` and `postprune/mask_tuning/`, plus combined `postprune/results.json`. Each budget prints `START <method> FLOPs=...` and `DONE <method> FLOPs=...` with validation/test perplexity in JSON. New Dual-CP jobs also print START/DONE. Existing running jobs are unaffected.

### Revision gpt2-residual-v2

- Mask-Tuning now includes teacher/student residual differences in its reconstruction target, follows the upstream first-layer attention exception and ±10 safety bound.
- KCM now reconstructs sequentially with already-pruned upstream layers, using the full baseline as teacher. Ranking, sigma, alpha and score normalization are unchanged because the unpublished GPT-2 setup cannot be inferred from Figure 3.
- Reconstruction covers up to 2048 tokens across 32 train blocks instead of the first 200 tokens of one block. This sample budget is a documented local choice, not a verified paper setting.
- The SciPy matrix-free solver remains a GPT-2 adaptation, not an exact port of upstream damped normal-equation/CuPy solver. Figure-3 numerical agreement is not established.
- CPU regression: `python experiments/figure3/gpt2_lm/check_reconstruction.py` checks identity reconstruction, fixed mask support and physical KCM pruning equivalence to gates. Full WikiText-2 GPU quality remains untested. Reuse existing baseline; validate 0.9/0.8/0.7 before full sweep.

### Revision gpt2-v3
For all five budgets, Mask-Tuning keeps the teacher mask from search without rearrangement and compares binary versus sequential reconstruction. KCM keeps its FFN-only ranking and compares binary, original local scaling (200 sampled tokens), and sequential reconstruction. Scale selection uses causal loss on up to 64 disjoint training blocks reserved before scoring and fitting. Validation/test perplexity is reported after selection. Candidates preserve the same mask within each budget. LSMR adds unit damping on the direct projection system (local adaptation, not the upstream normal-equation solver). The selected reconstruction and train losses appear in each DONE line and result. This shared GPT-2 pipeline also applies to future PTB postpruning runs. Figure 3 uses 10 runs; one GPU run is not proof of numerical replication.

## Lệnh chạy riêng theo dataset

Xem lệnh chạy riêng cho [WikiText-2](../wikitext2/README.md), [PTB](../ptb/README.md) và [UVW-2026](../uvw/README.md).
