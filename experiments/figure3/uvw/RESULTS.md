# Kết quả GPT-2 trên UVW-2026

## Figure 3

Test PPL theo FLOPs mục tiêu, seed 2024. Bảng giữ giá trị thực. Biểu đồ giới hạn trục PPL ở 100. [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-all/output?scriptVersionId=377410272) · [Manifest baseline](results/figure3_v1/baseline_manifest.json)

| Phương pháp | 100% | 90% | 80% | 70% | 60% | 50% |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 dense | 4,91185 | — | — | — | — | — |
| Dual-CP | — | 5,04076 | 5,19556 | 5,40578 | 5,72629 | 6,13533 |
| Mask-Tuning | — | 5,12855 | 5,74557 | 6,69579 | 11,15781 | 28,64097 |
| KCM | — | 5,30483 | 6,71722 | 12,05937 | 50,08494 | 518,93598 |

![Figure 3 trên UVW-2026](figure3_uvw_ppl100.png)

## Thực nghiệm mở rộng

| Thực nghiệm | Kết quả trong repo | Nguồn |
|---|---|---|
| PPL theo nhóm bài ở 60% FLOPs | [JSON tổng thể, theo nhóm và theo bài](results/grouped_v3/results.json) | [Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-grouped-ppl/output?scriptVersionId=377751749) |
| Limitation 2, context 128/512/1.024 | [JSON](results/context_v1/results.json) | [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-context-ablation/output?scriptVersionId=377978874) |
| Phân bổ ngân sách λ = 3/5/7 | [JSON](results/lambda_v2/results.json) | [Kaggle v2](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-lambda-ablation/output?scriptVersionId=378119653) |
| Limitation 3, ngẫu nhiên và phân tầng gần đều | [JSON](results/calibration_v1/results.json) | [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-calibration-ablation/output?scriptVersionId=378257592) |
| Limitation 3, phân tầng nhẹ | [JSON](results/calibration_light_v3/results.json) | [Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-uvw-gpt2-calibration-light/output?scriptVersionId=378399257) |
