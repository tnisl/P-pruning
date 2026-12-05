# Limitation 2 trên PhoBERT-large và ViBidLQA

Phiên v3 đã hoàn tất với seed `2024`, mục tiêu giữ 60% FLOPs và λ = 5. Bốn cấu hình dùng cùng cửa sổ 256 token khi fine-tune và đánh giá. Bảng ghi EM/F1 sau fine-tune trên 555 câu dev và 1.000 câu test. [Kết quả Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-large-vibidlqa-context-ablation/output?scriptVersionId=378455883) · [JSON kết quả](results/v3/results.json) · [Manifest](results/v3/manifest.json)

| Độ dài đầu vào calibration | Token đích lấy activation | FLOPs giữ lại | Dev EM / F1 | Test EM / F1 |
|---:|---:|---:|---:|---:|
| 128 | 200 | 59,863% | 37,66 / 71,43 | 28,90 / 60,94 |
| 128 | 400 | 59,905% | 41,62 / 73,88 | 28,90 / 61,02 |
| 256 | 200 | 59,830% | 42,16 / 74,56 | **31,20** / 62,65 |
| 256 | 400 | 59,824% | **43,42 / 75,90** | 30,40 / **64,01** |

Tăng số token đích từ 200 lên 400 làm Test F1 tăng **0,08 điểm** ở đầu vào 128 token và **1,36 điểm** ở đầu vào 256 token. Ở cả hai mức số mẫu, cosine similarity trung bình của các median theo layer cũng hơi cao hơn ở 256 token cho cả attention và FFN. Trong phạm vi 128–256 token và một seed, kết quả chưa cho thấy xu hướng context dài làm giảm similarity hay làm giảm lợi ích của việc tăng số mẫu. JSON lưu cosine từng layer và Jaccard của mask so với cấu hình 128/200.
