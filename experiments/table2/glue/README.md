# Table 2 · BERT trên GLUE và SQuAD

Từ thư mục gốc repo, dùng môi trường Python có PyTorch CUDA và TorchVision tương thích. Cài các thư viện của thực nghiệm.

```bash
python -m pip install -r experiments/shared/requirements-bert.txt
```

Chạy lại các hàng MRPC, SST-2 và QNLI của bảng trong README gốc.

```bash
python experiments/table2/glue/run_table2.py --mode full --tasks mrpc sst2 qnli \
  --conditions BERTBASE Random +MC +CS --output /tmp/p-pruning/table2-glue
```

Để kiểm tra luồng chạy, chọn một tác vụ và một điều kiện. Chế độ `smoke` fine-tune **một epoch trên toàn bộ tập train** theo cấu hình notebook đã dùng.

```bash
python experiments/table2/glue/run_table2.py --mode smoke --tasks mrpc \
  --conditions +CS --output /tmp/p-pruning/table2-smoke
```

- `--tasks` nhận `mrpc`, `stsb`, `sst2`, `squad` và `qnli`. `--conditions` nhận `BERTBASE`, `Random`, `+MC` và `+CS`. Điều kiện `Random` dùng cùng số head và neuron giữ lại với mask `+CS`, kể cả khi không fine-tune `+CS`.
- Có thể đặt `--seed`, `--learning-rate`, `--epochs`, `--batch-size`, `--warmup-ratio` và `--weight-decay` theo manifest của lượt cần đối chiếu. Batch size được tính trên mỗi GPU.
- Runner dùng commit nguồn `2b484bfae45a1cf578f69d4f36d533bb04d3471a` từ lịch sử của checkout hiện tại. Nếu dùng bản clone shallow thiếu commit này, tải lịch sử đầy đủ trước khi chạy.
- Chọn thư mục output mới hoặc trống cho mỗi lượt. Trong đó có `run_report.json`, `summary.json`, mask, log và checkpoint theo tác vụ và điều kiện. [Kết quả đã lưu](results/)

[Notebook đi kèm](run_table2.ipynb) gọi cùng script.
