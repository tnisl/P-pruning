# Mã dùng chung cho Figure 2 và Figure 3

Các script `prepare.py` dùng bản mã này để đóng gói các job tái thực nghiệm. Mã được lấy từ bản đã giải nén trong `source-code-thinh/gpt2_lm/error_check/figure3_source/source`. Bản này có các triển khai KCM, Mask-Tuning và các thay đổi tương thích mà các runner cần.

- Figure 2 gồm [MRPC](../../../figure2/mrpc/), [SST-2](../../../figure2/sst2/) và [QNLI](../../../figure2/qnli/).
- Figure 3 dùng [runner GPT-2](../../../figure3/gpt2_lm/) cho [WikiText-2](../../../figure3/wikitext2/) và [PTB](../../../figure3/ptb/).
- Nguồn của mã Mask-Tuning được ghi trong [PROVENANCE.md](third_party/mask_tuning/PROVENANCE.md).
