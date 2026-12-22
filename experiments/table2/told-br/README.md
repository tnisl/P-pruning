# Table 2 — ToLD-Br

Phân loại độc tính với XLM-R-base, seed 42. Chạy từ thư mục gốc P-pruning để tạo job cục bộ.

~~~powershell
python experiments/shared/uit_vsfc/prepare.py --username phamthinhzoro --experiment table2 --dataset told-br --backbone xlmr-base --seed 42
~~~

Đổi tên tài khoản nếu cần. Khi muốn chạy trên Kaggle, dùng lệnh sau.

~~~powershell
kaggle kernels push -p experiments/table2/told-br/jobs/told-br-table2-xlmr-base-seed42 --accelerator NvidiaTeslaT4
~~~
