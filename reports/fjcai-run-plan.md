# Kế hoạch chạy thí nghiệm cho paper FJCAI 2027

> Viết ngày 2026-12-06. Hạn nộp full paper: **15/12/2026**.
> Notebook: `experiments/notebooks/clip_lora_fedavg_colab.ipynb`, mục **13. FJCAI 2027 paper runs**.

## 1. Mục tiêu

Mỗi bộ dữ liệu cần 3 run: **FL non-IID**, **FL IID** và **centralized**. Ba run dùng chung toàn bộ siêu tham số, chỉ khác cách chia dữ liệu. Nhờ vậy tách được hai khoảng cách:

- **Chi phí của non-IID** = FL IID − FL non-IID (cùng là FL, chỉ khác partition)
- **Chi phí của FL** = centralized − FL IID (cùng phân phối dữ liệu, chỉ khác có FL hay không)

## 2. Protocol chung (bắt buộc giống nhau ở mọi run)

| Tham số | Giá trị | Flag |
|---|---|---|
| Backbone | CLIP ViT-B/16 (`openai/clip-vit-base-patch16`), đóng băng | mặc định |
| PEFT | LoRA r=4, alpha=8 (scale 2.0), trên q,k,v,out_proj của cả 2 encoder | `--tuning lora --lora_rank 4 --lora_alpha 8` |
| Tham số train | 491,520 (1.875 MB fp32 mỗi client mỗi round) | |
| Loss | SDM | mặc định `--loss sdm` |
| Round × local epoch | 25 × 1 | `--rounds 25 --local_epochs 1` |
| Batch | 64 | `--batch_size 64` |
| LR | 1e-4, cosine tính ở server theo round, warmup 3 round, min ratio 0.01 | `--lr 1e-4 --lr_schedule cosine --warmup_rounds 3` |
| Weight decay, temperature | 0.02, 0.02 | mặc định |
| Ảnh, text | 384×128, 77 token | mặc định |
| Client mỗi round | tất cả (fraction 1.0) | mặc định |
| Seed | 42 | mặc định |
| AMP | bật | mặc định |

**Không dùng** run nào không có `lr_schedule` trong `args.json`. Những run đó chạy bằng code trước commit `1b85ddf` (2026-09-21), dùng LR constant.

## 3. Ba kiểu chia dữ liệu

| Kiểu | Định nghĩa | Flag |
|---|---|---|
| **Non-IID** | RSTPReid, ICFG-PEDES: mỗi **camera** là 1 client (15 client), tức feature/domain skew + quantity skew, identity dùng chung giữa các camera. CUHK-PEDES: mỗi **bộ Re-ID nguồn** là 1 client (5 client: SSM, Market, CUHK03, CUHK01, VIPeR), tức domain skew + identity hoàn toàn tách rời | `--partition camera` / `--partition_file .../partition.json` |
| **IID** | Xáo trộn ngẫu nhiên các **ảnh** (giữ tất cả caption của 1 ảnh trong cùng client), chia đều cho **đúng số client của bản non-IID** (15 / 15 / 5), seed 42 | `--partition iid --num_clients 15` / `--partition_file` |
| **Centralized** | 1 client giữ toàn bộ train set. **Vẫn là LoRA r=4 + SDM** với cùng LR schedule, nên chỉ khác bản FL ở việc không chia dữ liệu và không có FedAvg. Dùng `--persistent_optimizer` (1 AdamW xuyên suốt) để giống train non-FL thông thường | `--partition centralized --persistent_optimizer` |

Thống kê partition (từ `data/*_fl_*/partition_stats.json`; số của RSTPReid camera lấy từ `reports/week-15-brief.md`):

| Dataset | Partition | #Client | Ảnh/client min–max | CV | Step/round | ID chỉ ở 1 client |
|---|---|---|---|---|---|---|
| RSTPReid | camera | 15 | 56 – 3,265 | 0.851 | 571 | 0.2% |
| RSTPReid | iid15 | 15 | 1,233 – 1,234 | 0 | 570 | 0% |
| ICFG-PEDES | camera | 15 | 190 – 8,095 | 1.060 | 534 | 1.3% |
| ICFG-PEDES | iid15 | 15 | 2,311 – 2,312 | 0 | 540 | 0% |
| CUHK-PEDES | source | 5 | 1,056 – 19,892 | 0.983 | 1,063 | 100% |
| CUHK-PEDES | iid5 | 5 | 6,810 – 6,811 | 0 | 1,060 | 9.3% |

Số step mỗi round của IID và non-IID gần bằng nhau, nên compute của hai bản đã khớp. Mỗi round centralized cũng tương đương một epoch.

## 4. Danh sách run

| ID | Dataset | Partition | Trạng thái | Out dir trên Drive (`/content/drive/MyDrive/runs/...`) | Ước tính* |
|---|---|---|---|---|---|
| B5c | RSTPReid | camera | **xong** 07/12 (`data/runs/B5_camera_lora4-20260712`, resume 1 lần ở round 4) | `cosine/B5_camera_lora4` | 3.3h |
| B3 | RSTPReid | iid15 | **xong** 07/12 (resume 1 lần ở round 7) | `cosine/B3_iid_lora4` | ~3h |
| C1-true | RSTPReid | centralized | xong (`data/runs/C1_true_centralized_lora4_20261309`, **20** epoch) | | |
| I5 | ICFG-PEDES | camera | xong (`data/runs/I5_camera_lora4`) | | |
| I3 | ICFG-PEDES | iid15 | **xong** 07/12 (`data/runs/I3_iid15_lora4`) | `icfg/I3_iid15_lora4` | ~3h |
| IC1-true | ICFG-PEDES | centralized | **xong** 07/12 (`data/runs/IC1_true_centralized_lora4`) | `icfg/IC1_true_centralized_lora4` | ~3h |
| I3b | ICFG-PEDES | iid7 | **bỏ** (người dùng chốt 07/12: đủ run cho paper) | | |
| K5 / K3 / KC1-true | CUHK-PEDES | source / iid5 / centralized | **bỏ cho paper 15/12** | `cuhk/...` | ~5h mỗi run |

\* Ước tính dựa trên I5: 10,373 s cho 25 round × 534 step, khoảng 0.66 s/step kể cả eval, với cùng loại GPU. CUHK có khoảng 1,060 step/round, tức gấp đôi. Tổng cộng khoảng **27 giờ GPU**.

**Thứ tự ưu tiên:** I3 → B3 → B5c → IC1-true → K5 → K3 → KC1-true.
Bốn run đầu đủ cho 2 bộ dữ liệu. Ba run CUHK chạy được tới đâu thì đưa vào paper tới đó.

**Lưu ý về C1-true của RSTPReid:** run này dùng 20 epoch, các run mới dùng 25. Đường R@1 của nó đã phẳng từ khoảng epoch 8, nên mình giữ lại và ghi rõ trong paper. Nếu còn GPU thì chạy lại 25 epoch cho đồng bộ (~3h).

**Eval:** `--eval_every 1` cho RSTPReid và CUHK-PEDES vì test set nhỏ, cho phép tính giá trị trung bình khi đã hội tụ. `--eval_every 5` cho ICFG-PEDES (19,848 × 19,848).

## 5. Vì sao cần centralized LoRA riêng, không dùng luôn run IRRA

Run IRRA đang có (`data/irra_rtsp/configs.yaml`) khác pipeline của mình ở **3 điểm cùng lúc**:

| | IRRA (`data/irra_rtsp`) | Centralized LoRA của mình |
|---|---|---|
| Tuning | full fine-tune (~195M tham số) | LoRA r=4 (0.49M) |
| Loss | `sdm+id+mlm` | chỉ SDM |
| LR / epoch | 1e-5, cosine, warmup 5, 60 epoch | 1e-4, cosine, warmup 3, 20–25 epoch |
| Dataset | chỉ RSTPReid | cả 3 bộ |

Nếu so FL LoRA thẳng với IRRA thì không tách được chênh lệch do FL, do LoRA hay do loss. IRRA chỉ dùng làm mốc tham khảo trong bảng so sánh với các công trình trước.

## 6. Kiểm tra sau mỗi run

1. Tải thư mục run về `data/runs/<ID>/`.
2. Kiểm tra `args.json` khớp protocol ở mục 2. Cell 13z trong notebook tự kiểm tra.
3. Đủ 25 dòng trong `log.csv`, có cột `lr`.


## 7. Kết quả và chốt phạm vi (cập nhật 07/12/2026)

**Chốt:** paper dùng 6 run chính (RSTPReid và ICFG-PEDES, mỗi bộ gồm camera, IID15 và centralized). Không chạy I3b, không chạy CUHK-PEDES. Số liệu và bảng kê file: `paper/results/README.md`.

Số ở round cuối (lấy từ `paper/results/*_log.csv`):

| Run | R@1 | R@5 | R@10 | mAP | mINP | Loss cuối |
|---|---|---|---|---|---|---|
| B5c RSTP camera (r25) | 53.40 | 75.20 | 83.95 | 41.51 | 20.16 | 16.43 |
| B3 RSTP IID15 (r25) | 49.80 | 74.00 | 82.90 | 38.44 | 18.08 | 15.56 |
| C1-true RSTP centralized (r20) | 56.95 | 80.85 | 88.70 | 45.42 | 23.93 | 8.07 |
| I5 ICFG camera (r25) | 41.80 | 62.47 | 70.72 | 23.60 | 3.40 | 8.88 |
| I3 ICFG IID15 (r25) | 37.12 | 57.83 | 66.39 | 20.24 | 2.67 | 9.55 |
| IC1-true ICFG centralized (r25) | 53.91 | 73.48 | 80.61 | 30.89 | 5.18 | 2.86 |

**Nhận xét chính** (mới có 1 seed):

1. **IID thấp hơn camera** trên cả hai bộ: ICFG 37.12 so với 41.80, RSTP 49.80 so với 53.40. Đã kiểm tra, không phải bug: args, độ phủ partition, step/round và quỹ đạo LR đều khớp.
   Giải thích hợp lý nhất: số bước local tuần tự có trọng số FedAvg trong mỗi round. ICFG: camera 76.3 bước, IID15 36.0, centralized khoảng 541. RSTP: camera 66.0, IID15 38.0.
   Với non-IID theo camera, các client lớn vừa đi nhiều bước hơn vừa có trọng số lớn hơn. Thứ tự IC1 > I5 > I3 khớp đúng thứ tự số bước. Run I3b dùng để kiểm chứng điều này đã bị bỏ, nên trong paper đây là **giả thuyết**.
2. **Khoảng cách FL so với centralized** ở 25 round cosine: RSTP 3.55 R@1 (C1-true r20 so với B5c r25), ICFG 12.1 R@1. Đây là so sánh ở **cùng ngân sách truyền thông**, và FL chưa hội tụ (loss FL khoảng 16 so với centralized khoảng 8). Vì vậy khoảng cách này là cận trên.
3. **Lịch LR:** bản camera dùng LR constant (B5 v1) đạt 57.05 R@1 ở round 25, còn cosine (B5c) đạt 53.40. Tổng hệ số LR của cosine trong 25 round là 12.6 so với 25. Lịch cosine hợp với centralized nhưng kìm FL khi ngân sách round cố định.
   Nhiễu giữa 2 lần chạy cùng seed (v1 và v2) là 0.2–1.7 R@1.
4. **Loss** (centralized RSTP, 30 epoch): SDM tốt nhất ở 58.85. InfoNCE đạt đỉnh 55.20 rồi giảm còn 48.60, MPCE đạt đỉnh 55.70 rồi còn 49.0.
   **Rank:** FL camera với r=8 đạt 57.40 ở r35, nhưng lịch LR bị gãy ở r20 (19 round đầu dùng horizon 50, sau đó resume với 35), nên chỉ là quan sát phụ.
