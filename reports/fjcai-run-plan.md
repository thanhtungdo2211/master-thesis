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
| B5c | RSTPReid | camera | **cần chạy** | `cosine/B5_camera_lora4` | ~3h |
| B3 | RSTPReid | iid15 | **cần chạy** | `cosine/B3_iid_lora4` | ~3h |
| C1-true | RSTPReid | centralized | có rồi (`data/runs/C1_true_centralized_lora4_20261309`, **20** epoch) | | |
| I5 | ICFG-PEDES | camera | có rồi (`data/runs/I5_camera_lora4`) | | |
| I3 | ICFG-PEDES | iid15 | **cần chạy** | `icfg/I3_iid15_lora4` | ~3h |
| IC1-true | ICFG-PEDES | centralized | **cần chạy** | `icfg/IC1_true_centralized_lora4` | ~3h |
| K5 | CUHK-PEDES | source | **cần chạy** | `cuhk/K5_source_lora4` | ~5h |
| K3 | CUHK-PEDES | iid5 | **cần chạy** | `cuhk/K3_iid5_lora4` | ~5h |
| KC1-true | CUHK-PEDES | centralized | **cần chạy** | `cuhk/KC1_true_centralized_lora4` | ~5h |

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
