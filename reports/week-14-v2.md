# Báo cáo Tuần 14 (v2): InfoNCE so với SDM, tổng hợp kết quả cũ, dataset và insight research

> **Ngày:** 2026-11-04.
> **Run mới:** `data/runs/C1_true_lora4_infonce/` (`partition=centralized`, `loss=infonce`, LoRA r=4/alpha 8, cosine warmup 3, 30 epoch dự kiến, **đã chạy 27/30**).
> **Run đối chứng:** `data/runs/C1_true_centralized_lora4_20261309/` (cùng config nhưng loss SDM, 20/20 epoch).
> **Kết quả cũ:** `data/runs/B5_camera_lora4_v1_20262308/`, `data/runs/B5_camera_lora4_v2_20260709/`, `data/runs/r8/`, và `reports/week-14-lora-rank8.md`.
> **Research:** `reports/research-fl-peft-hypothesis.md`.
> **Nguồn số liệu:** `log.csv` và `args.json` của từng run, đọc trực tiếp bằng script. Không có số nào suy diễn ra.
> **Bản online có biểu đồ:** https://claude.ai/artifact/7w613irsiBFJ3osRZBdssV

---

## TL;DR

1. **InfoNCE kém SDM rõ rệt.** Ở cùng config centralized LoRA r=4, best R@1 của InfoNCE là **55.20** (epoch 3), của SDM là **58.85** (epoch 9). Sau đỉnh, InfoNCE giảm 6.6 điểm xuống **48.60**, còn SDM chỉ giảm 1.9 điểm. Kết quả này củng cố lựa chọn SDM-only.
2. **Run InfoNCE là centralized (1 client), không phải FL.** Nó cho phép so sánh hai loss, nhưng chưa nói được gì về FL.
3. **Kết quả cũ:** FL + LoRA trên split 15 camera bão hoà quanh **R@1 ≈ 57**. Tăng rank từ 4 lên 8 không cải thiện accuracy mà còn gấp đôi uplink.
4. **Dataset ICFG-PEDES:** mới có annotation, chưa có ảnh (ảnh lấy từ MSMT17), nên cần xin ý kiến cô.
5. **Research:** PEFT giải quyết cost của FL chứ không giải quyết non-IID. Em đề xuất tách hypothesis thành 3 tầng: privacy (động cơ), cost (H1), heterogeneity (H2).

---

## 1. Kết quả cũ (nhắc lại)

| Run | Setting | Loss | LR schedule | Round chạy | Best R@1 (round) | mAP tại best | Uplink / client / round |
|---|---|---|---|---|---|---|---|
| Centralized r=4 (`C1_true_centralized_lora4`) | 1 client | SDM | cosine | 20/20 | **58.85** (9) | 45.46 | – |
| FL r=8 (`r8`) | 15 client camera | SDM | cosine (bị gãy ở round 20) | 35/35 | 57.40 (35) | 44.91 | 3.75 MB |
| FL r=4 v1 (`B5_camera_lora4_v1`) | 15 client camera | SDM | constant | 34/50 | 57.05 (25) | 44.23 | 1.875 MB |
| FL r=4 v2 (`B5_camera_lora4_v2`) | 15 client camera | SDM | constant | 21/25 | 56.20 (20) | 43.30 | 1.875 MB |
| IRRA README "CLIP baseline" | centralized | chưa xác minh | – | – | 54.05 | – | – |

Cấu hình chung: LoRA trên Q, K, V, O của cả 2 encoder CLIP ViT-B/16, batch 64, lr 1e-4, seed 42, 1 local epoch.

- **Rank không phải nút thắt.** r=8 chỉ hơn r=4 0.35 điểm R@1 (7/2000 query, 1 seed). Hai run r=4 cùng seed đã lệch nhau tới 1.7 điểm ở round 15, nên mức chênh này là noise.
- **Capacity tăng thêm được dùng để fit dữ liệu cục bộ.** Train loss của r=8 thấp hơn ở 14/15 client, độ lệch loss giữa các client tăng (CV 0.213 so với 0.200), nhưng R@1 test không đổi.
- **Confound:** r=4 chạy lr constant, còn r=8 chạy cosine và bị resume với `--rounds` khác. Cần một run r=4 cosine 35 round để đối chứng sạch.
- **Rank 16:** báo cáo tuần trước có nhắc, nhưng trong `data/runs/` chưa có log của run r=16. Cần bổ sung log trước khi đưa số này vào báo cáo.
- **Baseline 54.05:** chưa xác minh cấu hình loss của dòng này trong README của IRRA, nên chưa mô tả nó là SDM hay InfoNCE.

---

## 2. Kết quả mới: InfoNCE so với SDM (centralized, LoRA r=4)

### 2.1 Cấu hình

Hai run giống hệt nhau, chỉ khác loss (`--loss`, flag mới thêm ở commit `b20b026`):

| | SDM | **InfoNCE** |
|---|---|---|
| `partition` | centralized (1 client) | centralized (1 client) |
| Dữ liệu train | 37,010 cặp ảnh–caption, 3,701 ID | như bên trái |
| LoRA | r=4, alpha 8, Q/K/V/O | như bên trái |
| Trainable params / uplink | 491,520 / 1.875 MB | như bên trái |
| lr | 1e-4, cosine, warmup 3, min ratio 0.01 | như bên trái |
| batch / temperature / seed | 64 / 0.02 / 42 | như bên trái |
| `persistent_optimizer` | True | True |
| Số epoch | 20/20 | **27/30** (chưa xong) |
| Thời gian / epoch | ≈ 430 s | ≈ 398 s |

`infonce_loss` (`experiments/clip_lora_fedavg/loss.py`) là contrastive loss của CLIP chỉ dùng đường chéo, tương ứng `compute_itc` của IRRA. Hàm này **bỏ qua pid**, nên các cặp cùng ID nằm ngoài đường chéo bị coi là negative.

### 2.2 R@1 theo epoch (%)

| Epoch | 1 | 2 | 3 | 4 | 5 | 8 | 9 | 10 | 15 | 20 | 25 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SDM | 42.65 | 50.75 | 52.55 | 55.50 | 54.15 | 58.15 | **58.85** | 57.00 | 57.55 | 56.95 | – | – |
| **InfoNCE** | 42.20 | 51.15 | **55.20** | 53.80 | 53.55 | 52.80 | 51.75 | 51.75 | 49.80 | 49.10 | 48.35 | 48.60 |

### 2.3 Các metric khác

| Metric (%) | SDM tại best (ep 9) | InfoNCE tại best (ep 3) | SDM cuối (ep 20) | InfoNCE cuối (ep 27) |
|---|---|---|---|---|
| R@1 | 58.85 | 55.20 | 56.95 | 48.60 |
| R@5 | 80.30 | 76.65 | 80.85 | 75.10 |
| R@10 | 89.15 | 85.25 | 88.70 | 84.65 |
| mAP | 45.46 | 42.15 | 45.42 | 40.53 |
| mINP | 23.29 | 20.64 | 23.93 | 21.35 |

### 2.4 Cách đọc

- **InfoNCE overfit sớm.** Train loss giảm đều từ 2.10 xuống 0.29 nhưng R@1 test bắt đầu giảm từ epoch 4. Đỉnh rơi đúng lúc lr vừa hết warmup (epoch 3, lr = 1e-4). Từ epoch 4 trở đi, InfoNCE nằm dưới cả CLIP baseline 54.05 của IRRA.
- **SDM không những cao hơn mà còn ổn định hơn.** Sau đỉnh, R@1 dao động quanh 57, còn mAP gần như không đổi (45.46 so với 45.42).
- **Giá trị loss không so sánh giữa hai run được** (SDM khoảng 8–21, InfoNCE khoảng 0.3–2.1), vì hai hàm loss có thang đo khác nhau.
- **3 epoch còn lại khó thay đổi kết luận:** ở epoch 27, lr đã xuống 4.0e-6.
- **Giả thuyết (chưa kiểm chứng):** lý do thường được nêu là InfoNCE coi các cặp cùng ID ngoài đường chéo là negative (false negative). Tuy nhiên, mỗi ID có trung bình 10 cặp ảnh–caption (37,010 / 3,701). Với batch 64 xáo ngẫu nhiên (`shuffle=True`), xác suất một dòng có cặp cùng ID trong batch chỉ khoảng 1 − (1 − 9/37009)^63 ≈ **1.5%** (ước tính). Vì vậy, khoảng cách 3.65 điểm có thể đến từ **hình dạng loss** (SDM dùng KL(p‖q)) nhiều hơn là từ nhãn ID. Run `--loss mpce` (giữ nhãn ID nhưng đảo chiều KL) sẽ tách được hai yếu tố này.
- **Hệ quả cho thesis:** kết quả củng cố lựa chọn SDM-only và cho ra dòng đầu tiên của bảng ablation loss. Mới có 1 seed, chỉ ở centralized, và chưa chạy InfoNCE trong FL.

---

## 3. Dataset ICFG-PEDES: cần xin ý kiến cô

Em mới có file annotation của ICFG-PEDES, chưa có ảnh, nên chưa tạo được bản chia FL để train.

- **Đã có:** `data/ICFG-PEDES/ICFG-PEDES.json`, gồm 54,522 ảnh–caption (34,674 train, 19,848 test), mỗi ảnh 1 caption.
- **Chưa có:** ảnh. Ảnh của ICFG-PEDES lấy từ MSMT17, không tải hay crawl trực tiếp được.
- **Vẫn chia theo camera được:** tên file có dạng MSMT17 (ví dụ `0627_010_05_0303afternoon_1591_0.jpg`), nên có thể đọc ra camera ID giống cách đã làm với RSTPReid. Em cần kiểm tra lại ý nghĩa từng trường trước khi dùng.

**Câu hỏi cho cô:**
1. Lab/cô có sẵn MSMT17 hoặc ICFG-PEDES bản đầy đủ ảnh không, hay em cần gửi đơn xin quyền tới tác giả?
2. Nếu chưa lấy được ICFG, em có nên chuyển sang CUHK-PEDES làm bộ thứ hai, hay tập trung hoàn thiện RSTPReid trước?

---

## 4. Insight từ research và cách áp dụng vào thesis

PEFT giải quyết chi phí của FL, không giải quyết non-IID. Vì vậy thesis nên coi cost là điều kiện để FL khả thi, còn non-IID theo camera là câu hỏi nghiên cứu chính.

| Insight | Bằng chứng | Áp dụng vào thesis |
|---|---|---|
| PEFT trong FL chủ yếu giảm cost | [FedCLIP](https://arxiv.org/abs/2302.13485), [PromptFL](https://arxiv.org/abs/2208.11625), [FFA-LoRA](https://arxiv.org/abs/2403.12313). Pipeline của mình: 1.88 MiB so với 573 MiB/client/round khi full fine-tune (×305) | Giữ làm **H1 (cost)**: LoRA giúp FL-TBPS khả thi, và đo khoảng cách so với centralized |
| PEFT không khử được non-IID, còn suy giảm mạnh hơn full FT khi heterogeneity tăng | [FedPETuning](https://arxiv.org/abs/2212.10025) Sec. 4.5, [SLoRA](https://arxiv.org/abs/2308.06522). Chủ yếu là NLP với label skew | **H2 (heterogeneity)**: chia theo camera tạo feature/domain skew trên một bài toán retrieval, chưa có nghiên cứu nào đo. Đây là khoảng trống thesis lấp được |
| Đã có FL cho TBPS | [FedSH](https://lab-ant.github.io/Papers/2024/FedSH_Towards_Privacy-Preserving_Text-Based_Person_Re-Identification.pdf) (IEEE TMM 2024), ResNet-50 + Bi-LSTM, không dùng CLIP/PEFT | Sửa claim thành "to our knowledge, first FL + PEFT + CLIP for TBPS", và trích FedSH làm prior work |
| Federated ReID giữ ID classifier ở client, chỉ aggregate backbone | [FedPav](https://arxiv.org/abs/2008.11560) | Lập luận "bỏ ID loss vì không average được" chưa chặt. Thêm ablation **SDM + local ID head**, uplink không đổi |
| Chia theo camera là kịch bản FL khó nhất | FedPav: Market-1501 R@1 từ 88.93 (centralized) xuống 61.13 (federated-by-camera) | Củng cố lý do chọn camera split. Pipeline của mình mất ít hơn nhiều (58.85 xuống 57.05) |
| LoRA với vanilla FedAvg bị bias: avg(B)·avg(A) ≠ avg(B·A) | FFA-LoRA Eq. 3 | Hướng cải thiện là FFA-LoRA, FLoRA, FedSA-LoRA, thay vì tăng rank |

**Trả lời câu hỏi của cô** (client học ảnh–text, server học ID, áp dụng theo zone):

- SDM không thuần ảnh–text, vì nó dùng nhãn ID để biết cặp nào cùng người trong batch. Thứ bị bỏ chỉ là ID classifier.
- Có ba thiết kế khả thi, xếp theo thứ tự nên thử:
  1. local ID head theo kiểu FedPav;
  2. global LoRA + zone LoRA, với 2 nhóm camera A/B đã thấy ở tuần 12;
  3. server học ID trên dữ liệu public (ví dụ CUHK-PEDES) rồi distill.
- Ràng buộc khi search theo zone: nếu mỗi zone encode gallery bằng adapter khác nhau thì embedding giữa các zone không so sánh trực tiếp được.

Chi tiết và độ tin cậy của từng nguồn xem trong `reports/research-fl-peft-hypothesis.md`.

---

## 5. Kế hoạch tuần tới

Ưu tiên là làm rõ vì sao SDM tốt hơn InfoNCE, rồi quay lại FL với một đối chứng sạch.

- [ ] Chạy centralized với `--loss mpce` (cùng config với run InfoNCE). MPCE giữ nhãn ID của SDM nhưng đảo chiều KL, nên tách được tác động của nhãn ID với tác động của hình dạng loss.
- [ ] Đếm số cặp cùng ID trong mỗi batch thật trong quá trình train, để kiểm tra giả thuyết false negative.
- [ ] Chạy FL r=4, cosine, 35 round liền một mạch (không đổi `--rounds` khi resume), để đối chứng sạch với r=8.
- [ ] Bổ sung log của run r=16 vào `data/runs/`, hoặc bỏ số r=16 khỏi báo cáo.
- [ ] Thêm FedSH vào `refs.bib` và viết lại hypothesis H1/H2 trong `01_intro.tex`.
- [ ] Nếu còn GPU: chạy ablation SDM + local ID head trong FL.
- [ ] Copy `log.csv` của run InfoNCE vào `paper/results/` nếu muốn đưa kết quả này vào paper.

**Câu hỏi cho buổi họp:**
1. Nguồn ảnh cho ICFG-PEDES (MSMT17) lấy ở đâu, hay có nên đổi sang CUHK-PEDES?
2. Cô có đồng ý tách hypothesis thành privacy (động cơ), cost (H1) và heterogeneity (H2) không?
3. Với câu hỏi "server học ID", cô muốn ưu tiên hướng local ID head hay global + zone LoRA?
