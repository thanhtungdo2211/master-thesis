# Tuần 14 (v2): bảng kết quả

Báo cáo đầy đủ: `reports/week-14-v2.md`

## 1. Kết quả cũ: FL + LoRA, RSTPReid chia theo 15 camera

| Run | Setting | LR | Round | Best R@1 (round) | mAP | Uplink/client/round |
|---|---|---|---|---|---|---|
| Centralized r=4 | 1 client | cosine | 20/20 | **58.85** (9) | 45.46 | – |
| FL r=8 | 15 camera | cosine* | 35/35 | 57.40 (35) | 44.91 | 3.75 MB |
| FL r=4 v1 | 15 camera | constant | 34/50 | 57.05 (25) | 44.23 | 1.875 MB |
| FL r=4 v2 | 15 camera | constant | 21/25 | 56.20 (20) | 43.30 | 1.875 MB |
| IRRA CLIP baseline | centralized | – | – | 54.05 | – | – |

## 2. Kết quả mới: InfoNCE so với SDM (centralized, LoRA r=4, chỉ khác loss)

**R@1 (%) theo epoch**

| Epoch | 1 | 2 | 3 | 4 | 5 | 8 | 9 | 10 | 15 | 20 | 25 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SDM | 42.65 | 50.75 | 52.55 | 55.50 | 54.15 | 58.15 | **58.85** | 57.00 | 57.55 | 56.95 | – | – |
| InfoNCE | 42.20 | 51.15 | **55.20** | 53.80 | 53.55 | 52.80 | 51.75 | 51.75 | 49.80 | 49.10 | 48.35 | 48.60 |

**Tất cả metric (%)**

| | SDM best (ep 9) | InfoNCE best (ep 3) | SDM cuối (ep 20) | InfoNCE cuối (ep 27) |
|---|---|---|---|---|
| R@1 | **58.85** | 55.20 | 56.95 | 48.60 |
| R@5 | 80.30 | 76.65 | 80.85 | 75.10 |
| R@10 | 89.15 | 85.25 | 88.70 | 84.65 |
| mAP | 45.46 | 42.15 | 45.42 | 40.53 |
| mINP | 23.29 | 20.64 | 23.93 | 21.35 |

- InfoNCE: đạt đỉnh ở epoch 3, sau đó giảm 6.6 điểm. SDM: đạt đỉnh ở epoch 9, sau đó giảm 1.9 điểm.
- Run InfoNCE là centralized (không phải FL), mới chạy 27/30 epoch, 1 seed.

## 3. Dataset ICFG-PEDES và CUHK-PEDES

| Dataset | Có | Chưa có |
|---|---|---|
| ICFG-PEDES | Annotation: 54,522 ảnh–caption (34,674 train / 19,848 test) | Ảnh (lấy từ MSMT17) |
| CUHK-PEDES | Annotation (nhãn ID + caption): 40,206 ảnh, 13,003 ID, 80,412 caption, mỗi ảnh 2 caption (34,054 train / 3,078 val / 3,074 test)* | Ảnh (gộp từ 5 bộ Re-ID: CUHK03, Market-1501, SSM, VIPeR, CUHK01) |

\* Số liệu theo công bố của bộ dữ liệu, chưa đếm lại từ file annotation.

## 4. Insight research → thesis

| Insight | Nguồn | Áp dụng vào thesis |
|---|---|---|
| PEFT giảm cost của FL (1.88 so với 573 MiB/client/round, ×305) | FedCLIP, PromptFL, FFA-LoRA | H1: cost |
| PEFT không khử non-IID | FedPETuning, SLoRA | H2: camera skew là câu hỏi nghiên cứu chính |
| Đã có FL cho TBPS (không dùng CLIP/PEFT) | FedSH (TMM 2024) | Claim: "first FL + PEFT + CLIP for TBPS" |
| ID head giữ ở client, không aggregate | FedPav | Ablation: SDM + local ID head |
| Chia theo camera là kịch bản khó nhất (Market-1501: 88.93 → 61.13) | FedPav | Mình chỉ mất 58.85 → 57.05 |

## 5. Tuần tới

1. Chạy `--loss mpce` (centralized)
2. Chạy FL r=4 cosine 35 round (compare với r=8)
3. Chạy ablation SDM + local ID head
4. Bổ sung log r=16
