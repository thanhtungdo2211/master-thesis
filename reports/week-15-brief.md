# Tuần 15: ICFG-PEDES cho FL (bảng)

Báo cáo đầy đủ / speaker notes: `reports/week-15.md`

## 1. ICFG-PEDES so với RSTPReid

|                            | RSTPReid                           | ICFG-PEDES                                 |
| -------------------------- | ---------------------------------- | ------------------------------------------ |
| Nguồn ảnh                  | MSMT17                             | MSMT17                                     |
| Số camera                  | 15                                 | 15                                         |
| Tổng ảnh                   | 20,505                             | **54,522** (×2.7)                          |
| Tổng ID                    | 4,101                              | 4,102                                      |
| Ảnh/ID                     | 5.0                                | **13.3**                                   |
| Caption/ảnh                | 2                                  | 1                                          |
| Từ/caption (trung bình)    | 25.8                               | **34.9** (+35%)                            |
| Token CLIP/caption (train) | 32.3                               | **41.9** (+30%)                            |
| Caption > 77 token (train) | 7 (0.02%)                          | 24 (0.07%)                                 |
| Train                      | 18,505 ảnh / 3,701 ID              | 34,674 ảnh / 3,102 ID                      |
| Val                        | 1,000 ảnh / 200 ID                 | **không có**                               |
| Test                       | 1,000 ảnh / 2,000 caption / 200 ID | **19,848 ảnh / 19,848 caption / 1,000 ID** |

## 2. Camera ICFG/RSTP

| Camera | RSTP ảnh | RSTP ID | RSTP ảnh/ID | ICFG ảnh | ICFG ID | ICFG ảnh/ID |
|---|---|---|---|---|---|---|
| 1 | 3,071 | 2,421 | 1.27 | 8,095 | 2,222 | 3.64 |
| 5 | 2,504 | 2,208 | 1.13 | 6,087 | 1,984 | 3.07 |
| 14 | 3,265 | 2,307 | 1.42 | 5,973 | 1,913 | 3.12 |
| 7 | 2,045 | 1,968 | 1.04 | 3,478 | 1,715 | 2.03 |
| 13 | 1,521 | 1,360 | 1.12 | 3,006 | 801 | 3.75 |
| 11 | 1,820 | 1,393 | 1.31 | 2,476 | 814 | 3.04 |
| 15 | 999 | 952 | 1.05 | 1,326 | 634 | 2.09 |
| 12 | 1,187 | 1,105 | 1.07 | 1,051 | 598 | 1.76 |
| 10 | 410 | 228 | 1.80 | 918 | 182 | 5.04 |
| 6 | 388 | 370 | 1.05 | 726 | 247 | 2.94 |
| 8 | 297 | 290 | 1.02 | 395 | 165 | 2.39 |
| 3 | 313 | 307 | 1.02 | 379 | 168 | 2.26 |
| 9 | 115 | 114 | 1.01 | 308 | 112 | 2.75 |
| 4 | 514 | 503 | 1.02 | 264 | 127 | 2.08 |
| 2 | 56 | 53 | 1.06 | 190 | 35 | 5.43 |

## 3. Partition camera

| Chỉ số | RSTPReid | ICFG-PEDES |
|---|---|---|
| Ảnh/client min – max | 56 – 3,265 (×58.3) | 190 – 8,095 (×42.6) |
| CV (std/mean) | 0.851 | **1.060** |
| Top-3 camera: % data | 47.8% | 58.1% |
| Top-3 camera: % trọng số hiệu dụng (n·S) | 67.2% | **81.4%** |
| Camera nhỏ nhất: % trọng số hiệu dụng | 0.00% (cam 2) | 0.01% (cam 2) |
| Step/round (B=64) | 571 | 534 |
| Caption bị `drop_last` | 466 (1.26%) | 496 (1.43%) |
| Số camera/ID (trung bình) | 4.21 | 3.78 |
| ID chỉ ở 1 camera | 0.2% | 1.3% |

**Cấu trúc 2 cụm camera (containment matrix):**

| Nhóm | RSTPReid | ICFG-PEDES |
|---|---|---|
| A | 1, 3, 5, 7, 14, 15 | 1, 3, 5, 7, 14, 15 |
| B | 2, 6, 8, 9, 10, 11, 12, 13 | 2, 6, 8, 10, 11, 12, 13 |
| Cầu nối | 4 | 4, 9 |

## 4. `iid` và `time`?

| Partition | #Client | CV | ID chỉ ở 1 client | Mục đích | Đã có ai làm? | Đề xuất |
|---|---|---|---|---|---|---|
| `camera` | 15 | 1.060 | 1.3% | Kết quả chính | Có: "federated-by-camera" trong benchmark FedReID | **Chạy (chính)** |
| `iid` | 15 | 0.000 | 0.0% | Tách ảnh hưởng của non-IID khỏi FL | Đối chứng chuẩn của FL | **Nên chạy** |
| `time` (sáng/trưa/chiều) | 3 | 0.143 | **99.8%** | ID tách rời, size cân bằng | Chưa tìm thấy paper chia FL theo buổi chụp | Tuỳ chọn (ablation) |
