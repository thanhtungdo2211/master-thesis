# Prompt bàn giao cho session viết paper FJCAI 2027

> Session training soạn ngày 07/12/2026. Copy toàn bộ phần dưới đường kẻ sang session viết báo.

---

Bạn là session **viết paper** cho hội thảo FJCAI 2027. Một session khác (session training) chạy thí nghiệm song song và cập nhật kết quả vào `paper/results/`. Hãy đọc kỹ toàn bộ prompt trước khi làm.

## 0. Quy tắc bắt buộc

1. **Không bịa số.** Mọi con số trong paper phải lấy từ một file trong `paper/results/`. Bảng kê file nằm ở `paper/results/README.md`; hãy đọc nó trước tiên. Số nào chưa có thì giữ `\todo{...}` hiển thị trong PDF, không đoán.
2. **Phân quyền file:**
   - Bạn sở hữu `paper/fjcai2027/`, `paper/scripts/gen_tables.py`, `paper/generated/` và `paper/refs.bib`.
   - Bạn **chỉ đọc**, không sửa: `paper/results/`, `experiments/`, `data/`, `research/`.
   - Khi commit chỉ `git add <đường dẫn của bạn>`. **Không** dùng `git add -A` hay `git add .`.
   - Chỉ commit hoặc push khi người dùng yêu cầu.
3. **Trích dẫn:** mọi `\cite` phải có trong `paper/refs.bib`. Muốn thêm entry thì dùng `fetch_bibtex.sh` của latex-document-skill (theo DOI hoặc arXiv), không viết bibtex từ trí nhớ.
4. **Code là chuẩn cho phần Method:**
   - Mô tả nào cũng phải kiểm lại với code.
5. **Baseline "CLIP baseline 54.05 R@1" trong README của IRRA:** chưa xác minh cấu hình loss. Không được mô tả nó là InfoNCE hay SDM. Bảng hiện tại `paper/generated/tab_vs_irra.tex` đang ghi "InfoNCE" ở dòng này, và đó là **sai quy tắc**, cần sửa.
6. Đọc `CLAUDE.md` ở thư mục gốc repo.

## 1. Hội thảo và định dạng

**Hội thảo:**
- FJCAI 2027 (Hội thảo KH Quốc gia về Trí tuệ nhân tạo), VKU Đà Nẵng, 8–9/4/2027.
- **Hạn full paper: 15/12/2026.** Review 15/01/2027, camera-ready 01/02/2027.
- Nộp qua CMT: https://cmt3.research.microsoft.com/FJCAI2027
- Track: computer vision & multimodal.

**Định dạng:**
- IEEEtran `[9pt, conference, a4paper, compsocconf]`, 2 cột, lề và header cố định, **không được sửa**.
- **6–8 trang**, viết **hoàn toàn bằng tiếng Anh** (thuyết trình được dùng tiếng Việt).
- **Mục tiêu: 6 trang nội dung, tham khảo tràn sang trang 7.** Bản này đưa thầy cô review trước nên càng gọn càng tốt.
  - Web không nói tài liệu tham khảo có tính vào 6–8 trang hay không. Viết như trên thì đủ trang dù hiểu theo cách nào.
  - Không viết quá 7 trang.
- Tiêu đề và abstract không có công thức hay ký tự đặc biệt (ghi chú có trong template).
- **"Không chỉnh sửa định dạng, header/footer, số trang"** (trích trang Submission). Template đặt sẵn `\abstractname` là "Tóm tắt" và `\IEEEkeywordsname` là "Từ khóa", dù bài viết bằng tiếng Anh. Hỏi người dùng có được đổi thành "Abstract" và "Index Terms" không; chưa có trả lời thì giữ nguyên.
- Phản biện kín, ít nhất 2 chuyên gia. Web không ghi single hay double-blind; template có khối tác giả nên giữ tên tác giả.
- Trên CMT, nên đặt mọi tác giả là "Corresponding author" để ai cũng nhận được thông báo.
- Bài phải là bản gốc, là một nghiên cứu hoàn chỉnh có mô hình, thực nghiệm và thảo luận. Bài được đăng phải có người trình bày tại hội thảo.
- Bài được in trong kỷ yếu có ISBN (NXB KH&KT). Một số bài tốt được giới thiệu sang tạp chí.
- Nguồn: https://fjcai.vn/submission/index.html và https://fjcai.vn/notifications/thong-bao-so-4/index.html

**Template** ở `paper/fjcai2027/template/` (xem `README.md` trong đó):
- `FJCAI2027_Template_LaTeX.tex` + `IEEEtran.cls` + `ex.jpg`: template **chính thức 2027**, dùng làm gốc.
- `lab_skeleton_FJCAI2026.tex`: khung của lab cho năm 2026. Header (Cần Thơ 2026) và class options đều sai. **Chỉ lấy** khối tác giả và các ghi chú hướng dẫn viết.

**Biên dịch:**
- Template cần package `vietnam` (vntex), máy local **chưa cài**.
- Cách cài: `sudo apt install texlive-lang-other`, hoặc `tlmgr install vntex`.
- Nếu chưa cài được thì tạm comment dòng đó để xem trước, nhưng bản nộp phải giữ nguyên template.
- Gợi ý đặt bài ở `paper/fjcai2027/main.tex` và build vào `paper/fjcai2027/build/`.

**Tác giả** (lấy từ skeleton): Thanh-Tung Do, Thi Ngoc Diep Do, Thanh-Hai Tran, School of Electrical and Electronic Engineering, Hanoi University of Science and Technology. **Hỏi người dùng hai điểm:**
- Dòng email trong skeleton có vẻ sai định dạng.
- `\thanks` tài trợ AFOSR có thật sự thuộc dự án này không.

## 2. Tài liệu nên đọc trước khi viết

| File | Lấy gì |
|---|---|
| `paper/results/README.md` | Bảng kê mọi file số liệu, protocol, cảnh báo |
| `research/fjcai-2027/2026-12-08-run-plan.md` (mục 2, 3, 5, 7) | Protocol, định nghĩa 3 kiểu chia, bảng kết quả, nhận xét chính |
| `experiments/clip_lora_fedavg/REPORT.md` | Thiết kế pipeline, phân biệt C1 với C1-true, lý do chọn LoRA và SDM |
| `research/weekly-reports/2026-11-25-week-15.md`, `research/weekly-reports/2026-12-02-week-15-brief.md` | Thống kê ICFG-PEDES và phân tích chia theo camera |
| `research/weekly-reports/2026-11-04-week-14-v2.md` | So sánh InfoNCE và SDM |
| `paper/main.tex`, `paper/sections/*.tex` | Báo cáo tiến độ cũ (12 trang, class article). Có thể tái dùng ý và câu, nhưng **số liệu trong đó dùng run LR constant cũ**, phải thay |
| `paper/scripts/gen_tables.py`, `paper/generated/*` | Script sinh bảng hiện tại, **đang dùng B5_v1 (LR constant) ghép với C1true (cosine)**, cần viết lại |

## 3. Phương pháp (đã kiểm với code)

**Mô hình:**
- CLIP ViT-B/16 (`openai/clip-vit-base-patch16`), đóng băng toàn bộ backbone.
- LoRA r=4, alpha=8 trên q,k,v,out_proj của **cả hai** encoder (96 module LoRA).
- **491,520 tham số train**, trong tổng 150,109,185 tham số mô hình (`args.json`: `trainable_params` và `total_params`).
- Uplink **1.875 MB/client/round** (fp32).

**Loss:**
- Chỉ dùng **SDM** (similarity distribution matching, theo IRRA), temperature cố định 0.02.
- Không dùng ID loss, vì classifier theo identity không tương thích với FedAvg khi identity rải trên nhiều client.
- Không dùng MLM, vì head quá nặng cho client.

**FL:**
- FedAvg (McMahan 2017), trọng số theo n_k (số caption của client). Toàn bộ client tham gia mỗi round (cross-silo: mỗi camera là một silo).
- Client không giữ trạng thái: AdamW (lr 1e-4, wd 0.02) được tạo mới mỗi round.
- Cập nhật LoRA được tổng hợp bằng cách lấy trung bình riêng A và B (kiểu FedIT). Đây là sai lệch đã biết vì avg(B)·avg(A) ≠ avg(BA); nêu như một hạn chế.
- LR được **server tính theo round**: warmup 3 round rồi cosine về 0.01×. Mọi client trong một round dùng chung LR, nên FL và centralized đi cùng một quỹ đạo LR.
- Gradient clipping 5.0, AMP fp16. Ảnh 384×128, text 77 token, batch 64, `drop_last`.
- 25 round × 1 local epoch. Seed 42.

**Centralized ("C1-true"):**
- 1 client giữ toàn bộ train set, vẫn LoRA r=4 + SDM, cùng lịch LR.
- Dùng một AdamW duy nhất suốt run (`--persistent_optimizer`). Mỗi round tương đương một epoch.

**Ba kiểu chia dữ liệu:**

| Kiểu | Định nghĩa | Đặc điểm |
|---|---|---|
| Non-IID (camera) | Mỗi camera là một client, 15 client | Lệch đặc trưng/domain cộng lệch số lượng; identity dùng chung giữa các camera |
| IID15 | Xáo trộn ngẫu nhiên theo **ảnh** (các caption của một ảnh đi cùng nhau), chia đều thành 15 client, seed 42 | Cùng số client, cùng dữ liệu |
| Centralized | 1 client | |

**Đánh giá:** truy vấn text sang ảnh trên test set chuẩn, báo R@1, R@5, R@10, mAP, mINP của mô hình global.

## 4. Kết quả có sẵn

Lấy số từ CSV, không chép tay từ bảng dưới. Bảng dưới chỉ để định hướng.

**Headline: báo số ở ROUND CUỐI.** `best.pt` được chọn trên test set, nên "best" là nhìn trộm test.

| Run (prefix file) | Dataset | Partition | R@1 | R@5 | R@10 | mAP | mINP | Loss cuối |
|---|---|---|---|---|---|---|---|---|
| `B5c_` | RSTPReid | camera | 53.40 | 75.20 | 83.95 | 41.51 | 20.16 | 16.43 |
| `B3_` | RSTPReid | IID15 | **\todo, đang chạy** | | | | | |
| `C1true_` | RSTPReid | centralized, **20 epoch** | 56.95 | 80.85 | 88.70 | 45.42 | 23.93 | 8.07 |
| `I5_` | ICFG-PEDES | camera | 41.80 | 62.47 | 70.72 | 23.60 | 3.40 | 8.88 |
| `I3_` | ICFG-PEDES | IID15 | 37.12 | 57.83 | 66.39 | 20.24 | 2.67 | 9.55 |
| `IC1true_` | ICFG-PEDES | centralized | 53.91 | 73.48 | 80.61 | 30.89 | 5.18 | 2.86 |

**Lưu ý:**
- `C1true` của RSTP chỉ chạy 20 epoch (cosine trên 20), không phải 25 như IC1true. Cần ghi rõ trong caption hoặc footnote.
- ICFG eval mỗi 5 round, RSTP eval mỗi round.
- B5c và B3 đều từng bị ngắt và được resume từ checkpoint. Log vẫn sạch; không cần nhắc trong paper.

**Ablation phụ (khác protocol, chỉ dùng làm quan sát, phải nêu điểm khác):**
- **Lịch LR:**
  - `B5_v1_log.csv` (FL camera, LR constant) đạt R@1 57.05 ở round 25. B5c (cosine) đạt 53.40.
  - Tổng hệ số LR trong 25 round: cosine 12.6, constant 25.
  - Nhiễu giữa 2 lần chạy cùng seed (`B5_v1` và `B5_v2`, chênh do GPU không tất định): 0.2–1.7 R@1 ở các round 5–20.
- **Loss** (centralized RSTP, 30 epoch cosine):
  - SDM đạt đỉnh 58.85 (`C1true_log.csv`, 20 epoch).
  - InfoNCE (`C1true_infonce_log.csv`) đạt đỉnh 55.20 ở epoch 3 rồi tụt còn 48.60.
  - MPCE (`C1true_mpce_log.csv`) đạt đỉnh 55.70 rồi còn 49.0.
  - SDM vừa cao hơn vừa ổn định hơn.
- **Rank:** `B5c_r8_log.csv`, FL camera với r=8 (983,040 tham số), 35 round, đạt 57.40 ở round 35. Số round khác 25 nên không so thẳng với B5c.
- **Tham chiếu ngoài:** run IRRA của nhóm (`irra_rstp_*`): full fine-tune, sdm+id+mlm, lr 1e-5, 60 epoch. Chỉ là mốc tham khảo, không phải baseline centralized.

**Thống kê partition:** dùng `partition_stats*.json` cho bảng dữ liệu.

| Dataset / partition | Ảnh mỗi client | CV |
|---|---|---|
| RSTP camera | 56 – 3,265 | 0.851 |
| ICFG camera | 190 – 8,095 | 1.060 |
| RSTP IID15 | 1,233 – 1,234 | ≈0 |
| ICFG IID15 | 2,311 – 2,312 | ≈0 |

Mỗi bộ có 15 client. Số step mỗi round giữa camera và IID khớp nhau (RSTP 571 và 570, ICFG 534 và 540), tức tổng compute bằng nhau.

## 5. Các phát hiện và cách viết (một seed: viết là "observation", không viết "proof")

1. **Chi phí của FL ở cùng ngân sách 25 round** (lấy centralized trừ FL camera): RSTP khoảng 3.5 R@1, ICFG khoảng 12 R@1.
   - FL chưa hội tụ (loss FL khoảng 16 so với centralized khoảng 8, ICFG 8.9 so với 2.9). Vì vậy khoảng cách này là **cận trên** ở ngân sách truyền thông cố định, không phải giới hạn của FL.
   - Khoảng cách phụ thuộc kích thước và độ khó của bộ dữ liệu. Không được viết "FL gap nhỏ" chung chung.
2. **Non-IID theo camera không làm hại, thậm chí tốt hơn IID:**
   - ICFG: camera 41.80, IID 37.12. RSTP: chờ B3; lúc round 19 B3 đạt 49.75, còn B5c ở round 19 là 53.50, nhưng chỉ dùng số cuối của B3 khi có.
   - Đã kiểm tra không phải bug: args, độ phủ partition, step/round và LR đều khớp.
   - **Giả thuyết** (chưa kiểm chứng bằng run riêng): số bước local tuần tự có trọng số FedAvg mỗi round. ICFG: camera 76.3, IID 36.0, centralized khoảng 541. RSTP: camera 66.0, IID khoảng 38.
   - Lý do: chia theo camera tạo client lớn, client lớn vừa đi nhiều bước hơn vừa có trọng số lớn hơn khi tổng hợp. Thứ tự hiệu năng IC1 > I5 > I3 khớp đúng thứ tự số bước.
   - Giả thuyết đối thủ đã có dữ liệu phản bác một phần: thành phần batch (batch cùng camera có nhiều cặp cùng ID hơn, 0.071 so với 0.020 mỗi mẫu). Centralized có batch ngẫu nhiên (0.020) nhưng lại tốt nhất, nên giả thuyết này yếu đi.
   - Việc chạy kiểm chứng (IID với 7 client) **không được làm**, nên phải ghi vào limitations hoặc future work.
3. **Lịch LR quan trọng với FL:** cosine phù hợp với centralized (hội tụ sau vài epoch) nhưng kìm FL khi số round cố định (B5 v1 so với B5c, mục 4). Nên nêu như một bài học thực hành; chỉ có một seed.
4. **Chọn loss:** SDM tốt hơn InfoNCE và MPCE, và ổn định hơn sau đỉnh (centralized). Điều này củng cố lựa chọn SDM-only cho FL.
5. **Chi phí truyền thông:**
   - 1.875 MB/client/round.
   - Gửi toàn bộ CLIP ViT-B/16 thì khoảng 150.1M × 4 byte ≈ 573 MB, tức khoảng **305 lần** nhiều hơn. Tính từ `total_params` và `trainable_params` trong `args.json`, và ghi rõ phép tính.
   - Tổng uplink sau 25 round với 15 client: xem cột `cum_uplink_MB` (B5c: 703.1 MB).

## 6. Đề xuất framing và đóng góp (người dùng **chưa chốt**, hãy xác nhận với họ)

Paper dạng **benchmark + empirical study**, không đề xuất phương pháp mới:

- **C1.** Nghiên cứu đầu tiên (cần kiểm chứng) kết hợp FL + PEFT (LoRA) + CLIP cho text-based person search.
  - **Trước khi viết chữ "first" phải tìm lại arXiv và Google Scholar**, với các từ khóa như "federated text-based person search", "federated text-to-image person retrieval", "federated CLIP LoRA person re-identification".
  - Nếu có công trình trước đó thì đổi thành "among the first" hoặc nêu điểm khác biệt.
- **C2.** Một protocol non-IID **tự nhiên** theo camera trên RSTPReid và ICFG-PEDES, kèm đối chứng IID (cùng số client, cùng compute) và centralized (cùng LoRA, loss và lịch LR). Mục đích là tách riêng chi phí của non-IID và chi phí của FL.
- **C3.** Chi phí truyền thông thấp: 0.33% tham số, 1.875 MB/round, ít hơn khoảng 305 lần so với full model. Kèm phân tích khoảng cách FL so với centralized phụ thuộc bộ dữ liệu ở ngân sách cố định.
- **C4.** Phân tích thực nghiệm: non-IID theo camera không gây hại (giả thuyết số bước local), độ nhạy với lịch LR, và lựa chọn loss (SDM).

## 7. Gợi ý cấu trúc (6 trang nội dung + tham khảo)

Font 9pt, hai cột, nên 6 trang chứa khá nhiều. Hãy giữ gọn để thầy cô dễ review.

**Phân bổ trang:**

| Phần | Số trang |
|---|---|
| Tiêu đề, abstract (≤150 từ), Intro | ~1 |
| Related work | ~0.5 |
| Method, kèm 1 hình pipeline | ~1 |
| Setup, kèm bảng partition | ~0.75 |
| Results và analysis (1 bảng chính, 1 hình đường R@1, 1 bảng ablation gộp) | ~2 |
| Limitations và conclusion | ~0.5 |
| Tham khảo (~20–25 mục) | sang trang 7 |

**Tối đa:** 3 bảng và 2 hình. Các ablation (LR, loss, rank) gộp vào một bảng.

1. **Introduction:** TBPS cần nhiều dữ liệu camera nhạy cảm về quyền riêng tư, nên cần FL. Nhưng full fine-tune CLIP thì chi phí truyền thông quá lớn, nên dùng PEFT. Câu hỏi nghiên cứu; danh sách đóng góp.
2. **Related work:** TBPS (IRRA, UP-Person, DM-Adapter... đã có trong `refs.bib`), FL với non-IID (FedAvg, FedProx, SCAFFOLD), FL + PEFT (FedIT, FFA-LoRA...), FL cho person re-ID (FedReID...).
3. **Method:** hình pipeline (client với CLIP đóng băng + LoRA, server FedAvg), loss SDM, lịch LR phía server.
4. **Experimental setup:** dataset và bảng partition (mục 4), protocol, 3 setting, metric, phần cứng (Colab T4).
5. **Results:**
   - Bảng chính: 2 dataset × 3 setting × 5 metric.
   - Hình: đường R@1 theo round (RSTP: B5c, B3, C1true; ICFG: I5, I3, IC1true).
   - Bảng hoặc dòng về truyền thông.
6. **Analysis / ablation:** non-IID và IID (số bước local), lịch LR, loss, rank (nếu còn chỗ).
7. **Limitations:**
   - một seed;
   - không tune siêu tham số riêng cho FL;
   - chưa có FedProx/SCAFFOLD và các cách tổng hợp LoRA tốt hơn;
   - giả thuyết số bước chưa có run kiểm chứng;
   - chưa có CUHK-PEDES;
   - FL chưa hội tụ trong 25 round;
   - C1true của RSTP chạy 20 epoch.
8. **Conclusion.**

## 8. Việc cụ thể cần làm

1. Đọc các file ở mục 2. Hỏi người dùng để chốt framing (mục 6), email và `\thanks`.
2. Viết lại `paper/scripts/gen_tables.py` để sinh bảng **từ các run cosine** (`B5c`, `B3`, `C1true`, `I5`, `I3`, `IC1true`):
   - lấy số ở round cuối;
   - nếu file `B3_log.csv` chưa có thì sinh `\todo{B3}`.
   - Bỏ cặp ghép B5_v1 với C1true trong `tab_flgap`. Sửa nhãn "InfoNCE" ở dòng CLIP baseline trong `tab_vs_irra`.
3. Dựng `paper/fjcai2027/main.tex` từ template 2027, rồi viết từng phần.
4. Tìm tài liệu và kiểm chứng claim "first". Thêm bib bằng `fetch_bibtex.sh`.
5. Biên dịch và kiểm tra: số trang trong khoảng 6–8, không có `\todo` sót (trừ B3 nếu chưa có), không có cite thiếu.

## 9. Cập nhật từ session training

Khi B3 xong, session training sẽ:
- thêm `paper/results/B3_log.csv`, `B3_client_loss.csv` và `B3_args.json`;
- cập nhật `paper/results/README.md`;
- gửi một tin nhắn cập nhật qua người dùng.

Khi nhận được, chạy lại `gen_tables.py` và thay các `\todo{B3}`. Kiểm tra lại câu về "non-IID so với IID trên RSTP" sao cho khớp với số thật.
