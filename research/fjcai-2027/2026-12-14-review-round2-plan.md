# FJCAI 2027: kế hoạch sửa theo góp ý vòng 2 của cô Hải (14/12/2026)

Hạn: **CMT khóa lúc 14:59 ngày 16/12/2026.** Trước giờ đó phải cập nhật PDF, title và abstract trên CMT (cô nhắc).

Nguồn:
- Comment chat của cô Hải tối 14/12.
- Bản cô sửa trên Overleaf: `FJCAI2027_LORA_PersonSearch-20261412.zip` (Downloads).
- Mẫu đoạn "Problem formulation" cô gửi.

## 0. Cô đã sửa gì trên Overleaf

Theo `scripts/pull_overleaf.py`: 4 file section và `main.tex` được sửa trên Overleaf. Repo chưa đổi gì kể từ lần upload, nên không có conflict.

| File | Cô sửa |
|---|---|
| `main.tex` | Title mới: *Federated Text-Based Person Search via Per-Camera LoRA Fine-Tuning of CLIP* |
| `00_abstract.tex` | Viết lại toàn bộ (195 từ, 1.544 ký tự, vừa ô 2.000 ký tự của CMT). Hướng mới: random partition chỉ là mô phỏng, camera partition mới sát triển khai thực tế, nhấn mạnh tính khả thi và tầm quan trọng của việc đánh giá thực tế |
| `01_intro.tex` | Viết lại 5 đoạn và 3 contribution theo luồng: TBPS + CLIP ⇒ FL + LoRA ⇒ khoảng trống (FL thường chia random, không giống camera thật) ⇒ nghiên cứu này ⇒ kết quả. Intro cũ được giữ lại dưới dạng comment |
| `03_method.tex` | Đổi `\textbf{Problem setting.}` thành `\subsection{Problem statement.}` |
| `04_setup.tex` | Đổi `Partitions` thành `Data partitions` |

Bản cô sửa build ra **7 trang** (Conclusion ở trang 6). Giới hạn là 8 trang, nên còn khoảng 1 trang cho phần thêm mới.

## 1. Tư tưởng chung cô yêu cầu (áp cho toàn bài)

> "investigation of LoRA for CLIP on FL framework with real camera data streams"

- Bài **không đề xuất phương pháp mới**. Bài khảo sát một tình huống triển khai FL thực tế cho TBPS với dữ liệu đến từ các luồng camera.
- **Không khẳng định camera tốt hơn hay kém hơn random.** Chỉ đưa ra insight: khi triển khai thực tế thì kết quả thế nào, và vì sao.
- **Camera ≠ client.** Camera chỉ là nguồn dữ liệu local. Client là nút tính toán giữ dữ liệu của một camera; camera có tự tính toán được hay không thì bài đang mô phỏng. Phải bỏ mọi cách viết "each camera is a client", "camera clients", "15 camera clients", "data never leave the camera".
- Tổng quát hóa thành K camera / K client. Trong thí nghiệm thì K = 15.

## 2. Bảng comment → việc cần làm

| # | Comment của cô | Việc cần làm | Ở đâu |
|---|---|---|---|
| C1 | Đã revise abstract, title, intro theo hướng mới | Kéo bản của cô về repo (`pull_overleaf.py --apply`), chép title vào `main.tex`. Giữ nguyên lời văn của cô | 00, 01, main |
| C2 | Không đề xuất pp mới, là investigation | Rà Method, Setup, Results, Conclusion cho khớp giọng "khảo sát" | toàn bài |
| C3 | Không nhấn camera tốt hơn hay kém hơn random | Viết lại V-A thành phân tích trung tính: báo số, giải thích nguyên nhân, nêu ý nghĩa cho triển khai. Bỏ "we observe the opposite", "leads at every evaluated round". Bỏ chữ đậm "better FL partition" ở Table II (xem Q3) | 05, tab_main |
| C4 | Caption Fig. 1 dài quá | Rút caption từ khoảng 150 từ xuống khoảng 40–60 từ, đẩy phần giải thích sang text | 01 (figure) |
| C5 | 15 cam mà chỉ vẽ 10 | Cột (a) đổi nhãn thành Cam 1, Cam 2, …, Cam K. Không ghi số cụ thể | Fig. 1 |
| C6 | Khái quát hóa N camera | Dùng **K** cho thống nhất với Problem statement ("K clients chứa dữ liệu từ K camera") và ký hiệu sẵn có trong bài | Fig. 1, III |
| C7 | Camera không phải client, chỉ là local data | Fig. 1: mỗi hàng là "Client k" giữ dữ liệu của "Camera k"; legend "raw data stay on the client". Rà wording toàn bài | Fig. 1, 02–06 |
| C8 | Cô đã sửa intro, các phần sau theo mindset đó | Xem C2, C3, C7 | 03–06 |
| C9 | Sau này không chia file (chỉ hợp với thesis) | Xem mục 5 | quy trình |
| C10 | Sửa xong thì cập nhật title và abstract trên CMT | Bước cuối: thay PDF, title, abstract trên CMT trước 16/12 14:59 | CMT |
| C11 | Mục III bổ sung phát biểu bài toán: K client chứa dữ liệu từ K camera, cập nhật trọng số bằng FedAvg | Viết III-A Problem statement bằng toán: tập client, D_k từ camera k, objective toàn cục min_θ Σ_k (n_k/N) F_k(θ), F_k là SDM loss trên D_k, θ là LoRA, CLIP frozen; mỗi round client train rồi gửi θ_k lên, server cập nhật. Học theo đoạn mẫu nhưng đơn giản và nói về luồng camera. Phần aggregation chỉ trỏ sang III-D (Eq. FedAvg), không lặp lại. Đối chiếu với `federated.py` và `main.py` | 03 |
| C12 | Tiêu đề section chỉ viết hoa chữ đầu | Đổi sang sentence case cho mọi `\section` và `\subsection`, giữ hoa danh từ riêng (CLIP, LoRA, FedAvg, TBPS). Bỏ dấu chấm trong "Problem statement." | 02–06 |
| C13 | Có hình minh họa 15 luồng camera của 1–2 dataset không | **Hình mới (Fig. 2):** (a) mỗi camera của RSTPReid một ảnh mẫu, 15 ô; (b) số cặp ảnh–text của từng client theo camera, cả hai dataset, kèm mức chia IID (1 đường ngang) | 04 |
| C14 | IID chia random mà kết quả toàn thấp hơn camera | Giải thích trong V-A (đã có lý do số local step có trọng số: 66 so với 38 bước trên RSTPReid, 76,3 so với 36 trên ICFG) và trả lời cô trong chat (mục 6). Không thêm thí nghiệm. Lưu ý: V-A hiện viết rằng phép so sánh này **không tách được** các yếu tố, nên vẫn chỉ được nói là "một giải thích khả dĩ" | 05, chat |
| C15 | Partition per camera chưa nói rõ mỗi dataset bao nhiêu camera | IV-B: nói rõ cả hai dataset có 15 camera và cả 15 camera đều có trong tập train và test của cả hai (đã kiểm tra từ annotation) | 04 |
| C16 | Khẳng định IID cũng chia với từng đó client | IV-B: viết rõ "IID dùng cùng K = 15 client" (hiện đã có một câu, cần làm nổi hơn, đưa vào Table I và Fig. 2) | 04 |
| C17 | Nhận xét vì sao hai dataset khác nhau: cùng nguồn MSMT17 nhưng chia train/test khác | Đoạn mới ở V-B, dùng số liệu ở mục 3. Ý chính: ICFG có tập test lớn hơn nhiều, và phân bố camera của tập test lệch so với tập train, ngược với RSTPReid | 05 (+ Table I) |
| C18 | Phân tích phân bố dữ liệu IID và camera | Fig. 2(b) và đoạn văn: camera partition thì kích thước client chênh lệch tới 58 lần (RSTPReid) và 43 lần (ICFG), mỗi client một miền ảnh; IID thì client bằng nhau và trộn đủ 15 camera | 04, 05 |
| C19 | Thêm hình minh họa kết quả: 1 câu truy vấn và top 10 | **Hình mới (Fig. 4):** 1–2 câu truy vấn RSTPReid, hiện top 10 ảnh trả về, đánh dấu ảnh đúng người. Dùng checkpoint vòng cuối (`checkpoint.pt`, không dùng `best.pt`). Xem Q2 | 05 |
| C20 | Conclusion không nhắc lại chi tiết kết quả | Viết lại khoảng 5 câu: đã khảo sát gì; các tình huống partition cho kết quả ra sao (định tính); hướng tương lai: thuật toán tổng hợp khác trên server, mô hình TBPS khác, PEFT khác (prompt, adapter), dữ liệu camera thực | 06 |

## 3. Số liệu đã kiểm tra cho C15–C18

Tính từ `data/RSTPReid/data_captions.json` và `data/ICFG-PEDES/ICFG-PEDES.json`, dùng `parse_camera_id` của `experiments/clip_lora_fedavg/data.py`. Đây mới là số kiểm tra nhanh. Khi đưa vào bài, phải sinh bằng script vào `paper/generated/fjcai/`, không gõ tay.

| | RSTPReid | ICFG-PEDES |
|---|---|---|
| Số camera (train / test) | 15 / 15 | 15 / 15 |
| Train: ảnh, ID | 18.505 ảnh, 3.701 ID | 34.674 ảnh, 3.102 ID |
| Ảnh mỗi ID (train) | đúng 5 | 11,2 (trung bình) |
| Caption mỗi ảnh, số từ mỗi caption | 2; khoảng 26 từ | 1; khoảng 35 từ |
| Test: ID, gallery | 200 ID, 1.000 ảnh | 1.000 ID, 19.848 ảnh |
| Số camera mỗi ID (train / test) | 4,2 / 4,2 | 3,8 / 5,9 |
| Phân bố camera train so với test | Gần giống nhau (camera 1, 5, 7, 14 lớn ở cả hai) | **Lệch nhiều.** Camera 4, 6, 9 chỉ chiếm 0,8%, 2,1%, 0,9% tập train nhưng 6,8%, 7,9%, 6,2% tập test. Camera 1 giảm từ 23,3% xuống 9,9% |

Gợi ý giải thích cho C17 (chỉ viết như một quan sát, không khẳng định là nguyên nhân): FedAvg đặt trọng số theo n_k, nên camera nhỏ đóng góp ít vào mô hình chung. Trên ICFG, tập test lại có nhiều ảnh từ chính các camera nhỏ đó. Điều này có thể góp phần làm khoảng cách tới centralized lớn hơn (12,11 so với 3,55 điểm R@1). Ngoài ra tập test ICFG lớn gấp khoảng 20 lần nên khó hơn.

Muốn biến quan sát thành bằng chứng thì cần đo R@1 theo camera của query. Việc này tốn khoảng 1–2 giờ CPU cho tập test ICFG. Kết quả mới phải nằm trong `paper/results/` (session training quản lý). Đây là **việc tùy chọn**, chỉ làm nếu còn thời gian (Q4).

## 4. Thứ tự làm

**Bước 0: đồng bộ (khoảng 15 phút)**
1. `pull_overleaf.py --apply` để lấy 00, 01, 03, 04 của cô; chép title mới vào `main.tex`.
2. Build lại và kiểm tra ra đúng 7 trang như bản của cô.
3. Commit một mốc "bản cô sửa 14/12" trước khi sửa tiếp (cần bạn đồng ý).

**Bước 1: hình vẽ (ưu tiên, theo ý bạn)**
1. **Fig. 1** (C4–C7): nhãn Client 1…K, Camera k, hàng "⋯", bỏ "15 camera clients", legend mới, caption ngắn. Chạy lại `thesis-figure-skill` (gate hình học) và cập nhật bản standalone `figures/src/`.
2. **Fig. 2 (mới)** (C13, C15, C16, C18): luồng camera và phân bố dữ liệu. Số lấy từ script sinh dữ liệu mới (ví dụ `paper/scripts/gen_camera_stats.py`, ghi ra `paper/generated/fjcai/`). Ảnh mẫu: mỗi camera một ảnh, chọn theo quy tắc cố định (ví dụ ảnh đầu tiên theo tên file).
3. **Fig. 4 (mới)** (C19): kiểm tra checkpoint B5c (`data/runs/B5_camera_lora4-20260712/`) bằng cách chạy eval lại trên CPU, R@1 phải khớp `B5c_log.csv` vòng 25. Sau đó trích top 10 và vẽ. Nếu dùng thêm checkpoint centralized và IID thì cũng kiểm tra tương tự. Câu truy vấn chọn theo quy tắc ghi trong caption, không chọn tay để đẹp.

**Bước 2: văn bản**
1. III-A Problem statement (C11), đối chiếu code.
2. Sentence case các tiêu đề (C12).
3. Rà wording camera ≠ client (C7) ở 02–06, Algorithm 1 và các caption.
4. IV-B Data partitions (C15, C16) và đoạn phân bố dữ liệu (C18).
5. V-A viết lại trung tính (C3, C14); V-B thêm đoạn so sánh hai dataset (C17); V-D sửa câu cuối ("this loss is not caused by the camera partition…") cho trung tính.
6. Conclusion (C20).
7. Thêm `Fig.~\ref{fig:overview}` vào text. Intro mới của cô không còn câu nào trỏ tới Fig. 1.

**Bước 3: kiểm tra và nộp**
1. Build, kiểm tra ≤ 8 trang, font nhúng, không có lỗi tham chiếu, định dạng như lần kiểm tra 11/12.
2. Nếu quá 8 trang thì cắt theo thứ tự: rút V-C (so sánh published), gộp III-E (communication cost) vào III-D, rút Related Work đoạn cuối.
3. Upload Overleaf, gửi cô changelog ngắn.
4. **CMT: thay PDF, title, abstract** trước sáng 16/12, chậm nhất 14:59.

## 5. Chuyện gộp thành một file (C9)

Bạn muốn giữ cấu trúc `main.tex` + `sections/` lúc này, đợi ổn mới gộp. Tôi đề xuất cách dung hòa:

- **Ở repo vẫn giữ nhiều file**, vì `gen_tables.py`, `to_markdown.py`, `pull_overleaf.py` đều dựa vào cấu trúc này.
- **`make_overleaf.py` tự gộp khi đóng gói:** chèn nội dung các section vào một `main.tex` duy nhất, có dòng đánh dấu `% ==== BEGIN sections/01_intro.tex ====`. `pull_overleaf.py` dựa vào các dòng đánh dấu này để tách ngược lại khi kéo bản cô sửa về.
- Như vậy cô làm việc với một file ngay từ lần upload này, còn bạn không phải gộp tay. Sửa script mất khoảng 30–45 phút.

## 6. Câu trả lời cho câu hỏi của cô về IID (C14), có thể gửi trong chat

> Dạ, với cùng 15 client và cùng tổng số bước mỗi round (khoảng 570 bước trên RSTPReid), chia random làm mỗi client chỉ có khoảng 1.230 ảnh, nên mỗi client chỉ chạy khoảng 38 bước rồi đã gửi lên server. Chia theo camera thì các camera lớn (camera 14, 1, 5) có hơn 2.500 ảnh, chạy 78–102 bước, và FedAvg lại gán trọng số lớn cho chính các client này, nên trung bình có trọng số là 66 bước. Trên ICFG là 76 so với 36 bước. Em nghĩ đây là một nguyên nhân khả dĩ: mô hình chung ở split camera được cập nhật sâu hơn mỗi round. Nhưng split camera còn khác cả miền ảnh và thành phần ID trong batch, nên thí nghiệm hiện tại chưa tách được từng yếu tố. Bài em sẽ trình bày như một quan sát, không kết luận split nào tốt hơn ạ.

Nguồn các số:
- 570, 38, 66, 76, 36 lấy từ `paper/results/README.md`.
- 102 là `\RstpCamMaxSteps` (camera 14, 6.530 caption).
- 78 và 95 là floor(n_k/64) của camera 5 (5.008 caption) và camera 1 (6.142 caption, khớp cột `n_samples` của `B5c_client_loss.csv`).

## 7. Câu hỏi cần chốt

- **Q1. Title.** Title mới của cô có cụm "Per-Camera LoRA Fine-Tuning", dễ bị hiểu là mỗi camera có một LoRA riêng (personalized), trong khi bài học một LoRA chung bằng FedAvg. Có nên hỏi lại cô không? Ví dụ: *Federated LoRA Fine-Tuning of CLIP for Text-Based Person Search on Real Camera Data Streams*.
- **Q2. Fig. 4.** Chỉ hiện mô hình FL theo camera, hay so sánh 3 hàng (Centralized / IID / Camera) cho cùng câu truy vấn? Một hay hai câu truy vấn?
- **Q3. Table II.** Bỏ chữ đậm "better FL partition" để khớp tư tưởng không so hơn kém?
- **Q4.** Có làm phân tích R@1 theo camera của query (mục 3, tùy chọn) không, nếu còn thời gian?
- **Q5.** Gộp file bằng script ngay ở lần upload này (mục 5), hay để sau như bạn nói?

## 8. Việc dọn dẹp

- File `FJCAI2027_LORA_PersonSearch-20261412.zip` ở thư mục gốc repo đang untracked. Nó chứa cả các project khác của cô (fewshot, fednorm), nên **không được commit**. Sau khi kéo bản cô sửa về thì chuyển vào `reference/fjcai2027/` (git ignore) hoặc xóa, giống lần dọn ngày 13/12.

## 9. Quyết định của bạn sau khi xem hình (14/12, tối)

- **Title:** tạm giữ title của cô. Không hỏi lại.
- **Fig. 2 (luồng camera):** tạm bỏ khỏi paper vì dài. Code cất ở `figures/src/fig_cameras_parked.tex`, có hướng dẫn khôi phục. Sẽ hỏi cô; chỉ thêm lại nếu cô thật sự cần. C13, C15, C16, C18 xử lý ngắn bằng chữ ở IV-B.
- **Hình ví dụ truy vấn:** 1 câu, chỉ mô hình chia theo camera. Hình này giờ là **Fig. 3**, vì Fig. 2 bị bỏ nên hình đường cong R@1 lên thành Fig. 2.
- **Table II:** đã bỏ chữ đậm.
- **R@1 theo camera:** không làm vì không kịp.
- **Gộp một file:** để sau.
- **Caption:** đã rút ngắn tất cả. Mọi phần sửa hay thêm đều viết ngắn gọn, đủ ý.
- **Fig. 1:** nới rộng các ô Client (chữ "Client K" bị tràn).

**Số trang sau các sửa trên:** đúng 7 trang, trang 7 đầy cả hai cột. Còn khoảng 1 trang trống cho phần chữ (giới hạn 8). Không cần cắt V-C hay V-D vì lý do số trang.

## 10. Phần chữ đã sửa (14/12, khuya)

- **III-A Problem statement (C11):** K camera, K client. Client k là nút tính toán giữ dữ liệu của camera k. Bài toán Eq. (1) là min_θ Σ (n_k/N) F_k(θ), với θ là LoRA, CLIP frozen. Phần tổng hợp trỏ sang Eq. FedAvg và Algorithm 1. Thêm 1 câu: client được mô phỏng; khi triển khai, client có thể là chính camera hoặc server cục bộ.
- **Tiêu đề (C12):** mọi section và subsection chỉ viết hoa chữ đầu.
- **Camera ≠ client (C7):** sửa ở 02, 03, 04, 05, 06. Không còn "camera clients", "each camera is one client", "camera split".
- **IV-B (C15, C16, C18):**
  - Cả hai dataset có đủ 15 camera ở train và test.
  - Client k giữ dữ liệu camera k, K = 15. IID cũng K = 15, và client nào cũng có ảnh của đủ 15 camera.
  - Một ID xuất hiện ở trung bình 4,2 camera (RSTP) và 3,8 (ICFG), nên chủ yếu là domain skew.
  - Có hai nhóm camera, chỉ 19% và 8% số ID xuất hiện ở cả hai nhóm (lấy từ báo cáo tuần 11 và tuần 15).
- **V-A (C3, C14):** viết lại trung tính.
  - Số local step khác nhau: 38 so với 102 bước, trung bình có trọng số 66.
  - Trích FedNova: FedAvg tối ưu một hàm mục tiêu thay thế, với trọng số n_k·⌊n_k/b⌋.
  - Ba camera lớn nhất giữ 48% dữ liệu nhưng chiếm 67% trọng số (ICFG: 58% và 81%).
  - Kết: chia random không phải proxy trung thực cho dữ liệu camera.
- **V-B (C17):** thêm đoạn so sánh hai dataset. ICFG có tập test lớn hơn, và 7 camera nhỏ nhất chiếm 9,2% train nhưng 28,3% test (RSTP: 11,3% và 7,2%). Ghi rõ là chưa tách được nguyên nhân.
- **V-D:** bỏ câu "this loss is not caused by the camera partition".
- **VI (C20):** 6 câu, không có số chi tiết. Hướng tương lai: drift correction, tổng hợp LoRA trên server, mô hình TBPS và PEFT khác, luồng camera thực.
- **Intro:** thêm `(Fig. 1)`. Câu "outperforms random-partition … by 3.60 and 4.68 points" là chữ của cô nên giữ nguyên; sẽ hỏi cô.
- **Nguồn số mới:** `paper/scripts/gen_dataset_stats.py` ghi ra `generated/fjcai/dataset_stats.json`, rồi `gen_tables.py` sinh macro (`*CamPerId`, `*BothGroupsPct`, `*Small{Train,Test}Pct`, `SmallCams`, `*TopThree{Pairs,Eff}Pct`).
- **Số trang:** 8 trang tính cả references. Chữ kết thúc ở trang 6, references kéo sang khoảng 1/4 trang 8. Không có overfull hbox; còn 1 overfull vbox 1,8 pt ở trang cuối do gói balance, đã có từ trước, không nhìn thấy được.

## 11. Upload Overleaf và CMT (bản 14/12, khuya)

Changelog gửi cô: [2026-12-14-changelog-for-supervisor.md](2026-12-14-changelog-for-supervisor.md).

**Overleaf.** Đã so gói mới với zip của cô (`FJCAI2027_LORA_PersonSearch-20261412.zip`, 35 file).
- Cần upload 25 file, đã để sẵn trong `paper/fjcai2027/build/overleaf_update`:
  - 9 file chữ: `01_intro`, `02_related`, `03_method`, `04_setup`, `05_results`, `06_conclusion`, `macros`, `tab_main`, `refs.bib`.
  - 16 ảnh mới: 6 ảnh cho Fig. 1 và 10 ảnh cho Fig. 3.
- Xóa 6 ảnh cũ của Fig. 1: `rstp_0111_c5_0017`, `rstp_2672_c5_0012`, `rstp_2946_c5_0013`, `rstp_0947_c10_0020`, `rstp_1878_c10_0018`, `rstp_3181_c10_0045`.
- Không cần upload: `00_abstract.tex` và `main.tex` trùng từng byte với bản của cô.
- `refs.bib` chỉ khác ở chỗ bỏ entry `bian2025…`, entry không còn được cite.
- Đã dựng thử thư mục Overleaf sau khi upload (35 + 16 − 6 = 45 file) và compile bằng pdfLaTeX: ra 8 trang, chữ trùng hoàn toàn với PDF của repo.
- Upload xong thì chạy `make_overleaf.py --uploaded`.

**CMT** (chỉ làm sau khi cô duyệt, chậm nhất 14:59 ngày 16/12):
- **Title:** *Federated Text-Based Person Search via Per-Camera LoRA Fine-Tuning of CLIP*. Title cũ: *Federated LoRA Fine-Tuning of CLIP for Text-Based Person Search with Camera-Level Clients*.
- **Abstract:** bản cô viết lại, đã thay macro bằng số. File `Downloads/FJCAI2027_CMT_abstract-v3.txt`, 1.535 ký tự, 194 từ.
- **PDF:** `Downloads/FJCAI2027_LORA_PersonSearch-v3.pdf`, 8 trang, 1,3 MB, SHA-256 bắt đầu bằng `59ff0e7881a50de6` (bản đã bỏ "round 25" khỏi caption Fig. 3). Nếu cô sửa thêm thì build lại.
- **Không đổi:** tác giả, thứ tự tác giả, track, primary contact.

**Quyết định (14/12, khuya):** cập nhật CMT ngay bằng bản v3, không chờ cô duyệt. Cô góp ý thêm thì sửa, build lại rồi cập nhật CMT lần nữa, chậm nhất 14:59 ngày 16/12. Thứ tự: upload Overleaf → cập nhật CMT → nhắn cô.

**Đã upload Overleaf (14/12, 23:40).** Đã chạy `make_overleaf.py --uploaded`, manifest ghi 45 file. Sáu ảnh cũ của Fig. 1 vẫn còn trên Overleaf: không file nào dùng, để lại phòng khi cô muốn quay về ảnh cũ.

PDF Overleaf `Downloads/FJCAI2027_LORA_PersonSearch-v3-overleaf.pdf` đã kiểm tra:
- 8 trang A4, 1,3 MB, nhúng đủ font, không có font Type 3, không có tham chiếu `??`;
- Fig. 1 có 15 ảnh, Fig. 3 có 10 ảnh;
- chữ trùng với bản build ở repo, chỉ khác cách trích ký hiệu Σ;
- abstract trùng với file abstract cho CMT.

Dùng file này để nộp CMT.
