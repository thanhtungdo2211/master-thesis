# Sửa paper theo góp ý của cô Diệp (09/12/2026)

File này gồm plan và nhật ký sửa của từng mục, để bạn review trước khi upload lên Overleaf.

## Góp ý của cô

1. Bài còn ngắn, một số đoạn cần chi tiết hơn.
   - Phần I dẫn vào bài toán quá nhanh. Cần dẫn theo thứ tự FL ⇒ PEFT ⇒ TBPS.
   - Khi nhắc đến thuật ngữ, tên mô hình hay tên phương pháp, cần giải thích thêm vài câu, ví dụ non-IID, round, FedSH, FedAvg, để người ở lĩnh vực gần cũng hiểu.
2. Thêm hình vẽ mô tả bài toán fine-tuning cho TBPS.
3. Related Work:
   - Giải thích thêm các phương pháp PEFT khác như prompt tuning, adapter.
   - Nêu lý do chọn thử LoRA trước.
   - Table III có CSKT, DM-Adapter, UP-Person nên phải giải thích các phương pháp này trong Related Work.
4. Kết quả: biện luận kỹ hơn vì sao cập nhật tham số bằng LoRA có ý nghĩa. Chất lượng tìm kiếm chưa bằng centralized, nhưng đổi lại mình được gì.

Góp ý 4 cô không đánh số. Mình tách thành mục 4 để sửa riêng.

## Ràng buộc

- **Số trang:** bản hiện tại có nội dung kết thúc ở khoảng 60% trang 4, reference kéo sang trang 6. Giới hạn của hội nghị là 6–8 trang, nên bản sửa phải nằm trong 8 trang tính cả reference, phòng trường hợp reference cũng bị tính. Như vậy còn khoảng 2,5 trang để thêm.
- **Số liệu:** không thêm số nào ngoài pipeline. Số mới, ví dụ dung lượng optimizer state, được tính trong `paper/scripts/gen_tables.py` từ số tham số và in ra dưới dạng macro.
- **Trích dẫn:** reference mới chỉ thêm qua `fetch_bibtex.sh` (DOI/arXiv). Mô tả các phương pháp khác phải khớp với paper gốc.
- **Abstract:** giữ tối đa 150 từ, không có ký hiệu toán.

## Nguồn đã đọc để viết

| Nội dung | Nguồn |
|---|---|
| CSKT | Abstract arXiv 2309.09496v2 (bản ICASSP 2024). Bidirectional Prompts Transferring ở đầu vào, Dual Adapters Transferring ở đầu ra của multi-head attention, 7,4% tham số. |
| DM-Adapter | `reference/paper/2503.04144v1.pdf`. Sparse Mixture-of-Adapters song song với lớp MLP ở cả hai nhánh, Domain-Aware Router có thêm prompt học được. |
| UP-Person | `reference/paper/2504.10084v1.pdf`. Kết hợp S-Prefix, LoRA và L-Adapter, fine-tune 4,7% tham số. Ablation Table V trên CUHK-PEDES: LoRA đứng riêng cho R@1 cao nhất trong ba thành phần. |
| Lý do chọn LoRA | Paper LoRA (arXiv 2106.09685, Mục 3): adapter thêm độ trễ suy luận vì phải chạy tuần tự, prefix tuning khó tối ưu và chiếm một phần độ dài chuỗi. FedPETuning (arXiv 2212.10025): trong FL, băng thông xếp theo thứ tự FedFT ≫ prefix > adapter > LoRA > BitFit, adapter và LoRA đạt trên 95% kết quả của full fine-tuning, và tấn công DLG khôi phục dữ liệu từ adapter dễ hơn. |
| FedSH | Abstract trên Semantic Scholar (TMM 2024). Biểu diễn đặc trưng đa mức và mạng semantically self-aligned để xử lý dữ liệu đồng nhất bên trong mỗi tổ chức và khác biệt giữa các tổ chức. Chỉ cập nhật không gian biểu diễn chung để giảm truyền thông. |

## Plan

### Mục 1: Phần I và giải thích thuật ngữ

Viết lại Introduction theo thứ tự cô gợi ý, mỗi đoạn một ý:

1. **FL:** dữ liệu nằm ở nhiều tổ chức và không gom được vì quyền riêng tư. Giải thích cách FL hoạt động: server, client, một round gồm gửi model, train cục bộ, gửi cập nhật, tổng hợp. Giải thích FedAvg là trung bình có trọng số theo số mẫu. Giải thích non-IID là phân phối dữ liệu khác nhau giữa các client và vì sao nó làm FedAvg kém đi.
2. **PEFT:** foundation model như CLIP mạnh nhưng lớn. Trong FL, full fine-tuning buộc mỗi client gửi toàn bộ model mỗi round. PEFT đóng băng trọng số gốc và chỉ train một phần nhỏ (prompt, adapter, LoRA), nên chỉ phần nhỏ đó phải truyền đi.
3. **TBPS:** định nghĩa bài toán và ứng dụng. Dữ liệu đến từ camera của nhiều đơn vị nên FL là lựa chọn tự nhiên, và mỗi camera là một client tạo ra phân hoạch non-IID tự nhiên. Các phương pháp mạnh nhất hiện nay dùng CLIP, đều train tập trung.
4. **Khoảng trống:** FedSH là phương pháp FL duy nhất cho TBPS nhưng không dùng CLIP. Nêu ba câu hỏi mở: mất bao nhiêu độ chính xác, camera non-IID có làm tệ hơn không, và đổi lại được gì.
5. **Bài này làm gì**, dẫn tới Fig. 1.
6. **Kết quả chính và đóng góp:** thêm một ý về phân tích đánh đổi giữa độ chính xác và chi phí (mục 4).

Giải thích thêm thuật ngữ ở các phần khác:
- Phần III: round, local epoch, client drift.
- Phần IV: IID, feature skew, quantity skew, label skew; R@k, mAP, mINP mỗi cái một câu.

### Mục 2: Hình tổng quan (Fig. 1)

Vẽ bằng skill `thesis-figure-skill`, dạng TikZ đặt trực tiếp trong file section. Cách này không cần thêm file ảnh nên gói Overleaf không phải đổi. Hình rộng hai cột (`figure*`), cao khoảng 5 cm, sẽ nằm đầu trang 2. Hình có ba vùng:

- **Client:** Camera 1, Camera 2, …, Camera 15. Mỗi camera có dữ liệu ảnh–mô tả nằm tại chỗ, CLIP image encoder và text encoder đóng băng có gắn LoRA, và hàm loss SDM.
- **Server:** nhận θ_k (khoảng 1,9 MiB), tính FedAvg theo trọng số n_k/N, gửi lại θ và learning rate của round.
- **Truy vấn:** câu mô tả đi qua text encoder, ảnh gallery đi qua image encoder, rồi xếp hạng theo cosine similarity.
- Có thể thêm một ô nhỏ minh họa LoRA: W đóng băng cộng với BA được train.

Hình đường cong hiện tại sẽ thành Fig. 2.

### Mục 3: Related Work

Chia lại thành năm đoạn:

1. **CLIP-based TBPS:** giữ nội dung cũ, thêm một câu mô tả IRRA, gồm ba thành phần: SDM, MLM ngầm và ID loss.
2. **PEFT** (mới), gồm ba nhóm:
   - Prompt/prefix tuning: Lester et al., CoOp cho CLIP, VPT cho ViT, prefix tuning.
   - Adapter: Houlsby et al., CLIP-Adapter.
   - Reparameterization: LoRA.
   - Mỗi nhóm có một câu về cơ chế và một câu về điểm yếu.
3. **PEFT cho TBPS** (mới): mỗi phương pháp CSKT, DM-Adapter và UP-Person được giải thích một hai câu về cơ chế và số tham số. Đoạn này kết thúc bằng câu nhận xét rằng cả ba đều train tập trung.
4. **FL non-IID và FL cho ReID/TBPS:** giải thích kỹ hơn client drift, FedProx, SCAFFOLD và FedNova. FedSH được giải thích thêm theo abstract.
5. **Federated PEFT và lý do chọn LoRA trước:**
   - Không thêm độ trễ suy luận và không đổi kiến trúc hay độ dài chuỗi.
   - Trong FedPETuning, LoRA cần ít băng thông hơn adapter và prefix mà vẫn giữ trên 95% kết quả của full fine-tuning.
   - Trong ablation của UP-Person, LoRA đứng riêng là thành phần mạnh nhất.
   - Đã có nhiều nghiên cứu về cách tổng hợp LoRA trong FL để so sánh về sau.
   - Các dạng PEFT khác để lại cho nghiên cứu sau.

Cần thêm reference qua `fetch_bibtex.sh`: Lester et al. (EMNLP 2021), CoOp (IJCV 2022), VPT (ECCV 2022), CLIP-Adapter (IJCV 2024). FedPETuning đã có trong `refs.bib`.

### Mục 4: Biện luận kết quả

Thêm subsection "Accuracy versus Privacy and Cost" trong phần V, cùng một bảng nhỏ (Table IV) so sánh ba cách:

| | Centralized | FL, full model (ước tính, không chạy) | FL + LoRA (của mình) |
|---|---|---|---|
| Dữ liệu thô rời khỏi camera | có | không | không |
| Upload mỗi client mỗi round | không áp dụng | ~571 MiB | 1,9 MiB |
| Tham số train / optimizer state | | 149,6M | 0,49M |
| R@1 RSTPReid / ICFG-PEDES | | | |

Các ý biện luận:
- Trên RSTPReid, FL camera chỉ kém full fine-tuning CLIP tập trung của IRRA 0,65 R@1. Baseline đó gom toàn bộ dữ liệu và train toàn bộ 150M tham số, nên trên tập này lợi về quyền riêng tư và băng thông gần như không phải trả bằng độ chính xác.
- Trên ICFG-PEDES khoảng cách lớn hơn (12,11 so với centralized của mình), nên mức đánh đổi phụ thuộc dữ liệu. Ghi rõ điều này là hạn chế, không tô vẽ.
- Bộ nhớ: AdamW giữ hai moment cho mỗi tham số train, nên optimizer state giảm 304 lần. Ghi rõ là backward vẫn đi qua toàn bộ encoder, nên bộ nhớ activation và tính toán không giảm theo tỉ lệ đó.
- Lưu trữ và triển khai: adapter gộp vào W sau khi train nên không tăng độ trễ.

Cập nhật Conclusion, và nếu còn chỗ thì thêm nửa câu vào Abstract (vẫn ≤150 từ).

## Upload lên Overleaf sau khi sửa

1. Tải source từ Overleaf (Menu → Download → Source), chạy `python3 scripts/pull_overleaf.py <zip> --folder=FJCAI2027-fl-lora-tbps` để chắc cô chưa sửa gì trên đó.
2. `python3 scripts/make_overleaf.py`, rồi upload các file trong `build/overleaf_update/` vào thư mục `FJCAI2027-fl-lora-tbps`, ghi đè file cũ.
3. `python3 scripts/make_overleaf.py --uploaded`.

Manifest của bản đã upload hôm 08/12 đã được ghi (`paper/fjcai2027/overleaf_manifest.json`). Mình đã kiểm tra gói đó khớp từng byte với code hiện tại.

## Nhật ký sửa

Đã sửa xong cả 4 mục ngày 09/12/2026. Paper chưa commit và chưa upload lên Overleaf.

**Cách review:**
- PDF: `paper/fjcai2027/build/main.pdf`.
- Bản Markdown có hình: `paper/fjcai2027/build/review/FJCAI2027_draft.md`.
- Thay đổi theo từng dòng: `git diff paper/fjcai2027/sections`.

**Số trang:** từ 6 lên 8 trang tính cả reference. Nội dung kết thúc ở trang 6, reference chiếm hết trang 7 và một phần trang 8. Nếu giới hạn 8 trang tính cả reference thì bài đã kín, muốn thêm gì phải bớt chỗ khác.

### Mục 1: phần I và giải thích thuật ngữ

Phần I được viết lại theo thứ tự FL ⇒ PEFT ⇒ TBPS (`sections/01_intro.tex`):

| Đoạn | Nội dung |
|---|---|
| 1. FL | Server, client, round (gửi model, train cục bộ, gửi lại, tổng hợp), FedAvg là trung bình có trọng số theo số mẫu, IID và non-IID, client drift. |
| 2. PEFT | CLIP là gì. Vì sao full fine-tuning trong FL tốn kém (570,7 MiB mỗi lần truyền, gradient và optimizer state cho toàn bộ tham số). Ba dạng PEFT: prompt, adapter, LoRA. |
| 3. TBPS | Định nghĩa kèm câu ví dụ, các phương pháp dựa trên CLIP (IRRA, CSKT, DM-Adapter, UP-Person) đều train tập trung, mỗi camera là một client nên tự nhiên thành non-IID. |
| 4. Khoảng trống | FedReID chỉ có truy vấn bằng ảnh. FedSH không dùng CLIP. Ba câu hỏi mở, trong đó có thêm câu "đổi lại được gì". |
| 5. Bài này làm gì | Dẫn tới Fig. 1. |
| 6. Kết quả và đóng góp | Thêm ý: trên RSTPReid, FL camera chỉ kém full fine-tuning CLIP (dữ liệu gom tập trung) 0,65 R@1. Đóng góp 2 thêm phần tiết kiệm optimizer state. |

Giải thích thuật ngữ thêm ở các phần khác:
- **Phần III** (`03_method.tex`): rank của LoRA, câu trỏ sang lý do chọn LoRA ở phần II, local epoch (một lượt qua dữ liệu của client), vì sao mọi client tham gia mọi round, và ý nghĩa trọng số n_k/N của FedAvg. Câu "each camera is a stable silo" được thay bằng câu dễ hiểu hơn.
- **Phần IV** (`04_setup.tex`): định nghĩa ba loại skew (label, feature, quantity) theo [Li et al., ICDE 2022], và mỗi metric R@k, mAP, mINP một câu.

### Mục 2: hình tổng quan (Fig. 1)

- **Vị trí:** hình rộng hai cột ở đầu trang 2. Hình đường cong cũ thành Fig. 2.
- **Nội dung:**
  - Vùng client: dữ liệu ảnh–mô tả của camera k nằm tại chỗ, image encoder và text encoder đóng băng có badge LoRA, SDM loss, và ô minh họa h = Wx + (α/r)BAx với r = 4, 0,49M tham số. Các thẻ xếp chồng thể hiện 15 camera.
  - Mũi tên upload θ_k^{t+1} (1,875 MiB) và gửi xuống θ^t, η_t.
  - Vùng server: FedAvg và lịch learning rate.
  - Vùng search: câu truy vấn, CLIP đã gộp LoRA, xếp hạng gallery theo cosine similarity.
- **Cách vẽ:** dùng `thesis-figure-skill`, TikZ inline trong `sections/01_intro.tex`. Các số lấy từ macro (`\nUpMiB`, `\nRank`, `\nTrainableM`), nên đổi số liệu thì hình tự cập nhật. Không có file ảnh nên gói Overleaf không phải thêm file.
- **Kiểm tra:** qua bộ kiểm tra hình học của skill (hard=0). Chữ nhỏ nhất khi in là 6,8 pt. Đã xem bằng mắt theo 5 tiêu chí của skill.
- **Bản standalone** để chỉnh và kiểm tra lại: `paper/fjcai2027/figures/src/fig_overview_standalone.tex`, build bằng xelatex qua `figtool.py`.
- Preamble `main.tex` thêm `\usetikzlibrary{backgrounds,bending}`.
- Câu ví dụ trong phần I đổi thành "a woman in a red coat and black boots" để khớp với hình.

Cô viết "bài toán FT cho TBPS". Mình hiểu là federated fine-tuning cho TBPS nên vẽ cả quá trình train federated lẫn bước truy vấn. Nếu cô muốn hình chỉ về bài toán TBPS (truy vấn bằng câu → ảnh) thì cần hỏi lại.

#### Vòng 2 (10/12/2026): vẽ lại cho dễ hình dung

Bạn nhận xét bản 1 khó hình dung, cần nhiều thành phần và hình ảnh hơn. Bản 2 dùng ảnh thật và ba panel:

- **(a) Federated rounds:**
  - Thẻ server có icon, công thức FedAvg và đồ thị lịch learning rate. Đồ thị vẽ đúng hàm `round_lr` trong `federated.py`: tăng tuyến tính 3 round đầu (từ round 1), rồi cosine xuống 0,01 ở round 25, lấy từ macro `\nWarmup`, `\nRounds`, `\nLrMinRatio`.
  - Mũi tên gửi xuống θ^t, η_t và upload θ_k^{t+1} (1,875 MiB).
  - Ba hàng camera (Cam 1, Cam 5, Cam 10), mỗi hàng có icon camera, ba ảnh train thật của camera đó và chip LoRA θ_k. Cam 10 chọn vì cảnh tối, để thấy khác biệt miền giữa các camera. Cam 5 được tô viền vì panel (b) phóng to camera này.
- **(b) Local training on camera k (here Cam 5):**
  - Đầu vào là một ảnh train thật của Cam 5 (`2946_c5_0013`) và câu mô tả gốc của nó trong dataset (cắt bớt đuôi).
  - Image encoder và text encoder có bông tuyết (đóng băng), dải LoRA có ngọn lửa (được train).
  - Thẻ SDM có hai ma trận 4×4: p (dự đoán) và q (ground truth, ảnh 1 và 2 cùng một người). Đúng như `loss.py`: q chia đều cho mọi cặp cùng ID, loss là KL(p‖q) theo hai chiều. Mức đậm nhạt của p chỉ để minh họa, caption có ghi rõ.
  - Dải LoRA: sơ đồ x → W (đóng băng) + B·A → h, công thức, r = 4, 0,49M tham số, 1,875 MiB.
  - Chú giải: đóng băng, được train, dữ liệu không rời camera.
- **(c) Search after T rounds:** câu truy vấn thật của ảnh test `4010_c14_0027`, rồi text encoder, xếp hạng theo cosine similarity, image encoder, và năm ảnh gallery thật từ tập test. Hai ảnh có dấu tích xanh là cùng người với câu truy vấn (ID 4010), ba ảnh còn lại là người khác (ID 3946, 3958) cũng mặc áo khoác đỏ hoặc cam, cho thấy vì sao bài toán khó. Hình không vẽ thứ hạng hay điểm số do mô hình tính, vì mình không có số đó.

Không lấy hay chép hình của bài khác. Chỉ dùng các quy ước bố cục thường gặp trong bài TBPS (ảnh dataset, encoder có badge đóng băng hoặc được train). Icon camera, server, khóa, bông tuyết, ngọn lửa đều vẽ bằng TikZ.

- **Ảnh:** 14 file JPEG của RSTPReid (332 KB), chép vào `paper/fjcai2027/figures/persons/rstp_<tên file gốc>.jpg`. Đã kiểm tra split trong `data_captions.json`: ảnh ở (a) và (b) thuộc train, ảnh ở (c) thuộc test.
- **`main.tex`:** thêm `\newcommand{\figdir}{figures/persons/}`.
- **`make_overleaf.py`:** đổi `\figdir` thành rỗng trong gói phẳng, và thêm vào gói mọi ảnh `rstp_*.jpg` mà các section nhắc tới.
- **`to_markdown.py`:** thêm graphicx và `\figdir` vào preamble của hình. Bỏ các dòng chỉ có comment, vì sau khi xóa comment chúng thành dòng trống và làm hỏng `\tikzset`.
- **Caption** viết lại theo ba panel: (a) server gửi θ^t và η_t, FedAvg trọng số theo n_k; (b) SDM kéo p về q, chỉ A và B thay đổi; (c) xếp hạng theo cosine, LoRA "có thể" gộp vào trọng số CLIP. Chữ "có thể" là vì code đánh giá không gộp LoRA, giống câu trong phần III.
- **Nhãn trong (c)** là "Text encoder + LoRA", không ghi "LoRA merged", cũng vì code không gộp.
- **Kiểm tra:** gate hình học hard=0, chữ nhỏ nhất khi in 6,9 pt, hình 15,56 × 6,46 cm (bản 1 cao 5,08 cm). Đã so độ rộng chữ giữa bản standalone (xelatex, TeX Gyre Heros) và trong paper (pdfLaTeX, VnNimbusSansL): chỉ khác 1,3%, đúng bằng tỉ lệ co về `\textwidth`, nên kết quả gate áp dụng được cho paper. Paper vẫn 8 trang, References bắt đầu ở trang 6, không có tham chiếu lỗi. Gói Overleaf compile thử bằng `latexmk -cd` cũng ra 8 trang và có đủ 14 ảnh.

#### Vòng 3 (10/12/2026): bớt màu, bỏ biểu đồ η_t và số tham số

- **Bỏ biểu đồ η_t** trong ô server. Đồ thị đúng hình dạng: khớp cột `lr` trong `paper/results/B5c_log.csv`, sai lệch nhỏ hơn 5·10⁻⁸. Nhưng nó không có số trên trục, vẽ liền dù LR là một giá trị mỗi round, và dễ bị đọc nhầm thành đường kết quả. η_t vẫn ghi trên mũi tên gửi xuống. Caption đổi "(linear warm-up, then cosine decay)" thành "of the round", vì lịch LR đã được mô tả ở phần III.
- **Chỉ còn xám và cam:**
  - Ba khung panel cùng viền xám, nền xám rất nhạt. Ô server, ô SDM, ô công thức nền trắng viền xám.
  - Cam chỉ dành cho phần được train hoặc được gửi lên: dải LoRA, chip θ_k, A và B, mũi tên upload, khung tô Cam 5, ô công thức LoRA.
  - Ma trận p và q chuyển sang các mức xám. Bông tuyết, icon server, camera và khóa cũng sang xám.
  - Giữ dấu tích xanh lá nhỏ cho "đúng người".
- **Bỏ số tham số:** bỏ "rank r = 4" và "0.49M parameters, 1.875 MiB" trong ô LoRA, chỉ giữ công thức và "low rank r, in every attention projection of both encoders". Giữ nhãn 1,875 MiB trên mũi tên upload, vì đó là lượng dữ liệu mỗi camera gửi lên, ý chính của panel (a).
- **Git:** thêm `/paper/fjcai2027/figures/persons/` vào `.gitignore`, kèm lệnh chép lại ảnh từ `data/RSTPReid/imgs/`. Ảnh vẫn được đóng gói lên Overleaf.
- **Kiểm tra:** gate hard=0, chữ nhỏ nhất 6,9 pt. Paper 7 trang, không có tham chiếu lỗi.

### Mục 3: Related Work

`sections/02_related.tex` gồm năm đoạn:

1. **CLIP-based TBPS:** thêm mô tả ba objective của IRRA: SDM, implicit relation reasoning (đoán từ bị che từ ảnh), ID loss.
2. **PEFT** (mới):
   - Prompt: prompt tuning, prefix tuning, CoOp, VPT.
   - Adapter: Houlsby, CLIP-Adapter.
   - LoRA.
   - So sánh chi phí: adapter tăng độ trễ suy luận; prompt và prefix chiếm độ dài chuỗi và khó tối ưu; LoRA gộp được vào W.
3. **PEFT cho TBPS** (mới): CSKT, DM-Adapter và UP-Person, mỗi phương pháp hai câu về cơ chế, kèm tham chiếu tới Table III.
4. **FL non-IID, ReID và TBPS:**
   - Giải thích client drift, FedProx, SCAFFOLD và FedNova.
   - Mô tả FedSH chi tiết hơn: vấn đề nó giải quyết, đặc trưng đa mức, mạng self-aligned kiểu SSAN, và việc chỉ trao đổi không gian biểu diễn chung.
5. **Federated PEFT và lý do chọn LoRA:** kết quả FedPETuning, rồi bốn lý do chọn LoRA:
   1. Không thêm chi phí suy luận.
   2. Cân bằng tốt giữa truyền thông và độ chính xác.
   3. Là thành phần đơn lẻ mạnh nhất trong ablation của UP-Person.
   4. Có sẵn các phương pháp federated LoRA để so sánh về sau.

Bốn reference mới: Lester et al. (EMNLP 2021), CoOp (IJCV 2022), VPT (ECCV 2022), CLIP-Adapter (IJCV, vol. 132, 2024).
- **Lệch khỏi quy trình:** `fetch_bibtex.sh` bị doi.org chặn (trang "Security Challenge"). Mình lấy BibTeX từ Crossref API (`api.crossref.org/works/<DOI>/transform/application/x-bibtex`). Đây là registry mà doi.org dùng cho các DOI này, không viết từ trí nhớ.
- **Năm của CLIP-Adapter:** Crossref ghi bản online năm 2023, bản in tháng 2/2024. Mình để year = 2024 theo số volume và issue.

Câu nào cũng có nguồn:

| Câu trong bài | Nguồn đã đọc | Trạng thái |
|---|---|---|
| Adapter tăng độ trễ, prompt/prefix khó tối ưu và chiếm độ dài chuỗi | LoRA arXiv 2106.09685, Mục 3 | khớp |
| CSKT: prompt hai chiều ở đầu vào, adapter sau MHA ở đầu ra | Abstract arXiv 2309.09496v2 | khớp |
| DM-Adapter: mixture of adapters song song MLP, router chọn vài expert, prompt domain-aware giúp router và cân bằng | `reference/paper/2503.04144v1.pdf`, abstract và phần mở đầu | khớp |
| UP-Person: prefix ở key/value, LoRA trên key/value, adapter song song layer norm | `reference/paper/2504.10084v1.pdf`, abstract và chú thích Fig. 2 | khớp |
| LoRA đứng riêng có R@1 cao nhất trong ba thành phần (CUHK-PEDES) | UP-Person Table V: 72,56 so với 72,09 và 63,68 | khớp |
| FedPETuning: LoRA truyền ít hơn adapter và prefix, trên 95% kết quả FedFT, adapter dễ bị DLG hơn | arXiv 2212.10025, Mục 5 | khớp (thí nghiệm trên mô hình ngôn ngữ, bài đã ghi rõ) |
| FedSH: đồng nhất trong tổ chức, khác biệt giữa tổ chức, đặc trưng đa mức, self-aligned, cập nhật không gian biểu diễn chung | Abstract FedSH (Semantic Scholar) | khớp |
| IRRA có ba objective: IRR, SDM, ID | `reference/paper/2303.12501v1.pdf` | khớp |

### Mục 4: biện luận kết quả

- **Subsection V-D mới** "Accuracy versus Privacy and Cost" (`05_results.tex`), gồm bốn ý:
  - Dữ liệu ở lại camera, kèm lưu ý rằng update vẫn có thể rò rỉ thông tin.
  - Upload 1,875 MiB so với 570,7 MiB mỗi round.
  - Gradient + AdamW: 5,6 MiB so với 1,67 GiB. Ghi rõ là backward vẫn đi qua toàn bộ encoder, nên activation và tính toán không giảm theo tỉ lệ đó.
  - Độ chính xác:
    - LoRA tập trung hơn full fine-tuning CLIP 2,90 R@1 trên RSTPReid và kém 2,83 trên ICFG-PEDES.
    - FL camera kém LoRA tập trung 3,55 và chỉ kém full fine-tuning CLIP 0,65 trên RSTPReid.
    - Trên ICFG-PEDES khoảng cách là 12,11. Bài nói rõ đây là đánh đổi phải cân nhắc.
    - Phần mất là do federation, không phải do chia theo camera, vì chia ngẫu nhiên còn thấp hơn.
- **Table IV mới** (`tab_cost.tex`, sinh từ `gen_tables.py`): bốn tổ hợp full FT hoặc LoRA × tập trung hoặc FL, với các cột dữ liệu có rời camera không, upload mỗi round, số tham số train, gradient + AdamW, và R@1. Hàng "Full FT, FL" là ước tính, không chạy nên không có R@1.
- **Macro mới** trong `paper/scripts/gen_tables.py`:
  - `\nStateMiB` = 5.6 và `\nFullStateGiB` = 1.67, tính bằng 12 byte cho mỗi tham số train (một gradient fp32 và hai moment AdamW fp32). Theo code, AMP giữ tham số ở fp32 và AdamW chỉ ôm tham số train (`federated.py:55`).
  - `\PubIcfgCenBelowClip` = 2.83, có assert đi kèm.
- **Conclusion:** thêm câu về đánh đổi trên từng dataset.
- **Abstract:** thêm câu "trên RSTPReid chỉ kém full fine-tuning CLIP 0,65 điểm dù không ảnh nào rời camera". Đã rút gọn chỗ khác để còn 148 từ (giới hạn 150).

#### Vòng 2 (10/12/2026): bỏ Table IV, viết thành đoạn văn

Bạn thấy Table IV khó hiểu. Lý do:

- Ba cột R@1 trùng hoàn toàn với Table III (54,05/56,74, 56,95/53,91, 53,40/41,80).
- Số mới chỉ có hai cặp: upload 1,875 so với 570,7 MiB, và gradient + AdamW 5,6 MiB so với 1,67 GiB. Cặp upload đã có ở mục III-D.
- Cột "Data leave" ghi yes/no ngược chiều: "yes" là xấu. Ô "--" ở cột upload của hàng tập trung không rõ nghĩa. Hàng "Full FT, FL (estimate)" không có độ chính xác.
- Bảng trộn số của IRRA (60 epoch) với số của mình (20 hoặc 25 epoch) và số ước tính, nên một bảng mang nhiều thông điệp.

Đã sửa:

- **Bỏ Table IV** khỏi `05_results.tex`. Code sinh `tab_cost.tex` trong `gen_tables.py` vẫn giữ, chờ bạn chốt rồi mới xóa.
- **Thêm nhãn** `sec:gap` (V-B) và `sec:published` (V-C) để V-D dẫn lại.
- **V-D viết lại** thành câu mở đầu và hai đoạn:
  - *What federation saves:* dữ liệu ở lại camera; upload ít hơn 304 lần; trạng thái optimizer 5,6 MiB so với 1,67 GiB; hai giới hạn (activation và tính toán không giảm theo tỉ lệ đó; update vẫn có thể rò rỉ thông tin).
  - *What it costs in accuracy:* tách khoảng cách thành hai bước. Từ full FT sang LoRA (cả hai tập trung): +2,90 trên RSTPReid, −2,83 trên ICFG-PEDES. Từ LoRA tập trung sang FL theo camera: −3,55 và −12,11. Vì vậy trên RSTPReid FL chỉ kém full FT 0,65, còn trên ICFG-PEDES phần mất chủ yếu do federation. Phần mất không do chia theo camera, vì chia ngẫu nhiên còn thấp hơn.
- **Kết quả:** paper còn 7 trang, References bắt đầu giữa trang 6. Không có tham chiếu lỗi.

### Ngoài paper

- **`paper/fjcai2027/scripts/to_markdown.py`:** render được hình TikZ mới (thêm thư viện và font Helvetica, lấy cả phần định nghĩa màu và style), và đọc đúng nhãn subsection dạng `\mbox{III-D}`.
- **`paper/fjcai2027/overleaf_manifest.json`:** ghi lại bản đã upload ngày 08/12.

### Tự review (góc nhìn reviewer)

| Câu hỏi reviewer có thể hỏi | Trả lời trong bài |
|---|---|
| Vì sao không so với FL full fine-tuning thật? | Table IV ghi rõ là ước tính và không chạy. Phần chi phí là số tính từ số tham số, không phải số đo. |
| Bộ nhớ thực tế của client? | Chỉ khẳng định phần gradient + optimizer state, và nói rõ activation không giảm theo tỉ lệ đó. Không có số đo GPU nên không đưa vào. |
| FedPETuning làm trên NLP, áp dụng cho CLIP được không? | Bài ghi rõ "for federated language models" và "in the experiments of FedPETuning on language models". |
| ICFG-PEDES mất 12 điểm, vậy FL có đáng không? | Bài nói thẳng đây là đánh đổi phụ thuộc dữ liệu và cần đo trên dữ liệu giống mạng camera thật, không tô vẽ. |
| "First study" | Không đổi. Đã kiểm tra lại arXiv ngày 08/12. |

### Upload lên Overleaf

`make_overleaf.py` cho biết cần upload 24 file (cập nhật 10/12, sau khi vẽ lại Fig. 1 và bỏ Table IV). Các file đã có sẵn trong `paper/fjcai2027/build/overleaf_update/`:

- `00_abstract.tex`, `01_intro.tex`, `02_related.tex`, `03_method.tex`, `04_setup.tex`, `05_results.tex`, `06_conclusion.tex`, `macros.tex`, `main.tex`, `refs.bib`. Không còn `tab_cost.tex`.
- 14 ảnh `rstp_*.jpg` của Fig. 1 (file mới), upload cùng thư mục với `main.tex`.

Mình đã compile thử gói này theo cách của Overleaf (`latexmk -cd`, nằm trong thư mục con): 8 trang, không có tham chiếu lỗi. Làm theo ba bước ở mục "Upload lên Overleaf sau khi sửa" phía trên. Nhớ chạy `pull_overleaf.py` trước để chắc cô chưa sửa trực tiếp trên Overleaf.
