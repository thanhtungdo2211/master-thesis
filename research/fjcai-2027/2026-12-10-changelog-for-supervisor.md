# FJCAI 2027: các thay đổi theo góp ý của cô Diệp (bản 10/12/2026)

So với bản đã upload lên Overleaf ngày 08/12/2026. Bản này đã upload lên Overleaf ngày 11/12/2026, và danh sách dưới đây đã đối chiếu với diff đầy đủ giữa hai bản. Nhật ký chi tiết, gồm nguồn đã đọc cho từng câu, nằm ở [2026-12-09-review-fixes.md](2026-12-09-review-fixes.md).

Bài hiện dài 7 trang, tính cả reference. Nội dung kết thúc ở trang 6, reference chạy từ trang 6 sang trang 7. Bản 08/12 dài 6 trang, nội dung kết thúc ở giữa trang 4.

## Tóm tắt

| Góp ý | Đã sửa | Ở đâu |
|---|---|---|
| 1. Bài còn ngắn; phần I dẫn quá nhanh, cần dẫn FL ⇒ PEFT ⇒ TBPS và giải thích thuật ngữ | Nội dung dài thêm khoảng 1,7 trang (hết giữa trang 4 → hết đầu trang 6). Viết lại phần I theo đúng thứ tự FL ⇒ PEFT ⇒ TBPS; giải thích non-IID, round, FedAvg, FedSH, rank và các metric ngay chỗ xuất hiện lần đầu | Phần I, III, IV |
| 2. Thêm hình mô tả bài toán fine-tuning cho TBPS | Thêm Fig. 1 rộng hai cột, ba panel, dùng ảnh và câu mô tả thật của RSTPReid | Fig. 1, đầu trang 2 |
| 3. Related Work: giải thích PEFT khác, lý do chọn LoRA, giải thích CSKT, DM-Adapter, UP-Person | Viết lại phần II thành năm đoạn, có đoạn riêng cho PEFT, cho PEFT trong TBPS và cho lý do chọn LoRA | Phần II |
| 4. Biện luận LoRA trong FL được gì khi độ chính xác chưa bằng centralized | Thêm mục V-D: đặt cái được (dữ liệu, băng thông, bộ nhớ) cạnh cái mất (độ chính xác, tách làm hai bước); sửa theo cùng lập luận ở Abstract, phần I và Conclusion | Mục V-D, Abstract, phần I, phần VI |

## Góp ý 1: phần I và thuật ngữ

Phần I gồm sáu đoạn, theo thứ tự:

1. **FL:** có server và client; huấn luyện chia thành các communication round; FedAvg lấy trung bình có trọng số theo số mẫu; dữ liệu IID và non-IID; hiện tượng client drift.
2. **PEFT:** CLIP được huấn luyện trên 400 triệu cặp ảnh–văn bản. Full fine-tuning trong FL tốn khoảng 570,7 MiB mỗi lần truyền, cộng thêm gradient và trạng thái optimizer. Ba họ PEFT là prompt, adapter và LoRA.
3. **TBPS:** ví dụ câu truy vấn "a woman in a red coat and black boots"; các phương pháp mạnh nhất đều dựa trên CLIP (IRRA, CSKT, DM-Adapter, UP-Person); mỗi camera tự nhiên là một client non-IID.
4. **Khoảng trống:** federated ReID chỉ xử lý truy vấn bằng ảnh. FedSH dùng ResNet-50 và Bi-LSTM, chưa dùng CLIP. Từ đó nêu ba câu hỏi mở.
5. **Bài này làm gì:** dẫn sang Fig. 1.
6. **Kết quả chính và ba đóng góp.**

Các thuật ngữ được giải thích ở chỗ xuất hiện lần đầu:

| Thuật ngữ | Giải thích ở |
|---|---|
| FL, round, FedAvg, IID/non-IID, client drift | Phần I, đoạn 1 |
| FedAvg (công thức, trọng số n_k/N), một local epoch | Mục III-C |
| FedSH | Phần I, đoạn 4, và phần II, đoạn 4 |
| rank r của LoRA | Mục III-A |
| ba loại skew của non-IID: label, feature, quantity | Mục IV-B |
| R@k, mAP, mINP | Mục IV-C |

## Góp ý 2: hình mô tả bài toán

Fig. 1 là hình rộng hai cột, ba panel:

- **(a) Federated rounds:**
  - Server dùng FedAvg, công thức θ^{t+1} = Σ_k (n_k/N)·θ_k^{t+1}.
  - Server gửi θ^t và learning rate η_t xuống. Mỗi camera gửi lên θ_k^{t+1}, 1,875 MiB mỗi round.
  - 15 camera client, minh họa bằng Cam 1, Cam 5, Cam 10, mỗi camera ba ảnh train thật. Ảnh của Cam 10 là cảnh tối, để thấy khác biệt giữa các camera.
- **(b) Huấn luyện cục bộ trên camera k (ví dụ Cam 5):**
  - Đầu vào là một ảnh và câu mô tả gốc của nó.
  - Image encoder và text encoder bị đóng băng, chỉ phần LoRA được train.
  - SDM loss minh họa bằng hai ma trận p (dự đoán) và q (ground truth).
  - Sơ đồ LoRA h = Wx + (α/r)·BAx, áp dụng trong mọi phép chiếu attention của cả hai encoder.
- **(c) Truy vấn sau T round:**
  - Câu truy vấn thật được so với năm ảnh gallery thật bằng cosine similarity.
  - Hai ảnh có dấu tích là đúng người. Ba ảnh còn lại là người khác cũng mặc áo đỏ hoặc cam.

Ghi chú về hình:

- Ảnh và câu mô tả lấy từ RSTPReid. Hình không chép từ bài nào khác.
- Màu: xám cho cấu trúc và phần đóng băng, cam cho phần được train hoặc được gửi lên.
- Công thức và vị trí LoRA đã đối chiếu với code (`lora.py`, `federated.py`, `main.py`).
- Mức đậm nhạt của p chỉ để minh họa, caption có ghi rõ.

## Góp ý 3: Related Work

Phần II gồm năm đoạn:

1. **CLIP-based TBPS:**
   - Các mô hình TBPS chuyển từ hai backbone riêng sang CLIP.
   - CFine dùng image encoder của CLIP với một text encoder riêng.
   - IRRA dùng ba objective: SDM, implicit relation reasoning và ID loss.
2. **Parameter-efficient fine-tuning** (đoạn mới):
   - Prompt: prompt tuning, prefix tuning, CoOp, VPT.
   - Adapter: Houlsby, CLIP-Adapter.
   - LoRA.
   - So sánh chi phí: adapter thêm độ trễ suy luận; prompt và prefix chiếm độ dài chuỗi và khó tối ưu; LoRA gộp được vào trọng số sau khi train.
3. **PEFT cho TBPS** (đoạn mới): cơ chế của CSKT, DM-Adapter và UP-Person, mỗi phương pháp hai câu, kèm tham chiếu tới Table III.
4. **FL non-IID, ReID và TBPS:**
   - Client drift, FedProx, SCAFFOLD, FedNova.
   - FedPav, FedBPrompt.
   - FedSH được mô tả kỹ hơn.
5. **Federated PEFT và lý do chọn LoRA:** kết quả của FedPETuning, các phương pháp federated LoRA (FedIT, FFA-LoRA, FLoRA, LoRA-FAIR), và bốn lý do thử LoRA trước:
   1. Không thêm chi phí suy luận.
   2. Cân bằng tốt giữa truyền thông và độ chính xác trong federated PEFT.
   3. Là thành phần mạnh nhất trong ablation của UP-Person.
   4. Có sẵn các phương pháp federated LoRA để so sánh về sau.

Mô tả của từng phương pháp đã đối chiếu với bài gốc; bảng đối chiếu nằm trong file nhật ký. Thêm bốn reference: prompt tuning (Lester et al., EMNLP 2021), CoOp (IJCV 2022), VPT (ECCV 2022) và CLIP-Adapter (IJCV 2024).

## Góp ý 4: FL với LoRA đổi lại được gì

Thêm mục **V-D "Accuracy versus Privacy and Cost"**, gồm hai đoạn:

- **What federation saves:**
  - Ảnh và câu mô tả ở lại camera; chỉ các ma trận LoRA được gửi đi.
  - Mỗi round, mỗi client upload 1,875 MiB thay vì 570,7 MiB, ít hơn 304 lần.
  - Gradient và hai moment AdamW chỉ chiếm 5,6 MiB thay vì 1,67 GiB.
  - Kèm hai giới hạn. Activation và tính toán không giảm theo cùng tỉ lệ. Update vẫn có thể làm lộ thông tin, nhưng thí nghiệm của FedPETuning cho thấy update PEFT khó bị khôi phục dữ liệu hơn update toàn mô hình.
- **What it costs in accuracy:** khoảng cách R@1 được tách thành hai bước:

  | | Full FT CLIP, tập trung (IRRA) | LoRA, tập trung | LoRA, FL theo camera |
  |---|---|---|---|
  | RSTPReid | 54,05 | 56,95 (+2,90) | 53,40 (−3,55) |
  | ICFG-PEDES | 56,74 | 53,91 (−2,83) | 41,80 (−12,11) |

  Trên RSTPReid, FL chỉ kém full fine-tuning trên dữ liệu gộp 0,65 điểm, nên đổi lấy các lợi ích ở trên là hợp lý. Trên ICFG-PEDES, phần lớn khoảng cách đến từ federation, và bài nói rõ đây là đánh đổi cần cân nhắc. Phần mất không do chia theo camera, vì chia ngẫu nhiên còn thấp hơn. Bảng trên chỉ để giải thích; trong bài các số này được viết thành câu.

### Các chỗ khác được sửa theo cùng lập luận

Các câu tóm tắt kết quả ở Abstract, phần I và Conclusion cũng được sửa để nêu cả cái mất lẫn cái được. Trích dẫn dưới đây đã thay macro bằng số.

**Abstract, câu cuối.**
- Cũ: "Federated training on camera clients ends 3.55 and 12.11 points below the centralized references, so the cost of federation depends strongly on the dataset."
- Mới: "Camera-level federated training ends 3.55 and 12.11 points below centralized training. On RSTPReid it comes within 0.65 points of full fine-tuning of CLIP on pooled data, although no image leaves its camera."

**Phần I, đoạn 4: thêm câu hỏi mở thứ ba.**
- Cũ có hai câu hỏi: mất bao nhiêu độ chính xác, và non-IID theo camera có làm mất nhiều hơn chia ngẫu nhiên không.
- Mới thêm câu hỏi thứ ba: "and what the federated model offers in exchange". Mục V-D trả lời câu này.

**Phần I, đoạn 6: thêm một câu vào đoạn kết quả.**
- Mới: "On RSTPReid it also ends within 0.65 points of full fine-tuning of CLIP on pooled data as reported by IRRA, although no image leaves its camera and each client trains 0.49M parameters."

**Phần I, đóng góp 2.** Phần I kết thúc bằng danh sách ba đóng góp (gạch đầu dòng). Đóng góp 2 là gạch thứ hai, về khoảng cách độ chính xác so với centralized.
- Cũ: "We measure the accuracy gap between camera-level FL and centralized training, 3.55 and 12.11 R@1 points, with each client uploading 304 times less data per round than full-model exchange."
- Mới: "We measure the accuracy gap between camera-level FL and centralized training, 3.55 and 12.11 R@1 points, and set it against what federated LoRA saves: each client uploads 304 times less data per round than with full-model exchange and keeps gradients and optimizer states for 0.33% of the parameters."

**Conclusion (phần VI).**
- Cũ: "Camera-level FL ended 3.55 R@1 below centralized training on RSTPReid and 12.11 on ICFG-PEDES, so the cost of federation should be measured on data that resemble the target camera network."
- Mới: câu đầu giữ nguyên, phần "so the cost …" được tách ra, và thêm hai câu:
  - "On RSTPReid it came within 0.65 points of full fine-tuning of CLIP on pooled data, while no image left its camera and each client kept optimizer state for 0.49M parameters only."
  - "On ICFG-PEDES the larger gap has to be weighed against the barriers to pooling the footage, so the cost of federation should be measured on data that resemble the target camera network."

Ban đầu có thử thêm một Table IV so sánh chi phí, nhưng đã bỏ. Ba cột R@1 của nó trùng với Table III, và bảng trộn số đã công bố, số của mình và số ước tính nên khó đọc.

Ba số mới (5,6 MiB, 1,67 GiB và 2,83) được tính trong `paper/scripts/gen_tables.py` từ số tham số và kết quả, không nhập tay.

## Các thay đổi nhỏ khác

Các thay đổi này không thuộc riêng góp ý nào. Chúng được thấy khi đối chiếu diff ngày 11/12.

- **Abstract:** câu 2 và câu 4 được viết gọn lại để có chỗ cho câu mới ở cuối. "so federated learning is a natural alternative" thành "which motivates federated learning". "acts as one client, which gives a non-IID partition, and a balanced random (IID) split and centralized training serve as controls" thành "is one non-IID client, with a random (IID) split and centralized training as controls". Abstract hiện có 148 từ, giới hạn là 150.
- **Mục III-C:** "since each camera is a stable silo" thành "because each camera is assumed to stay connected throughout training", để bỏ chữ "silo" chưa được giải thích.
- **Đóng góp 1:** "parameter-efficient fine-tuning" thành "PEFT", vì từ viết tắt đã được định nghĩa ở đoạn 2 phần I.
- **Thay đổi kỹ thuật, không đổi nội dung:**
  - Thêm nhãn cho mục Communication Cost và ba mục đầu của phần V, để V-D tham chiếu tới.
  - `main.tex` thêm hai thư viện TikZ và đường dẫn ảnh cho Fig. 1.

## Kiểm tra citation (10/12/2026)

Bản 08/12 cite 32 reference, bản này cite 37. Thêm 5, không bỏ cái nào:

| Reference thêm | Lý do | Ở đâu |
|---|---|---|
| Prompt tuning (Lester et al., EMNLP 2021) | Góp ý 3: bài gốc của prompt tuning, phương pháp được giải thích trong phần PEFT | Phần I, phần II |
| CoOp (Zhou et al., IJCV 2022) | Góp ý 3: prompt tuning áp dụng cho CLIP, nền của PromptFL mà bài cũng cite | Phần II |
| VPT (Jia et al., ECCV 2022) | Góp ý 3: prompt cho phía ảnh (ViT), kiểu prompt mà FedBPrompt và CSKT dùng | Phần II |
| CLIP-Adapter (Gao et al., IJCV 2024) | Góp ý 3: ví dụ adapter cho CLIP, kiểu adapter mà FedCLIP dùng | Phần II |
| MSMT17 (Wei et al., CVPR 2018) | Bài nói cả hai benchmark lấy ảnh từ MSMT17 với 15 camera, cơ sở của cách chia client theo camera, nhưng trước đây chưa cite | Mục IV-A |

Kết quả kiểm tra:

- Mọi cite key đều có trong `refs.bib`. Không có bài nào bị trùng dưới hai key, build không còn citation lỗi. BibTeX của các reference mới lấy bằng `fetch_bibtex.sh`.
- Không có reference thừa: mỗi reference đều được nói tới trong bài. `refs.bib` còn một số entry bài này không dùng (thuộc báo cáo tiến độ cũ); gói Overleaf chỉ đóng gói các entry được cite.
- BERT và AdamW cũng chưa có cite. Hai chỗ này không cần cite nên không thêm:
  - Câu về CFine đổi "BERT text encoder" thành "a separate text encoder", vẫn đúng.
  - AdamW vẫn được nhắc tên, không kèm cite.
  - Nhờ vậy, danh sách reference không tràn sang trang 8.
- Ba reference chỉ có bản arXiv: SSAN (bài gốc của ICFG-PEDES), CPC (nguồn của InfoNCE) và survey của Bian et al. (2025). Ngày 10/12 đã kiểm tra lại trên arXiv và Crossref: cả ba vẫn chưa có bản công bố chính thức.
- Các chi tiết phụ như ResNet-50, Bi-LSTM, mixed precision hay random erasing cũng không cite, để danh sách reference không dài ra không cần thiết.

## Cần cô cho ý kiến

Danh sách đầy đủ ở [2026-12-08-questions-for-supervisors.md](2026-12-08-questions-for-supervisors.md). Ba câu liên quan trực tiếp đến bản này:

- **Fig. 1 (câu 6):** mình hiểu "FT" trong góp ý 2 là federated fine-tuning cho TBPS, nên hình vẽ cả quá trình train federated lẫn bước truy vấn. Cách hiểu này có đúng ý cô không?
- **Số trang (câu 2):** giới hạn 6–8 trang có tính cả reference không? Bản hiện tại dài 7 trang tính cả reference, nội dung kết thúc ở trang 6.
- **Hình thức phản biện (câu 1):** nếu là double-blind thì phải bỏ tên tác giả, đơn vị, email và Acknowledgment.

## Vòng 2: sửa theo phần cô sửa và comment trên Overleaf (13/12/2026)

Kéo bản trên Overleaf về bằng `pull_overleaf.py` (file zip tải ngày 13/12). Cô sửa ba file:

- **Abstract:** giữ nguyên bản cô sửa. Chỉ sửa một chỗ ngữ pháp: "cameras of RSTPReid and ICFG-PEDES dataset" thành "cameras of the RSTPReid and ICFG-PEDES datasets". Abstract có 154 từ, nằm trong khoảng 150–200 từ mà skeleton của lab khuyên dùng. Template chính thức không giới hạn số từ.
- **Phần I, đoạn 5** (cô comment "thêm mô tả ngắn 2 dataset này + reference"):
  - Thêm một câu giới thiệu hai benchmark, kèm reference: cả hai lấy ảnh từ 15 camera của MSMT17. RSTPReid có hai câu mô tả cho mỗi ảnh và 37,010 cặp ảnh–văn bản để train. ICFG-PEDES có một câu mô tả dài hơn cho mỗi ảnh và 34,672 cặp để train.
  - Giữ cách đánh số (1), (2), (3) của cô, và viết lại thành một câu: "we compare three settings with the same configuration: (1) …; (2) …; and (3) …".
- **Phần II:** giữ chỗ cô thêm "In the third approach," trước LoRA.

Bài thành 8 trang tính cả reference: reference [35]–[37] tràn sang trang 8. Đã thử rút câu mô tả dataset xuống mức ngắn nhất, nhưng bài vẫn 8 trang, nên giữ bản đầy đủ. Bài vẫn nằm trong giới hạn 6–8 trang.
