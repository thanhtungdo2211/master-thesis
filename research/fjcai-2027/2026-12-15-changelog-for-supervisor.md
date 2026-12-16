# FJCAI 2027: các thay đổi theo góp ý của cô Hải ngày 15/12/2026 (bản v4)

Bản này so với v3 (14/12, đã upload Overleaf). Bài còn **7 trang tính cả reference** (v3 có 8 trang). Phần chữ kết thúc ở trang 6, reference chiếm khoảng 60% trang 7. Các số liệu không đổi.

**Bản cuối:** giữ 22 reference (Tùng quyết định ngày 15/12, không thêm lại PromptFL/FedCLIP).

**Cập nhật 16/12 (v5):** cô Diệp chuyển 2 câu trong `03_method.tex` trên Overleaf, xem mục "Bản v5". PDF v5 đã nộp lên CMT.

**Cập nhật:** bản v4 đã gộp 2 chỗ cô sửa trực tiếp trên Overleaf (zip Source `FJCAI2027_LORA_PersonSearch-20261512am.zip`), xem mục "Cô sửa trên Overleaf".

## Tóm tắt

| Góp ý của cô | Đã sửa | Ở đâu |
|---|---|---|
| Kiểm tra toàn bộ reference, đảm bảo là bài có thật | Đối chiếu đủ 36 reference với Crossref, arXiv và trang proceedings chính thức. Bài nào cũng có thật, và tên bài, tác giả, năm, venue, số trang đều đúng | References |
| Chỉ cần khoảng 20 reference | Từ 36 còn 22. Bỏ 14 bài chỉ được nhắc một lần trong Related Work hoặc chỉ được cite kèm CLIP | II, III-B, III-C, VI |
| Khoảng 6 trang hoặc trong 7 trang | Từ 8 còn 7 trang. Không cắt nội dung của phương pháp, thí nghiệm hay kết quả | Toàn bài |
| Dòng 9 của Algorithm 1: bỏ số MiB | Dòng 9 giờ là "Upload θ_k^{t+1} ← θ_k" | Algorithm 1 |
| (Tùng thêm) Bỏ 1.875 MiB ở Fig. 1 cho thống nhất với Algorithm 1 | Bỏ "1.875 MiB" ở mũi tên upload. Nhãn θ^t, η_t (gửi xuống) và θ_k^{t+1} (gửi lên) nằm trên cùng một hàng | Fig. 1(a) |
| Hình 2 trái: vì sao centralized chỉ có 4 điểm | Không sửa bài, chỉ trả lời cô: run centralized trên RSTPReid được cấu hình 20 epoch ngay từ đầu, lịch learning rate cosine kết thúc ở epoch 20, và hình vẽ mỗi 5 epoch nên chỉ có 4 điểm (5, 10, 15, 20). Bài đã ghi 20 epoch ở dấu * của Table II, Table III và ở V-B. Caption Fig. 2 giữ đúng như v3 | (trả lời trong tin nhắn) |
| Bài arXiv nào đã xuất bản thì ghi thông tin bản xuất bản | Chỉ có 2 reference dạng arXiv, và cả hai chưa từng được xuất bản. CPC đã bỏ. ICFG-PEDES giữ bản arXiv, vì đây là bài gốc của dataset và IRRA, CSKT, DM-Adapter, UP-Person cũng cite bản này | References |
| (Cô sửa trên Overleaf) Bỏ "(Fig. 1)" ở Intro và bỏ "$K$ cameras and" ở III-A | Đã gộp vào v4, giữ nguyên chữ của cô | I, III-A |
| (Cô nhắn 15/12) Đổi email trong bài thành email của cô Hải | Dòng email dưới tên tác giả giờ là hai.tranthithanh1@hust.edu.vn. Bài không có dấu tác giả liên hệ nào khác. Danh sách tác giả trên CMT đã dùng đúng email này cho cô Hải. Lúc 14:18 cô Hải nói không cần chuyển, nhưng lúc 14:20 cô Diệp chốt giữ email cô Hải ("Tùng cứ để cô Hải nhé"), nên giữ nguyên | Trang 1 (`main.tex`) |
| (Cô Hải trả lời 14:11) Nhắc Hình 1 "ở mục III" | Cuối đoạn đầu III-A, sau câu FedAvg, thêm: "Fig.~1 gives an overview, and Algorithm~1 summarizes the training procedure." (trước đây là "Algorithm~1 summarizes the procedure.") | III-A |
| (Cô Diệp sửa trên Overleaf, 16/12, bản v5) Chuyển 2 câu của dòng trên | Câu Hình 1 lên đầu III-A: "Fig.~1 gives an overview of the Federated LoRA fine-tuning of CLIP for TBPS." Câu Algorithm 1 thành đoạn riêng ở cuối III-B, sau FedAvg: "Algorithm~1 summarizes the whole training procedure." Giữ nguyên chữ của cô | III-A, III-B |

Title, Abstract, IV, V (kể cả caption Fig. 2) và mọi con số giữ nguyên. Phần chữ của Intro chỉ đổi đúng chỗ cô sửa. Ở trang 1, dòng email đổi theo yêu cầu của cô.

## Cô sửa trên Overleaf (zip `FJCAI2027_LORA_PersonSearch-20261512am.zip`)

**Cách kiểm tra:** em so ba bản của từng file:
- bản v3 đã upload, làm gốc chung (hash khớp `overleaf_manifest.json`);
- bản đang có trên Overleaf;
- bản v4 trong repo.

Kết quả:
- Cô chỉ sửa 2 file, `01_intro.tex` và `03_method.tex`. Mọi file khác trên Overleaf vẫn đúng như bản v3 đã upload.
- Hai folder khác trong project không đổi.

| Ở đâu | Bản v3 | Cô sửa thành |
|---|---|---|
| I. Intro, đoạn "In this paper" | "...fine-tuning of CLIP for TBPS (Fig.~\ref{fig:overview}) using a frozen CLIP ViT-B/16 backbone..." | "...fine-tuning of CLIP for TBPS using a frozen CLIP ViT-B/16 backbone..." |
| III-A, câu đầu | "We consider $K$ cameras and $K$ clients, where client $k$ is the computing node that stores the images of camera $k$..." | "We consider $K$ clients, where client $k$ is the computing node that stores the images of camera $k$..." |

**Cách gộp:**
- Dùng `git merge-file` (v4, gốc v3, bản của cô): 0 xung đột.
- Kiểm tra hai chiều:
  - bản gộp khác v4 đúng ở 2 chỗ cô sửa;
  - bản gộp khác bản của cô đúng ở các sửa của v4 (Fig. 1(a), Algorithm 1 dòng 9, hai cite ở III-B và III-C).
- Chữ trong PDF so với v4 trước khi gộp chỉ khác đúng 2 chỗ này.
- Bài vẫn 7 trang, 22 reference.

**Phát hiện khi audit (đã xử lý, xem dòng cuối):** sau khi bỏ "(Fig. 1)", Hình 1 không còn được nhắc ở đâu trong phần chữ. Câu "outlined in Fig. 1" thuộc Intro cũ và đã bị comment. Theo quy ước của IEEE, hình nào cũng phải được nhắc trong bài. Em đề xuất sửa cuối đoạn III-A như sau, chưa sửa vì chờ quyết định:
> ...the server aggregates the uploads with FedAvg (Eq. 5); Fig.~1 and Algorithm~1 summarize the procedure.

Cô Hải trả lời "nói ở mục III" (14:11). Câu đã thêm vào cuối đoạn đầu III-A:
> ...the server aggregates the uploads with FedAvg (Eq. 5). Fig.~1 gives an overview, and Algorithm~1 summarizes the training procedure.

Lý do chọn chỗ này:
- Đây là chỗ đầu tiên mục III mô tả cả quy trình.
- Câu này vốn đã nhắc Algorithm 1.
- Hình 1 được nhắc lần đầu ở mục III, trước Fig. 2 và Fig. 3 ở mục V, nên thứ tự đánh số đúng.

Bài vẫn 7 trang. Trang 3 đã xem bằng ảnh: không có khoảng trắng lạ.

**Ảnh cũ trên Overleaf:** có 6 ảnh không còn dùng: `rstp_0111_c5_0017.jpg`, `rstp_0947_c10_0020.jpg`, `rstp_1878_c10_0018.jpg`, `rstp_2672_c5_0012.jpg`, `rstp_2946_c5_0013.jpg`, `rstp_3181_c10_0045.jpg`. Chúng có từ một bản Fig. 1 cũ, trước khi có manifest, và không ảnh hưởng đến việc compile. Xóa hay để nguyên đều được.

## Reference: từ 36 còn 22

### Cách kiểm tra

Script `paper/fjcai2027/scripts/check_refs.py` đọc các key được cite trong `build/main.aux`, rồi so từng entry trong `refs.bib` với nguồn gốc:
- **Bài có DOI:** Crossref.
- **Bài chỉ có trên arXiv:** arXiv.
- **Bài không có DOI:** trang proceedings chính thức: PMLR, NeurIPS, MLSys, ICLR, CVF, và trang số tạp chí IEEE Data Eng. Bull.

Kết quả:
- **v3 (36 reference):** 36/36 có thật. Tên bài, đủ tác giả theo đúng thứ tự, năm, venue, volume và số trang đều khớp nguồn.
- **v4 (22 reference):** chạy lại, được 22/22 OK.

Em cũng đọc lại bài gốc cho từng câu có trích dẫn trong paper. Tất cả đều khớp, chi tiết ở `2026-12-15-references-and-length-plan.md`, mục 2.

### 22 reference còn lại (số mới)

| Số | Reference | Vai trò trong bài |
|---|---|---|
| 1 | CUHK-PEDES (Li et al., CVPR 2017) | định nghĩa TBPS |
| 2 | CLIP (Radford et al., ICML 2021) | backbone |
| 3 | IRRA (Jiang và Ye, CVPR 2023) | SDM loss, baseline full fine-tuning |
| 4–6 | CSKT, DM-Adapter, UP-Person | các phương pháp PEFT cho TBPS, Table III |
| 7 | FedAvg (McMahan et al., AISTATS 2017) | thuật toán FL |
| 8 | LoRA (Hu et al., ICLR 2022) | phương pháp PEFT dùng trong bài |
| 9, 10 | FedPav, FedBPrompt | FL cho person re-identification (Intro) |
| 11 | FedSH (Ma et al., TMM 2024) | FL cho TBPS, gần bài mình nhất |
| 12–14 | RSTPReid, ICFG-PEDES, MSMT17 | dữ liệu và camera |
| 15, 16 | Prompt tuning (Lester et al.), Adapter (Houlsby et al.) | bài gốc của hai nhóm PEFT mà Related Work giải thích |
| 17 | Non-IID silos (Li et al., ICDE 2022) | định nghĩa label, feature và quantity skew |
| 18 | SCAFFOLD | client drift, hướng nghiên cứu tiếp |
| 19 | FedNova | phân tích ở V-A |
| 20 | FedPETuning | lý do chọn LoRA, quyền riêng tư (V-D) |
| 21 | FedIT | cách tổng hợp LoRA của bài |
| 22 | Ye et al. (TPAMI 2022) | nguồn của độ đo mINP |

### 14 reference đã bỏ (số cũ ở v3)

**Cách kiểm tra diff:** em dựng lại mã nguồn v3 bằng cách đảo ngược đúng các sửa của hôm nay. Bản dựng lại build ra PDF có phần chữ giống hệt file v3 đã nộp (8 trang, 36 reference). Sau đó em so v3 với v4 từng chữ (`git diff --word-diff`). Diff chỉ có các thay đổi liệt kê trong file này. Không reference nào bị bỏ còn được cite ở đâu: build không có citation thiếu.

| Số cũ | Reference | Câu ở v3 | Ở v4 | Mức quan trọng |
|---|---|---|---|---|
| 15 | CFine (TIP 2023) | II: "CFine fine-tunes the CLIP image encoder together with a separate text encoder." | bỏ câu | thấp: chỉ liệt kê, không có trong Table III |
| 16 | Cao et al. (AAAI 2024) | II: "show that a plain CLIP dual encoder performs well with suitable data augmentation and losses" | bỏ câu | thấp–vừa: ủng hộ việc dùng CLIP dual encoder thuần, nhưng bài không dựa vào kết quả của họ |
| 18 | Prefix tuning (ACL 2021) | II, đoạn PEFT: "prefix tuning prepends trainable vectors to the activations of every layer" | bỏ; câu chi phí đổi "prompts and prefixes" thành "prompts" | thấp |
| 19, 20 | CoOp (IJCV 2022), VPT (ECCV 2022) | II, đoạn PEFT: ví dụ prompt cho CLIP và cho ViT | bỏ câu | thấp: nhóm prompt vẫn được giải thích và cite Lester [15] |
| 22 | CLIP-Adapter (IJCV 2024) | II, đoạn PEFT: "or on top of the CLIP features, as in CLIP-Adapter" | bỏ vế này | thấp: nhóm adapter vẫn cite Houlsby [16] |
| 25 | FedProx (MLSys 2020) | II: "adds to the local loss a proximal term"; VI: cite cho "drift correction" | II bỏ câu; VI cite SCAFFOLD và FedNova | vừa: phương pháp non-IID kinh điển, nhưng bài không dùng hay so sánh |
| 27, 28 | PromptFL (TMC 2024), FedCLIP (2023) | II: "federate prompts or adapters of CLIP for image classification" | bỏ câu | vừa: gần nhất về FL + PEFT trên CLIP, nhưng cho phân loại ảnh, không phải TBPS |
| 31–33 | FFA-LoRA, FLoRA, LoRA-FAIR | II: "... propose remedies" cho cách tổng hợp LoRA của FedIT | bỏ vế này; câu FedIT vẫn nêu vấn đề | thấp–vừa: chỉ liên quan đến hướng nghiên cứu tiếp |
| 34 | ViT (ICLR 2021) | III-B: cite kèm CLIP cho "ViT-B/16" | chỉ cite CLIP | thấp: mô hình dùng là ViT-B/16 do CLIP phát hành |
| 35 | CPC (arXiv 2018) | III-C: cite kèm CLIP cho "the InfoNCE loss of CLIP" | chỉ cite CLIP | thấp: bản arXiv, chưa từng xuất bản |

Không reference nào bị bỏ hỗ trợ một con số, một dataset, một baseline, một thành phần của phương pháp, hay một câu ở Abstract, Intro, Results. Cũng không bài nào có trong Table III.

Hai cụm có mức "vừa" là FedProx và PromptFL/FedCLIP. Nếu cô muốn giữ phần nói về federated prompt/adapter cho CLIP, có thể thêm lại câu PromptFL/FedCLIP. Khi đó bài có 24 reference, vẫn 7 trang (đã build thử).

**Số cũ → số mới** của các reference giữ lại: [1]–[14] giữ nguyên, [17]→[15], [21]→[16], [23]→[17], [24]→[18], [26]→[19], [29]→[20], [30]→[21], [36]→[22].

### Các câu đã sửa

**II. Related work**
- *CLIP-based TBPS:* bỏ câu về CFine và câu về Cao et al.
- *Parameter-efficient fine-tuning:* vẫn giải thích ba nhóm prompt, adapter và LoRA, nhưng mỗi nhóm chỉ cite một bài gốc:
  > Prompt-based methods learn continuous vectors that are fed to the frozen model together with its input; prompt tuning~[15], for example, prepends trainable token embeddings to the input text. Adapter-based methods insert small bottleneck networks into the frozen model, for example inside every Transformer block~[16].

  Câu so sánh chi phí đổi "prompts and prefixes" thành "prompts", vì prefix tuning không còn được giới thiệu.
- *PEFT for TBPS:* giữ nguyên phần giải thích CSKT, DM-Adapter và UP-Person.
- *FL under non-IID data:* bỏ câu FedProx. Giữ SCAFFOLD, FedNova, FedPav, FedBPrompt và FedSH.
- *Federated PEFT and the choice of LoRA:*
  - Bỏ câu PromptFL và FedCLIP.
  - Câu FedIT đổi thành: "FedIT~[21] averages the two low-rank factors separately, although the average of their products differs from the product of their averages."
  - Lý do chọn LoRA còn ba thay vì bốn. Lý do bị bỏ là "the existing federated LoRA methods give reference points for later work", vì các phương pháp đó không còn được cite.

**III. Method**
- III-B: "the released CLIP ViT-B/16~[2]" (bỏ cite ViT).
- III-C: "the InfoNCE loss of CLIP~[2]" (bỏ cite CPC).
- Algorithm 1, dòng 9: bỏ "(1.875 MiB)".

**V. Results:** không đổi. Lúc đầu bản v4 có thêm "which runs 20 epochs on RSTPReid" vào caption Fig. 2. Sau đó Tùng quyết định bỏ, vì thông tin này đã có trong bài, nên caption giữ đúng như v3: "R@1 on the test set every five rounds (epochs for centralized training)."

**VI. Conclusion:** câu hướng nghiên cứu tiếp đổi thành "Future work includes drift correction~[18], the normalized averaging of FedNova~[19], LoRA-specific aggregation on the server, other TBPS models and PEFT methods, and real camera streams." Câu cũ cite FedProx và trỏ về Section II.

## Hình và thuật toán

- **Algorithm 1:** dòng 9 chỉ còn "Upload θ_k^{t+1} ← θ_k".
- **Fig. 1(a):** bỏ "1.875 MiB". Nhãn của mũi tên gửi trọng số global xuống (θ^t, η_t) và nhãn của mũi tên gửi lên (θ_k^{t+1}) giờ nằm trên cùng một hàng, ở giữa mũi tên. Bản hình riêng `figures/src/fig_overview_standalone.tex` cũng được sửa giống hệt.
- **Fig. 2:** số liệu trong `paper/results/C1true_args.json` và `C1true_log.csv`:
  - Run centralized RSTPReid được cấu hình 20 epoch. Lịch cosine kết thúc ở epoch 20, khi learning rate về 1e-6.
  - R@1 cao nhất là 58,85 ở epoch 9, rồi đi ngang trong khoảng 56,2–57,7 từ epoch 10. Loss ở epoch 18–20 khoảng 8,1.
  - Bài đã ghi 20 epoch từ trước: ở dấu * của Table II và Table III ("*20 epochs"), và ở V-B ("On RSTPReid the centralized run ends after 20 epochs..."). Vì vậy caption Fig. 2 không cần ghi thêm, và giữ đúng như v3.

Số MiB vẫn còn trong phần chữ, ở Abstract, Intro, III-E và V-D. Đây là chi phí truyền thông mà bài báo cáo, và cô chỉ yêu cầu bỏ ở Algorithm 1.

## Bài arXiv

| | v3 (36 reference) | v4 (22 reference) |
|---|---|---|
| Entry dạng arXiv | [13] Z. Ding, C. Ding, Z. Shao, and D. Tao, "Semantically self-aligned network for text-to-image part-aware person re-identification," arXiv:2107.12666, 2021. | [13] giữ nguyên |
| | [35] A. van den Oord, Y. Li, and O. Vinyals, "Representation learning with contrastive predictive coding," arXiv:1807.03748, 2018. | đã bỏ |

Cả hai bài chưa từng được xuất bản. Em kiểm tra ba nguồn:
- Trên arXiv, cả hai không có journal ref hay DOI.
- OpenAlex chỉ có bản arXiv.
- Crossref không có bản xuất bản, kể cả khi tìm theo tên tác giả Zefeng Ding.

**Vì sao vẫn giữ ICFG-PEDES dạng arXiv:**
- Đây là bài gốc giới thiệu dataset ICFG-PEDES. Một nửa thí nghiệm của bài chạy trên dataset này, nên phải cite nguồn gốc của nó.
- Bài này chưa có bản xuất bản nào để thay, nên vẫn đúng ý cô ("bài đã xuất bản thì ghi bản xuất bản").
- Các bài mình so sánh đều cite đúng bản arXiv:2107.12666 này: IRRA (CVPR 2023), CSKT (ICASSP 2024), DM-Adapter (AAAI 2025) và UP-Person (TCSVT 2025).

**CPC:** loss InfoNCE giờ chỉ cite CLIP, vì bài nói về "the InfoNCE loss of CLIP".

Mọi reference khác đều là bản đã xuất bản: bài tạp chí hoặc hội nghị có DOI, hoặc proceedings chính thức.

## Tin nhắn gửi cô

Bản Tùng gửi (15/12), gửi sau khi đã upload Overleaf và cập nhật CMT:

> Dạ em đã sửa theo góp ý của cô ạ:
> - Algorithm 1 dòng 9: em đã bỏ số MiB. Ở Fig. 1 em cũng bỏ cái chỗ 1.875 MiB luôn ạ
> - Reference: trước đó em đã đối chiếu toàn bộ 36 reference với Crossref, arXiv và trang proceedings rùi ạ.1 số comment trước của cô Diệp về việc trình bày về pfeft nên e có cite thêm 4 bài, nhưng hiện tại em rút còn 22 reference thui ạ.
> - arXiv: bài CPC cô note bên trên em đã bỏ ạ, hiện chỉ còn bài về ICFG-PEDES là SSAN (Ding et al.) chỉ có bản arXiv, và IRRA, CSKT, DM-Adapter, UP-Person cũng cite bản arXiv này, nên em giữ ạ.
> - chỗ cô sửa trên Overleaf (bỏ "(Fig. 1)") Sau khi bỏ "(Fig. 1)" thì Hình 1 không còn được nhắc trong paper hiện tại nên là cô có muốn em thêm phần nói về fig 1 này ở đâu không ạ
> Em đã cập nhật bản mới lên Overleaf và CMT, cô xem giúp em ạ.

Có thể thêm một dòng về email: "- Email trong bài em đã đổi thành email của cô Hải ạ."

Tin nhắn tiếp theo, gửi sau khi đã upload `03_method.tex` và thay PDF trên CMT:

> @Thanh Hai Dạ em đã thêm câu nhắc Hình 1 ở mục III (cuối đoạn đầu III-A): "Fig. 1 gives an overview, and Algorithm 1 summarizes the training procedure." Email trong bài em vẫn để email của cô theo ý cô Diệp ạ. Em đã cập nhật bản mới lên Overleaf và CMT rồi, cô check nốt giúp em ạ.

Căn cứ của các ý trên:
- 4 bài thêm theo góp ý 3 của cô Diệp là Lester (prompt tuning), CoOp, VPT và CLIP-Adapter (`2026-12-10-changelog-for-supervisor.md`). Bản 22 reference giữ Lester. Nhóm adapter cite Houlsby, bài này có từ trước vòng 1.
- Đoạn PEFT for TBPS (CSKT, DM-Adapter, UP-Person), cũng theo góp ý của cô Diệp, vẫn giữ nguyên.

Một dòng tùy chọn để đính chính câu đã trả lời cô ("dừng vì weight bão hòa"):
> - Hình 2: em xin nói lại cho đúng, run centralized trên RSTPReid được đặt 20 epoch ngay từ đầu chứ không phải dừng sớm. R@1 đi ngang từ khoảng epoch 10, và hình vẽ mỗi 5 epoch nên chỉ có 4 điểm ạ.

## Upload Overleaf và CMT

**Đã làm (15/12):**
- Khoảng 12:50: upload bộ 6 file của v4 (đã gộp phần cô sửa, caption Fig. 2 bản dài). PDF của bản đó đã được nộp lên CMT.
- 13:24: upload `main.tex` (đổi email) và `05_results.tex` (caption ngắn). PDF bản 13:21 đã được nộp lên CMT. Tin nhắn gửi cô lúc 13:28.
- Kiểm tra zip Source `FJCAI2027_LORA_PersonSearch-20261512pm.zip` (16:54):
  - folder bài báo trên Overleaf trùng từng byte với gói 13:21, nên cả hai file đã lên đúng và cô không sửa gì thêm trên Overleaf;
  - hai folder khác của project không đổi;
  - so với repo, Overleaf chỉ khác `03_method.tex`, tức là câu nhắc Hình 1;
  - `overleaf_manifest.json` đã ghi lại trạng thái lúc 16:54.

**Xong (15/12, khoảng 17:00):**
- Tùng đã upload `03_method.tex` lên Overleaf và thay PDF bản 16:52 trên CMT.
- Đã chạy `make_overleaf.py --uploaded`: Overleaf và repo giữ cùng một bài, không còn file nào cần upload.
- Đang chờ cô review tiếp.

Kiểm tra đã chạy (sau khi gộp phần cô sửa):
- `check_refs.py` trên bản v4: 22/22 OK. Sau khi gộp, danh sách 22 reference và số thứ tự không đổi.
- Bài build bằng latexmk:
  - 7 trang A4, 22 reference;
  - không có citation hoặc label bị thiếu, không có "??";
  - có một cảnh báo "Overfull vbox 1.76pt" ở trang reference, có từ bản v4 trước và không nhìn thấy được.
- Trang 1–3 đã xem bằng ảnh: bố cục ổn, các cột đầy đến cuối trang.
- Giả lập: lấy folder của cô trên Overleaf rồi chép đè các file v4. Kết quả trùng từng byte với gói Overleaf của repo, chỉ thừa 6 ảnh cũ không dùng.
- Gói đã upload lúc 12:47 so với gói hiện tại: chỉ khác `05_results.tex` (caption Fig. 2) và `main.tex` (email). Giả lập gói 12:47 cộng 2 file này cho ra đúng gói hiện tại.
- Đổi email: chữ trong PDF chỉ khác đúng dòng email, bài vẫn 7 trang.
- Câu nhắc Hình 1 ở III-A:
  - chữ trong PDF chỉ thêm đúng câu này;
  - bài nhắc đủ Fig. 1, 2, 3;
  - 7 trang, 22 reference, không có citation hoặc label bị thiếu;
  - hai gói Overleaf compile ra phần chữ giống hệt bản trong repo.
- Hai gói Overleaf (chia file và một file) compile bằng pdfLaTeX ra 7 trang, và phần chữ giống hệt bản build trong repo.
- Abstract trong PDF khớp từng chữ với `FJCAI2027_CMT_abstract-v3.txt`.
- Hình riêng Fig. 1 qua figtool: hard = 0. Hai cảnh báo nhỏ nằm ở panel (b), có từ trước và không liên quan đến chỗ sửa.

## Bản v5 (16/12/2026)

**Cô sửa gì** (zip Source `FJCAI2027_LORA_PersonSearch.zip`, tải 14:43):
- `pull_overleaf.py` so ba bản. Chỉ `03_method.tex` khác, mọi file khác trên Overleaf đúng như gói đã upload 15/12. 6 ảnh "chỉ có trên Overleaf" là ảnh cũ không dùng, đã biết từ trước.
- Câu "Fig.~1 gives an overview, and Algorithm~1 summarizes the training procedure." ở cuối đoạn đầu III-A được tách làm hai:
  - đầu III-A: "Fig.~\ref{fig:overview} gives an overview of the Federated LoRA fine-tuning of CLIP for TBPS."
  - đoạn riêng ở cuối III-B, sau câu FedIT: "Algorithm~\ref{alg:fedlora} summarizes the whole training procedure."
- Không đổi số liệu, citation, hình hay caption.

**Đã làm:**
- Chép `03_method.tex` của cô vào `sections/` (trước đó bản trong repo trùng từng byte với gói đã upload, nên chép đè không mất gì).
- Build: 7 trang, 22 reference, không có citation hoặc label bị thiếu, không có "??". Vẫn chỉ có cảnh báo "Overfull vbox 1.76pt" cũ.
- Gói Overleaf build lại trùng với bản trên Overleaf, đã chạy `make_overleaf.py --uploaded`. Không cần upload gì lên Overleaf.
- 14:44: PDF lưu thành `FJCAI2027_LORA_PersonSearch-v5.pdf`. Tùng đã thay PDF trên CMT.
- Bản tải lại từ trang submission của CMT (`FJCAI2027_LORA_PersonSearch-v5 (1).pdf`) trùng từng byte với bản build (sha256 `fb917592…122c42d`).

**Hạn CMT:** ghi chú cũ "14:59 ngày 16/12" chưa được kiểm chứng trên trang CMT (có thể nhầm với giờ tạo bài 2026-12-11 14:59:12). PDF v5 đã lên trước 14:59 nên không ảnh hưởng.
