# Kiểm tra reference và plan rút gọn (15/12/2026)

Góp ý mới của cô:

> em check lại toàn bộ các reference nhé, ensure they are real references. Nếu bài nào không quá quan trọng em có thể bỏ qua, chỉ cần để 20 references là được. Cô nghĩ để khoảng 6 trang hoặc trong 7 trang là đẹp.

Trạng thái: **đã áp dụng bản 22 reference** (mục 8) cùng các sửa theo comment của cô Hải, ngày 15/12. Changelog: `2026-12-15-changelog-for-supervisor.md`. Số [n] dưới đây là số của bản v3 hiện tại (36 reference, 8 trang).

## 1. Reference có thật không, metadata có đúng không

Script mới: `paper/fjcai2027/scripts/check_refs.py`. Script đọc các key được cite trong `build/main.aux`, rồi so từng entry trong `paper/refs.bib` với nguồn gốc:

| Loại entry | Nguồn đối chiếu | Số lượng |
|---|---|---|
| Có DOI | Crossref API | 23 |
| Chỉ có arXiv | arXiv API | 2 ([13] ICFG-PEDES/SSAN, [35] CPC) |
| Không DOI | Trang chính thức: PMLR (CLIP, FedAvg, Houlsby, SCAFFOLD), BibTeX trên MLSys (FedProx), NeurIPS (FedNova), ICLR 2024 proceedings (FFA-LoRA), CVF open access (FedBPrompt), trang số tạp chí IEEE Data Eng. Bull. 46(1) (FedCLIP), danh sách bài được nhận ICLR 2022 (LoRA) và ICLR 2021 (ViT) | 11 |

Kết quả: **36/36 reference có thật.** Tên bài, đủ tác giả theo đúng thứ tự, năm, venue, volume và số, trang đều khớp nguồn. Chạy lại: `cd paper/fjcai2027 && python3 scripts/check_refs.py`.

Ghi chú:
- Semantic Scholar API trả 429 (bị giới hạn) nên không dùng. OpenReview chặn script, vì vậy LoRA và ViT được đối chiếu bằng danh sách bài được nhận trên iclr.cc.
- Năm trong key BibTeX (ví dụ `mcmahan2023...`, `karimireddy2021...`) chỉ là tên key. Năm in ra lấy từ trường `year` và đều đúng (2017, 2020).
- [13] ICFG-PEDES được cite bằng bản arXiv 2021 của SSAN. Đây là bài giới thiệu bộ dữ liệu, các paper TBPS khác cũng cite như vậy.

## 2. Nội dung trích dẫn: câu trong bài có đúng với bài được cite không

| Câu trong bài | Nguồn đã đọc | Kết quả |
|---|---|---|
| [1] TBPS có ứng dụng trong giám sát | CUHK-PEDES (arXiv 1702.05729): "important applications in video surveillance", "criminal suspects" | khớp, xem lưu ý (a) |
| [3] IRRA: ba objective SDM, IRR và ID; ảnh 384×128; 60 epoch; baseline InfoNCE 54.05/56.74 | IRRA PDF, Mục 3–4 và Table 4 | khớp |
| [4]–[6] cơ chế CSKT, DM-Adapter, UP-Person; đều 60 epoch; ablation LoRA của UP-Person | abstract và PDF (đối chiếu vòng 1), số epoch kiểm tra lại hôm nay trong cả ba PDF | khớp |
| [8] adapter thêm độ trễ, prompt/prefix khó tối ưu và chiếm độ dài chuỗi; LoRA gộp được vào trọng số | LoRA, Mục 3 (đối chiếu vòng 1) | khớp |
| [9] FedPav thử cả kịch bản client là dataset và client là camera | arXiv 2008.11560: "federated-by-camera", "federated-by-dataset" | khớp |
| [10] FedBPrompt đóng băng ViT, chỉ train prompt để giảm truyền thông, bài toán ReID | abstract trên CVF | khớp |
| [11] FedSH: ResNet-50 + Bi-LSTM; đồng nhất trong tổ chức, khác biệt giữa tổ chức; đặc trưng đa mức; mạng self-aligned; chỉ gửi common subspace; đánh giá trên CUHK-PEDES và ICFG-PEDES; để CLIP cho future work | toàn văn FedSH (TMM 2024) | khớp |
| [23] label skew, feature skew, quantity skew | arXiv 2102.02079 | khớp |
| [24] client drift | SCAFFOLD | khớp |
| [26] FedAvg ngầm gán trọng số p_k·τ_k; hội tụ về điểm dừng của surrogate objective; phát biểu cho local SGD | FedNova (arXiv 2007.07481), Mục 3–4 và Theorem 1 | khớp, xem lưu ý (b) |
| [29] LoRA truyền ít hơn adapter/prefix và giữ trên 95% FedFT; tấn công DLG lấy được ít chữ hơn từ update PEFT (−40,7% so với FedFT) | FedPETuning (arXiv 2212.10025), Mục 1 và 5 | khớp |
| [30] FedIT tổng hợp tham số LoRA bằng FedAvg (A và B lấy trung bình riêng) | FedIT (arXiv 2305.05644): "aggregates the received adapters' parameters"; FLoRA cũng mô tả "FedIT averages local A and B independently" | khớp |
| [36] mINP | Ye et al. (arXiv 2001.04193) đề xuất mINP | khớp |
| [12]–[14] RSTPReid hai mô tả/ảnh, ICFG-PEDES một mô tả/ảnh, MSMT17 15 camera | dữ liệu và `gen_dataset_stats.py` (assert 15 camera) | khớp |

Lưu ý:
- **(a)** Intro (chữ của cô) viết "surveillance investigation and missing-person search~[1]". Bài [1] có nhắc giám sát video và truy tìm nghi phạm, nhưng không nhắc tìm người mất tích. Có thể giữ nguyên, vì đây chỉ là ví dụ ứng dụng. Nếu muốn chặt hơn thì bỏ "and missing-person search".
- **(b)** V-A viết "For local SGD, FedNova shows ...". Câu này đúng với FedNova. Client của mình dùng AdamW (IV-C), nên phép suy ra cho bài mình chỉ mang tính gợi ý. Có thể thêm "(our clients use AdamW)" nếu muốn chặt hơn; câu hiện tại không sai.

## 3. Plan: còn 20 reference

Nguyên tắc: giữ các reference mà phương pháp, dữ liệu, bảng so sánh, Intro (chữ của cô) và phần phân tích dựa vào. Bỏ các reference chỉ được nêu một lần trong Related Work để liệt kê phương pháp liên quan.

**Giữ (20):**

| [n] | Reference | Vai trò |
|---|---|---|
| 1 | CUHK-PEDES (Li et al., CVPR 2017) | định nghĩa TBPS (Intro) |
| 2 | CLIP | backbone |
| 3 | IRRA | SDM loss, baseline full fine-tuning, giao thức |
| 4–6 | CSKT, DM-Adapter, UP-Person | Table III, lý do chọn LoRA |
| 7 | FedAvg | thuật toán |
| 8 | LoRA | phương pháp |
| 9, 10 | FedPav, FedBPrompt | federated ReID, Intro của cô cite cả hai |
| 11 | FedSH | FL cho TBPS, gần nhất |
| 12–14 | RSTPReid, ICFG-PEDES, MSMT17 | dữ liệu và camera |
| 23 | Non-IID silos (Li et al., ICDE 2022) | định nghĩa skew (IV-B, V-A) |
| 24 | SCAFFOLD | client drift, future work |
| 26 | FedNova | phân tích V-A |
| 29 | FedPETuning | lý do chọn LoRA, quyền riêng tư (V-D) |
| 30 | FedIT | cách tổng hợp LoRA của bài |
| 36 | Ye et al. (survey ReID) | nguồn của mINP (IV-C) |

**Bỏ (16):**

| [n] | Reference | Chỉ cite ở |
|---|---|---|
| 15, 16 | CFine; Cao et al. | II, mỗi bài một câu |
| 17–22 | Prompt tuning, prefix tuning, CoOp, VPT, Houlsby adapter, CLIP-Adapter | II, đoạn PEFT |
| 25 | FedProx | II, kết luận |
| 27, 28 | PromptFL, FedCLIP | II, một câu |
| 31–33 | FFA-LoRA, FLoRA, LoRA-FAIR | II, một câu |
| 34 | ViT | III-B (cite kèm CLIP) |
| 35 | CPC/InfoNCE | III-C (cite kèm CLIP) |

## 4. Sửa chữ (3 file; Intro, IV, V và Abstract không đổi)

`refs.bib` không cần sửa, vì BibTeX chỉ in các reference được cite.

**`02_related.tex`**
- CLIP-based TBPS: bỏ câu CFine và câu Cao et al.
- PEFT: vẫn giải thích ba nhóm prompt, adapter và LoRA (cô Diệp yêu cầu ở vòng 1), nhưng không cite riêng sáu bài gốc:
  > Prompt-based methods learn continuous vectors that are fed to the frozen model together with its input or prepended to the activations of its layers. Adapter-based methods insert small bottleneck networks into the frozen model. In the third approach, LoRA~[8] ...

  Câu so sánh chi phí giữa ba nhóm vẫn cite LoRA [8].
- PEFT for TBPS (CSKT, DM-Adapter, UP-Person): giữ nguyên.
- FL non-IID: bỏ câu FedProx. Giữ SCAFFOLD, FedNova, FedPav, FedBPrompt và đoạn FedSH.
- Federated PEFT: bỏ câu PromptFL/FedCLIP. Câu FedIT đổi thành:
  > FedIT~[30] averages the two low-rank factors separately, although the average of their products differs from the product of their averages.

  Lý do chọn LoRA giảm từ bốn xuống ba. Lý do bị bỏ là "the existing federated LoRA methods give reference points", vì không còn cite các phương pháp đó. Câu cuối "adopts the simple FedIT-style averaging as the reference" vẫn giữ.

**`03_method.tex`**
- ViT-B/16 chỉ cite CLIP (bỏ ViT).
- InfoNCE của CLIP chỉ cite CLIP (bỏ CPC).

**`06_conclusion.tex`**
- Future work:
  > drift correction~[SCAFFOLD], the normalized averaging of FedNova~[26], LoRA-specific aggregation on the server, other TBPS models and PEFT methods, and real camera streams.

  FedNova khớp với phân tích ở V-A. Bỏ cụm "(Section II)" vì Section II không còn liệt kê các phương pháp tổng hợp LoRA.

## 5. Số trang

Đã thử trên một bản sao trong scratchpad, chưa sửa repo.

| | Số trang | Nội dung kết thúc | Reference kết thúc |
|---|---|---|---|
| v3 hiện tại (36 ref) | 8 | trang 6 | khoảng 1/4 trang 8 |
| Plan (20 ref) | **7** | trang 6 (Conclusion và tiêu đề References ở trang 6) | khoảng 1/2 trang 7 |

Plan đạt mức "trong 7 trang", với nội dung chính vừa đủ 6 trang. Để cả bài còn 6 trang thì phải cắt thêm khoảng một cột (~60 dòng), tức là bỏ Algorithm 1, Table IV hoặc một phần V-D/III. Không nên làm, trừ khi cô yêu cầu.

## 6. Phương án khác (nếu bạn hoặc cô muốn)

- Thêm lại Lester (prompt tuning) và Houlsby (adapter), lên 22 reference, nếu cô muốn có nguồn gốc cho hai nhóm PEFT.
- Bỏ Ye [36] và viết "following IRRA [3]" cho các độ đo, còn 19 reference.
- Đổi FedBPrompt lấy FedProx. Khi đó phải sửa câu Intro của cô ([9,10] thành [9]).

## 7. Sau khi duyệt

1. Sửa 3 file trong repo, build (`latexmk`), kiểm tra không có citation `?` và số trang.
2. Chạy `scripts/check_refs.py`: mong đợi 20/20 OK.
3. Cập nhật changelog và tin nhắn gửi cô.
4. Tạo lại gói Overleaf: bản chia file (chỉ 3 file .tex đổi) và bản một file.
5. Cập nhật PDF trên CMT trước 16/12 14:59.

## 8. Cập nhật trưa 15/12: bản 22 reference và comment mới của cô Hải

**Bản 22 reference** gồm 20 bài ở mục 3, cộng Lester (prompt tuning) và Houlsby (adapter). Hai bài này được cite trong đoạn PEFT của Related Work:

> Prompt-based methods learn continuous vectors that are fed to the frozen model together with its input; prompt tuning~[Lester], for example, prepends trainable token embeddings to the input text. Adapter-based methods insert small bottleneck networks into the frozen model, for example inside every Transformer block~[Houlsby].

Câu sau đó đổi "prompts and prefixes" thành "prompts", vì prefix tuning không còn được giới thiệu. Bản này bỏ 14 bài. Build thử (scratchpad): 7 trang, Conclusion và tiêu đề References ở trang 6, reference chiếm khoảng 60% trang 7. Không cần cắt thêm nội dung.

**Comment của cô Hải (15/12, 12:09–12:14):**

| Comment | Kiểm tra | Đề xuất |
|---|---|---|
| Dòng 9 của Algorithm 1: bỏ số MiB | Dòng 9 là `Upload θ_k^{t+1} ← θ_k (1.875 MiB)` | Bỏ "(\nUpMiB MiB)". Fig. 1(a) vẫn ghi 1.875 MiB ở mũi tên upload; cô không nhắc nên giữ. |
| Hình 2 trái: vì sao centralized chỉ có 4 điểm | `C1true_args.json`: rounds = 20, cosine kết thúc ở epoch 20 (LR = 1e-6). Hình lấy mẫu mỗi 5 epoch nên có 4 điểm (5, 10, 15, 20). R@1 cao nhất 58,85 ở epoch 9, từ epoch 10 đi ngang khoảng 56,2–57,7, loss khoảng 8,1 ở epoch 18–20. IV-C và dấu * ở Table II, III đã ghi 20 epoch. | Thêm vào caption Fig. 2: "(epochs for centralized training, which runs \RstpCenRounds{} epochs on RSTPReid)". Lưu ý: run này được cấu hình 20 epoch từ đầu, không phải dừng sớm (`paper/results/README.md`). |
| Bài arXiv đã xuất bản thì ghi thông tin xuất bản | Chỉ còn 2 entry arXiv: CPC [35] và ICFG-PEDES/SSAN [13]. Cả hai chưa từng xuất bản: arXiv không có journal_ref hay DOI, OpenAlex chỉ có bản arXiv, Crossref không tìm thấy. IRRA, CSKT, DM-Adapter và UP-Person đều cite ICFG-PEDES bằng arXiv:2107.12666. | CPC bị bỏ trong plan (InfoNCE chỉ cite CLIP). ICFG-PEDES giữ arXiv vì đây là bài gốc của bộ dữ liệu và không có bản xuất bản. |
