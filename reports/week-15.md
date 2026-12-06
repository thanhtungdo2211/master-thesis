# Báo cáo Tuần 15: ICFG-PEDES cho FL: dữ liệu, cách chia 15 camera, so sánh với RSTPReid

> **Ngày:** 2026-11-25.
> **Bản bảng (để trình chiếu):** `reports/week-15-brief.md`. File này là speaker notes: mỗi mục ứng với một mục trong brief, giải thích số liệu và những điều cần nói.
> **Nguồn số liệu:**
> - `data/ICFG-PEDES/ICFG-PEDES.json`, `data/RSTPReid/data_captions.json`;
> - partition report `data/icfgpedes_fl_{camera,time,iid15}/partition_report.md`, tạo bằng `data/scripts/make_fl_partition.py`;
> - kiểm tra ảnh trùng bằng dHash 256-bit trên toàn bộ ảnh của hai bộ.
>
> Mọi số đều đếm bằng script, không có số nào suy diễn ra.
> **Tài liệu dataset:** `data/reference/ICFG-PEDES_metadata_FL.md`.
>
> **Ký hiệu nguồn:** ✅ đếm/kiểm từ dữ liệu · ⚠️ từ search snippet hoặc paper chưa đọc kỹ · 💡 suy luận.

---

## TL;DR

1. **ICFG-PEDES đã đủ dữ liệu để train.** Label tải từ Kaggle, ảnh tải từ Baidu Pan chính thức. 54,521 ảnh khớp 100% với JSON, không thiếu, không hỏng.
2. **ICFG cũng chia được 15 camera như RSTPReid,** vì cả hai lấy ảnh từ MSMT17 và giữ mã camera trong tên file. Em chốt cách chia này làm setting chính.
3. **ICFG lớn hơn và "khó" hơn cho FL:**
   - số ảnh gấp 2.7 lần, mỗi người có 13.3 ảnh so với 5;
   - caption dài hơn 35% (theo số từ);
   - test lớn gấp 20 lần (19,848 cặp ảnh-text, 1,000 ID);
   - kích thước client lệch mạnh hơn (CV 1.060 so với 0.851).
4. **Phát hiện quan trọng: hai bộ dùng chung ảnh và chung người.**
   - 13.4% ảnh RSTPReid trùng với một ảnh ICFG, và mọi cặp trùng đều cùng số camera.
   - Một nửa số ID test của RSTPReid có ảnh nằm trong train ICFG.
   - Thí nghiệm trong từng bộ không bị ảnh hưởng, nhưng thí nghiệm chéo hai bộ bị leak.
5. **Đề xuất:** chạy thêm `iid` 15 client làm đối chứng. Chia theo buổi chụp (`time`) để làm ablation tuỳ chọn; em chưa tìm thấy ai làm cách này.

---

## 1. Dữ liệu ICFG-PEDES

**Nói gì:** tuần trước mới có label, tuần này đã đủ ảnh và đã kiểm tra toàn bộ.

- **Label:** `ICFG-PEDES.json` tải từ Kaggle. Số liệu khớp với công bố: 54,522 bản ghi; train 34,674 ảnh / 3,102 ID; test 19,848 ảnh / 1,000 ID. ✅
- **Ảnh:** tải từ Baidu Pan chính thức của SSAN, tác giả ICFG. Bản trên Kaggle chỉ có khoảng một nửa số ảnh (test còn 21%), nên không dùng. ✅
- **Kiểm tra:** 54,521 file trên đĩa khớp đúng 54,521 `file_path` khác nhau trong JSON. Không thiếu, không thừa, không file hỏng. Ảnh đều là RGB, kích thước từ 32×70 đến 1112×1915. ✅
- **1 lỗi annotation:**
  - Ảnh `test/2868/2868_005_05_0114afternoon_0833_1_ex.jpg` xuất hiện 2 lần, gán cho 2 ID với caption mâu thuẫn ("young woman" và "teenage man").
  - Loader bỏ cả 2 bản ghi, nên train còn 34,672 ảnh. ✅
- **Lưu ý về thư mục:** `imgs/train` và `imgs/test` là split của MSMT17, không phải của ICFG. Split chỉ lấy từ trường `split` trong JSON. IRRA cũng làm như vậy (`reference/IRRA/datasets/icfgpedes.py`, `_split_anno`). ✅
- **CUHK-PEDES:** đã có label, đã tạo sẵn partition theo 5 nguồn (`data/cuhkpedes_fl_source`), nhưng ảnh phải xin qua email bằng email trường.

---

## 2. ICFG-PEDES so với RSTPReid

**Nói gì:** hai bộ cùng nguồn MSMT17, cùng số người, nhưng cách chọn ảnh và viết caption khác nhau.

- **Cùng nguồn:**
  - RSTPReid ra đời cùng DSSL (Zhu et al., ACM MM 2021), ICFG cùng SSAN (Ding et al., 2021). Cả hai đều lấy ảnh từ MSMT17.
  - MSMT17 có 4,101 người và 15 camera. ⚠️ Theo mô tả trong các paper FedReID, MSMT17 có 126,441 bounding box.
  - ICFG lấy khoảng 43% số ảnh đó, RSTPReid khoảng 16%.
- **"Nhiều ảnh hơn" là nhiều hơn RSTPReid, không phải nhiều hơn MSMT17:**
  - Số người gần như bằng nhau: 4,101 so với 4,102.
  - Khác biệt nằm ở số ảnh mỗi người. RSTPReid chọn đúng 5 ảnh/người ở 5 camera khác nhau. ICFG giữ nhiều ảnh hơn, trung bình 13.3 ảnh/người. ✅
- **Caption dài hơn:**
  - Đo theo từ: trung bình 34.9 từ so với 25.8, tức dài hơn **35%**.
  - Đo theo token CLIP (tập train): 41.9 so với 32.3, tức dài hơn **30%**.
  - Ghi chú ban đầu là "khoảng 20%"; số đo thực tế cao hơn. ✅
  - Caption dài hơn thì mô tả chi tiết hơn (quần áo, phụ kiện, dáng người), nhưng cũng nhiều chi tiết thừa hơn.
  - Số caption bị cắt ở 77 token vẫn không đáng kể (0.07%).
- **ICFG chỉ có 1 caption/ảnh**, RSTPReid có 2. Vì vậy dù ICFG có gần gấp đôi số ảnh train, số mẫu train (cặp ảnh-caption) của hai bộ gần bằng nhau: 34,672 so với 37,010. Một round FL của ICFG có khối lượng tính toán tương đương RSTPReid (534 step so với 571 step).
- **Test của ICFG có 19,848 cặp ảnh-text** (19,848 ảnh, mỗi ảnh 1 caption, 1,000 ID). ✅ So với RSTPReid:

  | | Text query | Gallery ảnh | ID |
  |---|---|---|---|
  | RSTPReid test | 2,000 | 1,000 | 200 |
  | ICFG test | 19,848 | 19,848 | 1,000 |

  - **Thuận lợi:** kết quả ổn định hơn. RSTPReid chỉ có 200 ID test, nên 1 seed có thể lệch 1–2 điểm R@1, như đã thấy ở tuần 14.
  - **Bất lợi:** eval nặng hơn nhiều. Ma trận similarity khoảng 19.8k × 19.8k, so với 2k × 1k. Cần tăng `--eval_every`.
  - **Khó hơn:** mỗi query phải tìm đúng người trong 1,000 ID thay vì 200, nên R@1 trên ICFG thường thấp hơn trên RSTPReid.
- **Không có val, và IRRA chọn checkpoint trên test:**
  - Trong IRRA:
    - `--val_dataset` mặc định là `test` (`utils/options.py:12`);
    - `datasets/build.py:127-128` dùng test làm val loader, kèm comment "use test set as validate set";
    - `processor/processor.py:93-105` lưu `best.pth` theo R1 cao nhất trên loader đó;
    - `test.py:33` load lại `best.pth` và eval trên chính tập test. ✅
  - Run IRRA trên RSTPReid trong repo cũng như vậy: `data/irra_rtsp/configs.yaml` có `val_dataset: test` (dù RSTPReid có val), và `train_log.txt` kết thúc bằng `best R1: 60.20 at epoch 13`. ✅
  - Như vậy số trong README IRRA là **best-on-test**. Cách chọn checkpoint em đề xuất nằm ở mục 7.

---

## 3. Cách chia đã chốt: 15 camera

**Nói gì:** chia ICFG theo đúng cách đã dùng cho RSTPReid để kết quả hai bộ so sánh được với nhau.

- **Camera nằm ở đâu:**
  - Cả hai bộ đều không có trường camera trong JSON. Camera nằm trong **tên file ảnh**:

    | | Tên file | Camera |
    |---|---|---|
    | RSTPReid | `0000_c5_0022.jpg` | sau `_c` |
    | ICFG | `0627_010_05_0303afternoon_1591_0.jpg` | trường thứ 3 |

  - Parse được 100% tên file ở cả hai bộ, đều ra 15 camera. ✅
  - Tác giả SSAN ghi rõ họ giữ cấu trúc MSMT17 "to avoid the loss of information such as camera label, shooting time".
- **Vì sao chọn chia theo camera:**
  - Đây là cách chia tự nhiên duy nhất có sẵn trong dữ liệu, mô phỏng tình huống mỗi điểm đặt camera giữ dữ liệu của mình.
  - Benchmark FedReID gọi kịch bản này là "federated-by-camera": mỗi camera là một client. ⚠️ Benchmark này cũng ghi nhận đây là kịch bản khó hơn nhiều so với chia theo ID.
  - Code chia dùng chung cho cả hai bộ (`build_partition`, strategy `camera`). Chia lại RSTPReid bằng code mới cho ra partition **giống hệt** run B5, nên các kết quả cũ vẫn giữ nguyên. ✅
- **Đọc bảng từng camera:**
  - **Thứ hạng kích thước gần như giống nhau.** Bốn camera lớn nhất ở cả hai bộ đều là {1, 5, 14, 7}; camera 2 nhỏ nhất ở cả hai.
  - **Ảnh/ID trong mỗi camera khác hẳn nhau.** RSTPReid gần như 1.0 (mỗi người chỉ có 1 ảnh ở mỗi camera). ICFG từ 1.8 đến 5.4.
    - Hệ quả với SDM: ở RSTPReid, cặp positive trong batch chủ yếu là 2 caption của **cùng một ảnh** (đã phân tích ở week-11). Ở ICFG, mỗi client có nhiều ảnh khác nhau của cùng một người, nên SDM có tín hiệu cùng người, khác ảnh.
    - 💡 Dự đoán: FL trên ICFG có thể ít thiệt hơn ở khía cạnh này. Cần kiểm chứng bằng thí nghiệm.

---

## 4. Thống kê partition camera

**Nói gì:** ICFG lệch kích thước nặng hơn RSTPReid. Về cấu trúc chia sẻ ID, hai bộ gần giống nhau.

### Định nghĩa các chỉ số (giải thích khi được hỏi)
- **CV = độ lệch chuẩn / trung bình** của số ảnh mỗi client. Bằng 0 nghĩa là mọi client bằng nhau. Với ICFG: trung bình khoảng 2,311 ảnh/client, độ lệch chuẩn khoảng 2,450, nên CV ≈ 1.06. Nói nôm na, mức chênh điển hình giữa các client còn lớn hơn cả kích thước trung bình.
  - CV **không phải chỉ số chuẩn bắt buộc** của FL. Các benchmark có partition tự nhiên như LEAF thường báo mean và std số mẫu mỗi client; CV chỉ là cách tóm tắt hai số đó thành một. Em dùng CV để so sánh hai bộ có kích thước khác nhau. ⚠️
  - CV chỉ đo **lệch kích thước** (quantity skew). Nó không đo label skew hay domain skew.
- **Gini:** 0 là hoàn toàn đều, gần 1 là dồn hết vào một client.
- **Trọng số hiệu dụng ∝ n_k × S_k:**
  - FedAvg gộp theo số mẫu n_k. Đồng thời client lớn chạy nhiều step hơn mỗi round (S_k ∝ n_k với local_epochs=1).
  - Hai yếu tố cộng lại nên ảnh hưởng thực tế lên model global tỉ lệ gần với **bình phương kích thước client**. Đây là objective inconsistency mà FedNova phân tích.
- **Containment |A∩B| / min(|A|,|B|):** tỉ lệ ID của camera nhỏ hơn cũng xuất hiện ở camera lớn hơn. Bằng 1 nghĩa là tập ID nhỏ nằm gọn trong tập lớn. Chỉ số này dùng để phát hiện cấu trúc cụm.

### Đọc kết quả
- **ICFG lệch nặng hơn:**
  - CV 1.060 so với 0.851, Gini 0.549 so với 0.471.
  - Top-3 camera giữ 58% data nhưng chiếm **81%** trọng số hiệu dụng (RSTPReid: 48% → 67%).
  - Camera 2 chỉ có 190 ảnh, khoảng 2 step/round, và `drop_last` bỏ mất 62/190 mẫu. Client này gần như không tồn tại trong model global.
- **Mức chia sẻ ID tương tự RSTPReid:**
  - Trung bình mỗi ID xuất hiện ở 3.78 camera, chỉ 1.3% ID nằm gọn trong 1 camera.
  - Non-IID chủ yếu vẫn là domain skew (cùng người, khác camera), không phải label skew.
- **Cùng cấu trúc 2 cụm:**
  - Nhóm A {1, 3, 5, 7, 14, 15} và nhóm B {2, 6, 8, 10, 11, 12, 13} trùng khớp với RSTPReid. Khác biệt duy nhất: camera 9 của ICFG nằm giữa hai nhóm.
  - Trong nhóm, containment khoảng 0.8–0.96; giữa hai nhóm khoảng 0.00–0.15.
  - 💡 Hai cụm nhiều khả năng ứng với hai khu vực vật lý trong khuôn viên quay MSMT17.
  - Hệ quả: hướng clustered FL (IFCA, CFL) đề xuất từ tuần 11 áp dụng được cho cả ICFG.

---

## 5. Vấn đề phát hiện khi so sánh hai bộ

**Nói gì:** đây là phát hiện quan trọng nhất của tuần. Vì hai bộ cùng lấy từ MSMT17, em so khớp toàn bộ ảnh để kiểm tra xem chúng có dùng chung dữ liệu không.

### Cách kiểm tra
- **Bước 1:** tính dHash 256-bit cho 20,505 ảnh RSTPReid và 54,521 ảnh ICFG, ghép những cặp có hash giống hệt nhau.
- **Bước 2:** kiểm lại từng cặp ở mức pixel. Cả 2,749 cặp đều cùng kích thước, và sai khác trung bình dưới 2/255 mỗi kênh, chỉ do nén JPEG khác nhau. Đây là cùng một ảnh, không phải trùng hash ngẫu nhiên. ✅
- **Giới hạn:** cách này chỉ bắt được ảnh **trùng hệt**. Nếu hai bộ chọn các frame khác nhau của cùng một người thì không phát hiện được. Vì vậy các con số dưới đây là **cận dưới** của mức chung người.

### Kết quả
1. **Dùng chung ảnh:** 2,749/20,505 ảnh RSTPReid (**13.4%**) có ảnh trùng trong ICFG. ✅
2. **Cùng cách đánh số camera:** 2,749/2,749 cặp trùng có **cùng số camera** ở hai bộ. ✅
   - Trước đây em chỉ suy luận từ cấu trúc cụm; giờ đã có bằng chứng trực tiếp rằng "camera 5 của RSTPReid" chính là "camera 5 của ICFG".
   - Nhờ vậy có thể so sánh FL trên hai bộ theo từng camera.
3. **Chung người:**
   - 2,077 ID của RSTPReid có ảnh trùng trong ICFG. Trong đó 2,074 ID ứng với đúng một ID của ICFG, tức ánh xạ người giữa hai bộ nhất quán. ✅
   - Theo split của RSTPReid: train 1,872/3,701, val 105/200, **test 100/200** ID có ảnh trùng.
4. **Leak nếu train/test chéo hai bộ:**

   | RSTPReid \ ICFG | train | test |
   |---|---|---|
   | train | 1,981 | 504 |
   | val | 107 | 30 |
   | test | **103** | 24 |

   - Train trên ICFG rồi test trên RSTPReid: 103 ảnh test của RSTPReid **đã có trong train** ICFG, và một nửa số người test đã được thấy.
   - Ngược lại, train RSTPReid rồi test ICFG: 504 ảnh trùng.
   - Ảnh hưởng tới kế hoạch:
     - **Thí nghiệm trong từng bộ** (train và test cùng một bộ): **không ảnh hưởng**.
     - **Cross-dataset federation** (mỗi bộ là 1 client, đã nêu trong `08_next.tex`): RSTPReid và ICFG **không** có identity tách rời như paper đang viết. Câu "genuinely disjoint identity spaces" trong `03_data.tex` và `08_next.tex` cần sửa, hoặc phải lọc trùng trước.
     - **Domain generalization** (train bộ này, test bộ kia, như UP-Person Table XI): bị leak nếu không lọc.
5. **Lệch kích thước nặng hơn:** xem mục 4. Ngoài FedAvg chuẩn, có thể cần thêm FedNova hoặc gộp các camera rất nhỏ.
6. **Không có val và test lớn:** xem mục 2.

---

## 6. Có nên thêm `iid` và chia theo `time`?

### `iid` (15 client chia đều): **nên chạy**
- **Mục đích:** tách hai nguồn thiệt hại.
  - centralized → iid: thiệt hại do **bản thân FL** (chia nhỏ data, aggregate).
  - iid → camera: thiệt hại do **non-IID theo camera**.
  - Không có iid thì không biết phần mất đi đến từ đâu.
- **Partition đã tạo sẵn** (`data/icfgpedes_fl_iid15`): mỗi client 2,311–2,312 ảnh, CV = 0. Mỗi ID xuất hiện ở trung bình 7.90 client.
- Chi phí: thêm 1 run, khối lượng mỗi round tương đương camera (540 step so với 534).
- Đây là đối chứng chuẩn của FL. Benchmark FedReID cũng so camera-split với split cân bằng theo ID. ⚠️

### `time` (3 client: sáng / trưa / chiều): **tuỳ chọn, làm ablation**
- **Thông tin có sẵn:** tên file ICFG còn ngày và buổi chụp (`0303afternoon`): 4 ngày × 3 buổi. RSTPReid đã mất thông tin này khi đổi tên file. ✅
- **Kết quả chia:**

  | Client | Ảnh |
  |---|---|
  | morning | 12,738 |
  | afternoon | 12,718 |
  | noon | 9,216 |

  CV = 0.143, tức khá cân bằng. ✅
- **Điểm bất ngờ:** 99.8% ID chỉ xuất hiện ở một buổi, vì mỗi người trong MSMT17 chỉ được quay trong một buổi. ✅
  - Ban đầu em nghĩ cách chia này chỉ tạo khác biệt về ánh sáng (domain skew). Thực tế nó là **ID gần như tách rời giữa client + khác ánh sáng + kích thước cân bằng**.
- **Giá trị:** đây là kịch bản label-disjoint với kích thước client cân bằng, trái ngược với camera (ID chia sẻ, kích thước rất lệch). Dùng làm ablation cho câu hỏi "FL + LoRA chịu được label skew tới đâu".
- **Đã có ai làm chưa:**
  - Em **chưa tìm thấy** paper nào chia client FL theo buổi chụp hay khung giờ. Đây là kết quả từ một lượt search, chưa phải khảo sát đầy đủ. ⚠️
  - Các hướng gần nhất:
    - **FedSTIL** (arXiv 2207.11759): FL cho lifelong ReID, khai thác tương quan không gian-thời gian giữa các camera. Thời gian ở đây là dữ liệu đến dần theo thời gian (continual), không phải chia client theo buổi. ⚠️
    - **ST-ReID-Datasets** (MSNLAB): các bộ ReID chia theo thời gian và không gian cho federated continual learning. ⚠️
    - Một số paper FedReID nêu "khác thời điểm thu thập" như một nguồn non-IID, nhưng không dùng nó làm tiêu chí chia client. ⚠️
  - Nếu làm, nên viết là "to our knowledge" và trích các paper trên. Trước khi trích phải đọc kỹ và thêm bibtex qua `fetch_bibtex.sh`.
- **Hạn chế:** chỉ có 3 client, quá ít để nói về FL quy mô lớn. Nếu cần nhiều client hơn có thể chia theo ngày × buổi (tối đa 12 client); code hiện chưa có.

---

## 7. Tuần tới

1. **Cách chọn checkpoint (đề xuất):**
   - **Bối cảnh:** IRRA chọn checkpoint ngay trên test, kể cả với RSTPReid vốn có val (xem mục 2). Pipeline của mình hiện cũng làm vậy (`best.pt`). Vì vậy best-on-test là quy ước chung để so sánh, nhưng con số bị lạc quan. Ví dụ, centralized LoRA r=4 trên RSTPReid: best 58.85 (epoch 9) so với cuối 56.95 (epoch 20), chênh 1.9 điểm.
   - **ICFG** (không có val): báo cáo **cả hai** con số, best-on-test (so sánh với IRRA) và round cuối (con số sạch). Không tách val từ train, vì như vậy tập train sẽ khác với các paper khác.
   - **RSTPReid:** báo cáo cả hai như ICFG, cộng thêm **chọn checkpoint trên val có sẵn (200 ID) rồi báo cáo test**. Đây là cách chặt chẽ nhất mà không phải đổi tập train.
   - **Paper:** ghi rõ trong phần setup rằng best-on-test theo quy ước IRRA, kèm kết quả round cuối (hoặc chọn theo val với RSTPReid).
   - **Code cần sửa:** `main.py` hiện chỉ eval trên test. Cần thêm eval trên val (RSTPReid) và ghi riêng R@1 cuối vào log.
2. **Chạy ICFG** (LoRA r=4, SDM, cosine, cùng recipe RSTPReid): centralized (C1) → FL 15 camera → FL iid15. Ước lượng compute: mỗi round khoảng 534–541 step, tương đương RSTPReid; riêng eval nặng hơn nhiều.
3. **Sửa paper:**
   - `03_data.tex`: thêm việc ICFG và RSTPReid dùng chung ảnh và người.
   - `08_next.tex`: kế hoạch cross-dataset phải lọc trùng trước.
4. **CUHK-PEDES:** gửi email xin ảnh (bằng email trường).

---

## Câu hỏi cho cô

1. Cô có đồng ý cách báo cáo ở mục 7 không: best-on-test kèm round cuối, và với RSTPReid thêm chọn checkpoint theo val?
2. Có giữ kế hoạch cross-dataset federation (CUHK / ICFG / RSTPReid) không, khi đã biết RSTPReid và ICFG chung khoảng một nửa số người?
3. Có nên đưa chia theo `time` vào luận văn làm ablation label skew, hay chỉ tập trung vào camera và iid?

---

## Nguồn

- [Performance Optimization for Federated Person Re-identification via Benchmark Analysis (arXiv 2008.11560)](https://arxiv.org/abs/2008.11560): kịch bản federated-by-camera ⚠️
- [Optimizing Performance of Federated Person Re-identification: Benchmarking and Analysis (arXiv 2205.12144)](https://arxiv.org/abs/2205.12144) ⚠️
- [Spatial-Temporal Federated Learning for Lifelong Person Re-identification on Distributed Edges, FedSTIL (arXiv 2207.11759)](https://arxiv.org/abs/2207.11759) ⚠️
- [MSNLAB/ST-ReID-Datasets](https://github.com/MSNLAB/ST-ReID-Datasets) ⚠️
- [SSAN repo (ICFG-PEDES)](https://github.com/zifyloo/SSAN): câu trích về việc giữ cấu trúc MSMT17 ✅
- `reference/IRRA/datasets/icfgpedes.py`, `reference/IRRA/utils/options.py`: cách IRRA chia split và chọn val ✅
