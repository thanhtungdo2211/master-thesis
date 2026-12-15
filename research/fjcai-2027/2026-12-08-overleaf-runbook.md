# Runbook: đưa paper FJCAI 2027 lên Overleaf và cập nhật

**Nguyên tắc:** repo là bản gốc. Overleaf là bản để cô đọc, góp ý và sửa. Paper nằm trong thư mục `FJCAI2027-fl-lora-tbps` của project chung của cô.

## Vì sao không upload thẳng file zip

Overleaf chỉ giải nén zip khi **tạo project mới** (New Project → Upload Project). Trong một project đã có, nút Upload chỉ nhận từng file. Vì vậy gói được để sẵn ở dạng **thư mục phẳng**: 35 file nằm chung một chỗ, không có thư mục con. Bạn chỉ cần chọn tất cả rồi upload một lần.

Gói đầy đủ (bản 10/12) gồm: `main.tex`, 7 file section `00_abstract.tex` … `06_conclusion.tex`, `refs.bib` (chỉ các entry được cite), `macros.tex`, các bảng `tab_*.tex` và đường cong `curve_*.csv`, `IEEEtran.cls`/`IEEEtran.bst`, và 14 ảnh `rstp_*.jpg` của Fig. 1. Ảnh nằm chung thư mục với `main.tex`, không để trong thư mục con.

## Đường dẫn

Dán các đường dẫn này vào thanh địa chỉ của hộp thoại chọn file trên Windows. Nếu `\\wsl$` không mở được thì thay bằng `\\wsl.localhost`.

| Nội dung | Đường dẫn |
|---|---|
| Gói đầy đủ (35 file) | `\\wsl$\Ubuntu\home\tung\code\master-thesis\paper\fjcai2027\build\overleaf` |
| Chỉ các file đã đổi | `\\wsl$\Ubuntu\home\tung\code\master-thesis\paper\fjcai2027\build\overleaf_update` |
| Thư mục Downloads, nhìn từ WSL | `/mnt/c/Users/admin/Downloads` |

## A. Upload lần đầu (làm một lần)

1. Trên Overleaf, bấm vào thư mục `FJCAI2027-fl-lora-tbps` để chọn nó.
2. Bấm **Upload → Select files**. Dán đường dẫn của *gói đầy đủ* vào thanh địa chỉ rồi Enter. Bấm **Ctrl+A** để chọn cả 35 file, rồi bấm **Open**.
3. Ghi lại **Main document** hiện tại của project, ví dụ `paper_draft1.tex`.
4. Vào **Menu**, đặt **Main document** là `FJCAI2027-fl-lora-tbps/main.tex` và **Compiler** là **pdfLaTeX**. Bấm **Recompile**. Kết quả đúng là 7 trang (bản 10/12).
5. Đổi **Main document** về file cũ của cô. Main document là thiết lập chung cho cả project, nên không đổi lại thì lần sau cô compile sẽ ra paper của bạn.
6. Báo Claude **"đã upload lên Overleaf"**. Claude chạy `make_overleaf.py --uploaded` để ghi lại trạng thái hiện có trên Overleaf.

## B. Cập nhật sau mỗi lần có góp ý

**Trường hợp 1: cô chỉ góp ý (comment trên Overleaf hoặc nhắn), không sửa trực tiếp**

1. Dán góp ý (text hoặc ảnh chụp) cho Claude. Claude sửa trong repo, build lại PDF, rồi tạo gói cập nhật.
2. Claude báo danh sách file cần upload. Các file này đã nằm sẵn trong thư mục *chỉ các file đã đổi*.
3. Trên Overleaf, chọn thư mục `FJCAI2027-fl-lora-tbps` rồi upload: **Upload → Select files**, dán đường dẫn *chỉ các file đã đổi*, **Ctrl+A**, **Open**. Overleaf hỏi ghi đè thì chọn đồng ý.
4. Bấm **Recompile**. Nếu cần, đổi Main document như ở bước A.4 và A.5.
5. Báo Claude **"đã upload lên Overleaf"**. Bạn cũng có thể bảo commit và push luôn.

**Trường hợp 2: cô sửa trực tiếp trên Overleaf**

Phải kéo bản của cô về **trước** khi upload bất cứ thứ gì, nếu không sẽ ghi đè mất phần cô sửa.

1. Trên Overleaf, chọn **Menu → Download → Source**. Bạn sẽ có file zip của cả project trong thư mục Downloads.
2. Báo Claude: **"cô sửa trên Overleaf, file zip ở Downloads tên …, kéo về giúp"**. Claude chạy `pull_overleaf.py`, so sánh ba bản: bản trên Overleaf, bản đã upload lần trước, và bản trong repo.
   - Các file nội dung (`00_abstract.tex` … `06_conclusion.tex`) mà chỉ cô sửa được kéo thẳng vào repo.
   - Nếu file nào cả hai bên cùng sửa, script báo **CONFLICT** và Claude gộp bằng tay.
   - Phần cô sửa trong `main.tex` hoặc `refs.bib` thì Claude chuyển bằng tay.
   - Số liệu (`macros.tex`, `tab_*.tex`, `curve_*.csv`) không được nhận từ Overleaf. Script chỉ báo lại, vì số phải sinh từ log thí nghiệm.
3. Sau đó làm tiếp như trường hợp 1.

**Quy ước nên nói với cô:** sửa văn bản trong các file `00_abstract.tex` … `06_conclusion.tex`. Nếu cần đổi con số, hãy nhắn lại thay vì sửa `macros.tex` hay các bảng.

## C. Câu nhờ Claude (copy rồi dán)

- "Cô góp ý: … Sửa paper và chuẩn bị bản cập nhật Overleaf."
- "Đã upload lên Overleaf."
- "Cô sửa trên Overleaf, file zip ở Downloads tên …. Kéo về giúp."
- "Commit và push."

## D. Tự chạy lệnh (nếu cần)

```bash
cd ~/code/master-thesis/paper/fjcai2027
python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   # build
python3 scripts/make_overleaf.py               # tạo gói và in danh sách file cần upload
python3 scripts/make_overleaf.py --uploaded    # chạy NGAY sau khi upload xong
python3 scripts/pull_overleaf.py /mnt/c/Users/admin/Downloads/<project>.zip           # xem cô sửa gì
python3 scripts/pull_overleaf.py /mnt/c/Users/admin/Downloads/<project>.zip --apply   # kéo về repo
```

`overleaf_manifest.json` ghi lại bản đang có trên Overleaf. Nhờ file này, script biết file nào cần upload và file nào cô đã sửa. Chỉ chạy `--uploaded` sau khi đã thực sự upload.

## E. Khi có sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| Báo "File … not found" | Kiểm tra Main document có trỏ đúng `FJCAI2027-fl-lora-tbps/main.tex` không, và thư mục có đủ 35 file không. |
| Danh mục tham khảo hiện `[?]` | Recompile thêm một lần. Nếu vẫn lỗi, mở menu cạnh nút Recompile và chọn **Recompile from scratch**. |
| Lỡ ghi đè mất bản cô sửa | Mở **History** trên Overleaf, chọn phiên bản trước, khôi phục file đó, rồi làm theo trường hợp 2. |
| Muốn nhanh hơn nữa | Nếu project của cô dùng gói Overleaf trả phí, trong **Menu → Sync** sẽ có mục **Git**. Khi đó Claude đẩy cập nhật bằng một lệnh, không cần upload tay. |

## F. Bản gộp một file (từ 15/12/2026)

Cô muốn bài nằm trong một file `.tex`. Repo vẫn giữ nhiều file, và script tự gộp khi đóng gói:

```bash
python3 scripts/make_overleaf.py --single              # tạo build/overleaf_single/ (28 file)
python3 scripts/make_overleaf.py --single --uploaded   # chạy sau khi upload thư mục gộp
```

- **Nội dung thư mục:** `main.tex` chứa toàn bộ chữ, bảng, macro số liệu, và dữ liệu đường cong (ghi ra file CSV lúc compile bằng `filecontents*`). Ngoài ra chỉ có `refs.bib`, `IEEEtran.cls`, `IEEEtran.bst` và 24 ảnh.
- **Dòng đánh dấu:** mỗi phần nằm giữa `% >>> BEGIN <file trong repo>` và `% <<< END <file>`. Hàm `split_single()` dựa vào đó để tách ngược về từng file trong repo. Mỗi lần build, script tự kiểm tra việc tách ngược cho ra đúng từng byte.
- **Đã kiểm tra:** PDF của bản gộp trùng từng pixel với PDF của bản nhiều file.
- **Trên Overleaf:** để ở thư mục riêng `FJCAI2027-fl-lora-tbps-1file`. Thư mục cũ `FJCAI2027-fl-lora-tbps` giữ nguyên để đối chiếu.
- **Khi cô sửa bản gộp:** tải zip, tách `main.tex` bằng `split_single()`, rồi so với repo. `pull_overleaf.py` chưa có chế độ một file, nên lần đầu làm tay.
