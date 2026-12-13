# FJCAI 2027: bản đã nộp và cách quay lại (13/12/2026)

## Bản đang nộp trên CMT

| | |
|---|---|
| Paper ID | 132, Track 3 - Computer Vision and Multimodal Context Understanding |
| Hạn sửa trên CMT | 16/12/2026, 14:59 (giờ Việt Nam) |
| PDF đang nộp | Bản v2, upload 13/12/2026 lúc 16:51. Gồm 8 trang, tính cả reference. |
| Abstract trên CMT | Trùng từng ký tự với `paper/fjcai2027/sections/00_abstract.tex`, sau khi thay macro bằng số |
| Git tag của source | `fjcai2027-cmt132-v2` |

Nội dung bản v2 so với bản 08/12:

- Sửa theo 4 góp ý của cô ngày 09/12. Chi tiết trong [2026-12-10-changelog-for-supervisor.md](2026-12-10-changelog-for-supervisor.md).
- Phần cô sửa trực tiếp trên Overleaf ngày 12/12 (Abstract, phần II) được giữ nguyên. Comment chữ đỏ của cô ở phần I đã được xử lý. Chi tiết trong mục "Vòng 2" của changelog.

## Bản lưu trữ trên máy (không đưa lên git)

Các file sau nằm trong `reference/fjcai2027/`, thư mục đã bị git ignore:

| File | Nội dung |
|---|---|
| `submissions/2026-12-11_cmt-paper132_v1.pdf` | PDF nộp lần đầu (11/12). Lúc đó source chưa được commit, nên không có tag tương ứng. |
| `submissions/2026-12-13_cmt-paper132_v2.pdf` | PDF đang nộp, tải từ Overleaf |
| `submissions/SHA256SUMS` | Mã băm của hai PDF trên |
| `overleaf_pull_2026-12-13/` | Thư mục paper trên Overleaf lúc tải về ngày 13/12 (không gồm ảnh), tức bản có phần cô sửa và comment chữ đỏ. Chỉ giữ thư mục paper, không giữ các project khác trong Overleaf của cô. |
| `RIVF2026_LMHoang.pdf` | Bài RIVF 2026 của lab, dùng làm mẫu trình bày. Không đưa lên git. |

SHA-256 của PDF v2: `a429e0f25e98fd4d305849012f221968cbccb595f7740c1df83314e0fefb9aef`.

## Cách dựng lại hoặc quay lại bản v2

1. Lấy source:
   - Chỉ xem: `git checkout fjcai2027-cmt132-v2`.
   - Muốn sửa tiếp từ bản này: `git switch -c <tên-nhánh> fjcai2027-cmt132-v2`.
2. Chép lại ảnh RSTPReid của Fig. 1. Ảnh bị git ignore vì là ảnh của dataset; danh sách tên ảnh nằm trong `paper/fjcai2027/figures/src/fig_overview_standalone.tex`:

   ```bash
   mkdir -p paper/fjcai2027/figures/persons
   for n in 4010_c1_0003 4010_c5_0021 3946_c14_0013 3946_c5_0006 3958_c1_0000 \
            2946_c5_0013 0111_c5_0017 2672_c5_0012 2529_c1_0000 2355_c1_0003 \
            0584_c1_0009 3181_c10_0045 1878_c10_0018 0947_c10_0020; do
     cp data/RSTPReid/imgs/$n.jpg paper/fjcai2027/figures/persons/rstp_$n.jpg
   done
   ```

3. Build:

   ```bash
   cd paper/fjcai2027 && python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex
   ```

   Ngày 13/12 đã kiểm tra: phần chữ của PDF build ra trùng với PDF v2 tải từ Overleaf. Chỗ khác duy nhất là cách trích ký hiệu Σ, do hai trình biên dịch nhúng font toán khác nhau.

4. Muốn đưa bản này lên lại Overleaf thì chạy `python3 scripts/make_overleaf.py`, rồi làm theo [2026-12-08-overleaf-runbook.md](2026-12-08-overleaf-runbook.md).

## Dọn dẹp ngày 13/12

- Xóa các bản PDF và zip trùng lặp ở thư mục gốc repo và trong Downloads. Các bản cần giữ đã chuyển vào `reference/fjcai2027/` như bảng trên.
- Xóa `FJCAI2026-conference-template.tex` ở thư mục gốc repo. File này giống hệt `paper/fjcai2027/template/lab_skeleton_FJCAI2026.tex`.
- Bỏ Table IV khỏi `paper/scripts/gen_tables.py`, xóa `tab_cost.tex`. Hai macro dung lượng optimizer state mà mục V-D dùng vẫn được sinh như cũ, và `macros.tex` không đổi.
- Bỏ ảnh xem trước (`.pdf`, `.png`) của Fig. 1 trong `figures/src/`, vì chúng chứa ảnh của dataset. Có thể sinh lại từ file `.tex` bằng thesis-figure-skill.
