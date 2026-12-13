# Việc còn chờ xác nhận

Cập nhật 2026-12-08, sau lượt sửa theo các mục bạn đồng ý. Phần "Đã làm" ở cuối file để bạn review.

## Còn chờ

Các câu cần hỏi cô: xem `2026-12-08-questions-for-supervisors.md`.

1. **Số trang:** paper hiện có 6 trang, tính cả reference. Bạn kiểm tra lại giới hạn trên trang FJCAI.

Các mục đã chốt ngày 2026-12-08:
- Funding và email giữ như hiện tại, theo bài RIVF của lab: AFOSR nằm trong ACKNOWLEDGMENT, email chỉ ghi của cô Diệp.
- UP-Person giữ số của bản arXiv v1; không đối chiếu bản TCSVT.
- CLAUDE.md đã sửa: xóa TODO về baseline 54.05, thêm ngoại lệ BibTeX lấy từ trang proceedings chính thức.
- Gói Overleaf và cách cập nhật: xem `research/fjcai-2027/2026-12-08-overleaf-runbook.md`.

## Đã làm (2026-12-08)

- **Nhãn partition:** Non-IID (camera), IID (random) và Centralized, dùng thống nhất ở Table I, Table II, Fig. 1, Setup, abstract và intro.
- **Format:**
  - Dấu phân cách hàng nghìn thống nhất là dấu phẩy (18,505).
  - Table I đổi sang số cặp ảnh–text mỗi client (n_k, chính là trọng số FedAvg).
  - Table II in đậm partition FL tốt hơn ở từng metric.
  - Câu văn ghi "38 steps" thay vì "38.0".
- **Citation:**
  - Thêm [4] ở Eq. (4), [6] ở "Following IRRA", [5]+[31] cho InfoNCE.
  - Thêm AGW (TPAMI 2022, lấy qua DOI) cho mINP.
  - Giữ đủ 4 bài nền (Houlsby, Prefix-tuning, survey, FedCLIP).
- **refs.bib:**
  - 11 bài arXiv được thay bằng bản hội nghị chính thức. DBLP chặn truy cập tự động, nên BibTeX được lấy từ PMLR, MLSys, NeurIPS, ICLR proceedings và CVF. LoRA và ViT được đối chiếu với danh sách bài ICLR 2022 và 2021.
  - FedBPrompt nay là CVPR 2026.
  - CPC vẫn là arXiv, sửa năm thành 2018.
  - FedCLIP đổi sang bản IEEE Data Eng. Bull. 46(1), trang 52–66 (đối chiếu với mục lục và PDF trên trang của Bulletin). SSAN và bài survey chưa có bản chính thức nên vẫn trích arXiv.
  - Mọi venue rút gọn theo kiểu IEEE. Bỏ các trường month, publisher, ISSN và url.
  - Các key giữ nguyên.
- **Table III mới (kết quả đã công bố):**
  - Số liệu nằm trong `data/published_results.csv`, mỗi dòng ghi nguồn (bài, phiên bản, số bảng).
  - Số được đối chiếu với text của PDF gốc bằng script, và kiểm tra bằng mắt trên ảnh trang.
  - Nguồn: IRRA (CVPR, CVF open access), CSKT (arXiv v2, bản ICASSP đã chấp nhận), DM-Adapter (AAAI, ojs) và UP-Person (arXiv v1).
- **FedSH:** chỉ so sánh bằng lời trong Related Work, không đưa số vào.
