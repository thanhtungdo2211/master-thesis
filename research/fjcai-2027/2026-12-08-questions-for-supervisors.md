# Những điểm cần hỏi cô trước khi nộp FJCAI 2027

Hạn nộp full paper: **15/12/2026**. Hiện trạng (10/12): paper 7 trang tính cả reference, nội dung kết thúc ở trang 6. Bản trên Overleaf của cô (thư mục `FJCAI2027-fl-lora-tbps`) vẫn là bản 08/12; các thay đổi từ đó ghi trong [2026-12-10-changelog-for-supervisor.md](2026-12-10-changelog-for-supervisor.md).

## 1. Ảnh hưởng đến việc bài có hợp lệ hay không (nên hỏi trước)

| # | Câu hỏi | Hiện trạng | Nếu cô trả lời khác thì phải làm gì |
|---|---|---|---|
| 1 | Hội nghị phản biện **ẩn danh hai chiều (double-blind)** hay chỉ ẩn danh người phản biện (single-blind)? Trang fjcai.vn chỉ ghi "phản biện kín". | Bài đang ghi tên tác giả, trường, email và mục Acknowledgment. Template chính thức có sẵn khối tác giả, nên nhiều khả năng là single-blind. | Nếu là double-blind, bản nộp phải bỏ tên, đơn vị, email và mục Acknowledgment. Việc này sửa trong khoảng 10 phút. |
| 2 | Giới hạn **6–8 trang** có tính cả phần reference không? | Bản 10/12: 7 trang tính cả reference, nội dung kết thúc ở trang 6. | Nếu reference được tính thì còn khoảng 1 trang để thêm. Nếu không tính thì còn khoảng 2 trang. |
| 3 | Bài viết tiếng Anh có giữ nhãn **"Tóm tắt" / "Từ khóa"** của template không? | Đã đổi thành "Abstract" / "Index Terms" vì bài viết bằng tiếng Anh. Đây là chỗ duy nhất khác template. | Nếu cô bảo giữ nguyên template thì đổi lại hai nhãn, sửa trong một phút. |

## 2. Nội dung (xin ý kiến cô)

| # | Câu hỏi | Hiện trạng |
|---|---|---|
| 4 | Tên bài mới có ổn không? | "Federated LoRA Fine-Tuning of CLIP for Text-Based Person Search with Camera-Level Clients" |
| 5 | Có giữ **Table III** không? Bảng này so với kết quả đã công bố của IRRA, CSKT, DM-Adapter và UP-Person. | Có kèm câu nói rõ phép so sánh không có kiểm soát: các bài đó train 60 epoch, dùng loss khác. Số của UP-Person lấy từ bản arXiv. |
| 6 | Fig. 1 mới (hình tổng quan federated LoRA cho TBPS) có đúng ý cô không? | Cô yêu cầu thêm hình ngày 09/12, đã vẽ: client camera, server FedAvg và bước truy vấn. Cô viết "bài toán FT cho TBPS", mình hiểu là federated fine-tuning. |
| 7 | Kết quả chỉ có **một seed** và không train thêm. Ghi điều này thành hạn chế trong phần Conclusion có chấp nhận được không? | Đã ghi trong Conclusion. Không còn thời gian chạy thêm seed trước hạn nộp. |
| 8 | Câu "To the best of our knowledge, this is the first study that combines FL, PEFT and a CLIP backbone for TBPS" có giữ không? | Đã kiểm tra lại trên arXiv ngày 08/12/2026. Chưa thấy bài nào kết hợp đủ cả bốn yếu tố. FedSH là FL cho TBPS nhưng dùng ResNet-50 và Bi-LSTM, không dùng CLIP. |
| 9 | Thứ tự tác giả và đơn vị có đúng không? | Thanh-Tung Do, Thi Ngoc Diep Do, Thanh-Hai Tran, School of Electrical and Electronic Engineering, HUST. Thông tin lấy từ skeleton FJCAI 2026 của lab. |

## 3. Thủ tục nộp bài

| # | Câu hỏi | Ghi chú |
|---|---|---|
| 10 | Ai nộp bài trên CMT (cmt3.research.microsoft.com/FJCAI2027), và chọn track nào? | Track phù hợp là computer vision & multimodal. Tác giả liên hệ hiện là cô Diệp. |
| 11 | Cô review và sửa trực tiếp trên Overleaf hay góp ý qua comment? | Cách cập nhật cho từng trường hợp nằm trong `2026-12-08-overleaf-runbook.md`. Lưu ý: Main document là thiết lập chung cho cả project. |

## Đã chốt, không cần hỏi lại

- **Header "Hội thảo khoa học Quốc gia về Trí tuệ nhân tạo 2027 (FJCAI) - Đà Nẵng, 8-9/4/2027":** trùng từng chữ với template chính thức FJCAI 2027 tải từ fjcai.vn, và hội nghị yêu cầu giữ nguyên template.
- **Funding và email:** theo bài RIVF 2026 của lab. AFOSR FA2386-23-1-4064 nằm trong ACKNOWLEDGMENT, email chỉ ghi của cô Diệp. Bạn đã quyết định không hỏi lại. Nếu tiện, có thể xác nhận luôn với cô rằng đề tài AFOSR áp dụng cho bài này, và hợp đồng tài trợ có yêu cầu thêm câu miễn trừ (disclaimer) hay không. Bài RIVF không có câu này.
