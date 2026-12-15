# FJCAI 2027: các thay đổi theo góp ý vòng 2 của cô Hải (bản 14/12/2026)

So với bản cô sửa trên Overleaf ngày 14/12. Bài dài **8 trang tính cả reference**, đúng giới hạn 8 trang. Phần chữ kết thúc ở trang 6.

Mọi con số trong bài đều sinh bằng script, từ log thí nghiệm và file annotation của dataset.

## Tóm tắt

| Góp ý của cô | Đã sửa | Ở đâu |
|---|---|---|
| Cô đã sửa title, abstract, intro | Giữ nguyên lời văn của cô. Chỉ thêm "(Fig. 1)" vào đoạn 4 của intro | Title, Abstract, I |
| Bài là khảo sát; không nhấn camera hơn hay kém random | V-A viết lại: chỉ báo kết quả và phân tích nguyên nhân, không kết luận cách chia nào tốt hơn. Bỏ chữ đậm ở Table II. Bỏ câu so sánh ở cuối V-D | V-A, Table II, V-D |
| Camera chỉ là nguồn dữ liệu, không phải client; tổng quát K camera | Client k là nút tính toán giữ dữ liệu của camera k. Bỏ hết cách viết "camera client", "each camera is one client" | Fig. 1, II–VI |
| Caption Fig. 1 dài; 15 camera mà chỉ vẽ 10 | Caption còn khoảng 40 từ. Các hàng là Client 1, 2, …, K, giữ dữ liệu của Cam 1, 2, …, K | Fig. 1 |
| Phần III cần phát biểu bài toán | Viết lại mục III-A (thay đoạn Problem setting cũ): K client giữ dữ liệu của K camera, thêm công thức bài toán (Eq. 1) | III-A |
| Tiêu đề chỉ viết hoa chữ đầu | Đã đổi mọi section và subsection | Toàn bài |
| Mỗi dataset có bao nhiêu camera; IID có cùng số client không | Cả hai dataset có đủ 15 camera ở cả train và test. IID cũng có 15 client, client nào cũng có ảnh của cả 15 camera | IV-B |
| Phân tích phân bố dữ liệu IID và camera | Đoạn phân tích ở IV-B và V-A | IV-B, V-A |
| Chia random mà kết quả thấp hơn chia theo camera | Giải thích bằng số local step và trọng số thực của FedAvg, ghi rõ là giải thích khả dĩ | V-A |
| Vì sao hai dataset cho kết quả khác nhau | Thêm một đoạn ở V-B | V-B |
| Thêm hình kết quả: 1 câu truy vấn và top 10 | Thêm Fig. 3 | Fig. 3 |
| Conclusion không nhắc lại chi tiết kết quả | Viết lại 6 câu, không có số; thêm hướng nghiên cứu tiếp | VI |

## Chi tiết các phần mới

**III-A. Problem statement** (viết lại đoạn Problem setting cũ, cô đã đổi tên thành Problem statement)
- Có K camera và K client. Client k là nút tính toán lưu ảnh của camera k cùng câu mô tả, gồm n_k cặp ảnh–văn bản.
- CLIP được đóng băng. Tham số θ cần train là các ma trận LoRA.
- Bài toán: min_θ F(θ) = Σ_k (n_k/N)·F_k(θ), trong đó F_k là SDM loss trên dữ liệu của client k (Eq. 1).
- Mỗi round, client train θ trên dữ liệu của mình rồi gửi lên; server tổng hợp bằng FedAvg (Eq. 5, Algorithm 1).
- Trong thí nghiệm, các client được mô phỏng trên một máy. Khi triển khai thật, client có thể là chính camera hoặc một server cục bộ gắn với camera.

**IV-B. Phân bố dữ liệu**
- Kích thước client chênh nhau 58 lần (RSTPReid) và 43 lần (ICFG-PEDES).
- Trung bình mỗi người xuất hiện ở 4,2 camera (RSTPReid) và 3,8 camera (ICFG-PEDES), nên lệch chủ yếu là feature (domain) skew.
- Vẫn có một phần label skew. Trừ camera 4 và 9, các camera chia thành hai nhóm {1, 3, 5, 7, 14, 15} và {2, 6, 8, 10–13}. Chỉ 19% (RSTPReid) và 8% (ICFG-PEDES) số người xuất hiện ở cả hai nhóm.

**V-A. Chia theo camera và chia random**
- Phần này chỉ báo mức chênh lệch, không kết luận cách chia nào tốt hơn.
- Hai cách chia khác nhau ở nhiều yếu tố cùng lúc, nên thí nghiệm không tách riêng được từng yếu tố.
- Riêng số local step thì khác rõ: mỗi client random chạy 38 bước mỗi round, còn client của camera lớn nhất chạy 102 bước (ICFG-PEDES: 36 và 126).
- Theo FedNova, khi đó FedAvg thực chất tối ưu một hàm mục tiêu trong đó client k có trọng số n_k·⌊n_k/b⌋. Ba camera lớn nhất giữ 48% dữ liệu nhưng chiếm 67% trọng số này (ICFG-PEDES: 58% và 81%). Nghĩa là trong mạng camera, mô hình chung chủ yếu đi theo các camera đông người.
- Ý nghĩa cho triển khai: chia random xóa cả hai hiệu ứng trên, nên không phản ánh đúng việc huấn luyện trên dữ liệu camera.

**V-B. Vì sao hai dataset khác nhau**
- Hai dataset cùng lấy ảnh từ 15 camera của MSMT17 nhưng chia train/test khác nhau.
- Tập test của ICFG-PEDES có 1.000 người và 19.848 ảnh gallery. Tập test của RSTPReid có 200 người và 1.000 ảnh.
- Bảy camera ít ảnh train nhất (2, 3, 4, 6, 8, 9, 10) chỉ chiếm 9,2% ảnh train nhưng chiếm 28,3% ảnh test của ICFG-PEDES. Ở RSTPReid, hai con số này là 11,3% và 7,2%.
- Bài ghi rõ thí nghiệm chưa tách được ảnh hưởng của các khác biệt này. Đánh giá theo từng camera được để lại cho hướng sau.

**Fig. 3 (mới)**
- Top 10 ảnh trả về cho một câu truy vấn test chọn ngẫu nhiên, dùng mô hình FL train trên dữ liệu RSTPReid chia theo camera.
- Khung xanh đánh dấu ảnh đúng người; ảnh đúng nằm ở hạng 1 và hạng 3.
- Trước khi vẽ, em đã chạy lại đánh giá mô hình này. R@1, R@5, R@10 và mAP khớp đúng với log.

**Fig. 1**
- Ảnh ở hàng 2 và hàng K được thay bằng ảnh thật của camera 2 và camera 15, để nhãn Cam 2 và Cam K khớp với dữ liệu.
- Ảnh ở panel (b) là ảnh thứ ba của hàng Client 2, đi kèm câu mô tả gốc của ảnh đó.

## Xin ý kiến cô

1. Em đã vẽ hình minh họa 15 luồng camera (mỗi camera một ảnh, kèm biểu đồ số cặp ảnh–văn bản của từng client) nhưng chưa đưa vào, vì bài đã đủ 8 trang. Nếu cô thấy cần, em sẽ thêm hình và rút gọn phần khác.
2. Đoạn cuối phần I (cô viết) vẫn có câu camera "outperforms random-partition federated training by 3.60 and 4.68 points". Em giữ nguyên. Cô xem có muốn sửa câu này để không so sánh hơn kém, giống cách viết ở V-A, không ạ.
3. Em chưa làm phân tích R@1 theo từng camera vì không kịp hạn.
