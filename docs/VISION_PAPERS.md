# Kiểm tra Vision trong chế độ papers

Đặt `APP_SCOPE=papers`, cài các gói trong `requirements.txt` vào môi trường Python của dự án và chạy `python -m uvicorn app.api:app --reload --port 8000`. Mở [trang local](http://127.0.0.1:8000/). Khi thử, mở hội thoại mới cho từng ảnh.

## Chọn đúng tác vụ

| Tệp gửi | Chọn trên giao diện | Kết quả cần xem |
|---|---|---|
| Ảnh biểu đồ | Chỉ phân tích hình | Bảng, trục, đơn vị, nhận xét và các phép kiểm tra thực hiện được |
| Ảnh có chú thích | Tìm bài gốc | Chú thích đọc được, căn cứ từ nguồn học thuật, trạng thái đối chiếu PDF |
| Ảnh và một PDF | Đối chiếu ảnh với PDF | Vị trí hình trong tệp gửi kèm, nếu đủ đặc điểm để khớp |
| Ảnh có chủ đề nghiên cứu | Tìm nghiên cứu cùng chủ đề | Các bài liên quan và lý do xếp hạng |

## Bằng chứng và giới hạn

- Chọn **Tìm bài gốc** hoặc hỏi “Hình ảnh này nằm trong bài báo nào?”. Khi có vùng khớp, bấm vào **Ảnh bạn gửi** và **Vùng cắt từ PDF** để phóng to từng ảnh. Chọn **Xem trang đã khoanh vùng** để kiểm tra khung đỏ trên trang PDF. Với tài liệu tải từ nguồn công khai, liên kết mở PDF kèm số trang. Một số trình duyệt có thể tải tệp xuống.
- Ảnh bên phải lấy từ bản dựng màu của trang PDF trước khi vẽ khung. Số hình chỉ hiển thị khi đọc được một nhãn tương ứng tại vùng đó. Khi nhiều bài có cùng hình, kiểm tra từng bản trước khi trích dẫn. Chưa xác minh được hình có thể do thiếu PDF hoặc không tìm được vùng khớp trong các trang đã kiểm tra.
- Ba ảnh xem trước dạng JPEG được lưu cùng kết quả trong lịch sử hội thoại, tối đa 90 KB mỗi ảnh trước khi mã hóa. Khi xuất Markdown, báo cáo giữ số trang và liên kết PDF nếu có. Để xem bằng chứng bằng ảnh cho kết quả cũ, hãy chạy lại yêu cầu tìm nguồn.
- Tiêu đề, nhãn và số do Vision đọc vẫn có thể sai. Dấu `~` biểu thị ước lượng, dấu `?` biểu thị chưa đọc rõ. Xem lại bản in trước khi trích dẫn.
- Khi tìm nguồn, mã gợi ý trên hình cắt chỉ dùng để chọn tài liệu cần kiểm tra. Mức xác minh nêu bằng chứng hiện có. Khớp mã bài và khớp hình là hai kết quả riêng. Một hình có thể được tái sử dụng.
- Khi chỉ có ảnh, hệ thống chọn tối đa hai PDF ứng viên từ nguồn mở hỗ trợ, theo kết quả tra cứu. Mỗi tệp tải về giới hạn 24 MB. Tệp do người dùng tải lên giới hạn 15 MB.
- PDFium dựng trang trong tiến trình riêng. OpenCV tìm đặc trưng SIFT, kiểm tra vị trí tương ứng và nét vẽ sau căn chỉnh. Hệ thống ưu tiên theo chú thích hoặc bản xem trước, kiểm tra chi tiết tối đa 12 trang trong 60 trang đầu. Giới hạn xử lý so ảnh là 22 giây mỗi lần. Ảnh mờ, ảnh ít đặc điểm và PDF dài có thể không tìm được kết quả. Số trang tính từ trang PDF đầu tiên.
- Các phép kiểm tra số liệu phụ thuộc cấu trúc bảng. Hệ thống kiểm tra tổng tỷ lệ, phép trừ đỉnh và đáy, số vượt biên trục và giá trị khác xa nhóm. Cảnh báo ngoại lệ dùng ngưỡng 3 lần khoảng tứ phân vị với cột có ít nhất tám số. Khi có nhiều ảnh, hệ thống có thể cảnh báo giá trị khác nhau ở cùng nhãn và cột. Cần kiểm tra xem chúng có cùng kỳ đo hay không.
- Phân tích ảnh vẫn cần dịch vụ Vision. Bước so khớp hình với PDF đã gửi chạy tại máy chủ ứng dụng. Khi dùng dịch vụ triển khai, cần kiểm tra thêm mức sử dụng RAM và thời gian xử lý thực tế.

## Kiểm thử

Chạy `python -m pytest tests/test_vision_evidence.py tests/test_papers_chart.py tests/test_api_papers.py -q`. Các kiểm thử này dùng dữ liệu mẫu, mô hình giả hoặc PDF tạo trong thư mục tạm. Kiểm thử bộ lọc đa lĩnh vực không đo độ chính xác của dịch vụ tìm kiếm trực tuyến.
