# Kết quả chạy câu hỏi thật (28/11/2026)

Chạy bằng `python eval/cau_hoi_thuc/run.py`, đi đúng đường của giao diện web (`/api/ask`, `/api/deep_research`), dùng model thật qua model pool (Groq + Gemini, gói miễn phí). `RESEARCH_ARCH=topics`.

Bốn mức: **nhẹ** = `eco`, **cơ bản** = `standard`, **cao** = `full`, **chuyên sâu** = `/api/deep_research` (hồ sơ `standard`).

Đáp án đối chiếu bằng tin thật tại thời điểm chạy. Ví dụ câu Nvidia: Jensen Huang từ chức ngày 12/11, hội đồng quản trị từ chối cho quay lại ngày 17/11, rồi tái bổ nhiệm ông ngày 23/11/2026 (thông cáo 8-K trên SEC).

Lưu ý môi trường: lần chạy này không kết nối được arXiv, nên các lượt gọi `scholar_agent` bị chậm thêm vì phải chờ hết thời gian kết nối. Trên máy nhóm, arXiv vẫn kết nối được, chỉ thỉnh thoảng trả lỗi 429.

## Lần 1: trước khi sửa

| Mã | Câu hỏi | Mức | Thời gian (s) | Lượt LLM | Agent chủ đề | Nguồn | Đánh giá |
|---|---|---|---|---|---|---|---|
| Q1-eco | Tình hình Nvidia sau khi CEO nhận lại chức | nhẹ | 12,2 | 6 | news | 5 | Đạt |
| Q1-std | 〃 | cơ bản | 88,8 | 15 | news ×3 (1 không có dữ liệu) | 7 | Đạt, chậm (một lượt model treo gần 60 s) |
| Q1-full | 〃 | cao | 20,0 | 7 | news | 3 | Một phần: đúng sự kiện nhưng ghi mốc "2024–2025" |
| Q1-deep | 〃 | chuyên sâu | 113,6 | 12 | news ×4 | 20 | Đạt, có thông cáo tái bổ nhiệm 23/11 |
| Q2-eco | Tốc độ phát triển AI, số liệu mới nhất | nhẹ | 281,9 | 14 | news, scholar (đều không có dữ liệu) | 0 | Không đạt: truy vấn dùng năm 2023–2024 |
| Q2-std | 〃 | cơ bản | 66,4 | 7 | news | 3 | Một phần: có số liệu nhưng khung năm cũ |
| Q2-full | 〃 | cao | 239,8 | 22 | 5 lượt, 4 không có dữ liệu | 0 | Không đạt |
| Q3-eco | Nhân viên Anthropic nhận xét gì về AI | nhẹ | 7,0 | 6 | news | 5 | Đạt (nhãn nguồn chưa đánh số) |
| Q3-std | 〃 | cơ bản | 12,0 | 6 | news | 4 | Một phần: mất mục NGUỒN |
| Q3-full | 〃 | cao | 52,4 | 7 | news (grounding loại 3 câu) | 3 | Đạt |
| Q3-deep | 〃 | chuyên sâu | 90,8 | 14 | news ×5 | 19 | Đạt, có báo cáo METR 05/11/2026 |
| Q4-eco | Bài báo về rotary positional encoding | nhẹ | 13,7 | 7 | scholar | 3 | Đạt |
| Q4-std | 〃 | cơ bản | 46,2 | 6 | scholar | 2 | Đạt |
| Q4-full | 〃 | cao | 24,1 | 7 | scholar | 5 | Đạt |
| Q4-deep | 〃 | chuyên sâu | 48,3 | 9 | scholar ×2 | 7 | Đạt |
| Q5-std | Ảnh mèo: loài gì, tìm tài liệu | cơ bản | 80,1 | 9 | vision → scholar | 3 | Đạt: mèo mướp, 3 bài có DOI |

Tổng: 11/16 đạt, 3 đạt một phần, 2 không đạt. Không lượt nào lỗi HTTP. Cả 16 lượt dùng 154 lần gọi model trên 8 model khác nhau. Model pool chuyển model 59 lần, chủ yếu vì Groq báo vượt trần token/phút và Gemini 3.6/3.5 Flash hết lượt trong ngày. Người dùng không thấy lỗi nào.

## Lỗi tìm ra và cách sửa

1. **Model không biết hôm nay là ngày nào.** Research lead tự viết truy vấn kiểu "latest news … 2024 2025", nên news_agent kéo về tin cũ hoặc không có gì. Sửa: supervisor, research lead, research agent (chế độ single) và news_agent được báo ngày hiện tại ở đầu prompt (`app/core/ngay_hien_tai.py`). Ngày được tính lúc gọi, không phải lúc dựng agent.
2. **Pool đốt lượt Gemini vì những lần Groq chỉ bắt chờ 2–3 giây.** Sửa: nếu nhà cung cấp báo chờ ≤ 8 giây thì chờ rồi gọi lại chính model đó.
3. **Gemini 3.8 Flash treo gần 1 phút rồi trả 504.** Sửa: lỗi 504 hoặc quá thời gian thì cất model 10 phút, quá tải 503 thì cất 2 phút. Hạ điểm 3.8 Flash trong bảng.
4. **Supervisor viết lại câu trả lời nhưng làm rơi mục NGUỒN**, khiến các số [1] [2] không mở được. Sửa: API chép lại mục NGUỒN từ câu trả lời của research agent (`bu_danh_sach_nguon`).
5. **gpt-oss viết mã tin bằng gạch nối Unicode** ("gn‑e770246a"), nên giao diện không nối được tới bài báo. Sửa: chuẩn hoá về gạch nối ASCII.

## Lần 2: sau khi sửa (chạy lại các câu chưa đạt)

| Mã | Thời gian (s) | Lượt LLM | Agent chủ đề | Nguồn | Đánh giá |
|---|---|---|---|---|---|
| Q1-full | 10,4 | 6 | news (truy vấn "… 2026") | 5, mở được link | Đạt: nêu đúng ngày tái bổ nhiệm 23/11/2026 |
| Q2-eco | 48,4 | 6 | news ("2025-2026") | 5 | Đạt |
| Q2-std | 8,4 | 6 | news | 4 | Đạt |
| Q2-full | 34,6 | 10 | scholar (không có dữ liệu), news | 4 | Đạt |
| Q3-std | 16,6 | 6 | news | 8, có mục NGUỒN | Đạt |

## Còn tồn tại

- Ở lần chạy thứ ba, Q3-std có một lượt research lead trả "không đủ dữ liệu" dù news_agent có kết quả. Chạy lại hai lần ngay sau đó thì không gặp nữa, nên chưa tìm ra nguyên nhân.
- Grounding chỉ kiểm tra nhãn nguồn có thật hay không, không kiểm tra con số trong câu có khớp nội dung bài hay không. Ví dụ các con số thị trường AI ở Q2 lấy từ tiêu đề và tóm tắt tin, nhóm chưa đối chiếu từng con số.
- Ở mức chuyên sâu, một câu hỏi mất 50–115 giây, có lúc lâu hơn khi model treo.
