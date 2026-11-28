# Model pool và bảng đánh giá model

> Cập nhật 28/11/2026 (sau đợt chạy câu hỏi thật). Mã nguồn: `app/core/model_pool.py`, `app/core/model_catalog.json`, `app/core/llm.py`, `eval/models/run_eval.py`.

## 1. Yêu cầu (đã làm rõ)

1. **Gom mọi model dùng được vào một danh mục.** Danh mục ghi nhà cung cấp, tên model, có gọi tool không, có đọc ảnh không, độ dài ngữ cảnh, hạn mức miễn phí. Model của nhà cung cấp chưa có API key tự bị loại, nên thêm key mới (OpenRouter, Mistral) là có thêm model mà không phải sửa code.
2. **Bảng đánh giá:** mỗi model có điểm 0–10 cho từng loại việc. Mỗi vai trò của hệ thống làm một loại việc. Điểm là mức phù hợp tổng thể: chất lượng, tốc độ và hạn mức miễn phí có hợp với kiểu gọi của việc đó không.
3. **Ưu tiên theo việc:** danh sách model của một vai trò = các model đủ năng lực bắt buộc (vd việc ảnh chỉ lấy model đọc được ảnh), xếp theo điểm của đúng loại việc đó từ cao xuống thấp. Biến `MODEL_<VAI_TRÒ>` trong `.env`, nếu đặt, được **ghim lên đầu**; để trống thì theo bảng hoàn toàn.
4. **Hết token thì tự chuyển:** nếu nhà cung cấp chỉ bắt chờ vài giây (trần token/phút của Groq, ≤ 8 giây) thì chờ rồi gọi lại chính model đó, không đốt lượt của model sau. Còn lại, model đang dùng trả lỗi hết hạn mức (429, `RESOURCE_EXHAUSTED`), quá tải (503), quá thời gian, model bị gỡ (404) hay từ chối yêu cầu (400, 413) thì hệ thống tự gọi model kế tiếp trong danh sách, ngay trong cùng lượt, người dùng không thấy lỗi. Model vừa lỗi bị **tạm cất** một thời gian (đọc từ thông báo lỗi, vd Groq "try again in 7m12s"); sổ tạm cất dùng chung cho mọi vai trò.

## 2. Vai trò → loại việc

| Vai trò (`get_llm`) | Loại việc | Việc cụ thể | Năng lực bắt buộc |
|---|---|---|---|
| `supervisor` | Điều phối (`dieu_phoi`) | Supervisor: đọc câu hỏi, chọn đúng agent con, gọi tool, tổng hợp ngắn. Prompt ngắn, cần nhanh và gọi tool chắc. | tool |
| `research` | Tra cứu (`tra_cuu`) | Research agent / research lead / bước plan của tìm kiếm chuyên sâu: tách ý, viết truy vấn, gọi tool nhiều vòng. | tool |
| `research_topic` | Tổng hợp (`tong_hop`) | Agent chủ đề + bước write của tìm kiếm chuyên sâu: đọc nhiều bằng chứng dài, viết câu trả lời có nhãn nguồn. | tool |
| `vision` | Thị giác (`thi_giac`) | Vision agent (vòng ReAct có ảnh) + đếm vật ngoài COCO (trả hộp bao). | tool, anh |
| `describe` | Đọc ảnh (`doc_anh`) | Mô tả ảnh / trả lời ảnh trực tiếp / so sánh ảnh, có structured output. | tool, anh |
| `utility` | Tiện ích (`tien_ich`) | Việc phụ gọi nhiều lần: hồ sơ ảnh (có ảnh), tóm tắt, gợi ý câu hỏi, đọc URL/PDF. | anh |

## 3. Bảng điểm ban đầu

Chấm tay ngày 28/11/2026 dựa trên: gọi thử từng model bằng key của nhóm (cột "Kiểm tra"), hạn mức công bố của Groq/Google/OpenRouter, và so sánh công khai (Artificial Analysis, bảng vision eval của Roboflow). "–" = model không đủ năng lực bắt buộc của việc đó nên không bao giờ được chọn.

| Model | Ảnh | Điều phối | Tra cứu | Tổng hợp | Thị giác | Đọc ảnh | Tiện ích | Hạn mức miễn phí | Kiểm tra |
|---|---|---|---|---|---|---|---|---|---|
| `groq:openai/gpt-oss-120b` | không | 9 | 8 | 7 | – | – | – | 30 RPM · 1K RPD · 8K TPM · 200K TPD | 28/11/2026: gọi tool OK, 0.5s |
| `groq:qwen/qwen3.8-27b` | có | 8 | 8 | 8 | 6 | 6 | 4 | 30 RPM · 1K RPD · 8K TPM · 200K TPD | 28/11/2026: gọi tool OK, đọc ảnh OK |
| `groq:openai/gpt-oss-20b` | không | 7 | 7 | 6 | – | – | – | 30 RPM · 1K RPD · 8K TPM · 200K TPD | 28/11/2026: gọi tool OK, 0.5s |
| `google:gemini-3.6-flash` | có | 6 | 7 | 8 | 9 | 8 | 3 | free tier, RPD thấp (xem AI Studio) | 28/11/2026: gọi tool OK, ~15s |
| `google:gemini-3.8-flash` | có | 3 | 4 | 5 | 6 | 6 | 2 | free tier, RPD thấp | 28/11/2026: nhiều lần trả 504 DEADLINE_EXCEEDED sau ~59 s khi chạy câu hỏi thật |
| `google:gemini-3.5-flash` | có | 5 | 6 | 7 | 8 | 8 | 3 | free tier, RPD thấp | 28/11/2026: gọi tool OK, ~18s |
| `google:gemini-3.5-flash-lite` | có | 6 | 6 | 6 | 7 | 7 | 9 | free tier, RPD cao hơn Flash | 28/11/2026: gọi tool OK, 1.3s |
| `google:gemini-3.1-flash-lite` | có | 5 | 5 | 5 | 6 | 6 | 8 | free tier, RPD cao | 28/11/2026: gọi tool OK, 1.0s |
| `google:gemini-3-flash-preview` | có | 5 | 5 | 6 | 7 | 7 | 5 | preview: hạn mức chặt hơn bản ổn định | 28/11/2026: gọi tool OK, 1.9s |
| `google:gemma-4-26b-a4b-it` | có | 4 | 4 | 5 | 5 | 5 | 6 | free tier | 28/11/2026: gọi tool OK, 3.7s |
| `google:gemma-4-31b-it` | có | 4 | 5 | 5 | 5 | 5 | 5 | free tier | 28/11/2026: 503 quá tải |
| `openrouter:nvidia/nemotron-3-ultra-550b-a55b:free` | không | 6 | 7 | 7 | – | – | – | 20 RPM · 50 RPD (1.000 RPD nếu nạp $10) | chưa kiểm chứng (chưa có OPENROUTER_API_KEY) |
| `openrouter:nvidia/nemotron-3.5-super-vl:free` | có | 5 | 6 | 6 | 6 | 6 | 4 | 20 RPM · 50 RPD | chưa kiểm chứng |
| `openrouter:nvidia/nemotron-3.5-lightning:free` | không | 5 | 5 | 5 | – | – | – | 20 RPM · 50 RPD | chưa kiểm chứng |
| `openrouter:google/gemma-4-31b-it:free` | có | 4 | 4 | 5 | 5 | 5 | 4 | 20 RPM · 50 RPD | chưa kiểm chứng |
| `openrouter:openrouter/free` | có | 3 | 3 | 3 | 3 | 3 | 3 | router: chọn ngẫu nhiên một model :free hợp yêu cầu | chưa kiểm chứng |
| `mistral:mistral-medium-latest` | có | 6 | 6 | 7 | 6 | 6 | 4 | gói Experiment miễn phí (xác minh số điện thoại, dữ liệu có thể dùng để huấn luyện) | chưa kiểm chứng (chưa có MISTRAL_API_KEY) |
| `mistral:mistral-small-latest` | có | 5 | 5 | 6 | 5 | 5 | 6 | gói Experiment miễn phí | chưa kiểm chứng |

Vài lý do chính:
- **Điều phối** ưu tiên Groq vì prompt ngắn, cần gọi tool chắc và trả lời dưới 1 giây. Gemini Flash gọi tool tốt nhưng mất 15–40 giây mỗi lượt.
- **Tổng hợp** (agent chủ đề) phải nhồi nhiều bằng chứng dài. Groq chỉ cho 8K token/phút nên dễ bị 413; Gemini có ngữ cảnh 1M và TPM lớn nên điểm cao ngang hoặc hơn.
- **Thị giác / đọc ảnh** chỉ lấy model đọc được ảnh. Gemini Flash dẫn đầu; `qwen3.8-27b` trên Groq cũng đọc được ảnh (đã thử) nên là phao khi hết lượt Gemini.
- **Tiện ích** gọi rất nhiều lần, có cả ảnh (hồ sơ ảnh) nên ưu tiên Flash-Lite: nhanh, nhiều lượt/ngày.
- Các model OpenRouter và Mistral **chưa kiểm chứng** vì chưa có key; điểm để thấp hơn model đã thử.
- `gemini-3.8-flash` bị hạ điểm sau đợt chạy câu hỏi thật 28/11: nhiều lần trả 504 sau gần 1 phút.
- Không đưa vào: `gemini-2.5-*` (Google báo không còn cho người dùng mới), `gemini-3.7-flash` / `gemini-4-*` / `gemini-3.1-pro-preview` (không thuộc gói miễn phí), `allam-2-7b` (không gọi tool được).

## 4. Chấm lại bằng số liệu thật

```bash
python eval/models/run_eval.py                       # chạy bộ bài nhỏ, in bảng
python eval/models/run_eval.py --ghi                 # ghi điểm đo vào "diem_do" (đè điểm tay khi xếp)
python eval/models/run_eval.py --model groq:qwen/qwen3.8-27b --viec dieu_phoi
```

Mỗi loại việc có 1–4 bài kiểm bằng code (chọn đúng tool, truy vấn tiếng Anh đúng từ khoá, không bịa nhãn nguồn, nhận ra mèo trong ảnh...). Điểm = 10 × tỉ lệ đúng, trừ điểm nếu chậm. Lỗi hết hạn mức không tính là sai. **Lưu ý:** chạy đủ danh mục tốn khoảng 100 request, có thể làm cạn hạn mức Gemini trong ngày. Bộ bài hiện còn dễ: lần chạy thử ngày 28/11 cả ba model Groq đều đạt 10/10, nên muốn phân biệt model mạnh cần thêm bài khó hơn.

## 5. Vận hành

- Xem thứ tự model của từng vai trò: `python -m app.main --config`, hoặc gọi `GET /api/models` (kèm danh sách model đang bị tạm cất và lý do).
- Model nào đã trả lời một lượt: `AIMessage.response_metadata["model_pool"]`.
- Log khi chuyển model: `model_pool[<vai trò>]: <model> lỗi (<lý do>) -> thử model kế tiếp`.
- Thêm model: thêm một dòng vào `models` trong `model_catalog.json` (id dạng `provider:model`, `tool`, `anh`, `diem`). Tắt tạm: `"bat": false`.
- Tắt tự chuyển (quay về một model mỗi vai trò): `MODEL_FALLBACK=false`.
- Lỗi do code của mình (ValueError, KeyError...) **không** chuyển model mà ném ra ngay, để không che bug bằng cách đốt hạn mức cả danh sách.
- Khi đang stream câu trả lời, chỉ chuyển model được trước khi chữ đầu tiên hiện ra.
