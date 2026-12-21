"""Cấu hình tập trung — MỌI biến môi trường chỉ được đọc ở file này.

Quy tắc (xem QUY_TAC_THIET_KE.md, Bảng 5):
- Không os.getenv() rải rác trong code agent/tool.
- Không hard-code API key ở bất kỳ đâu.

Cấu hình LAI (hybrid): mỗi vai trò có thể chạy trên một nhà cung cấp khác nhau,
khai báo ngay trong tên model theo cú pháp `provider:model`:

    MODEL_SUPERVISOR=groq:llama-3.3-70b-versatile
    MODEL_DESCRIBE=google:gemini-3.5-flash-lite

Không ghi tiền tố thì dùng LLM_PROVIDER làm mặc định.
Lý do tồn tại cơ chế này: Groq cho hạn mức miễn phí lớn gấp hàng chục lần Gemini
nhưng phần đọc ảnh của đồ án lại cần model đa phương thức ổn định của Google.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
DOTENV_PATH = ROOT_DIR / ".env"

# Nạp .env — và GHI LẠI kết quả. Trước đây chỗ này nuốt lỗi im lặng, khiến khi
# chạy nhầm Python hệ thống (chưa cài python-dotenv) thì .env không được đọc và
# hệ thống báo "thiếu key" trong khi key vẫn nằm nguyên trong file.
DOTENV_LOADED = False
DOTENV_PROBLEM = ""
try:
    from dotenv import load_dotenv

    DOTENV_LOADED = bool(load_dotenv(DOTENV_PATH))
    if not DOTENV_LOADED and DOTENV_PATH.exists():
        DOTENV_PROBLEM = f"Không đọc được {DOTENV_PATH}"
except ImportError:  # pragma: no cover
    if DOTENV_PATH.exists():
        DOTENV_PROBLEM = (
            "Có file .env nhưng THIẾU thư viện python-dotenv nên không nạp được.\n"
            "     Gần như chắc chắn bạn đang chạy nhầm Python hệ thống thay vì venv.\n"
            "     Sửa: kích hoạt venv (.venv\\Scripts\\Activate.ps1) rồi chạy lại."
        )


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _canh_bao_sai_so(key: str, raw: str, default) -> None:
    import logging

    logging.getLogger(__name__).warning(
        "Bien moi truong %s=%r khong phai so hop le, dung gia tri mac dinh %r.", key, raw, default
    )


def _env_int(key: str, default: int) -> int:
    raw = _env(key)
    try:
        return int(raw) if raw else default
    except ValueError:
        _canh_bao_sai_so(key, raw, default)
        return default


def _env_bool(key: str, default: bool = False) -> bool:
    raw = _env(key).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "y", "on"}


def _env_float(key: str, default: float) -> float:
    raw = _env(key)
    try:
        return float(raw) if raw else default
    except ValueError:
        _canh_bao_sai_so(key, raw, default)
        return default


# --------------------------------------------------------------------------- #
# Nhà cung cấp
# --------------------------------------------------------------------------- #
PROVIDER_GOOGLE = "google"   # SDK native của Google (langchain-google-genai)
PROVIDER_GROQ = "groq"       # giao thức OpenAI, endpoint của Groq
PROVIDER_OPENAI = "openai"   # giao thức OpenAI (OpenAI thật, Ollama, ...)
PROVIDER_OPENROUTER = "openrouter"   # giao thức OpenAI, nhiều model ":free" qua một key
PROVIDER_MISTRAL = "mistral"         # giao thức OpenAI, gói Experiment miễn phí
PROVIDERS = (PROVIDER_GOOGLE, PROVIDER_GROQ, PROVIDER_OPENAI, PROVIDER_OPENROUTER, PROVIDER_MISTRAL)

# Sáu vai trò của get_llm(); mỗi vai trò có biến MODEL_<VAI_TRÒ> (tuỳ chọn, để ghim model).
VAI_TRO_MODEL = ("supervisor", "research", "research_topic", "vision", "describe", "utility")

# Giá trị hợp lệ của RESEARCH_ARCH / RESEARCH_MODE.
RESEARCH_ARCHS = ("single", "topics")
RESEARCH_MODES = ("eco", "standard", "full")
APP_SCOPES = ("papers", "all")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
GEMINI_OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Key Gemini đời mới (từ 06/2026) bắt đầu bằng "AQ." thay cho "AIza".
# Key AQ. chạy tốt trên đường native nhưng bị từ chối trên đường tương thích OpenAI.
GEMINI_AUTH_KEY_PREFIX = "AQ."
GEMINI_LEGACY_KEY_PREFIX = "AIza"

_TRANG_LAY_KEY = {
    PROVIDER_GOOGLE: "https://aistudio.google.com/apikey",
    PROVIDER_GROQ: "https://console.groq.com/keys",
    PROVIDER_OPENAI: "https://platform.openai.com/api-keys",
    PROVIDER_OPENROUTER: "https://openrouter.ai/keys",
    PROVIDER_MISTRAL: "https://console.mistral.ai/api-keys",
}
_TEN_BIEN_KEY = {
    PROVIDER_GOOGLE: "GEMINI_API_KEY",
    PROVIDER_GROQ: "GROQ_API_KEY",
    PROVIDER_OPENAI: "OPENAI_API_KEY",
    PROVIDER_OPENROUTER: "OPENROUTER_API_KEY",
    PROVIDER_MISTRAL: "MISTRAL_API_KEY",
}


@dataclass(frozen=True)
class Settings:
    # --- Nhà cung cấp mặc định (dùng khi MODEL_* không ghi tiền tố) ---
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", PROVIDER_GROQ).lower())

    # --- Key theo từng nhà cung cấp ---
    # LLM_API_KEY là key của nhà cung cấp MẶC ĐỊNH, dùng khi biến riêng bỏ trống.
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    google_api_key: str = field(
        default_factory=lambda: _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
    )
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"))
    mistral_api_key: str = field(default_factory=lambda: _env("MISTRAL_API_KEY"))

    # Chỉ dùng cho provider "openai" (Ollama, OpenAI thật, endpoint lạ).
    llm_base_url: str = field(
        default_factory=lambda: _env("LLM_BASE_URL") or _env("OPENAI_BASE_URL")
    )

    # --- Model theo vai trò, cú pháp "provider:model" ---
    #
    # Từ 11/2026 model của mỗi vai trò do MODEL POOL chọn (app/core/model_pool.py +
    # model_catalog.json): xếp các model có key theo bảng đánh giá, hết token thì tự
    # nhảy model kế tiếp. MODEL_<VAI_TRÒ> bên dưới là tuỳ chọn: đặt thì model đó được
    # GHIM lên đầu danh sách; để trống thì theo bảng hoàn toàn.
    #
    # (Ghi chú cũ, vẫn đúng) hạn mức miễn phí tính riêng theo từng model, nên ghim
    # các vai trò vào các model khác nhau thì tổng số lượt chạy mỗi ngày lớn hơn.
    #
    # Bố trí lai: đường TEXT (supervisor + research) chạy Groq vì hạn mức lớn
    # (~1.000 req/ngày/model); đường ẢNH chạy Gemini vì Groq không có model đa
    # phương thức ổn định. Đường ảnh dù sao cũng bị chặn ở ~20 req/ngày của
    # Gemini nên để cả vòng ReAct của Vision Agent bên đó luôn cho gọn.
    #
    # LƯU Ý: Groq khai tử llama-3.3-70b-versatile và llama-3.1-8b-instant cho
    # free tier từ 16/08/2026, thay bằng openai/gpt-oss-120b và -20b. Trước khi
    # đổi model, chạy `python -m app.main --models` để lấy danh sách THẬT thay vì
    # tin tài liệu.
    model_supervisor: str = field(
        default_factory=lambda: _env("MODEL_SUPERVISOR")
    )
    model_research: str = field(
        default_factory=lambda: _env("MODEL_RESEARCH")
    )
    model_vision: str = field(
        default_factory=lambda: _env("MODEL_VISION")
    )
    model_describe: str = field(
        default_factory=lambda: _env("MODEL_DESCRIBE")
    )
    model_utility: str = field(
        default_factory=lambda: _env("MODEL_UTILITY")
    )
    # Vai trò thứ SÁU: 10 agent chủ đề bên trong research lead + bước write của tìm
    # kiếm chuyên sâu. Để trống -> model pool chọn theo loại việc "tong_hop".
    model_research_topic: str = field(default_factory=lambda: _env("MODEL_RESEARCH_TOPIC"))
    temperature: float = 0.0

    # --- Research tools ---
    arxiv_top_k: int = field(default_factory=lambda: _env_int("ARXIV_TOP_K", 2))
    arxiv_max_chars: int = field(default_factory=lambda: _env_int("ARXIV_MAX_CHARS", 1000))
    wikipedia_top_k: int = field(default_factory=lambda: _env_int("WIKIPEDIA_TOP_K", 2))
    wikipedia_max_chars: int = field(default_factory=lambda: _env_int("WIKIPEDIA_MAX_CHARS", 2000))
    wikipedia_user_agent: str = field(
        default_factory=lambda: _env(
            "WIKIPEDIA_USER_AGENT", "VisualAgenticAI/1.0 (contact: team@example.com)"
        )
    )
    openalex_top_k: int = field(default_factory=lambda: _env_int("OPENALEX_TOP_K", 2))
    openalex_max_chars: int = field(default_factory=lambda: _env_int("OPENALEX_MAX_CHARS", 1000))
    # OpenAlex khong bat buoc mailto, nhung co no thi vao "polite pool": nhanh va
    # on dinh hon (it bi rate-limit khi tai cao). Mac dinh la placeholder, KHONG
    # phai email that cua nguoi dung -- doi trong .env neu muon dung email that.
    openalex_mailto: str = field(
        default_factory=lambda: _env("OPENALEX_MAILTO", "team@example.com")
    )

    # Trần số lượt tìm kiếm cho MỘT câu hỏi. Đây là dây phanh của vòng ReAct:
    # ở temperature 0, khi kết quả không như ý model gặp lại đúng bối cảnh cũ
    # nên ra đúng quyết định cũ -> gọi lặp một truy vấn -> hội thoại phình to
    # -> Groq trả 400 output_parse_failed. Xem app/agents/research_agent/tools.py.
    research_max_searches: int = field(
        default_factory=lambda: _env_int("RESEARCH_MAX_SEARCHES", 6)
    )
    # Có ai đặt RESEARCH_MAX_SEARCHES không? Chế độ "topics" chỉ ghi đè trần của
    # SearchProfile khi biến này được đặt thật, không phải khi đang dùng mặc định 6.
    research_max_searches_set: bool = field(
        default_factory=lambda: bool(_env("RESEARCH_MAX_SEARCHES"))
    )

    # --- Research nhiều agent chủ đề ---
    app_scope: str = field(default_factory=lambda: _env("APP_SCOPE", "papers").lower())
    # "single": một ReAct agent như cũ (mặc định). "topics": research lead điều
    # phối các agent chủ đề. Xem docs/research-topics/SPEC_RESEARCH_TOPICS.md.
    research_arch: str = field(default_factory=lambda: _env("RESEARCH_ARCH", "single").lower())
    # eco | standard | full: bộ giới hạn tìm kiếm (SearchProfile), chỉ có nghĩa
    # khi RESEARCH_ARCH=topics.
    research_mode: str = field(default_factory=lambda: _env("RESEARCH_MODE", "standard").lower())
    # OpenAlex bắt buộc key từ 02/2026 (miễn phí). Thiếu key -> bỏ qua nguồn này.
    openalex_api_key: str = field(default_factory=lambda: _env("OPENALEX_API_KEY"))
    # Không có key vẫn chạy nhưng hay dính 429.
    # CORS: danh sách origin cách nhau bởi dấu phẩy. Mặc định "*" cho máy dev; khi triển khai
    # đặt đúng tên miền, vd https://visual-agentic-ai.onrender.com
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "*"))
    # Model pool: tắt (false) thì mỗi vai trò chỉ dùng model đứng đầu, không tự chuyển.
    model_fallback: bool = field(default_factory=lambda: _env("MODEL_FALLBACK", "auto").lower() in ("auto", "1", "true", "yes", "y", "on"))
    # Đường dẫn danh mục model khác (mặc định app/core/model_catalog.json).
    model_catalog: str = field(default_factory=lambda: _env("MODEL_CATALOG"))
    # Giây chờ tối đa một lượt gọi model trước khi coi là treo và chuyển model khác.
    llm_timeout: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT", 60.0))
    semantic_scholar_api_key: str = field(
        default_factory=lambda: _env("SEMANTIC_SCHOLAR_API_KEY")
    )
    # Tăng hạn mức PubMed (E-utilities). Không bắt buộc.
    ncbi_api_key: str = field(default_factory=lambda: _env("NCBI_API_KEY"))

    # Cac model "gpt-oss" cua Groq la reasoning model: mac dinh Groq tu dat
    # reasoning_effort=medium, va model dot GAN HET ngan sach token mac dinh
    # (2048) vao phan suy nghi AN, khong con cho de in cau tra loi -> tra loi
    # bi cat ngang giua chung (finish_reason=length, content rong).
    # Da kiem chung: dat "low" thi finish_reason=stop, reasoning_tokens giam
    # tu ~2046 xuong ~28, tong token/luot goi giam manh (2048+ -> ~500).
    # Chi ap dung cho vai tro "research" (xem app/core/llm.py) va chi khi model
    # thuc su la gpt-oss -- de trong ("") de tat neu doi sang model khac.
    research_reasoning_effort: str = field(
        default_factory=lambda: _env("RESEARCH_REASONING_EFFORT", "low")
    )

    # --- Vision tools ---
    # yolo11n.pt (~5MB) đủ cho dev; yolo11x.pt (~109MB) chỉ dùng khi cần độ chính xác.
    yolo_weights: str = field(default_factory=lambda: _env("YOLO_WEIGHTS", "yolo11n.pt"))
    yolo_conf: float = field(default_factory=lambda: _env_float("YOLO_CONF", 0.25))
    # Ngưỡng NMS: 2 khung cùng loại vật thể chồng nhau quá tỉ lệ này (IoU) sẽ bị
    # gộp/loại còn 1 khung tốt nhất. Mặc định ultralytics là 0.7 (khá lỏng), dễ
    # để lọt 2 khung trên cùng 1 vật thể khi ảnh có nhiều đối tượng sát nhau
    # (mặt chó chụm lại, đám đông...). Hạ xuống 0.45 để loại trùng lặp mạnh hơn.
    yolo_iou: float = field(default_factory=lambda: _env_float("YOLO_IOU", 0.45))
    # Mặc định TẮT: chỉ lưu thêm ảnh có vẽ khung khi thật sự cần xem trực quan,
    # tránh sinh file "_detected.jpg" rác mỗi lần chạy câu hỏi đếm vật thể.
    draw_detections_enabled: bool = field(
        default_factory=lambda: _env_bool("DRAW_DETECTIONS", False)
    )
    # `detail` là tham số RIÊNG của OpenAI. Để rỗng là bỏ hẳn trường này khỏi payload.
    vision_detail: str = field(default_factory=lambda: _env("VISION_DETAIL"))
    # Xem Bảng 3 mục IF-06: mặc định False để ReAct loop không bị cắt ngang.
    image_describer_return_direct: bool = field(
        default_factory=lambda: _env_bool("IMAGE_DESCRIBER_RETURN_DIRECT", False)
    )

    # --- Runtime ---
    recursion_limit: int = field(default_factory=lambda: _env_int("RECURSION_LIMIT", 50))
    # Ngân sách gọi agent con trong MỘT lượt supervisor (app/agents/supervisor/budget.py):
    # tối đa N lần cho mỗi agent và M lần tổng cộng; vượt thì tool trả lỗi CALL_BUDGET_*.
    supervisor_max_calls_per_agent: int = field(
        default_factory=lambda: _env_int("SUPERVISOR_MAX_CALLS_PER_AGENT", 3)
    )
    supervisor_max_total_calls: int = field(
        default_factory=lambda: _env_int("SUPERVISOR_MAX_TOTAL_CALLS", 6)
    )

    # --- Lưu trữ hội thoại (chỉ web UI dùng, CLI không đụng tới) ---
    #
    # Để TRỐNG -> dùng file SQLite ngay trong repo (dev trên máy, không cần mạng).
    # Khi deploy PHẢI trỏ sang Postgres ngoài, vì Render free tier xoá sạch ổ đĩa
    # mỗi lần restart/deploy: file SQLite nằm trên server sẽ bốc hơi cùng lịch sử
    # hội thoại của người dùng. Dạng chuỗi:
    #   postgresql+psycopg://user:pass@host/dbname?sslmode=require
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))

    # Số LƯỢT hỏi-đáp cũ được gửi lại cho agent khi người dùng hỏi tiếp trong một
    # hội thoại. Đây là dây phanh chi phí: mỗi lượt gửi lại là thêm token cho MỌI
    # lần gọi LLM của lượt mới (supervisor + agent con + tổng hợp). Để quá cao vừa
    # đốt hạn mức vừa dễ dính 400 output_parse_failed vì hội thoại phình to.
    history_max_turns: int = field(default_factory=lambda: _env_int("HISTORY_MAX_TURNS", 6))
    # Moi cau tra loi CU gui lai cho agent chi giu toi da chung nay ky tu. Cau tra loi
    # co bang 34 dong / danh sach bai bao rat dai, gui nguyen ca 6 luot la cach nhanh
    # nhat lam supervisor het ngan sach token. Phan dau cau tra loi la du de hieu
    # "hoi tiep". 0 = khong cat.
    history_max_chars: int = field(default_factory=lambda: _env_int("HISTORY_MAX_CHARS", 700))

    # --- Bộ nhớ ảnh theo hội thoại (app/image_memory.py, chỉ web UI dùng) ---
    #
    # Số ảnh GẦN NHẤT của mỗi hội thoại còn được nhớ: còn bản ảnh trong database
    # để phân tích lại, và còn nằm trong danh mục gửi cho supervisor. Ảnh cũ hơn
    # bị xoá bản ảnh (hồ sơ chữ vẫn giữ). Khác HISTORY_MAX_TURNS: danh mục ảnh
    # KHÔNG bị cắt theo số lượt hỏi-đáp, nên ảnh gửi từ 15 lượt trước vẫn gọi lại được.
    image_memory_max: int = field(default_factory=lambda: _env_int("IMAGE_MEMORY_MAX", 20))
    # Bật: mỗi ảnh MỚI tốn thêm một lượt gọi model vai trò "utility" để lập hồ sơ
    # có cấu trúc (loài, số lượng, màu, bối cảnh) — thứ giúp phân biệt hai ảnh
    # cùng loại ("con mèo cam" với "con mèo đen"). Tắt, hoặc lượt gọi đó lỗi/hết
    # hạn mức: hồ sơ chỉ còn đoạn trích câu trả lời đầu tiên về ảnh.
    image_profile_llm: bool = field(
        default_factory=lambda: _env_bool("IMAGE_PROFILE_LLM", True)
    )
    # Bật: ảnh được gán một chủ đề (động vật, du lịch, món ăn, tài liệu, chung) và
    # lượt nhìn ảnh nhận lời dặn riêng của chủ đề đó (app/agents/vision_agent/topics.py).
    # Không tốn thêm lượt gọi model, nhưng ảnh MỚI được lập hồ sơ TRƯỚC khi trả lời
    # (thay vì sau) để biết chủ đề ngay lượt đầu. Tắt: chạy y như trước khi có chủ đề.
    vision_topics: bool = field(default_factory=lambda: _env_bool("VISION_TOPICS", True))
    # Bật: câu hỏi về ảnh KHÔNG cần đếm vật thể được trả lời bằng MỘT lượt model nhìn
    # ảnh (vai trò "describe") thay cho chuỗi supervisor -> vision agent -> tool ->
    # vision agent (khoảng 3 lượt gọi model về phía vision). Câu hỏi đếm vẫn qua YOLO,
    # và đường nhanh lỗi thì tự quay về chuỗi cũ. Tắt: luôn đi chuỗi cũ.
    vision_direct: bool = field(default_factory=lambda: _env_bool("VISION_DIRECT", True))
    # Bật: với video, YOLO đếm xong thì MỘT lượt model nhìn tất cả khung hình để kiểm tra lại
    # nhãn và số đếm (yolo11n hay đoán nhầm chó con thành gấu bông / người / bát). Tốn thêm
    # 1 lượt gọi model cho mỗi câu hỏi về video; lỗi thì tự dùng số đếm của YOLO. Tắt: chỉ YOLO.
    video_verify: bool = field(default_factory=lambda: _env_bool("VIDEO_VERIFY", True))

    # --- Đăng nhập bằng Google (tuỳ chọn) ---
    # Client ID lấy ở Google Cloud Console. Đây là giá trị CÔNG KHAI, nằm ngay
    # trong HTML gửi xuống trình duyệt — không phải bí mật, không cần giấu.
    google_client_id: str = field(default_factory=lambda: _env("GOOGLE_CLIENT_ID"))

    # Khoá để KÝ phiếu đăng nhập của chính hệ thống này (không phải của Google).
    # Đây MỚI là bí mật: ai biết nó có thể tự ký phiếu và mạo danh người khác.
    # Để trống -> tắt đăng nhập, web chạy chế độ ẩn danh như cũ.
    session_secret: str = field(default_factory=lambda: _env("SESSION_SECRET"))

    # Số ngày một lần đăng nhập còn hiệu lực trước khi phải đăng nhập lại.
    session_days: int = field(default_factory=lambda: _env_int("SESSION_DAYS", 30))

    # ----------------------------------------------------------------- #
    # Tách "provider:model" và lấy key tương ứng
    # ----------------------------------------------------------------- #
    def split_model(self, spec: str) -> Tuple[str, str]:
        """'groq:llama-3.3-70b' -> ('groq', 'llama-3.3-70b').

        Không có tiền tố -> dùng LLM_PROVIDER. Cẩn thận: tên model của Groq có
        thể chứa dấu '/' (openai/gpt-oss-120b) nhưng không chứa ':', nên tách
        theo dấu ':' đầu tiên là an toàn.
        """
        spec = (spec or "").strip()
        if ":" in spec:
            provider, _, model = spec.partition(":")
            provider = provider.strip().lower()
            if provider in PROVIDERS:
                return provider, model.strip()
        return self.llm_provider, spec

    def research_arch_hop_le(self) -> str:
        """RESEARCH_ARCH đã kiểm tra. Giá trị lạ -> báo lỗi rõ thay vì chạy sai âm thầm."""
        if self.research_arch not in RESEARCH_ARCHS:
            raise RuntimeError(
                f"RESEARCH_ARCH={self.research_arch!r} không hợp lệ. Chọn một trong "
                f"{list(RESEARCH_ARCHS)} (sửa trong .env, rồi kiểm tra: python -m app.main --config)."
            )
        return self.research_arch

    def research_mode_hop_le(self) -> str:
        """RESEARCH_MODE đã kiểm tra, cùng cách báo lỗi với research_arch_hop_le()."""
        if self.research_mode not in RESEARCH_MODES:
            raise RuntimeError(
                f"RESEARCH_MODE={self.research_mode!r} không hợp lệ. Chọn một trong "
                f"{list(RESEARCH_MODES)} (sửa trong .env, rồi kiểm tra: python -m app.main --config)."
            )
        return self.research_mode

    def app_scope_hop_le(self) -> str:
        """APP_SCOPE đã kiểm tra. Giá trị lạ -> báo lỗi rõ thay vì chạy sai âm thầm."""
        if self.app_scope not in APP_SCOPES:
            raise RuntimeError(
                f"APP_SCOPE={self.app_scope!r} không hợp lệ. Chọn một trong {list(APP_SCOPES)}."
            )
        return self.app_scope

    def api_key_for(self, provider: str) -> str:
        """Key của một nhà cung cấp. Raise kèm hướng dẫn nếu thiếu."""
        rieng = {
            PROVIDER_GOOGLE: self.google_api_key,
            PROVIDER_GROQ: self.groq_api_key,
            PROVIDER_OPENAI: self.openai_api_key,
            PROVIDER_OPENROUTER: self.openrouter_api_key,
            PROVIDER_MISTRAL: self.mistral_api_key,
        }.get(provider, "")
        key = rieng or (self.llm_api_key if provider == self.llm_provider else "")

        if not key or key.endswith("..."):
            bien = _TEN_BIEN_KEY.get(provider, "LLM_API_KEY")
            trang = _TRANG_LAY_KEY.get(provider, "")
            them = f"\n  LƯU Ý: {DOTENV_PROBLEM}" if DOTENV_PROBLEM else ""
            raise RuntimeError(
                f"Thiếu API key cho nhà cung cấp {provider!r}.\n"
                f"  1. Lấy key tại {trang}\n"
                f"  2. Điền vào dòng {bien}= trong .env "
                "(không dấu ngoặc kép, không khoảng trắng)\n"
                "  3. Kiểm tra lại: python -m app.main --config" + them
            )

        # Chặn sớm tổ hợp sai thay vì để 401 khó hiểu nổ ra giữa graph.
        if (
            provider == PROVIDER_OPENAI
            and "googleapis.com" in self.llm_base_url
            and key.startswith(GEMINI_AUTH_KEY_PREFIX)
        ):
            raise RuntimeError(
                "Key Gemini đời mới (AQ.) bị từ chối trên endpoint tương thích OpenAI.\n"
                "  Sửa: dùng tiền tố google: trong MODEL_* (vd google:gemini-3.5-flash-lite)."
            )
        return key

    def model_ghim(self, vai_tro: str) -> str:
        """MODEL_<VAI_TRÒ> trong .env ('' nếu để trống)."""
        return getattr(self, f"model_{vai_tro}", "") or ""

    def co_key(self, provider: str) -> bool:
        """Có key dùng được cho nhà cung cấp này không (không raise)."""
        try:
            return bool(self.api_key_for(provider))
        except RuntimeError:
            return False

    def base_url_for(self, provider: str) -> str:
        if provider == PROVIDER_GROQ:
            return GROQ_BASE_URL
        if provider == PROVIDER_OPENROUTER:
            return OPENROUTER_BASE_URL
        if provider == PROVIDER_MISTRAL:
            return MISTRAL_BASE_URL
        if provider == PROVIDER_OPENAI:
            return self.llm_base_url
        return ""

    # ----------------------------------------------------------------- #
    # Chẩn đoán (không lộ nội dung key)
    # ----------------------------------------------------------------- #
    @property
    def provider_name(self) -> str:
        return f"mặc định={self.llm_provider}"

    def key_kind(self, provider: str) -> str:
        try:
            k = self.api_key_for(provider)
        except RuntimeError:
            return "thiếu"
        if k.startswith(GEMINI_AUTH_KEY_PREFIX):
            return f"Gemini Auth key (AQ.), {len(k)} ký tự"
        if k.startswith(GEMINI_LEGACY_KEY_PREFIX):
            return f"Gemini Standard key (AIza) — hết hạn 09/2026, {len(k)} ký tự"
        if k.startswith("sk-or-"):
            return f"OpenRouter key (sk-or-), {len(k)} ký tự"
        if k.startswith("gsk_"):
            return f"Groq key (gsk_), {len(k)} ký tự"
        if k.startswith("sk-"):
            return f"OpenAI key (sk-), {len(k)} ký tự"
        return f"không rõ định dạng, {len(k)} ký tự"

    def mo_ta_database(self) -> str:
        """Mô tả nơi lưu hội thoại, KHÔNG in mật khẩu trong chuỗi kết nối."""
        raw = self.database_url
        if not raw:
            return "sqlite (mặc định, file trong repo) — KHÔNG bền khi deploy"
        if "://" not in raw:
            return "chuỗi DATABASE_URL sai định dạng"
        scheme, _, phan_con_lai = raw.partition("://")
        # Chuỗi Postgres có dạng user:mat_khau@host/db — cắt lấy phần sau '@'
        # để không bao giờ in mật khẩu ra màn hình hay log.
        host = phan_con_lai.split("@")[-1].split("/")[0]
        return f"{scheme} @ {host}" if host else f"{scheme} (file cục bộ)"

    def dang_nhap_bat(self) -> bool:
        """Chỉ bật đăng nhập khi có ĐỦ cả hai: Client ID để hỏi Google người này
        là ai, và khoá bí mật để tự ký phiếu đăng nhập. Thiếu một trong hai mà
        vẫn bật thì hoặc không đăng nhập được, hoặc phiếu ai cũng giả được."""
        return bool(self.google_client_id and self.session_secret)

    def mo_ta_dang_nhap(self) -> str:
        """Mô tả trạng thái đăng nhập, KHÔNG in khoá bí mật ra màn hình."""
        if self.dang_nhap_bat():
            return "Google (mỗi người thấy lịch sử của mình)"
        if self.google_client_id and not self.session_secret:
            return "TẮT — có GOOGLE_CLIENT_ID nhưng THIẾU SESSION_SECRET"
        if self.session_secret and not self.google_client_id:
            return "TẮT — có SESSION_SECRET nhưng THIẾU GOOGLE_CLIENT_ID"
        return "ẩn danh (lịch sử theo từng trình duyệt)"

    def mo_ta_cau_hinh(self) -> str:
        """Bảng tóm tắt vai trò -> provider/model, dùng cho `--config`."""
        dong = []
        try:
            from app.core.model_pool import ung_vien_cho
        except Exception:  # noqa: BLE001 - mô tả cấu hình không được phép làm sập --config
            ung_vien_cho = None
        dung_toi = set()
        for vai_tro in VAI_TRO_MODEL:
            ghim = self.model_ghim(vai_tro)
            try:
                ds = ung_vien_cho(vai_tro, ghim) if ung_vien_cho else []
            except Exception as exc:  # noqa: BLE001
                ds, loi = [], f"lỗi danh mục: {exc}"
            else:
                loi = ""
            if not self.model_fallback:
                ds = ds[:1]
            dung_toi.update(self.split_model(m)[0] for m in ds)
            dau = ds[0] if ds else (loi or "(không có model nào có key)")
            p_g, m_g = self.split_model(ghim)
            nhan = " [ghim]" if ghim and ds and ds[0] == f"{p_g}:{m_g}" else ""
            dong.append(f"  {vai_tro:<14} {dau}{nhan}")
            if len(ds) > 1:
                dong.append(f"  {'':<14} dự phòng: {', '.join(ds[1:4])}" + (f" (+{len(ds) - 4})" if len(ds) > 4 else ""))
        dong.append(f"  {'':<14} tự chuyển model khi hết token: {'BẬT' if self.model_fallback else 'TẮT'}")
        dong.append("")
        for p in sorted(dung_toi | {self.llm_provider}):
            dong.append(f"  key[{p}]: {self.key_kind(p)}")

        import sys

        dong.append("")
        dong.append(f"  python : {sys.executable}")
        trong_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        dong.append(f"  venv   : {'có' if trong_venv else 'KHÔNG (đang dùng Python hệ thống)'}")
        dong.append(f"  research: arch={self.research_arch} mode={self.research_mode}")
        dong.append(f"  app_scope: {self.app_scope}")
        dong.append(f"  video_verify: {'on' if self.video_verify else 'off'} (model nhin anh kiem tra lai so dem video)")
        dong.append(f"  db     : {self.mo_ta_database()}")
        dong.append(f"  login  : {self.mo_ta_dang_nhap()}")
        if DOTENV_LOADED:
            dong.append(f"  .env   : đã nạp ({DOTENV_PATH})")
        elif DOTENV_PROBLEM:
            dong.append(f"  .env   : LỖI — {DOTENV_PROBLEM}")
        else:
            dong.append(f"  .env   : không có ({DOTENV_PATH})")
        return "\n".join(dong)


settings = Settings()
