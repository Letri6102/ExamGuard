"""Các tính năng AI bật/tắt được theo từng kỳ thi.

Danh mục này là nguồn duy nhất: trang quản trị lấy nhãn/mô tả qua GET /api/admin/ai-features, máy thí sinh nhận
cấu hình đã giải qua GET /api/exam/state, pipeline áp dụng phía server (che modality, bỏ khung, chọn bộ chấm).

Kỳ thi lưu trong `Exam.ai_features_json` CHỈ những khóa đã đặt; khóa thiếu lấy mặc định ở đây — kỳ thi tạo trước khi
có tính năng này vẫn chạy đủ như cũ.
"""
from __future__ import annotations

import json

# (khóa, nhãn, mô tả, mặc định)
AI_FEATURES: list[tuple[str, str, str, bool]] = [
    ("face", "Theo dõi khuôn mặt",
     "Phát hiện vắng mặt, có nhiều khuôn mặt, quay đầu khỏi màn hình (BlazeFace chạy trên máy thí sinh).", True),
    ("audio", "Phát hiện giọng nói",
     "Nhận biết có người nói trong phòng (Silero VAD trên máy thí sinh, không gửi âm thanh).", True),
    ("browser", "Giám sát trình duyệt",
     "Chuyển tab, mất tiêu điểm, dán nội dung, thoát toàn màn hình, phím chụp màn hình.", True),
    ("keystroke", "Nhịp gõ phím",
     "Đặc trưng nhịp gõ đã chuẩn hóa và thêm nhiễu trên máy — không gửi nội dung phím.", True),
    ("objects", "Phát hiện vật thể (YOLO)",
     "Gửi ảnh camera 320 px (không làm mờ mặt) để tìm điện thoại, sách, tai nghe, người thứ hai, màn hình phụ. "
     "Tắt thì cũng không có ảnh bằng chứng khi gắn cờ.", True),
    ("clips", "Ghi clip bằng chứng (video + âm thanh)",
     "Máy thí sinh ghi liên tục vào bộ đệm 15 giây (không gửi); khi có sự kiện — nhất là không tập trung vào màn hình — "
     "gửi đoạn 10 giây trước + 10 giây sau. Chỉ lưu khi bị gắn cờ. Thí sinh phải đồng ý trước khi làm bài; "
     "tắt \"Phát hiện giọng nói\" thì clip không có tiếng.", True),
    ("reverify", "Xác thực lại khuôn mặt",
     "Định kỳ gửi ảnh crop khuôn mặt sang FaceReg để kiểm tra đúng người (cần FaceReg).", True),
    ("fusion", "Mô hình hợp nhất AI",
     "Dùng mô hình GRU (nếu server đã nạp) cộng với luật ngưỡng. Tắt thì chỉ chấm bằng luật ngưỡng.", True),
    ("warnings", "Cảnh báo tức thì cho thí sinh",
     "Hiện nhắc nhở ngay trên màn hình thí sinh khi phát hiện hành vi bất thường.", True),
]
DEFAULTS: dict[str, bool] = {k: d for k, _, _, d in AI_FEATURES}

# Tính năng nào ứng với modality nào trong feature_schema.json (tắt -> mask = 0, luật của modality đó bị bỏ qua)
FEATURE_MODALITY = {"face": "face", "audio": "audio", "browser": "browser", "keystroke": "keystroke",
                    "objects": "object", "reverify": "identity"}


def catalog() -> list[dict]:
    return [{"key": k, "label": lb, "description": ds, "default": d} for k, lb, ds, d in AI_FEATURES]


def clean(raw: dict | None) -> dict[str, bool]:
    """Chỉ giữ khóa hợp lệ, ép về bool."""
    return {k: bool(v) for k, v in (raw or {}).items() if k in DEFAULTS}


def resolve(stored: str | dict | None) -> dict[str, bool]:
    """Giá trị lưu trong CSDL (JSON) -> cấu hình đầy đủ mọi khóa."""
    if isinstance(stored, str):
        try:
            stored = json.loads(stored or "{}")
        except ValueError:
            stored = {}
    return {**DEFAULTS, **clean(stored if isinstance(stored, dict) else {})}
