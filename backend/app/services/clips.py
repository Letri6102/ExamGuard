"""Clip bằng chứng: đoạn video + âm thanh (WebM) máy thí sinh cắt quanh sự kiện từ bộ đệm vòng của nó.

Máy thí sinh ghi liên tục nhưng chỉ GIỮ 15 giây gần nhất trong RAM; khi có sự kiện (không tập trung vào màn hình,
nhiều khuôn mặt, có tiếng nói, server yêu cầu...) nó gửi các đoạn ~4 giây phủ 10 giây trước + 10 giây sau.

Ở server, đoạn nào tới khi phiên CHƯA có cờ thì nằm tạm trong `clips_tmp/` (không phải bằng chứng); khi cờ được tạo,
các đoạn tạm gần đó được chuyển vào thư mục bằng chứng của cờ, đoạn tới khi cờ đang mở (hoặc vừa đóng) gắn thẳng vào
cờ đó. Đoạn tạm quá `PENDING_TTL` giây mà không có cờ thì bị xóa — giống nguyên tắc "chỉ lưu khi có cờ" của ảnh.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings

log = logging.getLogger("examguard.clips")

MAX_BYTES = 3_000_000      # một đoạn ~4 giây ở ~280 kbps chỉ ~150 KB; trần rộng cho máy cấu hình bitrate cao
PENDING_TTL = 180.0        # giây: đoạn tạm không gắn được vào cờ nào thì xóa
ATTACH_MARGIN = 25.0       # giây (thời gian phiên): đoạn cách khoảng cờ chừng này vẫn tính là của cờ
PER_FLAG = 40              # tối đa số đoạn giữ cho một cờ (~160 giây)
_SAFE = re.compile(r"[^A-Za-z0-9_-]")


@dataclass
class PendingClip:
    path: Path
    t0: float
    t1: float
    meta: dict
    at: float = field(default_factory=time.time)


def tmp_dir(settings: Settings, attempt_id: int) -> Path:
    return settings.data_dir / "clips_tmp" / f"attempt_{attempt_id}"


def evidence_folder(settings: Settings, exam_id: int | None, attempt_id: int) -> Path:
    """Thư mục bằng chứng (ảnh + clip) của một phiên, xếp theo kỳ thi để xuất/giữ/xoá theo kỳ thi được.

    `exam_id` trống (dữ liệu cũ, hoặc chưa biết kỳ thi) thì dùng lại chỗ cũ phẳng.
    """
    root = settings.evidence_dir
    return (root / f"exam_{int(exam_id)}" / f"attempt_{attempt_id}") if exam_id else (root / f"attempt_{attempt_id}")


def evidence_file(settings: Settings, exam_id: int | None, attempt_id: int, name: str, ext: str) -> Path:
    """Đường dẫn một file bằng chứng. File ghi trước khi xếp theo kỳ thi nằm ở chỗ phẳng nên phải tìm cả ở đó."""
    if "/" in name or "\\" in name or not name.endswith(ext):
        raise ValueError("bad name")
    p = evidence_folder(settings, exam_id, attempt_id) / name
    if p.exists() or not exam_id:
        return p
    old = evidence_folder(settings, None, attempt_id) / name
    return old if old.exists() else p


def clip_path(settings: Settings, attempt_id: int, name: str, exam_id: int | None = None) -> Path:
    return evidence_file(settings, exam_id, attempt_id, name, ".webm")


def clean_meta(raw: dict) -> dict:
    """Metadata từ máy thí sinh là dữ liệu không tin cậy: ép kiểu, cắt độ dài, kẹp tọa độ hộp mặt về [0, 1]."""
    def num(v, default=0.0):
        try:
            f = float(v)
            return f if f == f and abs(f) < 1e7 else default
        except (TypeError, ValueError):
            return default

    t0, t1 = num(raw.get("t0")), num(raw.get("t1"))
    faces = []
    for item in (raw.get("faces") or [])[:120]:  # ~1 mẫu/giây
        try:
            t, boxes = num(item[0]), item[1]
            faces.append([round(t, 2), [[round(min(1.0, max(0.0, num(v))), 4) for v in b[:4]] for b in boxes[:6] if len(b) >= 4]])
        except (TypeError, IndexError, KeyError):
            continue
    return {"clip_id": _SAFE.sub("", str(raw.get("clip_id", "")))[:24] or "clip", "seq": int(num(raw.get("seq"))) % 10000,
            "t0": round(t0, 2), "t1": round(max(t0, t1), 2), "why": str(raw.get("why", ""))[:32], "faces": faces,
            "mime": str(raw.get("mime", "video/webm"))[:64], "audio": bool(raw.get("audio", False))}


def save_pending(settings: Settings, attempt_id: int, data: bytes, meta: dict) -> PendingClip:
    folder = tmp_dir(settings, attempt_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{meta['clip_id']}_{meta['seq']:04d}_{int(time.time() * 1000) % 1_000_000:06d}.webm"
    path.write_bytes(data)
    return PendingClip(path, meta["t0"], meta["t1"], meta)


def store_for_flag(settings: Settings, exam_id: int | None, attempt_id: int, flag_id: int, clips: list[PendingClip]) -> list[str]:
    """Chuyển đoạn tạm vào thư mục bằng chứng của cờ (kèm file .json thông tin vẽ). Trả tên các đoạn đã chuyển."""
    folder = evidence_folder(settings, exam_id, attempt_id)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for c in clips:
        name = f"flag{flag_id}_clip_{c.path.stem}.webm"
        try:
            shutil.move(str(c.path), folder / name)
        except OSError:
            log.exception("Không chuyển được đoạn clip %s", c.path)
            continue
        try:  # thông tin vẽ là phụ: hỏng thì vẫn giữ video
            (folder / (name[:-5] + ".json")).write_text(json.dumps(c.meta), encoding="utf-8")
        except (TypeError, ValueError, OSError):
            log.exception("Không ghi được thông tin clip %s", name)
        names.append(name)
    return names


def discard(clips: list[PendingClip]) -> None:
    for c in clips:
        c.path.unlink(missing_ok=True)


def read_meta(settings: Settings, attempt_id: int, name: str, exam_id: int | None = None) -> dict:
    try:
        meta = json.loads(clip_path(settings, attempt_id, name, exam_id).with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return {"name": name, "t0": meta.get("t0"), "t1": meta.get("t1"), "why": meta.get("why", ""),
            "clip_id": meta.get("clip_id", ""), "seq": meta.get("seq", 0), "faces": meta.get("faces", []),
            "audio": meta.get("audio", False), "mime": meta.get("mime", "video/webm")}


def reset_tmp(settings: Settings) -> None:
    """Khởi động lại server: hàng đợi đoạn tạm trong RAM đã mất nên xóa luôn file tạm (chưa phải bằng chứng)."""
    shutil.rmtree(settings.data_dir / "clips_tmp", ignore_errors=True)
