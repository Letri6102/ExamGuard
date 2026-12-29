"""API cho trang thử camera (/test/camera). CHỈ sống khi DEV_QUICK_LOGIN=1, ngoài ra trả 404.

Chạy đúng `YoloDetector` và bộ luật của pipeline để số đo trên trang khớp hệ thống thật, nhưng không đụng tới phiên
thi nào: không ghi CSDL, không lưu ảnh, khung xử lý xong là bỏ.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..services.risk import RULES, RuleScorer
from ..services.vision import YoloDetector

MAX_JPEG = 1_000_000


def _dev_only(request: Request) -> None:
    if not request.app.state.settings.dev_quick_login:
        raise HTTPException(404, "Không tìm thấy.")


router = APIRouter(prefix="/api/dev", tags=["dev"], dependencies=[Depends(_dev_only)])


@router.get("/info")
def info(request: Request):
    p = request.app.state.pipeline
    det: YoloDetector | None = p.detector
    return {"yolo": det is not None, "yolo_size": det.size if det else None,
            "frame_width": det.frame_width if det else 320,
            "dynamic_size": bool(det and det.dynamic_size),
            "classes": list(det.names.values()) if det else [], "groups": list(det.group_ids) if det else [],
            "scorer": p.scorer.name, "scorer_validated": bool(getattr(p.scorer, "validated", True)),
            "flag_threshold": request.app.state.settings.flag_threshold,
            "rules": [{"code": r.code, "label": r.label, "modality": r.modality, "weight": r.weight} for r in RULES]}


@router.post("/detect")
async def detect(request: Request, conf: float = Query(0.25, ge=0.01, le=0.95), imgsz: int = Query(320)):
    """Thân request là một ảnh JPEG. Trả xác suất từng nhóm, các hộp và thời gian xử lý ở server (ms)."""
    if imgsz not in (320, 480, 640):
        raise HTTPException(400, "imgsz phải là 320, 480 hoặc 640.")
    det: YoloDetector | None = request.app.state.pipeline.detector
    if det is None:
        raise HTTPException(503, "Chưa có mô hình YOLO (backend/models/proctor_yolo.onnx).")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_JPEG:
            raise HTTPException(413, "Ảnh quá lớn.")
    if not data:
        raise HTTPException(400, "Thiếu ảnh JPEG.")
    t0 = time.perf_counter()
    groups, boxes = (await run_in_threadpool(det.detect, [bytes(data)], conf, imgsz))[0]
    if groups is None:
        raise HTTPException(400, "Không đọc được ảnh JPEG.")
    return {"groups": {k: round(v, 4) for k, v in groups.items()}, "boxes": boxes,
            "ms": round((time.perf_counter() - t0) * 1000, 2)}


class ScoreIn(BaseModel):
    values: dict[str, float] = Field(default_factory=dict)
    masks: dict[str, int] = Field(default_factory=dict)


@router.post("/score")
def score(body: ScoreIn):
    """Chấm MỘT cửa sổ bằng bộ luật thật (risk.py::RULES), không qua mô hình hợp nhất."""
    s, reasons = RuleScorer().score(body.values, body.masks)
    return {"score": round(100 * s, 1), "reasons": reasons}
