"""Giám thị: theo dõi rủi ro, rà soát cờ (= nhãn), mẫu ngẫu nhiên, bằng chứng (có nhật ký), số liệu đánh giá."""
from __future__ import annotations

import csv
import io
import json
import re
import time
import zipfile
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import (
    Attempt, Candidate, Exam, FeatureWindow, Flag, IdentityCheck, Registration, SessionEvent, SessionReview, User,
)
from ..security import audit, decode_token, require_staff
from ..services import clips as clipmod
from ..services.pipeline import evidence_meta, evidence_path

router = APIRouter(prefix="/api/proctor", tags=["proctor"])


@router.get("/exams")
def exams(_: User = Depends(require_staff), db: Session = Depends(get_db)):
    out = []
    for e in db.scalars(select(Exam).where(Exam.status != "draft").order_by(Exam.id.desc())):
        base = select(func.count()).select_from(Attempt).join(Registration).where(Registration.exam_id == e.id)
        out.append({"id": e.id, "code": e.code, "title": e.title, "status": e.status,
                    "attempts": db.scalar(base), "in_progress": db.scalar(base.where(Attempt.status == "in_progress")),
                    "flagged": db.scalar(base.where(Attempt.flagged.is_(True)))})
    return out


def _attempt_rows(db: Session, exam_id: int):
    return db.execute(select(Attempt, Candidate).join(Registration, Registration.id == Attempt.registration_id)
                      .join(Candidate, Candidate.id == Registration.candidate_id)
                      .where(Registration.exam_id == exam_id)).all()


def _exam_of(db: Session, attempt_id: int) -> int | None:
    return db.scalar(select(Registration.exam_id).join(Attempt, Attempt.registration_id == Registration.id)
                     .where(Attempt.id == attempt_id))


# Sự kiện trình duyệt được coi là "hành vi bị ghi nhận" trong hồ sơ bằng chứng (sự kiện thường như q_view, burst thì không)
RECORDED_EVENTS = ("tab_hidden", "window_blur", "fullscreen_exit", "paste_blocked", "copy_blocked", "drop_blocked",
                   "screenshot", "screen_change", "warning", "proctor_warning")


def _exam_flag_stats(db: Session) -> dict[int, dict]:
    """Theo kỳ thi: số cờ, số phiên có cờ, số khung bằng chứng đang giữ."""
    out: dict[int, dict] = {}
    rows = db.execute(select(Registration.exam_id, Flag.attempt_id, Flag.evidence_json, Flag.clips_json)
                      .join(Attempt, Attempt.id == Flag.attempt_id)
                      .join(Registration, Registration.id == Attempt.registration_id)).all()
    for exam_id, attempt_id, ev, cl in rows:
        st = out.setdefault(exam_id, {"flags": 0, "flagged_attempts": set(), "evidence_frames": 0, "evidence_clips": 0})
        st["flags"] += 1
        st["flagged_attempts"].add(attempt_id)
        st["evidence_frames"] += len(json.loads(ev or "[]"))
        st["evidence_clips"] += len(json.loads(cl or "[]"))
    return {k: {**v, "flagged_attempts": len(v["flagged_attempts"])} for k, v in out.items()}


@router.get("/evidence/exams")
def evidence_exams(_: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Cấp 1 của hồ sơ bằng chứng: mọi kỳ thi đã mở/đóng, mới nhất trước, kèm số cờ và số khung bằng chứng."""
    stats = _exam_flag_stats(db)
    out = []
    for e in db.scalars(select(Exam).where(Exam.status != "draft").order_by(Exam.id.desc())):
        n = db.scalar(select(func.count()).select_from(Attempt).join(Registration).where(Registration.exam_id == e.id))
        st = stats.get(e.id, {"flags": 0, "flagged_attempts": 0, "evidence_frames": 0, "evidence_clips": 0})
        out.append({"id": e.id, "code": e.code, "title": e.title, "status": e.status, "created_at": e.created_at,
                    "attempts": n, **st})
    return out


@router.get("/evidence/exams/{exam_id}")
def evidence_candidates(exam_id: int, _: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Cấp 2: thí sinh của kỳ thi với tóm tắt hành vi bị ghi nhận (cờ, lý do chính, sự kiện, khung bằng chứng)."""
    exam = db.get(Exam, exam_id)
    if not exam:
        raise HTTPException(404, "Không tìm thấy kỳ thi.")
    rows = _attempt_rows(db, exam_id)
    ids = [a.id for a, _ in rows]
    flags: dict[int, list[Flag]] = {}
    events: dict[int, dict[str, int]] = {}
    mismatches: dict[int, int] = {}
    if ids:
        for f in db.scalars(select(Flag).where(Flag.attempt_id.in_(ids))):
            flags.setdefault(f.attempt_id, []).append(f)
        for aid, kind, n in db.execute(select(SessionEvent.attempt_id, SessionEvent.kind, func.count())
                                       .where(SessionEvent.attempt_id.in_(ids), SessionEvent.kind.in_(RECORDED_EVENTS))
                                       .group_by(SessionEvent.attempt_id, SessionEvent.kind)):
            events.setdefault(aid, {})[kind] = n
        mismatches = dict(db.execute(select(IdentityCheck.attempt_id, func.count())
                                     .where(IdentityCheck.attempt_id.in_(ids), IdentityCheck.status == "MISMATCH")
                                     .group_by(IdentityCheck.attempt_id)).all())
    out = []
    for a, c in rows:
        fl = flags.get(a.id, [])
        reasons: dict[str, int] = {}
        for f in fl:
            for label, n in json.loads(f.reasons_json):
                reasons[label] = reasons.get(label, 0) + n
        by_status = {s: sum(f.status == s for f in fl) for s in ("open", "confirmed", "dismissed")}
        out.append({"attempt_id": a.id, "candidate_code": c.code, "full_name": c.full_name, "pseudonym": a.pseudonym,
                    "status": a.status, "peak": a.risk_peak, "flags": len(fl), **{f"flags_{k}": v for k, v in by_status.items()},
                    "evidence_frames": sum(len(json.loads(f.evidence_json or "[]")) for f in fl),
                    "evidence_clips": sum(len(json.loads(f.clips_json or "[]")) for f in fl),
                    "top_reasons": sorted(reasons.items(), key=lambda kv: -kv[1])[:4],
                    "events": events.get(a.id, {}), "id_mismatch": mismatches.get(a.id, 0)})
    # có hành vi ghi nhận lên trước: cờ chưa xử lý, rồi cờ xác nhận, rồi số cờ, rồi rủi ro cao nhất
    out.sort(key=lambda r: (-r["flags_open"], -r["flags_confirmed"], -r["flags"], -sum(r["events"].values()), -r["peak"]))
    return {"exam": {"id": exam.id, "code": exam.code, "title": exam.title, "status": exam.status}, "candidates": out}


@router.get("/exams/{exam_id}/attempts")
def attempts(exam_id: int, _: User = Depends(require_staff), db: Session = Depends(get_db)):
    open_flags = dict(db.execute(select(Flag.attempt_id, func.count()).where(Flag.status == "open")
                                 .group_by(Flag.attempt_id)).all())
    reviewed = {a for (a,) in db.execute(select(SessionReview.attempt_id).distinct())}
    rows = []
    for a, c in _attempt_rows(db, exam_id):
        rows.append({"id": a.id, "pseudonym": a.pseudonym, "candidate_code": c.code, "full_name": c.full_name,
                     "status": a.status, "risk": a.risk, "peak": a.risk_peak, "flagged": a.flagged,
                     "open_flags": open_flags.get(a.id, 0), "last_seen": a.last_seen_at, "tier": a.device_tier,
                     "facereg_status": a.facereg_status, "review_sample": a.review_sample, "reviewed": a.id in reviewed,
                     "score": a.score})
    rows.sort(key=lambda r: (-r["open_flags"], -r["risk"]))
    return rows


@router.get("/attempts/{attempt_id}")
def attempt_detail(attempt_id: int, request: Request, user: User = Depends(require_staff), db: Session = Depends(get_db)):
    a = db.get(Attempt, attempt_id)
    if not a:
        raise HTTPException(404, "Không tìm thấy phiên thi.")
    reg = db.get(Registration, a.registration_id)
    cand = db.get(Candidate, reg.candidate_id)
    spec = request.app.state.pipeline.spec
    wins = db.scalars(select(FeatureWindow).where(FeatureWindow.attempt_id == a.id).order_by(FeatureWindow.t_index)).all()
    timeline = [{"t": w.t_index * 2, "risk": w.risk, "s": w.window_score, "r": json.loads(w.reasons_json)} for w in wins]
    mods = spec.modalities
    avail = [0] * len(mods)
    for w in wins:
        for i, m in enumerate(json.loads(w.masks_json)):
            avail[i] += m
    flags = db.scalars(select(Flag).where(Flag.attempt_id == a.id).order_by(Flag.start_t)).all()
    events = db.scalars(select(SessionEvent).where(SessionEvent.attempt_id == a.id).order_by(SessionEvent.t).limit(2000)).all()
    ids = db.scalars(select(IdentityCheck).where(IdentityCheck.attempt_id == a.id).order_by(IdentityCheck.t)).all()
    reviews = db.execute(select(SessionReview, User.username).outerjoin(User, User.id == SessionReview.reviewer_id)
                         .where(SessionReview.attempt_id == a.id)).all()
    audit(db, request, user, "view_attempt", a.pseudonym)
    return {
        "attempt": {"id": a.id, "pseudonym": a.pseudonym, "status": a.status, "risk": a.risk, "peak": a.risk_peak,
                    "tier": a.device_tier, "device": json.loads(a.device_json or "{}"), "facereg_status": a.facereg_status,
                    "started_at": a.started_at, "submitted_at": a.submitted_at, "review_sample": a.review_sample,
                    "watermark": a.watermark, "score": a.score},
        "candidate": {"code": cand.code, "full_name": cand.full_name},
        "timeline": timeline,
        "modality_coverage": {m: round(avail[i] / len(wins), 3) if wins else 0 for i, m in enumerate(mods)},
        "flags": [{"id": f.id, "start_t": f.start_t, "end_t": f.end_t, "score": f.score, "status": f.status,
                   "reasons": json.loads(f.reasons_json), "evidence": json.loads(f.evidence_json),
                   "clips": json.loads(f.clips_json or "[]"), "note": f.note}
                  for f in flags],
        "events": [{"t": e.t, "kind": e.kind, "detail": json.loads(e.detail_json)} for e in events],
        "identity": [{"t": i.t, "status": i.status, "score": i.score, "reason": i.reason} for i in ids],
        "reviews": [{"verdict": r.verdict, "note": r.note, "by": u, "at": r.created_at} for r, u in reviews],
        "feature_names": spec.names, "modalities": mods,
    }


@router.get("/attempts/{attempt_id}/windows")
def attempt_windows(attempt_id: int, request: Request, start: float = 0, end: float = 1e9,
                    _: User = Depends(require_staff), db: Session = Depends(get_db)):
    wins = db.scalars(select(FeatureWindow).where(FeatureWindow.attempt_id == attempt_id,
                                                  FeatureWindow.t_index >= int(start // 2),
                                                  FeatureWindow.t_index <= int(end // 2))
                      .order_by(FeatureWindow.t_index).limit(1800)).all()
    return {"names": request.app.state.pipeline.spec.names,
            "rows": [{"t": w.t_index * 2, "v": json.loads(w.values_json), "m": json.loads(w.masks_json),
                      "s": w.window_score} for w in wins]}


class WarnIn(BaseModel):
    message: str = Field(..., min_length=3, max_length=300)


@router.post("/attempts/{attempt_id}/warn")
async def warn_candidate(attempt_id: int, body: WarnIn, request: Request, user: User = Depends(require_staff),
                         db: Session = Depends(get_db)):
    """Giám thị gửi cảnh báo tới màn hình thí sinh ngay lập tức (qua WebSocket đang mở)."""
    a = db.get(Attempt, attempt_id)
    if not a:
        raise HTTPException(404, "Không tìm thấy phiên thi.")
    if a.status != "in_progress":
        raise HTTPException(409, "Thí sinh không còn đang làm bài.")
    msg = body.message.strip()
    delivered = await request.app.state.pipeline.candidates.send(attempt_id, {"type": "warning", "code": "PROCTOR", "text": msg})
    t = time.time() - (a.started_at or time.time())
    db.add(SessionEvent(attempt_id=attempt_id, t=t, kind="proctor_warning",
                        detail_json=json.dumps({"text": msg, "by": user.username, "delivered": delivered}, ensure_ascii=False)))
    db.commit()
    audit(db, request, user, "warn_candidate", a.pseudonym, msg)
    return {"delivered": delivered}


class FlagReviewIn(BaseModel):
    status: str = Field(..., pattern="^(confirmed|dismissed|open)$")
    note: str = Field("", max_length=1000)


@router.post("/flags/{flag_id}/review")
def review_flag(flag_id: int, body: FlagReviewIn, request: Request, user: User = Depends(require_staff),
                db: Session = Depends(get_db)):
    f = db.get(Flag, flag_id)
    if not f:
        raise HTTPException(404, "Không tìm thấy cờ.")
    f.status, f.note, f.reviewer_id, f.reviewed_at = body.status, body.note, user.id, time.time()
    db.commit()
    audit(db, request, user, "review_flag", str(flag_id), body.status)
    return {"ok": True}


@router.get("/flags/{flag_id}/evidence-meta")
def evidence_list(flag_id: int, request: Request, _: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Thông tin vẽ kèm các khung bằng chứng của cờ (thứ tự thời gian). Không chứa ảnh: xem ảnh vẫn qua endpoint
    bên dưới, nơi mỗi lần xem được ghi nhật ký."""
    f = db.get(Flag, flag_id)
    if not f:
        raise HTTPException(404, "Không có cờ này.")
    s = request.app.state.settings
    exam_id = _exam_of(db, f.attempt_id)
    frames = []
    for name in json.loads(f.evidence_json):
        try:
            frames.append(evidence_meta(s, f.attempt_id, name, exam_id))
        except ValueError:
            continue
    return sorted(frames, key=lambda m: (m["t"] is None, m["t"] or 0, m["name"]))


@router.get("/flags/{flag_id}/clips")
def clip_list(flag_id: int, request: Request, _: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Các đoạn clip (video + âm thanh) của cờ theo thời gian, kèm hộp khuôn mặt máy thí sinh dò được mỗi giây.
    Không chứa video: tải từng đoạn qua endpoint bên dưới, nơi mỗi lần xem được ghi nhật ký."""
    f = db.get(Flag, flag_id)
    if not f:
        raise HTTPException(404, "Không có cờ này.")
    s = request.app.state.settings
    exam_id = _exam_of(db, f.attempt_id)
    out = []
    for name in json.loads(f.clips_json or "[]"):
        try:
            out.append(clipmod.read_meta(s, f.attempt_id, name, exam_id))
        except ValueError:
            continue
    return sorted(out, key=lambda m: (m["t0"] is None, m["t0"] or 0, m["name"]))


@router.get("/flags/{flag_id}/clips/{name}")
def clip_file(flag_id: int, name: str, request: Request, user: User = Depends(require_staff), db: Session = Depends(get_db)):
    f = db.get(Flag, flag_id)
    if not f or name not in json.loads(f.clips_json or "[]"):
        raise HTTPException(404, "Không có đoạn clip.")
    try:
        p = clipmod.clip_path(request.app.state.settings, f.attempt_id, name, _exam_of(db, f.attempt_id))
    except ValueError as e:
        raise HTTPException(400, "Tên file không hợp lệ.") from e
    if not p.exists():
        raise HTTPException(410, "Clip đã bị xóa theo thời hạn lưu.")
    audit(db, request, user, "view_evidence_clip", f"flag:{flag_id}", name)  # mọi lần xem clip đều được ghi
    return Response(p.read_bytes(), media_type="video/webm", headers={"Cache-Control": "no-store"})


@router.get("/flags/{flag_id}/evidence/{name}")
def evidence(flag_id: int, name: str, request: Request, user: User = Depends(require_staff), db: Session = Depends(get_db)):
    f = db.get(Flag, flag_id)
    if not f or name not in json.loads(f.evidence_json):
        raise HTTPException(404, "Không có bằng chứng.")
    try:
        p = evidence_path(request.app.state.settings, f.attempt_id, name, _exam_of(db, f.attempt_id))
    except ValueError as e:
        raise HTTPException(400, "Tên file không hợp lệ.") from e
    if not p.exists():
        raise HTTPException(410, "Bằng chứng đã bị xóa theo thời hạn lưu.")
    audit(db, request, user, "view_evidence", f"flag:{flag_id}", name)  # mọi lần xem bằng chứng đều được ghi
    return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


ZIP_MAX_BYTES = 400 * 1024 * 1024   # chặn một cú bấm kéo cả ổ đĩa vào RAM


def _safe(part: str) -> str:
    """Một thành phần đường dẫn an toàn trong zip (không dấu, không ký tự lạ)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", part)[:60] or "x"


def _zip_evidence(settings, exam: Exam | None, items: list[tuple]) -> tuple[bytes, dict]:
    """Đóng gói khung ảnh và clip bằng chứng. `items` = [(attempt, candidate, exam_id, [flag, ...]), ...].

    Kèm `manifest.json` và một ghi chú đọc được: thiếu ngữ cảnh thì tập ảnh rời rạc không dùng làm bằng chứng được.
    Manifest dùng **số báo danh + mã giả danh**, không ghi họ tên — file zip có thể đi ra ngoài hệ thống.
    """
    buf = io.BytesIO()
    total = 0
    stats = {"frames": 0, "clips": 0, "missing": 0, "flags": 0, "truncated": False}
    man: dict = {"exam": exam.code if exam else None, "exam_title": exam.title if exam else None,
                 "exported_at": time.time(), "attempts": []}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # JPEG nén sẵn rồi, nén lại chỉ tốn thời gian
        for att, cand, exam_id, flags in items:
            base = f"{_safe(exam.code) if exam else 'ky_thi'}/{_safe(cand.code)}_phien{att.id}"
            a_man = {"attempt_id": att.id, "candidate_code": cand.code, "pseudonym": att.pseudonym,
                     "device_tier": att.device_tier, "risk_peak": att.risk_peak, "status": att.status, "flags": []}
            for f in flags:
                stats["flags"] += 1
                folder = f"{base}/co{f.id}_{f.start_t:.0f}s-{f.end_t:.0f}s"
                kept: dict[str, list[str]] = {"frames": [], "clips": []}
                for kind, names, path_of in (("frames", f.evidence_json, evidence_path), ("clips", f.clips_json, clipmod.clip_path)):
                    for n in json.loads(names or "[]"):
                        try:
                            p = path_of(settings, att.id, n, exam_id)
                        except ValueError:
                            continue
                        if not p.exists():
                            stats["missing"] += 1
                            continue
                        data = p.read_bytes()
                        if total + len(data) > ZIP_MAX_BYTES:
                            stats["truncated"] = True
                            break
                        total += len(data)
                        stats[kind] += 1
                        z.writestr(f"{folder}/{'video/' if kind == 'clips' else ''}{n}", data)
                        kept[kind].append(n)
                a_man["flags"].append({"flag_id": f.id, "start_t": f.start_t, "end_t": f.end_t, "score": f.score,
                                       "status": f.status, "reasons": json.loads(f.reasons_json or "[]"), "folder": folder,
                                       "frames": kept["frames"],
                                       "clips": [clipmod.read_meta(settings, att.id, n, exam_id) for n in kept["clips"]]})
                if stats["truncated"]:
                    break
            man["attempts"].append(a_man)
            if stats["truncated"]:
                break
        man["stats"] = stats
        z.writestr("manifest.json", json.dumps(man, ensure_ascii=False, indent=1))
        z.writestr("DOC_TRUOC_KHI_DUNG.txt",
                   "BẰNG CHỨNG GIÁM SÁT THI — ExamGuard\r\n"
                   "\r\n"
                   "Gói này có hai loại bằng chứng, xếp theo từng cờ (thư mục co<mã cờ>_<từ giây>-<đến giây>):\r\n"
                   "\r\n"
                   "1) Các file .jpg: khung ảnh rời từ camera, rộng 320-480 px, KHÔNG làm mờ mặt, khoảng 1 khung/giây\r\n"
                   "   trong quãng 10 giây trước và sau sự kiện.\r\n"
                   "\r\n"
                   "2) Thư mục video/: các đoạn .webm khoảng 4 giây, KHÔNG làm mờ mặt, có thể CÓ TIẾNG. Máy thí sinh chỉ\r\n"
                   "   gửi khi có dấu hiệu bất thường, sau khi thí sinh đã đồng ý ghi hình và ghi âm; hệ thống chỉ lưu khi\r\n"
                   "   phiên bị gắn cờ. Thứ tự và thời điểm từng đoạn nằm trong manifest.json (t0, t1).\r\n"
                   "\r\n"
                   "Cả hai đều nhận ra mặt người: hãy xử lý như dữ liệu cá nhân, chỉ chuyển cho người có thẩm quyền,\r\n"
                   "không đăng tải, và xóa khi hết nhu cầu.\r\n"
                   "\r\n"
                   "Tên file ảnh: flag<mã cờ>_c<mã đoạn>_<giây>.jpg — số giây tính từ lúc thí sinh BẮT ĐẦU làm bài,\r\n"
                   "không phải giờ trong ngày. Thứ tự tên file chính là thứ tự thời gian.\r\n"
                   "\r\n"
                   "manifest.json có: số báo danh, mã giả danh phiên, khoảng thời gian từng cờ, điểm rủi ro và\r\n"
                   "các lý do hệ thống đưa ra. Họ tên KHÔNG nằm trong gói này; tra số báo danh trong hệ thống.\r\n"
                   "\r\n"
                   "Điểm rủi ro là chỉ dấu để con người xem xét, KHÔNG phải kết luận gian lận. Hệ thống không\r\n"
                   "tự khóa bài và không tự kết luận; giám thị là người quyết định.\r\n")
    return buf.getvalue(), stats


def _zip_response(data: bytes, filename: str) -> Response:
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/flags/{flag_id}/evidence.zip")
def flag_evidence_zip(flag_id: int, request: Request, user: User = Depends(require_staff),
                      db: Session = Depends(get_db)):
    f = db.get(Flag, flag_id)
    if not f:
        raise HTTPException(404, "Không có cờ này.")
    row = db.execute(select(Attempt, Candidate, Registration.exam_id, Exam)
                     .join(Registration, Registration.id == Attempt.registration_id)
                     .join(Candidate, Candidate.id == Registration.candidate_id)
                     .join(Exam, Exam.id == Registration.exam_id)
                     .where(Attempt.id == f.attempt_id)).first()
    if not row:
        raise HTTPException(404, "Không có phiên này.")
    att, cand, exam_id, exam = row
    data, stats = _zip_evidence(request.app.state.settings, exam, [(att, cand, exam_id, [f])])
    audit(db, request, user, "export_evidence", f"flag:{flag_id}", json.dumps(stats))
    return _zip_response(data, f"bangchung_{_safe(exam.code)}_{_safe(cand.code)}_co{flag_id}.zip")


@router.get("/attempts/{attempt_id}/evidence.zip")
def attempt_evidence_zip(attempt_id: int, request: Request, user: User = Depends(require_staff),
                         db: Session = Depends(get_db)):
    row = db.execute(select(Attempt, Candidate, Registration.exam_id, Exam)
                     .join(Registration, Registration.id == Attempt.registration_id)
                     .join(Candidate, Candidate.id == Registration.candidate_id)
                     .join(Exam, Exam.id == Registration.exam_id)
                     .where(Attempt.id == attempt_id)).first()
    if not row:
        raise HTTPException(404, "Không có phiên này.")
    att, cand, exam_id, exam = row
    flags = list(db.scalars(select(Flag).where(Flag.attempt_id == attempt_id).order_by(Flag.start_t)))
    data, stats = _zip_evidence(request.app.state.settings, exam, [(att, cand, exam_id, flags)])
    audit(db, request, user, "export_evidence", f"attempt:{attempt_id}", json.dumps(stats))
    return _zip_response(data, f"bangchung_{_safe(exam.code)}_{_safe(cand.code)}.zip")


@router.get("/exams/{exam_id}/evidence.zip")
def exam_evidence_zip(exam_id: int, request: Request, user: User = Depends(require_staff),
                      db: Session = Depends(get_db)):
    """Cả kỳ thi. Gói có thể rất lớn: dừng ở ZIP_MAX_BYTES và ghi `truncated` vào manifest."""
    exam = db.get(Exam, exam_id)
    if not exam:
        raise HTTPException(404, "Không có kỳ thi này.")
    items = []
    for a, c in _attempt_rows(db, exam_id):
        flags = list(db.scalars(select(Flag).where(Flag.attempt_id == a.id).order_by(Flag.start_t)))
        if flags:
            items.append((a, c, exam_id, flags))
    data, stats = _zip_evidence(request.app.state.settings, exam, items)
    audit(db, request, user, "export_evidence", f"exam:{exam_id}", json.dumps(stats))
    return _zip_response(data, f"bangchung_{_safe(exam.code)}_toan_ky.zip")


@router.get("/exams/{exam_id}/review-queue")
def review_queue(exam_id: int, _: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Cờ đang mở + mẫu ngẫu nhiên các phiên KHÔNG bị gắn cờ (để ước lượng recall không thiên lệch)."""
    reviewed = {a for (a,) in db.execute(select(SessionReview.attempt_id).distinct())}
    flags, sample = [], []
    for a, c in _attempt_rows(db, exam_id):
        for f in db.scalars(select(Flag).where(Flag.attempt_id == a.id, Flag.status == "open")):
            flags.append({"flag_id": f.id, "attempt_id": a.id, "pseudonym": a.pseudonym, "candidate_code": c.code,
                          "start_t": f.start_t, "end_t": f.end_t, "score": f.score, "reasons": json.loads(f.reasons_json)})
        if a.review_sample and not a.flagged and a.id not in reviewed and a.status == "submitted":
            sample.append({"attempt_id": a.id, "pseudonym": a.pseudonym, "candidate_code": c.code, "peak": a.risk_peak})
    flags.sort(key=lambda x: -x["score"])
    return {"flags": flags, "sample": sample}


class SessionReviewIn(BaseModel):
    verdict: str = Field(..., pattern="^(clean|cheating|unsure)$")
    note: str = Field("", max_length=1000)


@router.post("/attempts/{attempt_id}/session-review")
def session_review(attempt_id: int, body: SessionReviewIn, request: Request, user: User = Depends(require_staff),
                   db: Session = Depends(get_db)):
    if not db.get(Attempt, attempt_id):
        raise HTTPException(404, "Không tìm thấy phiên thi.")
    db.add(SessionReview(attempt_id=attempt_id, reviewer_id=user.id, verdict=body.verdict, note=body.note))
    db.commit()
    audit(db, request, user, "session_review", str(attempt_id), body.verdict)
    return {"ok": True}


@router.get("/exams/{exam_id}/export.csv")
def export_windows(exam_id: int, request: Request, user: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Đặc trưng + nhãn giám thị để huấn luyện lại (notebooks/03). Chỉ có mã giả danh, không có danh tính."""
    spec = request.app.state.pipeline.spec
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["session", "t", *spec.names, *[f"mask_{m}" for m in spec.modalities], "window_label", "session_label", "tier"])
    for a, _c in _attempt_rows(db, exam_id):
        flags = db.scalars(select(Flag).where(Flag.attempt_id == a.id, Flag.status.in_(("confirmed", "dismissed")))).all()
        verdicts = [v for (v,) in db.execute(select(SessionReview.verdict).where(SessionReview.attempt_id == a.id))]
        confirmed = any(f.status == "confirmed" for f in flags) or "cheating" in verdicts
        clean = (not confirmed) and ("clean" in verdicts or (flags and all(f.status == "dismissed" for f in flags)))
        session_label = 1 if confirmed else 0 if clean else ""
        for fw in db.scalars(select(FeatureWindow).where(FeatureWindow.attempt_id == a.id).order_by(FeatureWindow.t_index)):
            t = fw.t_index * 2
            label = ""
            for f in flags:
                if f.start_t - 2 <= t <= f.end_t + 2:
                    label = 1 if f.status == "confirmed" else 0
            if label == "" and session_label == 0:
                label = 0
            w.writerow([a.pseudonym, t, *json.loads(fw.values_json), *json.loads(fw.masks_json), label, session_label,
                        a.device_tier])
    exam = db.get(Exam, exam_id)
    audit(db, request, user, "export_features", exam.code if exam else str(exam_id))
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="features_exam{exam_id}.csv"'})


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if len(pairs) < 2:
        return None
    labels = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == k for a, _ in pairs) / n) * (sum(b == k for _, b in pairs) / n) for k in labels)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


@router.get("/exams/{exam_id}/metrics")
def metrics(exam_id: int, _: User = Depends(require_staff), db: Session = Depends(get_db)):
    """Số liệu tổng hợp cho triển khai thực tế (C4) và công bằng theo hạng máy (C5)."""
    rows = _attempt_rows(db, exam_id)
    ids = [a.id for a, _ in rows]
    flags = db.scalars(select(Flag).where(Flag.attempt_id.in_(ids))).all() if ids else []
    by_status = defaultdict(int)
    for f in flags:
        by_status[f.status] += 1
    reviewed = by_status["confirmed"] + by_status["dismissed"]
    tiers: dict[str, dict] = defaultdict(lambda: {"attempts": 0, "flagged": 0, "dismissed_flags": 0, "confirmed_flags": 0})
    tier_of = {a.id: a.device_tier for a, _ in rows}
    for a, _ in rows:
        tiers[a.device_tier]["attempts"] += 1
        tiers[a.device_tier]["flagged"] += int(a.flagged)
    for f in flags:
        if f.status in ("confirmed", "dismissed"):
            tiers[tier_of[f.attempt_id]][f"{f.status}_flags"] += 1
    for t in tiers.values():
        t["flag_rate"] = round(t["flagged"] / t["attempts"], 3) if t["attempts"] else None
        r = t["confirmed_flags"] + t["dismissed_flags"]
        t["false_flag_share"] = round(t["dismissed_flags"] / r, 3) if r else None
    # mẫu ngẫu nhiên phiên KHÔNG bị gắn cờ -> tỉ lệ gian lận bị bỏ sót
    reviews = db.execute(select(SessionReview.attempt_id, SessionReview.verdict, SessionReview.reviewer_id)
                         .where(SessionReview.attempt_id.in_(ids))).all() if ids else []
    sampled = {a.id for a, _ in rows if a.review_sample and not a.flagged}
    sample_verdicts = [v for aid, v, _ in reviews if aid in sampled]
    miss_rate = round(sample_verdicts.count("cheating") / len(sample_verdicts), 3) if sample_verdicts else None
    per_attempt = defaultdict(list)
    for aid, v, rid in reviews:
        per_attempt[aid].append((rid, v))
    kappa_pairs = [(lst[0][1], lst[1][1]) for lst in per_attempt.values() if len({r for r, _ in lst}) >= 2]
    return {
        "attempts": len(rows), "flagged_attempts": sum(a.flagged for a, _ in rows), "flags": len(flags),
        "flags_by_status": dict(by_status),
        "flag_precision": round(by_status["confirmed"] / reviewed, 3) if reviewed else None,
        "unflagged_sample_size": len(sample_verdicts), "unflagged_cheating_rate": miss_rate,
        "reviewer_kappa": cohen_kappa(kappa_pairs), "kappa_pairs": len(kappa_pairs),
        "by_tier": dict(tiers),
    }


# ------------------------------------------------------------------ WebSocket dashboard
ws_router = APIRouter()


@ws_router.websocket("/ws/proctor")
async def ws_proctor(ws: WebSocket, token: str = "", exam_id: int = 0):
    try:
        claims = decode_token(ws.app.state.settings.secret_key, token)
    except Exception:  # noqa: BLE001
        await ws.close(code=4401)
        return
    if claims.get("role") not in ("admin", "proctor"):
        await ws.close(code=4403)
        return
    await ws.accept()
    hub = ws.app.state.pipeline.hub
    hub.subscribe(exam_id, ws)
    try:
        while True:
            await ws.receive_text()  # giữ kết nối; dashboard chỉ nhận
    except WebSocketDisconnect:
        pass
    finally:
        hub.unsubscribe(exam_id, ws)
