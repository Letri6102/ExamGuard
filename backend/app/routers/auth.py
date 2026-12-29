from __future__ import annotations

import logging
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Attempt, Candidate, Exam, Registration, User
from ..security import audit, current_user, hash_password, make_token, random_code, verify_password

log = logging.getLogger("examguard.auth")
router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginIn(BaseModel):
    username: str = Field(..., max_length=64)
    password: str = Field(..., max_length=256)


class CandidateLoginIn(BaseModel):
    exam_code: str = Field(..., max_length=64)
    candidate_code: str = Field(..., max_length=64)
    access_code: str = Field(..., max_length=16)


@router.post("/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == body.username.strip()))
    if not user or not verify_password(body.password, user.password_hash):
        audit(db, request, None, "login_failed", body.username[:64])
        raise HTTPException(401, "Sai tên đăng nhập hoặc mật khẩu.")
    audit(db, request, user, "login")
    s = request.app.state.settings
    return {"token": make_token(s.secret_key, str(user.id), user.role, 12 * 3600),
            "user": {"id": user.id, "username": user.username, "role": user.role, "full_name": user.full_name}}


@router.get("/me")
def me(user: User = Depends(current_user)):
    return {"id": user.id, "username": user.username, "role": user.role, "full_name": user.full_name}


def new_attempt(db: Session, reg: Registration) -> Attempt:
    for _ in range(10):
        pseudo, wm = "P" + random_code(7), random_code(8)
        if not db.scalar(select(Attempt.id).where((Attempt.pseudonym == pseudo) | (Attempt.watermark == wm))):
            att = Attempt(registration_id=reg.id, pseudonym=pseudo, watermark=wm)
            db.add(att)
            db.commit()
            return att
    raise HTTPException(500, "Không tạo được mã phiên.")


@router.get("/dev-status")
def dev_status(request: Request):
    """Trang chủ hỏi ô này để biết có hiện lối tắt chế độ thử không."""
    return {"quick_login": bool(request.app.state.settings.dev_quick_login)}


class DevStaffLoginIn(BaseModel):
    role: str = Field("proctor", max_length=16)


@router.post("/dev-staff-login")
def dev_staff_login(body: DevStaffLoginIn, request: Request, db: Session = Depends(get_db)):
    """CHỈ để thử nhanh: cấp token giám thị/quản trị mà KHÔNG cần mật khẩu. Sống khi DEV_QUICK_LOGIN=1."""
    s = request.app.state.settings
    if not s.dev_quick_login:
        raise HTTPException(404, "Không tìm thấy.")
    role = body.role.strip().lower()
    if role not in ("proctor", "admin"):
        raise HTTPException(400, "role phải là 'proctor' hoặc 'admin'.")
    user = db.scalars(select(User).where(User.role == role).order_by(User.id)).first()
    if user is None:
        # Chưa có tài khoản vai trò này: tạo một cái cho chế độ thử. Mật khẩu ngẫu nhiên và KHÔNG in ra —
        # tài khoản này chỉ vào được qua chính cửa sau này, nên tắt cờ là nó thành vô dụng chứ không thành lỗ hổng.
        user = User(username=f"dev_{role}", password_hash=hash_password(secrets.token_urlsafe(32)),
                    role=role, full_name=f"{role} (chế độ thử)")
        db.add(user)
        db.commit()
        log.warning("CHẾ ĐỘ THỬ: đã tạo tài khoản %s vai trò %s", user.username, role)
    log.warning("CHẾ ĐỘ THỬ: dev-staff-login cấp token %s cho '%s' — không kiểm tra mật khẩu", role, user.username)
    audit(db, request, user, "dev_staff_login", role)
    return {"token": make_token(s.secret_key, str(user.id), user.role, 12 * 3600),
            "user": {"id": user.id, "username": user.username, "role": user.role, "full_name": user.full_name}}


class DevLoginIn(BaseModel):
    exam_code: str = Field("DEMO01", max_length=64)
    candidate_code: str = Field("SV001", max_length=64)


@router.post("/dev-login")
def dev_login(body: DevLoginIn, request: Request, db: Session = Depends(get_db)):
    """CHỈ để thử nhanh: cấp token thí sinh mà KHÔNG cần mã dự thi. Chỉ sống khi DEV_QUICK_LOGIN=1.

    Đây là cửa sau thật sự — bật nó lên thì bất kỳ ai gọi được API đều vào được phiên của bất kỳ thí sinh nào.
    Mặc định tắt, và `main.py` kêu to mỗi lần khởi động khi nó mở.
    """
    s = request.app.state.settings
    if not s.dev_quick_login:
        raise HTTPException(404, "Không tìm thấy.")
    row = db.execute(
        select(Registration, Exam, Candidate)
        .join(Exam, Exam.id == Registration.exam_id).join(Candidate, Candidate.id == Registration.candidate_id)
        .where(func.upper(Exam.code) == body.exam_code.strip().upper(),
               func.upper(Candidate.code) == body.candidate_code.strip().upper())
    ).first()
    if not row:
        raise HTTPException(404, f"Không có {body.candidate_code} trong kỳ thi {body.exam_code}. "
                                 "Chạy `python -m app.seed_demo` trước.")
    reg, exam, cand = row
    att = db.scalar(select(Attempt).where(Attempt.registration_id == reg.id)) or new_attempt(db, reg)
    if att.status == "submitted":   # thử lại được: mở lại từ đầu thay vì bắt seed dữ liệu mới
        att.status, att.started_at, att.submitted_at = "precheck", None, None
        db.commit()
    log.warning("CHẾ ĐỘ THỬ: dev-login cho %s/%s (phiên %s) — không kiểm tra mã dự thi",
                exam.code, cand.code, att.id)
    audit(db, request, None, "dev_login", f"attempt:{att.id}", f"{exam.code}/{cand.code}")
    ttl = (exam.duration_minutes + 120) * 60
    return {"token": make_token(s.secret_key, str(att.id), "candidate", ttl),
            "attempt": {"id": att.id, "status": att.status}, "exam": {"code": exam.code, "title": exam.title},
            "candidate": {"code": cand.code, "full_name": cand.full_name}}


class JoinIn(BaseModel):
    exam_code: str = Field(..., max_length=64)
    full_name: str = Field(..., min_length=2, max_length=128)


@router.post("/join")
def open_join(body: JoinIn, request: Request, db: Session = Depends(get_db)):
    """Tham gia tự do: chỉ với kỳ thi đang mở VÀ được quản trị bật `open_join`. Tự tạo thí sinh (số báo danh
    KHACH-xxxxx), đăng ký và phiên thi; trả kèm số báo danh + mã dự thi để thí sinh đăng nhập lại được."""
    exam = db.scalar(select(Exam).where(func.upper(Exam.code) == body.exam_code.strip().upper()))
    if not exam or not exam.open_join:
        raise HTTPException(403, "Kỳ thi này không cho tham gia tự do. Hãy đăng nhập bằng số báo danh và mã dự thi.")
    if exam.status != "open":
        raise HTTPException(403, "Kỳ thi chưa mở hoặc đã đóng.")
    name = " ".join(body.full_name.split())
    for _ in range(10):
        code = "KHACH-" + random_code(5)
        if not db.scalar(select(Candidate.id).where(Candidate.code == code)):
            break
    else:
        raise HTTPException(500, "Không cấp được số báo danh.")
    cand = Candidate(code=code, full_name=name)
    db.add(cand)
    db.flush()
    reg = Registration(exam_id=exam.id, candidate_id=cand.id, access_code=random_code(6))
    db.add(reg)
    db.commit()
    att = new_attempt(db, reg)
    audit(db, request, None, "open_join", f"attempt:{att.id}", f"{exam.code}/{code} {name}"[:200])
    s = request.app.state.settings
    ttl = (exam.duration_minutes + 120) * 60
    return {"token": make_token(s.secret_key, str(att.id), "candidate", ttl),
            "attempt": {"id": att.id, "status": att.status}, "exam": {"code": exam.code, "title": exam.title},
            "candidate": {"code": cand.code, "full_name": cand.full_name}, "access_code": reg.access_code}


@router.post("/candidate-login")
def candidate_login(body: CandidateLoginIn, request: Request, db: Session = Depends(get_db)):
    row = db.execute(
        select(Registration, Exam, Candidate)
        .join(Exam, Exam.id == Registration.exam_id).join(Candidate, Candidate.id == Registration.candidate_id)
        .where(func.upper(Exam.code) == body.exam_code.strip().upper(),
               func.upper(Candidate.code) == body.candidate_code.strip().upper())
    ).first()
    if not row or not secrets.compare_digest(row[0].access_code, body.access_code.strip().upper()):
        raise HTTPException(401, "Sai mã kỳ thi, số báo danh hoặc mã dự thi.")
    reg, exam, cand = row
    if exam.status != "open":
        raise HTTPException(403, "Kỳ thi chưa mở hoặc đã đóng.")
    att = db.scalar(select(Attempt).where(Attempt.registration_id == reg.id)) or new_attempt(db, reg)
    if att.status == "submitted":
        raise HTTPException(403, "Bạn đã nộp bài.")
    s = request.app.state.settings
    ttl = (exam.duration_minutes + 120) * 60
    return {"token": make_token(s.secret_key, str(att.id), "candidate", ttl),
            "attempt": {"id": att.id, "status": att.status}, "exam": {"code": exam.code, "title": exam.title},
            "candidate": {"code": cand.code, "full_name": cand.full_name}}
