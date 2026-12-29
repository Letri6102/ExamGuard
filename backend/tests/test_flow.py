"""Luồng đầy đủ: quản trị tạo kỳ thi -> thí sinh check-in FaceReg -> làm bài -> đặc trưng -> cờ -> giám thị."""
from __future__ import annotations

import base64
import io
import json

import cv2
import numpy as np
from sqlalchemy import select

from conftest import wait_for


CONSENT = {"consent_recording": True}


def admin_headers(c):
    r = c.post("/api/auth/login", json={"username": "admin", "password": "admin-pass-123"})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def setup_exam(c, H, require_facereg=True):
    qs = []
    payloads = [
        {"type": "single", "stem": "Thủ đô của Việt Nam?", "options": ["Hà Nội", "Huế", "Đà Nẵng", "Cần Thơ"], "answer": ["A"]},
        {"type": "multi", "stem": "Số nguyên tố?", "options": ["2", "3", "4", "9"], "answer": ["A", "B"]},
        {"type": "numeric", "stem": "Tính {{a}} * {{b}}", "params": {"a": {"min": 2, "max": 9}, "b": {"min": 2, "max": 9}},
         "answer": "a*b", "variants": ["Nhân {{a}} với {{b}} được bao nhiêu?"]},
        {"type": "essay", "stem": "Viết đoạn văn ngắn về mùa thu."},
    ]
    for p in payloads:
        r = c.post("/api/admin/questions", json=p, headers=H)
        assert r.status_code == 200, r.text
        qs.append(r.json()["id"])
    bad = c.post("/api/admin/questions", json={"type": "numeric", "stem": "{{__import__('os')}}", "answer": "1"}, headers=H)
    assert bad.status_code == 422
    r = c.post("/api/admin/exams", json={"code": "T1", "title": "Thi thử", "duration_minutes": 20,
                                         "require_facereg": require_facereg}, headers=H)
    exam_id = r.json()["id"]
    assert c.post(f"/api/admin/exams/{exam_id}/status", json={"status": "open"}, headers=H).status_code == 409  # chưa có câu
    c.put(f"/api/admin/exams/{exam_id}/questions", json={"question_ids": qs}, headers=H)
    csv_data = "code,full_name\nSV1,Nguyễn Văn A\nSV2,Trần Thị B\n"
    r = c.post(f"/api/admin/exams/{exam_id}/candidates/import", files={"file": ("ds.csv", csv_data.encode())}, headers=H)
    assert r.json() == {"added": 2, "updated": 0}
    assert c.post(f"/api/admin/exams/{exam_id}/status", json={"status": "open"}, headers=H).status_code == 200
    roster = {x["code"]: x["access_code"] for x in c.get(f"/api/admin/exams/{exam_id}/candidates", headers=H).json()}
    return exam_id, roster


def candidate_login(c, code, access):
    r = c.post("/api/auth/candidate-login", json={"exam_code": "T1", "candidate_code": code, "access_code": access})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}, r.json()["token"]


def jpeg_bytes(w=320, h=240):
    img = np.full((h, w, 3), 128, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def window(t, **v):
    base = {"face_count_mean": 1, "face_count_max": 1, "face_missing_ratio": 0, "face_conf": 0.9, "keys": 0}
    base.update(v)
    return {"t": t, "v": base, "m": {"face": 1, "audio": 1, "browser": 1, "keystroke": 1, "answer": 1, "system": 1}, "ev": []}


def test_full_flow(client):
    c = client
    H = admin_headers(c)
    exam_id, roster = setup_exam(c, H)

    # --- đăng nhập thí sinh, sai mã bị chặn
    assert c.post("/api/auth/candidate-login", json={"exam_code": "T1", "candidate_code": "SV1", "access_code": "XXXX"}).status_code == 401
    CH, ctoken = candidate_login(c, "SV1", roster["SV1"])
    st = c.get("/api/exam/state", headers=CH).json()
    assert st["facereg"]["required"] and "code=SV1" in st["facereg"]["checkin_url"]
    assert c.post("/api/exam/device", json={"cores": 2, "memory_gb": 4, "face_ms": 50}, headers=CH).json()["tier"] == "low"

    # --- chưa xác thực thì không được bắt đầu; không được bỏ qua FaceReg khi bắt buộc
    assert c.post("/api/exam/start", headers=CH).status_code == 409
    assert c.post("/api/exam/facereg/skip", headers=CH).status_code == 403

    # --- token FaceReg của người khác bị từ chối
    c.fr["tokens"]["tok-other"] = {"candidate_code": "SV2", "exam_code": "T1", "final_status": "ACCEPT", "checkin_id": 9, "score": 0.9}
    assert c.post("/api/exam/facereg/callback", json={"ftoken": "tok-other"}, headers=CH).status_code == 403
    c.fr["tokens"]["tok-sv1-abc"] = {"candidate_code": "SV1", "exam_code": "T1", "final_status": "ACCEPT", "checkin_id": 1, "score": 0.9}
    r = c.post("/api/exam/facereg/callback", json={"ftoken": "tok-sv1-abc"}, headers=CH).json()
    assert r["status"] == "verified"

    # --- bắt đầu (kỳ thi bật clip bằng chứng: phải đồng ý ghi hình), lấy đề, trả lời đúng hết phần trắc nghiệm/số
    assert c.get("/api/exam/state", headers=CH).json()["recording"] == {"required": True, "consented": False}
    assert c.post("/api/exam/start", headers=CH).status_code == 409
    assert c.post("/api/exam/start", json=CONSENT, headers=CH).json()["status"] == "in_progress"
    assert c.get("/api/exam/state", headers=CH).json()["recording"]["consented"] is True
    from app import db as dbmod
    from app.models import Attempt, PaperItem, Question

    with dbmod.SessionLocal() as db:
        att = db.scalar(select(Attempt))
        items = db.scalars(select(PaperItem).where(PaperItem.attempt_id == att.id).order_by(PaperItem.position)).all()
        qmap = {q.id: q for q in db.scalars(select(Question))}
    for it in items:
        q = c.get(f"/api/exam/question/{it.position}", headers=CH).json()
        assert "{{" not in q["stem"] and "answer" in q
        qq = qmap[it.question_id]
        perm = json.loads(it.option_perm_json)
        params = json.loads(it.params_json)
        if qq.qtype == "single":
            val = perm.index("A")
        elif qq.qtype == "multi":
            val = [perm.index("A"), perm.index("B")]
        elif qq.qtype == "numeric":
            val = params["a"] * params["b"]
            assert str(params["a"]) in q["stem"]
        else:
            val = "Mùa thu Hà Nội..."
        r = c.post("/api/exam/answer", json={"position": it.position, "value": val, "client_seq": 1, "t": 10 + it.position}, headers=CH)
        assert r.json()["ok"], r.text
    # gửi lại cùng client_seq (gửi bù sau mất mạng) -> không tính là đổi đáp án
    assert c.post("/api/exam/answer", json={"position": 0, "value": 0, "client_seq": 1}, headers=CH).json().get("duplicate")

    # --- WebSocket: 3 cửa sổ bình thường, rồi rời tab + gõ nhiều sau khi quay lại -> cờ
    with c.websocket_connect(f"/ws/exam?token={ctoken}") as ws:
        ws.send_json({"type": "windows", "windows": [window(i) for i in range(3)]})
        assert ws.receive_json()["t"] == 2
        ws.send_json({"type": "frame", "hi": True, "t": 6.0, "jpeg": base64.b64encode(jpeg_bytes()).decode(), "id": 1,
                      "why": "multi_face", "faces": [[0.1, 0.2, 0.3, 0.4], [2, "x"], [-1, 0.5, 0.5, 0.5]]})
        assert ws.receive_json()["ok"]
        ws.send_json({"type": "windows", "windows": [window(3, hidden_sec=2, tab_switches=1, chars_after_return=45,
                                                             paste_attempts=1)]})
        ws.receive_json()

    def flagged():
        rows = c.get(f"/api/proctor/exams/{exam_id}/attempts", headers=H).json()
        return rows[0] if rows[0]["open_flags"] else None
    row = wait_for(flagged)
    assert row["risk"] >= 70 and row["tier"] == "low"

    # --- xác thực lại: FaceReg báo MISMATCH -> cửa sổ sau có id_mismatch
    c.fr["monitor_status"], c.fr["monitor_score"] = "MISMATCH", 0.1
    r = c.post("/api/exam/reverify", files={"image": ("f.jpg", jpeg_bytes(128, 128), "image/jpeg")}, data={"reason": "reappear"},
               headers=CH).json()
    assert r["status"] == "MISMATCH" and c.fr["monitor_calls"] == 1
    c.post("/api/exam/telemetry", json={"windows": [window(4)]}, headers=CH)

    def mismatch_recorded():
        d = c.get(f"/api/proctor/attempts/{row['id']}", headers=H).json()
        return d if any("ID_MISMATCH" in w["r"] for w in d["timeline"]) else None
    detail = wait_for(mismatch_recorded)
    assert detail["identity"][0]["status"] == "MISMATCH"
    assert detail["modality_coverage"]["object"] == 0  # chưa có YOLO
    flag = detail["flags"][0]
    assert any("Rời tab" in r[0] for r in flag["reasons"])
    assert flag["evidence"], "khung chùm sự kiện được giữ làm bằng chứng"

    # --- xem bằng chứng được ghi nhật ký; giám thị xác nhận cờ -> nhãn khi xuất dữ liệu
    ev = c.get(f"/api/proctor/flags/{flag['id']}/evidence/{flag['evidence'][0]}", headers=H)
    assert ev.status_code == 200 and ev.headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/proctor/flags/{flag['id']}/evidence/..%2F..%2Fx.jpg", headers=H).status_code == 404
    # thông tin vẽ kèm khung: lý do chụp, hộp mặt đã lọc (hộp hỏng bị bỏ, số kẹp về [0, 1]), hộp YOLO (chưa có mô hình)
    meta = c.get(f"/api/proctor/flags/{flag['id']}/evidence-meta", headers=H).json()
    assert [m["name"] for m in meta] == flag["evidence"]
    assert meta[0]["t"] == 6.0 and meta[0]["why"] == "multi_face" and meta[0]["detections"] == []
    assert meta[0]["faces"] == [[0.1, 0.2, 0.3, 0.4], [0.0, 0.5, 0.5, 0.5]]
    # --- clip bằng chứng (video + tiếng): cờ đang mở nên gắn thẳng vào cờ
    assert _clip(c, CH, 8, why="PHONE").json() == {"ok": True}
    clip_name = wait_for(lambda: c.get(f"/api/proctor/attempts/{row['id']}", headers=H).json()["flags"][0]["clips"])[0]

    # --- tải .zip: có đủ khung, có manifest và ghi chú, không lộ họ tên
    import zipfile

    z = c.get(f"/api/proctor/attempts/{row['id']}/evidence.zip", headers=H)
    assert z.status_code == 200 and z.headers["content-type"] == "application/zip"
    assert ".zip" in z.headers["content-disposition"]
    zf = zipfile.ZipFile(io.BytesIO(z.content))
    assert zf.testzip() is None
    man = json.loads(zf.read("manifest.json"))
    assert man["stats"]["frames"] == len(flag["evidence"]) and man["stats"]["missing"] == 0
    assert man["attempts"][0]["candidate_code"] == "SV1" and "Nguyễn" not in zf.read("manifest.json").decode()
    note = zf.read("DOC_TRUOC_KHI_DUNG.txt").decode("utf-8")
    assert "KHÔNG làm mờ mặt" in note and "CÓ TIẾNG" in note
    assert sum(1 for n in zf.namelist() if n.endswith(".jpg")) == len(flag["evidence"])
    assert [n.rsplit("/", 2)[1:] for n in zf.namelist() if n.endswith(".webm")] == [["video", clip_name]]
    assert man["stats"]["clips"] == 1 and man["attempts"][0]["flags"][0]["clips"][0]["why"] == "PHONE"
    assert c.get(f"/api/proctor/flags/{flag['id']}/evidence.zip", headers=H).status_code == 200
    assert c.get(f"/api/proctor/exams/{exam_id}/evidence.zip", headers=H).status_code == 200
    assert any(a["action"] == "export_evidence" for a in c.get("/api/admin/audit", headers=H).json())

    # hồ sơ bằng chứng: kỳ thi -> thí sinh (người có cờ lên đầu, kèm lý do, sự kiện, khung, lần mặt không khớp)
    ex = next(e for e in c.get("/api/proctor/evidence/exams", headers=H).json() if e["id"] == exam_id)
    assert ex["flags"] == 1 and ex["flagged_attempts"] == 1 and ex["evidence_frames"] == len(flag["evidence"]) and ex["attempts"] == 1
    ev = c.get(f"/api/proctor/evidence/exams/{exam_id}", headers=H).json()
    sv1 = ev["candidates"][0]
    assert ev["exam"]["code"] == "T1" and sv1["candidate_code"] == "SV1" and sv1["flags_open"] == 1
    assert sv1["evidence_frames"] == len(flag["evidence"]) and sv1["id_mismatch"] == 1 and sv1["evidence_clips"] == 1
    assert any("Rời tab" in label for label, _ in sv1["top_reasons"])
    assert c.get("/api/proctor/evidence/exams/999999", headers=H).status_code == 404
    c.post(f"/api/proctor/flags/{flag['id']}/review", json={"status": "confirmed", "note": "đã xem"}, headers=H)
    audit = c.get("/api/admin/audit", headers=H).json()
    assert any(a["action"] == "view_evidence" for a in audit)
    # --- dọn dữ liệu: xem trước KHÔNG được xóa gì; xóa thật mới xóa, và phải vào nhật ký
    usage = c.get("/api/admin/maintenance/evidence-usage", headers=H).json()
    assert usage["total_files"] > 0 and usage["exams"]
    dry = c.post("/api/admin/maintenance/purge-evidence", json={"days": 0, "dry_run": True}, headers=H).json()
    assert dry["files"] > 0 and dry["deleted"] == 0, "xem truoc khong duoc xoa"
    assert c.get("/api/admin/maintenance/evidence-usage", headers=H).json()["total_files"] == usage["total_files"]
    old_only = c.post("/api/admin/maintenance/purge-evidence", json={"days": 3650, "dry_run": False}, headers=H).json()
    assert old_only["deleted"] == 0, "file moi khong duoc dinh vao han luu 10 nam"
    gone = c.post("/api/admin/maintenance/purge-evidence", json={"days": 0, "dry_run": False}, headers=H).json()
    assert gone["deleted"] == dry["files"] and gone["clips"] >= 1
    assert c.get("/api/admin/maintenance/evidence-usage", headers=H).json()["total_files"] == 0
    assert not list(c.app.state.settings.evidence_dir.rglob("*.json")), "thông tin hộp phải bị xóa cùng khung"
    assert any(a["action"] == "purge_evidence" for a in c.get("/api/admin/audit", headers=H).json())

    csv_text = c.get(f"/api/proctor/exams/{exam_id}/export.csv", headers=H).text
    lines = csv_text.strip().splitlines()
    header = lines[0].split(",")
    assert "SV1" not in csv_text and "Nguyễn" not in csv_text  # chỉ mã giả danh
    li = header.index("window_label")
    assert any(l.split(",")[li] == "1" for l in lines[1:])

    # --- nộp bài, chấm điểm (3 câu tự chấm đúng, tự luận chấm tay)
    assert c.post("/api/exam/submit", headers=CH).json()["status"] == "submitted"
    with dbmod.SessionLocal() as db:
        assert db.scalar(select(Attempt)).score == 3.0
    m = c.get(f"/api/proctor/exams/{exam_id}/metrics", headers=H).json()
    assert m["flags_by_status"]["confirmed"] >= 1 and m["by_tier"]["low"]["flagged"] == 1
    sys_stats = c.get("/api/analysis/system", headers=H).json()
    assert sys_stats["latency_p95"] is not None and sys_stats["latency_p95"] < 5

    # --- truy vết lộ đề: chép lại đề của SV1 -> SV1 đứng đầu
    CH2, _ = candidate_login(c, "SV2", roster["SV2"])
    c.fr["tokens"]["tok-sv2-xyz"] = {"candidate_code": "SV2", "exam_code": "T1", "final_status": "ACCEPT", "checkin_id": 2, "score": 0.9}
    c.post("/api/exam/facereg/callback", json={"ftoken": "tok-sv2-xyz"}, headers=CH2)
    c.post("/api/exam/start", json=CONSENT, headers=CH2)
    with dbmod.SessionLocal() as db:
        from app.services.paper import render_item
        att1 = db.scalars(select(Attempt).order_by(Attempt.id)).first()
        items = db.scalars(select(PaperItem).where(PaperItem.attempt_id == att1.id).order_by(PaperItem.position)).all()
        leaked = "\n".join(f"Câu {i + 1}. {r.stem}\n" + "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(r.options))
                           for i, r in enumerate(render_item(it, qmap[it.question_id]) for it in items))
    res = c.post(f"/api/analysis/exams/{exam_id}/leak-trace", json={"text": leaked + f"\n{att1.watermark}"}, headers=H).json()
    assert res["watermark_matches"][0]["candidate_code"] == "SV1"
    assert res["content_ranking"][0]["candidate_code"] == "SV1"


def test_staff_accounts_share_permissions(client):
    """Một vai trò cán bộ chung: tài khoản giám thị cũ cũng quản trị được; thí sinh và người lạ thì không."""
    c = client
    H = admin_headers(c)
    c.post("/api/admin/users", json={"username": "gt1", "password": "matkhau123", "role": "proctor"}, headers=H)
    c.post("/api/admin/users", json={"username": "cb2", "password": "matkhau123"}, headers=H)  # không cần chọn vai trò
    r = c.post("/api/auth/login", json={"username": "gt1", "password": "matkhau123"})
    PH = {"Authorization": "Bearer " + r.json()["token"]}
    assert c.get("/api/admin/questions", headers=PH).status_code == 200
    assert c.post("/api/admin/exams", json={"code": "GT1", "title": "Giám thị tạo"}, headers=PH).status_code == 200
    assert c.get("/api/admin/audit", headers=PH).status_code == 200
    assert c.post("/api/auth/login", json={"username": "cb2", "password": "matkhau123"}).status_code == 200
    assert c.get("/api/proctor/exams", headers=PH).status_code == 200
    assert c.get("/api/proctor/exams").status_code == 401
    assert c.get("/api/admin/questions").status_code == 401


def test_optional_facereg_skip(client, monkeypatch):
    c = client
    H = admin_headers(c)
    exam_id, roster = setup_exam(c, H, require_facereg=False)
    CH, _ = candidate_login(c, "SV2", roster["SV2"])
    assert c.post("/api/exam/facereg/skip", headers=CH).json()["status"] == "verified"
    assert c.post("/api/exam/start", json=CONSENT, headers=CH).status_code == 200


def _start_candidate(c, H, code="SV1"):
    exam_id, roster = setup_exam(c, H, require_facereg=False)
    CH, tok = candidate_login(c, code, roster[code])
    c.post("/api/exam/facereg/skip", headers=CH)
    c.post("/api/exam/start", json=CONSENT, headers=CH)
    return exam_id, CH, tok


def _recv_until(ws, pred, limit=10):
    for _ in range(limit):
        m = ws.receive_json()
        if pred(m):
            return m
    raise AssertionError("không nhận được tin mong đợi")


def test_realtime_warnings(client):
    c = client
    H = admin_headers(c)
    exam_id, CH, tok = _start_candidate(c, H)
    st = c.get("/api/exam/state", headers=CH).json()
    assert st["warnings"] == {"enabled": True, "cooldown": 30}
    pipe = c.app.state.pipeline
    attempt_id = c.get(f"/api/proctor/exams/{exam_id}/attempts", headers=H).json()[0]["id"]
    with c.websocket_connect(f"/ws/exam?token={tok}") as ws:
        ws.send_json({"type": "windows", "windows": [window(0)]})
        _recv_until(ws, lambda m: m["type"] == "ack")
        assert pipe.candidates.connected(attempt_id)

        # YOLO thấy điện thoại -> cảnh báo PHONE (giả lập kết quả YOLO + cho phép phương thức vật thể)
        state = wait_for(lambda: pipe.states.get(attempt_id))
        pipe.detector = object()  # chỉ để _server_features coi phương thức vật thể là có
        import time as _t
        state.objects["obj_phone"] = (0.9, _t.time())
        state.last_frame_at = _t.time()
        ws.send_json({"type": "windows", "windows": [window(1)]})
        ws.send_json({"type": "windows", "windows": [window(2)]})  # điện thoại vẫn còn: trong thời gian chờ
        wait_for(lambda: state.last_t_index == 2)  # pipeline đã xử lý xong cả hai cửa sổ
        ws.send_json({"type": "ping"})
        got = []
        while True:
            m = ws.receive_json()
            got.append(m)
            if m["type"] == "pong":
                break
        warned = [m["code"] for m in got if m["type"] == "warning"]
        # PHONE (trọng số 0,6) đẩy rủi ro lên 60 = ngưỡng -> mở cờ -> FLAGGED; PHONE chỉ gửi 1 lần (thời gian chờ)
        assert "FLAGGED" in warned and warned.count("PHONE") == 1, warned
        pipe.detector = None

        # giám thị gửi cảnh báo -> tới màn hình thí sinh, được ghi vào dòng thời gian + nhật ký
        r = c.post(f"/api/proctor/attempts/{attempt_id}/warn", json={"message": "Vui lòng cất điện thoại"}, headers=H).json()
        assert r["delivered"] is True
        m = _recv_until(ws, lambda m: m["type"] == "warning")
        assert m == {"type": "warning", "code": "PROCTOR", "text": "Vui lòng cất điện thoại"}
    assert not pipe.candidates.connected(attempt_id)
    r = c.post(f"/api/proctor/attempts/{attempt_id}/warn", json={"message": "Còn đó không?"}, headers=H).json()
    assert r["delivered"] is False  # thí sinh không còn kết nối: vẫn ghi lại
    d = c.get(f"/api/proctor/attempts/{attempt_id}", headers=H).json()
    pw = [e for e in d["events"] if e["kind"] == "proctor_warning"]
    assert [e["detail"]["delivered"] for e in pw] == [True, False]
    assert any(a["action"] == "warn_candidate" for a in c.get("/api/admin/audit", headers=H).json())
    assert c.post(f"/api/proctor/attempts/{attempt_id}/warn", json={"message": "x"}, headers=H).status_code == 422


def test_warnings_can_be_disabled(client):
    c = client
    c.app.state.settings.candidate_warnings = False
    H = admin_headers(c)
    exam_id, CH, tok = _start_candidate(c, H)
    assert c.get("/api/exam/state", headers=CH).json()["warnings"]["enabled"] is False
    with c.websocket_connect(f"/ws/exam?token={tok}") as ws:
        ws.send_json({"type": "windows", "windows": [window(0, hidden_sec=2, tab_switches=1, chars_after_return=40, paste_attempts=1)]})
        _recv_until(ws, lambda m: m["type"] == "ack")
        ws.send_json({"type": "ping"})
        m = ws.receive_json()
        assert m["type"] == "pong"  # không có tin "warning" nào chen vào


def test_ai_features_per_exam(client):
    """Quản trị bật/tắt tính năng AI theo kỳ thi: lưu, trả về máy thí sinh, server áp dụng ngay cho phiên đang chạy."""
    c = client
    H = admin_headers(c)
    cat = c.get("/api/admin/ai-features", headers=H).json()
    keys = {f["key"] for f in cat}
    assert {"face", "audio", "browser", "keystroke", "objects", "reverify", "fusion", "warnings"} <= keys
    assert all(f["label"] and f["description"] for f in cat)

    exam_id, CH, tok = _start_candidate(c, H)
    ex = next(e for e in c.get("/api/admin/exams", headers=H).json() if e["id"] == exam_id)
    assert all(ex["ai_features"][k] for k in keys)  # kỳ thi không đặt gì -> mặc định bật hết

    # kỳ thi tạo kèm cấu hình; khóa lạ bị bỏ
    r = c.post("/api/admin/exams", json={"code": "T2", "title": "Thi 2", "ai_features": {"audio": False, "hack": True}},
               headers=H).json()
    assert r["ai_features"]["audio"] is False and r["ai_features"]["face"] is True and "hack" not in r["ai_features"]

    # chỉ toàn khóa lạ -> 422
    assert c.put(f"/api/admin/exams/{exam_id}/ai-features", json={"bogus": True}, headers=H).status_code == 422

    pipe = c.app.state.pipeline
    attempt_id = c.get(f"/api/proctor/exams/{exam_id}/attempts", headers=H).json()[0]["id"]
    with c.websocket_connect(f"/ws/exam?token={tok}") as ws:
        ws.send_json({"type": "windows", "windows": [window(0)]})
        _recv_until(ws, lambda m: m["type"] == "ack")
        state = wait_for(lambda: pipe.states.get(attempt_id))

        r = c.put(f"/api/admin/exams/{exam_id}/ai-features",
                  json={"browser": False, "objects": False, "warnings": False, "reverify": False}, headers=H).json()
        assert r["ai_features"]["browser"] is False and r["ai_features"]["face"] is True
        assert state.features["browser"] is False  # phiên đang chạy nhận ngay

        # tắt giám sát trình duyệt: hành vi trình duyệt không còn đẩy rủi ro, không cảnh báo
        ws.send_json({"type": "windows", "windows": [window(1, hidden_sec=2, tab_switches=3, chars_after_return=40,
                                                            paste_attempts=2)]})
        wait_for(lambda: state.last_t_index == 1)
        assert state.risk == 0

        # tắt phát hiện vật thể: server từ chối khung
        ws.send_json({"type": "frame", "id": 7, "hi": True, "t": 3, "jpeg": base64.b64encode(jpeg_bytes()).decode()})
        assert _recv_until(ws, lambda m: m["type"] == "frame_ack") == {"type": "frame_ack", "id": 7, "ok": False}

    st = c.get("/api/exam/state", headers=CH).json()
    assert st["ai_features"]["objects"] is False and st["warnings"]["enabled"] is False
    rv = c.post("/api/exam/reverify", files={"image": ("f.jpg", jpeg_bytes())}, headers=CH).json()
    assert rv["status"] == "SKIPPED"
    assert any(a["action"] == "exam_ai_features" for a in c.get("/api/admin/audit", headers=H).json())


# ------------------------------------------------------------------ trang thử camera
def _fake_yolo(path):
    """ONNX tối giản, đầu ra cố định: một điện thoại 0,30 ở giữa ảnh 320."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    out = np.zeros((1, 6, 1), np.float32)
    out[0, :, 0] = [160, 160, 40, 80, 0.0, 0.30]
    g = helper.make_graph([helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(out))], "g",
                          [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
                          [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 1])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    helper.set_model_props(m, {"names": "{0: 'person', 1: 'cell phone'}", "imgsz": "[320, 320]"})
    onnx.save(m, str(path))


def test_devtest_camera(client):
    import cv2
    import numpy as np

    from app.config import DEFAULT_YOLO_CLASSES
    from app.services.vision import YoloDetector
    p = client.app.state.pipeline
    jpg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    assert client.post("/api/dev/detect", content=jpg).status_code == 503  # chưa có mô hình
    path = client.app.state.settings.data_dir / "fake.onnx"
    _fake_yolo(path)
    p.detector = YoloDetector(path, DEFAULT_YOLO_CLASSES)
    r = client.post("/api/dev/detect?conf=0.25", content=jpg).json()
    assert r["groups"]["obj_phone"] == 0.3 and [b["group"] for b in r["boxes"]] == ["obj_phone"]
    # conf chỉ đổi hộp được vẽ, không đổi xác suất
    r = client.post("/api/dev/detect?conf=0.5&imgsz=640", content=jpg).json()
    assert r["boxes"] == [] and r["groups"]["obj_phone"] == 0.3
    assert client.post("/api/dev/detect", content=b"khong phai anh").status_code == 400
    assert client.post("/api/dev/detect", content=b"x" * 1_000_001).status_code == 413
    s = client.post("/api/dev/score", json={"values": {"obj_phone": 0.6}, "masks": {"object": 1}}).json()
    assert s["score"] == 60 and s["reasons"][0]["code"] == "PHONE"
    client.app.state.settings.dev_quick_login = False  # thi thật: cả nhóm API biến mất
    assert client.get("/api/dev/info").status_code == 404
    assert client.post("/api/dev/detect", content=jpg).status_code == 404
def test_open_join(client):
    """Kỳ thi bật "cho phép bất kỳ ai tham gia": vào bằng mã kỳ thi + họ tên, tự cấp số báo danh và mã dự thi."""
    c = client
    H = admin_headers(c)
    exam_id, _ = setup_exam(c, H, require_facereg=False)  # T1, đang mở, open_join mặc định tắt
    join = lambda **kw: c.post("/api/auth/join", json={"exam_code": "t1", "full_name": "  Lê   Văn  Khách ", **kw})
    assert join().status_code == 403

    ex = next(e for e in c.get("/api/admin/exams", headers=H).json() if e["id"] == exam_id)
    body = {k: ex[k] for k in ("code", "title", "duration_minutes", "per_question_seconds", "shuffle_questions",
                               "shuffle_options", "use_variants", "allow_back", "require_facereg")}
    r = c.put(f"/api/admin/exams/{exam_id}", json={**body, "open_join": True}, headers=H).json()
    assert r["open_join"] is True and r["ai_features"]["face"] is True  # sửa cài đặt không làm mất cấu hình AI

    j = join().json()
    assert j["candidate"]["code"].startswith("KHACH-") and j["candidate"]["full_name"] == "Lê Văn Khách"
    CH = {"Authorization": "Bearer " + j["token"]}
    assert c.get("/api/exam/state", headers=CH).json()["attempt"]["status"] == "precheck"
    # đăng nhập lại bằng số báo danh + mã dự thi được cấp
    again = c.post("/api/auth/candidate-login", json={"exam_code": "T1", "candidate_code": j["candidate"]["code"],
                                                      "access_code": j["access_code"]})
    assert again.status_code == 200 and again.json()["attempt"]["id"] == j["attempt"]["id"]
    assert join(full_name="A").status_code == 422  # họ tên quá ngắn

    c.post(f"/api/admin/exams/{exam_id}/status", json={"status": "draft"}, headers=H)
    assert join().status_code == 403  # kỳ thi chưa mở
    assert any(a["action"] == "open_join" for a in c.get("/api/admin/audit", headers=H).json())


WEBM = b"\x1aE\xdf\xa3" + b"\x00" * 200  # đủ để server nhận như một đoạn WebM (server không giải mã video)


def _clip(c, CH, t0, why="head_away", clip_id="c1", seq=0, data=WEBM, mime="video/webm"):
    meta = {"clip_id": clip_id, "seq": seq, "t0": t0, "t1": t0 + 4, "why": why, "audio": True,
            "faces": [[t0 + 1, [[0.3, 0.2, 0.2, 0.3], [2, "x"]]], ["bad"]]}
    return c.post("/api/exam/clip", files={"file": ("s.webm", data, mime)}, data={"meta": json.dumps(meta)}, headers=CH)


def test_evidence_clips(client):
    """Clip video + âm thanh: tới trước cờ thì giữ tạm, cờ tạo ra thì gắn vào; tới khi cờ đang mở thì gắn thẳng."""
    c = client
    H = admin_headers(c)
    exam_id, CH, tok = _start_candidate(c, H)
    pipe = c.app.state.pipeline
    attempt_id = c.get(f"/api/proctor/exams/{exam_id}/attempts", headers=H).json()[0]["id"]

    assert _clip(c, CH, 0, data=b"x" * 3_000_001).status_code == 413
    assert _clip(c, CH, 0, mime="text/plain").status_code == 415
    assert _clip(c, CH, 0).json() == {"ok": True}           # chưa có cờ: giữ tạm, chưa phải bằng chứng
    state = pipe.states[attempt_id]
    assert len(state.clips_pending) == 1 and state.clips_pending[0].path.exists()

    with c.websocket_connect(f"/ws/exam?token={tok}") as ws:
        ws.send_json({"type": "windows", "windows": [window(i) for i in range(3)]})
        _recv_until(ws, lambda m: m["type"] == "ack")
        ws.send_json({"type": "windows", "windows": [window(3, hidden_sec=2, tab_switches=1, chars_after_return=45,
                                                            paste_attempts=1)]})
        # cờ mới -> server bảo máy thí sinh cắt clip (bộ đệm vòng còn 10 giây trước đó)
        assert _recv_until(ws, lambda m: m["type"] == "clip")["why"] == "FLAGGED"
    flag = wait_for(lambda: next((f for f in c.get(f"/api/proctor/attempts/{attempt_id}", headers=H).json()["flags"]
                                  if f["clips"]), None))
    assert len(flag["clips"]) == 1 and not state.clips_pending  # đoạn tạm đã chuyển vào bằng chứng của cờ

    assert _clip(c, CH, 8, seq=1).json() == {"ok": True}      # cờ đang mở: gắn thẳng
    clips = wait_for(lambda: (lambda l: l if len(l) == 2 else None)(c.get(f"/api/proctor/flags/{flag['id']}/clips", headers=H).json()))
    assert [m["t0"] for m in clips] == [0, 8] and clips[0]["why"] == "head_away" and clips[0]["audio"] is True
    assert clips[0]["faces"] == [[1.0, [[0.3, 0.2, 0.2, 0.3]]]]  # hộp hỏng / mục hỏng bị bỏ

    v = c.get(f"/api/proctor/flags/{flag['id']}/clips/{clips[0]['name']}", headers=H)
    assert v.status_code == 200 and v.headers["content-type"] == "video/webm" and v.content == WEBM
    assert c.get(f"/api/proctor/flags/{flag['id']}/clips/..%2Fx.webm", headers=H).status_code == 404
    assert any(a["action"] == "view_evidence_clip" for a in c.get("/api/admin/audit", headers=H).json())
    ev = c.get(f"/api/proctor/evidence/exams/{exam_id}", headers=H).json()["candidates"][0]
    assert ev["evidence_clips"] == 2

    # file ghi trước khi xếp theo kỳ thi nằm ở evidence/attempt_<id>/: vẫn phải xem được
    from app.services.clips import evidence_folder
    s = c.app.state.settings
    old = evidence_folder(s, None, attempt_id)
    old.mkdir(parents=True)
    (evidence_folder(s, exam_id, attempt_id) / clips[0]["name"]).rename(old / clips[0]["name"])
    assert c.get(f"/api/proctor/flags/{flag['id']}/clips/{clips[0]['name']}", headers=H).status_code == 200

    # kỳ thi tắt clip: server không nhận; thí sinh chưa đồng ý: bị chặn
    c.put(f"/api/admin/exams/{exam_id}/ai-features", json={"clips": False}, headers=H)
    assert _clip(c, CH, 20).json() == {"ok": False}
    c.put(f"/api/admin/exams/{exam_id}/ai-features", json={"clips": True}, headers=H)
    from app import db as dbmod
    from app.models import Attempt
    with dbmod.SessionLocal() as db:
        db.get(Attempt, attempt_id).consent_at = None
        db.commit()
    assert _clip(c, CH, 24).status_code == 403
