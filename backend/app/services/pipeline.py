r"""Pipeline phía server: đặc trưng 2 giây + khung camera 320 px -> điểm rủi ro -> cờ -> dashboard giám thị.

  gateway (WebSocket/REST) --publish--> bus --worker đặc trưng--> chấm rủi ro, ghi lô xuống CSDL, cờ, đẩy dashboard
                                         \--worker khung------> YOLO theo lô -> cập nhật xác suất vật thể (khung bị bỏ)
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sqlalchemy import insert, select, update

from .. import db as dbmod
from ..config import Settings
from ..models import Attempt, Exam, FeatureWindow, Flag, Registration, SessionEvent
from . import ai_features, clips
from .clips import evidence_folder
from .bus import CandidateHub, Hub, InMemoryBus
from .risk import FeatureSpec, FusionScorer, RuleScorer, load_scorer, update_risk
from .vision import load_detector

log = logging.getLogger("examguard.pipeline")

OBJECT_GROUPS = ["obj_phone", "obj_book", "obj_headphone", "obj_person_extra", "obj_screen"]
OBJECT_TTL = 15.0      # kết quả vật thể còn hiệu lực bao lâu (giây)
OBJECT_CONFIRM_S = 6.0  # xác nhận vật thể trên các khung nhận trong khoảng này (hoặc 3 khung cuối nếu gửi thưa)
# Luật chỉ server phát hiện được (trình duyệt không biết) -> đẩy cảnh báo tức thời cho thí sinh.
# Các hành vi trình duyệt tự phát hiện (rời tab, dán, mất mặt...) được cảnh báo ngay trên máy, không qua server.
SERVER_WARNINGS = ("PHONE", "PERSON_EXTRA", "HEADPHONE", "BOOK", "SCREEN")
# Bằng chứng: giữ khung trong RAM bao lâu, và mỗi lần ghi lấy tối đa bao nhiêu khung.
# Một đoạn ±10 giây ~22 khung và phần sau còn đang tới, nên cả hai phải rộng hơn bản chùm 3–5 khung trước đây.
EVIDENCE_KEEP_S = 45.0
EVIDENCE_PER_SAVE = 24
EVIDENCE_MAX_PER_FLAG = 60
CLIP_REQUEST_COOLDOWN = 20.0  # giây: server yêu cầu máy thí sinh cắt clip (YOLO thấy điện thoại...) tối đa 1 lần/20 s
WINDOW = 2.0


@dataclass
class AttemptState:
    attempt_id: int
    exam_id: int
    tier: str
    threshold: float
    risk: float = 0.0
    peak: float = 0.0
    h: np.ndarray | None = None
    id_status: str = ""
    id_score: float = 0.0
    id_new: bool = False
    objects: dict[str, tuple[float, float]] = field(default_factory=dict)  # nhóm -> (xác suất, thời điểm)
    recent_objects: deque = field(default_factory=lambda: deque(maxlen=64))  # (thời điểm nhận, {nhóm: xác suất})
    last_frame_at: float = 0.0
    open_flag: int | None = None
    flag_reasons: Counter = field(default_factory=Counter)
    flag_peak: float = 0.0
    flag_evidence: list[str] = field(default_factory=list)
    last_push: float = -1.0
    last_push_at: float = 0.0
    # (thời điểm nhận, t_rel, jpeg, mã đoạn, meta). Một đoạn ±10 giây khoảng 22 khung, giữ đủ chỗ cho hai đoạn.
    # meta = lý do chụp + hộp mặt + hộp YOLO, ghi cạnh ảnh (.json) khi có cờ
    burst: deque = field(default_factory=lambda: deque(maxlen=64))
    last_t_index: int = -1
    warned: dict[str, float] = field(default_factory=dict)  # mã cảnh báo -> lần gửi gần nhất
    features: dict[str, bool] = field(default_factory=lambda: dict(ai_features.DEFAULTS))  # bật/tắt theo kỳ thi
    clips_pending: deque = field(default_factory=deque)  # đoạn clip tới khi chưa có cờ (clips.PendingClip)
    last_flag: tuple[int, float] | None = None           # (id, t kết thúc) cờ vừa đóng: đoạn hậu sự kiện gắn vào đó
    clip_req_at: float = 0.0


class Pipeline:
    def __init__(self, settings: Settings, bus=None, hub: Hub | None = None):
        self.s = settings
        self.spec = FeatureSpec(settings.schema)
        self.scorer = load_scorer(settings.fusion_model, self.spec, settings.fusion_allow_unvalidated,
                                  settings.fusion_model_cut)
        self.detector = load_detector(settings.yolo_model, settings.yolo_classes)
        self.bus = bus or InMemoryBus(settings.frame_queue_max)
        self.hub = hub or Hub()
        self.candidates = CandidateHub()
        self.states: dict[int, AttemptState] = {}
        self.tasks: list[asyncio.Task] = []
        self.latencies: deque = deque(maxlen=5000)   # giây: nhận cửa sổ -> cập nhật dashboard
        self.frame_stats = Counter()

    # ------------------------------------------------------------------ vòng đời
    def start(self) -> None:
        clips.reset_tmp(self.s)
        self.tasks = [asyncio.create_task(self._feature_loop(), name="features"),
                      asyncio.create_task(self._frame_loop(), name="frames")]

    async def stop(self) -> None:
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.bus.close()

    # ------------------------------------------------------------------ đầu vào
    async def ingest_windows(self, attempt_id: int, windows: list[dict]) -> int:
        rx = time.time()
        n = 0
        for w in windows:
            if not isinstance(w, dict) or "t" not in w:
                continue
            await self.bus.publish_features({"a": attempt_id, "w": w, "rx": rx})
            n += 1
        return n

    async def ingest_frame(self, attempt_id: int, jpeg: bytes, t_rel: float, high: bool, reason: str = "",
                           faces: list[list[float]] | None = None, cid: str = "") -> bool:
        """`faces`: hộp khuôn mặt máy thí sinh đã dò (chuẩn hóa [x, y, w, h]) — chỉ để vẽ lên khung bằng chứng."""
        if len(jpeg) > 300_000:
            return False
        st = await self.state(attempt_id)
        if st is not None and not st.features.get("objects", True):
            return False  # kỳ thi tắt phát hiện vật thể: không nhận khung (kể cả máy thí sinh cũ vẫn gửi)
        return await self.bus.publish_frame({"a": attempt_id, "t": t_rel, "hi": high, "why": reason, "jpeg": jpeg,
                                             "faces": _clean_faces(faces), "cid": cid,
                                             "rx": time.time()}, high)

    def on_identity(self, attempt_id: int, status: str, score: float | None) -> None:
        st = self.states.get(attempt_id)
        if st:
            st.id_status, st.id_score, st.id_new = status, float(score or 0.0), True

    # ------------------------------------------------------------------ trạng thái phiên
    def _load_state(self, attempt_id: int) -> AttemptState | None:
        with dbmod.SessionLocal() as db:
            row = db.execute(select(Attempt, Registration.exam_id).join(Registration, Registration.id == Attempt.registration_id)
                             .where(Attempt.id == attempt_id)).first()
            if not row:
                return None
            att, exam_id = row
            feats = ai_features.resolve(db.scalar(select(Exam.ai_features_json).where(Exam.id == exam_id)))
            open_flag = db.scalar(select(Flag.id).where(Flag.attempt_id == attempt_id, Flag.status == "open",
                                                        Flag.end_t >= 0).order_by(Flag.id.desc()).limit(1))
        thr = self.s.tier_thresholds.get(att.device_tier, self.s.flag_threshold)
        st = AttemptState(attempt_id, exam_id, att.device_tier, thr, risk=att.risk, peak=att.risk_peak, features=feats)
        st.open_flag = open_flag if att.risk >= 0.7 * thr else None
        if isinstance(self.scorer, FusionScorer):
            st.h = self.scorer.init_state()
        return st

    async def state(self, attempt_id: int) -> AttemptState | None:
        st = self.states.get(attempt_id)
        if st is None:
            st = await asyncio.to_thread(self._load_state, attempt_id)
            if st:
                self.states[attempt_id] = st
        return st

    def set_exam_features(self, exam_id: int, feats: dict[str, bool]) -> None:
        """Quản trị đổi bật/tắt: áp dụng ngay cho các phiên đang giữ trong RAM của kỳ thi đó."""
        for st in self.states.values():
            if st.exam_id == exam_id:
                st.features = dict(feats)
                if not feats.get("objects", True):
                    st.objects.clear()
                    st.recent_objects.clear()
                    st.burst.clear()
                if not feats.get("clips", True):
                    clips.discard(list(st.clips_pending))
                    st.clips_pending.clear()

    def forget(self, attempt_id: int) -> None:
        """Bỏ trạng thái trong RAM — nhưng GHI NỐT bằng chứng trước đã.

        `st.burst` là phần đoạn ±10 giây chưa kịp xuống đĩa, thường là phần SAU của sự kiện cuối cùng. Nộp bài,
        hết giờ hay đổi hạng máy đều gọi hàm này; bỏ thẳng trạng thái là mất đúng những khung đáng xem nhất.
        Khung đã ghi xuống đĩa thì không liên quan — nộp bài không xoá file nào (xem `purge-evidence`).
        """
        st = self.states.pop(attempt_id, None)
        if st is None:
            return
        clips.discard(list(st.clips_pending))  # đoạn clip tạm chưa gắn được vào cờ nào thì bỏ
        if not st.burst or not st.open_flag or st.open_flag <= 0:
            return
        names = self._save_evidence(st, st.open_flag)
        if not names:
            return
        try:
            with dbmod.SessionLocal() as db:
                f = db.get(Flag, st.open_flag)
                if f:
                    keep = (json.loads(f.evidence_json or "[]") + names)[-EVIDENCE_MAX_PER_FLAG:]
                    f.evidence_json = json.dumps(keep)
                    db.commit()
                    log.info("Phiên %s kết thúc: ghi nốt %d khung bằng chứng cho cờ %s",
                             attempt_id, len(names), st.open_flag)
        except Exception as e:  # noqa: BLE001  — mất bằng chứng thì tiếc, nhưng không được làm hỏng việc nộp bài
            log.warning("Không ghi được bằng chứng còn lại của phiên %s: %s", attempt_id, e)

    # ------------------------------------------------------------------ clip bằng chứng (video + âm thanh)
    async def ingest_clip(self, attempt_id: int, data: bytes, meta: dict) -> bool:
        """Một đoạn WebM máy thí sinh cắt quanh sự kiện. Cờ đang mở / vừa đóng -> gắn thẳng; chưa có cờ -> giữ tạm."""
        st = await self.state(attempt_id)
        if st is None or not st.features.get("clips", True) or self.s.evidence_frames != "flagged":
            return False
        clip = await asyncio.to_thread(clips.save_pending, self.s, attempt_id, data, meta)
        target = None
        if st.open_flag and st.open_flag > 0:
            target = st.open_flag
        elif st.last_flag and clip.t0 <= st.last_flag[1] + clips.ATTACH_MARGIN:
            target = st.last_flag[0]
        if target:
            await asyncio.to_thread(self._attach_now, st.exam_id, attempt_id, target, [clip])
        else:
            st.clips_pending.append(clip)
        old = []
        while st.clips_pending and st.clips_pending[0].at < time.time() - clips.PENDING_TTL:
            old.append(st.clips_pending.popleft())
        clips.discard(old)
        return True

    def _take_pending(self, st: AttemptState, t_from: float, t_to: float) -> list:
        """Lấy các đoạn tạm nằm gần khoảng [t_from, t_to] (thời gian phiên); đoạn khác để lại chờ cờ sau hoặc hết hạn."""
        take, keep = [], []
        while st.clips_pending:
            c = st.clips_pending.popleft()
            near = c.t1 >= t_from - clips.ATTACH_MARGIN and c.t0 <= t_to + clips.ATTACH_MARGIN
            (take if near else keep).append(c)
        st.clips_pending.extend(keep)
        return take

    def _attach_in_tx(self, f: Flag, st: AttemptState, take: list) -> None:
        if take:
            names = clips.store_for_flag(self.s, st.exam_id, st.attempt_id, f.id, take)
            f.clips_json = json.dumps((json.loads(f.clips_json or "[]") + names)[-clips.PER_FLAG:])

    def _attach_now(self, exam_id: int, attempt_id: int, flag_id: int, take: list) -> None:
        with dbmod.SessionLocal() as db:
            f = db.get(Flag, flag_id)
            if f is None:
                clips.discard(take)
                return
            names = clips.store_for_flag(self.s, exam_id, attempt_id, flag_id, take)
            f.clips_json = json.dumps((json.loads(f.clips_json or "[]") + names)[-clips.PER_FLAG:])
            db.commit()

    def _clip_requests(self, st: AttemptState, reasons: list[dict], flag_ops: list[dict], now: float) -> list[tuple[int, dict]]:
        """Sự kiện chỉ server biết (YOLO thấy điện thoại, người thứ hai...) hoặc cờ mới: bảo máy thí sinh gửi clip + chùm khung.
        Bộ đệm vòng ở máy vẫn còn ~10 giây trước đó nên vẫn có đoạn trước sự kiện. Không phụ thuộc việc có hiện cảnh
        báo cho thí sinh hay không."""
        if not (st.features.get("clips", True) or st.features.get("objects", True)):
            return []
        why = next((r["code"] for r in reasons if r["code"] in SERVER_WARNINGS), None)
        if why is None and any(op["op"] == "create" for op in flag_ops):
            why = "FLAGGED"
        if why is None or now - st.clip_req_at < CLIP_REQUEST_COOLDOWN:
            return []
        st.clip_req_at = now
        return [(st.attempt_id, {"type": "clip", "why": why})]

    # ------------------------------------------------------------------ đặc trưng
    def _server_features(self, st: AttemptState, now: float) -> tuple[dict, dict]:
        v: dict[str, float] = {}
        m: dict[str, int] = {}
        m["identity"] = 1 if st.id_status else 0
        v["id_score"] = st.id_score
        v["id_checked"] = 1.0 if st.id_new else 0.0
        v["id_mismatch"] = 1.0 if st.id_status == "MISMATCH" else 0.0
        st.id_new = False
        fresh = self.detector is not None and now - st.last_frame_at <= 30
        m["object"] = 1 if fresh else 0
        for g in OBJECT_GROUPS:
            conf, t = st.objects.get(g, (0.0, 0.0))
            v[g] = conf if now - t <= OBJECT_TTL else 0.0
        v["obj_age"] = min(now - st.last_frame_at, 30.0) if st.last_frame_at else 30.0
        return v, m

    async def _feature_loop(self) -> None:
        while True:
            try:
                msgs = await self.bus.consume_features(500, 0.5)
                if msgs:
                    await self._process_features(msgs)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("Lỗi worker đặc trưng")
                await asyncio.sleep(0.5)

    async def _process_features(self, msgs: list[dict]) -> None:
        now = time.time()
        rows, events, flag_ops, touched, warnings = [], [], [], {}, []
        msgs.sort(key=lambda x: (x["a"], x["w"]["t"]))
        for msg in msgs:
            st = await self.state(int(msg["a"]))
            if st is None:
                continue
            w = msg["w"]
            t_index = int(w["t"])
            values = {k: float(v) for k, v in (w.get("v") or {}).items() if k in self.spec.index and _finite(v)}
            masks = {k: int(bool(v)) for k, v in (w.get("m") or {}).items()}
            sv, sm = self._server_features(st, now)
            values.update(sv)
            masks.update(sm)
            masks.setdefault("answer", 1)
            for feat, modality in ai_features.FEATURE_MODALITY.items():
                if not st.features.get(feat, True):  # tính năng bị tắt: luật của modality đó không được dùng
                    masks[modality] = 0
            if isinstance(self.scorer, FusionScorer) and not st.features.get("fusion", True):
                prob, reasons = self.scorer.rules.score(values, masks)
            elif isinstance(self.scorer, FusionScorer):
                prob, reasons, st.h = self.scorer.score(values, masks, st.h)
            else:
                prob, reasons = self.scorer.score(values, masks)
            replay = t_index <= st.last_t_index  # cửa sổ gửi bù sau khi mất mạng: lưu nhưng không làm đổi rủi ro hiện tại
            if not replay:
                st.risk = update_risk(st.risk, prob)
                st.peak = max(st.peak, st.risk)
                st.last_t_index = t_index
            rows.append({"attempt_id": st.attempt_id, "t_index": t_index,
                         "values_json": json.dumps([round(values.get(n, 0.0), 4) for n in self.spec.names]),
                         "masks_json": json.dumps([masks.get(mo, 0) for mo in self.spec.modalities]),
                         "risk": st.risk, "window_score": round(prob, 4),
                         "reasons_json": json.dumps([r["code"] for r in reasons]), "created_at": now})
            for e in (w.get("ev") or [])[:50]:
                events.append({"attempt_id": st.attempt_id, "t": float(e.get("t", t_index * WINDOW)),
                               "kind": str(e.get("k", "event"))[:32], "detail_json": json.dumps(e.get("d", {}))[:2000]})
            if not replay:
                ops = self._flag_logic(st, t_index * WINDOW, reasons, now)
                flag_ops.extend(ops)
                warnings.extend(self._server_warnings(st, reasons, ops, now))
                warnings.extend(self._clip_requests(st, reasons, ops, now))
            touched[st.attempt_id] = (st, msg.get("rx", now))
        await asyncio.to_thread(self._flush, rows, events, flag_ops, [st for st, _ in touched.values()], now)
        for attempt_id, msg in warnings:
            await self.candidates.send(attempt_id, msg)
        for st, rx in touched.values():
            changed = abs(st.risk - st.last_push) >= 2 or now - st.last_push_at > 10
            if changed or any(op["st"] is st for op in flag_ops):
                st.last_push, st.last_push_at = st.risk, now
                await self.hub.publish(st.exam_id, {"type": "attempt", "id": st.attempt_id, "risk": st.risk,
                                                    "peak": st.peak, "flagged": st.open_flag is not None,
                                                    "last_seen": now})
                self.latencies.append(time.time() - rx)

    def _server_warnings(self, st: AttemptState, reasons: list[dict], flag_ops: list[dict], now: float) -> list[tuple[int, dict]]:
        if not self.s.candidate_warnings or not st.features.get("warnings", True):
            return []
        codes = [r["code"] for r in reasons if r["code"] in SERVER_WARNINGS]
        if self.s.warn_on_flag and any(op["op"] == "create" for op in flag_ops):
            codes.append("FLAGGED")
        out = []
        for code in codes:
            if now - st.warned.get(code, 0) >= self.s.warning_cooldown_seconds:
                st.warned[code] = now
                out.append((st.attempt_id, {"type": "warning", "code": code}))
        return out

    def _flag_logic(self, st: AttemptState, t_rel: float, reasons: list[dict], now: float) -> list[dict]:
        ops = []
        if st.risk >= st.threshold:
            for r in reasons:
                st.flag_reasons[r["label"]] += 1
            st.flag_peak = max(st.flag_peak, st.risk)
            if st.open_flag is None:
                st.open_flag = -1  # sẽ có id sau khi ghi
                ops.append({"op": "create", "st": st, "t": t_rel})
            else:
                ops.append({"op": "update", "st": st, "t": t_rel})
        elif st.open_flag is not None and st.risk < 0.7 * st.threshold:
            ops.append({"op": "close", "st": st, "t": t_rel})
        return ops

    def _save_evidence(self, st: AttemptState, flag_id: int) -> list[str]:
        """Ghi các khung đang đệm thành bằng chứng của cờ, giữ nguyên thứ tự thời gian trong từng đoạn.

        Khác bản cũ ở hai điểm, đều vì đoạn ±10 giây:
        - **Không xoá sạch đệm**: phần sau của đoạn còn đang trên đường tới, lần `_save_evidence` tiếp theo
          (cờ vẫn mở → `update`) mới nhận được. Chỉ bỏ khung quá cũ.
        - **Không cắt theo 20 giây**: phần trước của đoạn có `t_rel` sớm hơn lúc phát hiện tới 10 giây, cắt
          như cũ là vứt đúng phần đáng xem nhất.
        """
        if self.s.evidence_frames != "flagged" or not st.burst:
            return []
        folder = evidence_folder(self.s, st.exam_id, st.attempt_id)
        folder.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - EVIDENCE_KEEP_S
        st.burst = deque((e for e in st.burst if e[0] >= cutoff), maxlen=st.burst.maxlen)
        names = []
        for at, t_rel, jpeg, cid, meta in sorted(st.burst, key=lambda e: (e[3], e[1])):
            # tên sắp xếp được: đoạn trước, rồi thời điểm trong đoạn (đệm 0 để so sánh chuỗi ra đúng thứ tự)
            name = f"flag{flag_id}_c{cid or 'x'}_{max(t_rel, 0):09.2f}.jpg"
            if name in st.flag_evidence or name in names:
                continue
            (folder / name).write_bytes(jpeg)
            try:  # thông tin vẽ kèm là phụ: hỏng thì vẫn giữ ảnh, không được làm hỏng cả lô ghi CSDL
                (folder / (name[:-4] + ".json")).write_text(json.dumps({"t": round(t_rel, 2), **meta}), encoding="utf-8")
            except (TypeError, ValueError, OSError):
                log.exception("Không ghi được thông tin hộp cho %s", name)
            names.append(name)
        return names[-EVIDENCE_PER_SAVE:]

    def _flush(self, rows, events, flag_ops, states, now) -> None:
        with dbmod.SessionLocal() as db:
            if rows:
                db.execute(_insert_ignore(db, FeatureWindow), rows)
            if events:
                db.execute(insert(SessionEvent), events)
            for op in flag_ops:
                st = op["st"]
                if op["op"] == "create":
                    f = Flag(attempt_id=st.attempt_id, start_t=max(op["t"] - 6, 0), end_t=op["t"], score=st.risk,
                             reasons_json=json.dumps(st.flag_reasons.most_common(8), ensure_ascii=False))
                    db.add(f)
                    db.flush()
                    st.open_flag = f.id
                    st.flag_evidence = self._save_evidence(st, f.id)
                    f.evidence_json = json.dumps(st.flag_evidence)
                    self._attach_in_tx(f, st, self._take_pending(st, f.start_t, f.end_t))
                elif st.open_flag and st.open_flag > 0:
                    f = db.get(Flag, st.open_flag)
                    if f:
                        f.end_t = op["t"]
                        f.score = max(f.score, st.flag_peak)
                        f.reasons_json = json.dumps(st.flag_reasons.most_common(8), ensure_ascii=False)
                        new = self._save_evidence(st, f.id)
                        if new:
                            st.flag_evidence = (st.flag_evidence + new)[-EVIDENCE_MAX_PER_FLAG:]
                            f.evidence_json = json.dumps(st.flag_evidence)
                        self._attach_in_tx(f, st, self._take_pending(st, f.start_t, op["t"]))
                        if op["op"] == "close":
                            st.last_flag = (f.id, op["t"])
                    if op["op"] == "close":
                        st.open_flag = None
                        st.flag_reasons = Counter()
                        st.flag_peak = 0.0
                        st.flag_evidence = []
            for st in states:
                db.execute(update(Attempt).where(Attempt.id == st.attempt_id).values(
                    risk=st.risk, risk_peak=st.peak, last_seen_at=now,
                    **({"flagged": True} if st.open_flag is not None else {})))
            db.commit()

    # ------------------------------------------------------------------ khung hình
    async def _frame_loop(self) -> None:
        while True:
            try:
                frames = await self.bus.consume_frames(self.s.yolo_batch, 0.5)
                if frames:
                    await self._process_frames(frames)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("Lỗi worker khung hình")
                await asyncio.sleep(0.5)

    async def _process_frames(self, frames: list[dict]) -> None:
        now = time.time()
        if self.detector is None:
            results: list[tuple[dict | None, list[dict]]] = [(None, [])] * len(frames)
        else:
            results = await asyncio.to_thread(self.detector.detect, [f["jpeg"] for f in frames])
        for f, (res, boxes) in zip(frames, results):
            st = await self.state(int(f["a"]))
            if st is None:
                continue
            self.frame_stats["hi" if f.get("hi") else "lo"] += 1
            st.last_frame_at = now
            if res:
                st.recent_objects.append((now, res))
                for g, conf in confirm_objects(st.recent_objects, now).items():
                    st.objects[g] = (conf, now)
            if f.get("hi") and self.s.evidence_frames == "flagged":
                # chỉ giữ tạm trong RAM, ghi xuống đĩa khi có cờ
                meta = {"why": f.get("why", ""), "faces": f.get("faces") or [], "detections": boxes}
                st.burst.append((now, float(f.get("t", 0)), f["jpeg"], str(f.get("cid") or "")[:24], meta))
            # khung không được lưu xuống đĩa ở bước này

    # ------------------------------------------------------------------ thống kê
    def stats(self) -> dict:
        lat = sorted(self.latencies)

        def pct(p):
            return round(lat[min(int(p * len(lat)), len(lat) - 1)], 3) if lat else None

        return {"bus": self.bus.stats(), "scorer": self.scorer.name, "yolo": self.detector is not None,
                "active_attempts": len(self.states), "frames_processed": dict(self.frame_stats),
                "latency_p50": pct(0.5), "latency_p95": pct(0.95), "latency_p99": pct(0.99)}


def confirm_objects(recent, now: float) -> dict[str, float]:
    """Gộp kết quả YOLO của vài khung gần nhất. Khớp notebooks/eg_common.py::confirm_objects.

    Lấy điểm cao THỨ HAI của mỗi nhóm: vật phải có ở ít nhất 2 khung mới tính. Nhờ vậy một khung mờ không xóa mất
    phát hiện trước đó, và một khung nhận nhầm riêng lẻ không đủ gắn cờ (gửi khung càng dày càng nhiều cơ hội nhầm).
    Chưa đủ 3 khung (vừa vào thi, máy chậm gửi thưa) thì không có gì để đối chiếu: lấy điểm cao nhất.
    """
    live = [(t, r) for t, r in recent if now - t <= OBJECT_TTL]
    fresh = [r for t, r in live if now - t <= OBJECT_CONFIRM_S]
    use = fresh if len(fresh) >= 3 else [r for _, r in live[-3:]]
    out = {}
    for g in {g for r in use for g in r}:
        confs = sorted((r.get(g, 0.0) for r in use), reverse=True)
        out[g] = confs[1] if len(confs) >= 3 else confs[0]
    return out


def _finite(v) -> bool:
    try:
        return np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _insert_ignore(db, model):
    if db.bind.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        return pg_insert(model).on_conflict_do_nothing()
    return insert(model).prefix_with("OR IGNORE")


def _clean_faces(faces) -> list[list[float]]:
    """Hộp mặt từ máy thí sinh là dữ liệu không tin cậy: tối đa 6 hộp, mỗi hộp 4 số trong [0, 1]."""
    out = []
    for f in (faces or [])[:6]:
        try:
            box = [min(1.0, max(0.0, float(v))) for v in f[:4]]
        except (TypeError, ValueError):
            continue
        if len(box) == 4 and all(math.isfinite(v) for v in box):
            out.append([round(v, 4) for v in box])
    return out


def evidence_meta(settings: Settings, attempt_id: int, name: str, exam_id: int | None = None) -> dict:
    """Thông tin vẽ kèm một khung bằng chứng (thời điểm, lý do chụp, hộp mặt, hộp YOLO); khung cũ không có thì rỗng."""
    p = evidence_path(settings, attempt_id, name, exam_id).with_suffix(".json")
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return {"name": name, "t": meta.get("t"), "why": meta.get("why", ""), "faces": meta.get("faces", []),
            "detections": meta.get("detections", [])}


def evidence_path(settings: Settings, attempt_id: int, name: str, exam_id: int | None = None) -> Path:
    """Đường dẫn một khung bằng chứng (.jpg)."""
    return clips.evidence_file(settings, exam_id, attempt_id, name, ".jpg")
