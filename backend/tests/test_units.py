from __future__ import annotations

import asyncio
import json
import random
import time

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from app.config import load_settings
from app.services import collusion
from app.services.bus import InMemoryBus, RedisBus
from app.services.paper import _kendall, find_watermarks, render_text, safe_eval, sample_params
from app.services.risk import FeatureSpec, FusionScorer, RuleScorer, calibrate_model, load_scorer, update_risk


# ------------------------------------------------------------------ đề
def test_safe_eval_blocks_code():
    assert safe_eval("2**(h+1) - 1", {"h": 3}) == 15
    assert safe_eval("sqrt(16) + pi*0", {}) == 4
    for bad in ["__import__('os')", "a.__class__", "(lambda: 1)()", "9**99999", "[1,2]"]:
        with pytest.raises(Exception):
            safe_eval(bad, {"a": 1})


def test_params_render():
    rng = random.Random(1)
    p = sample_params({"a": {"min": 10, "max": 50, "step": 5}, "b": {"values": [2, 4]}}, rng)
    assert p["a"] % 5 == 0 and 10 <= p["a"] <= 50 and p["b"] in (2, 4)
    assert render_text("{{a}} + {{ a * b }}", {"a": 3, "b": 1.5}) == "3 + 4.5"
    assert _kendall([1, 2, 3, 4]) == 1.0 and _kendall([4, 3, 2, 1]) == 0.0
    assert find_watermarks("ảnh có mã ABCD2345 ở góc, và 12345678") == ["ABCD2345"]


# ------------------------------------------------------------------ thông đồng (mô phỏng có nhãn đúng)
def simulate(n=60, q=40, k=4, copy_rate=0.6, seed=0):
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)
    diff = rng.normal(0, 1, q)
    resp = []
    for i in range(n):
        ans, cor, times = {}, {}, {}
        for j in range(q):
            p = 1 / (1 + np.exp(-(ability[i] - diff[j])))
            ok = rng.random() < p
            wrong = rng.choice(["B", "C", "D"], p=[0.6, 0.3, 0.1])  # phân bố đáp án sai không đều
            ans[j], cor[j], times[j] = ("A" if ok else wrong), ok, j * 60 + rng.normal(0, 25)
        resp.append(collusion.Response(i, ans, cor, times))
    # cặp thông đồng: b chép a với tỉ lệ copy_rate, trễ ~10 giây
    pairs = [(2 * t, 2 * t + 1) for t in range(k)]
    for a, b in pairs:
        ra, rb = resp[a], resp[b]
        for j in range(q):
            if rng.random() < copy_rate:
                rb.answers[j], rb.correct[j] = ra.answers[j], ra.correct[j]
                rb.times[j] = ra.times[j] + 10 + rng.normal(0, 3)
    return resp, pairs


@pytest.mark.parametrize("rate,min_recall", [(0.5, 0.5), (0.9, 1.0)])
def test_collusion_finds_planted_pairs(rate, min_recall):
    recalls, fps = [], []
    for seed in range(3):
        resp, planted = simulate(copy_rate=rate, seed=seed)
        res = collusion.analyze(resp)  # ngưỡng Bonferroni theo số cặp
        thr = res["stats"]["z_threshold"]
        found = {(p["a"], p["b"]) for p in res["pairs"] if p["z"] >= thr}
        recalls.append(len(found & set(planted)) / len(planted))
        fps.append(len(found - set(planted)))
    assert np.mean(recalls) >= min_recall, recalls
    assert sum(fps) == 0, fps
    if rate == 0.9:
        top = next(p for p in res["pairs"] if (p["a"], p["b"]) in planted)
        assert top["within_30s"] > 0.4 and top["identical_wrong"] >= 5
        assert any(set(g["members"]) <= {a for p in planted for a in p} for g in res["groups"])


def test_collusion_prefilter_large_class():
    resp, planted = simulate(n=300, copy_rate=0.9, seed=1, k=5)
    res = collusion.analyze(resp, full_pairs_max=1000)
    assert res["stats"]["mode"] == "rare_wrong_prefilter"
    assert res["stats"]["candidate_pairs"] < res["stats"]["all_pairs"]
    found = {(p["a"], p["b"]) for p in res["pairs"] if p["z"] >= res["stats"]["z_threshold"]}
    assert found == set(planted)


# ------------------------------------------------------------------ hàng đợi
def test_inmemory_drops_only_low_priority():
    async def run():
        bus = InMemoryBus(frame_queue_max=10)
        for i in range(50):
            await bus.publish_frame({"i": i, "jpeg": b"x"}, high=False)
        for i in range(30):
            await bus.publish_frame({"i": 1000 + i, "jpeg": b"x"}, high=True)
        got = []
        while True:
            b = await bus.consume_frames(16, 0.05)
            if not b:
                break
            got += b
        return bus, got
    bus, got = asyncio.run(run())
    hi = [g for g in got if g["i"] >= 1000]
    assert len(hi) == 30 and got[0]["i"] == 1000      # chùm sự kiện luôn giữ và ưu tiên
    assert len(got) - len(hi) == 10 and bus.dropped == 40


def test_redis_bus_roundtrip():
    fakeredis = pytest.importorskip("fakeredis")

    async def run():
        bus = RedisBus("redis://fake", 100, client=fakeredis.FakeAsyncRedis())
        await bus.publish_features({"a": 1, "w": {"t": 0}})
        await bus.publish_frame({"a": 1, "t": 2.0, "hi": True, "jpeg": b"\xff\xd8abc"}, high=True)
        await bus.publish_frame({"a": 1, "t": 3.0, "hi": False, "jpeg": b"\xff\xd8def"}, high=False)
        f = await bus.consume_features(10, 0.1)
        fr = await bus.consume_frames(10, 0.1)
        again = await bus.consume_features(10, 0.05)
        return f, fr, again
    f, fr, again = asyncio.run(run())
    assert f == [{"a": 1, "w": {"t": 0}}] and again == []
    assert [x["jpeg"] for x in fr] == [b"\xff\xd8abc", b"\xff\xd8def"]


# ------------------------------------------------------------------ chấm rủi ro
def spec():
    return FeatureSpec(load_settings().schema)


def test_rules_respect_missing_modalities():
    sp = spec()
    v = {n: 0.0 for n in sp.names}
    v.update(obj_phone=0.9, hidden_sec=2)
    s1, r1 = RuleScorer().score(v, {"object": 1, "browser": 1})
    s2, r2 = RuleScorer().score(v, {"object": 0, "browser": 1})
    assert s1 > s2 and {x["code"] for x in r1} == {"PHONE", "TAB_AWAY"} and [x["code"] for x in r2] == ["TAB_AWAY"]
    assert update_risk(80, 0.0) == 72 and update_risk(10, 0.6) == 60
    x = sp.model_input(v, {"object": 1})
    assert x.shape == (sp.dim,) and x[sp.index["hidden_sec"]] == 0  # browser không có mask -> bị che
    assert x[sp.index["obj_phone"]] == pytest.approx(0.9)


def make_fusion_onnx(path, dim, hidden=8, mods=8, meta=None):
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.3, (dim, 1)).astype(np.float32)
    wh = rng.normal(0, 0.3, (dim, hidden)).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["logit"]), helper.make_node("Sigmoid", ["logit"], ["prob"]),
        helper.make_node("MatMul", ["x", "wh"], ["xh"]), helper.make_node("Add", ["xh", "h"], ["hs"]),
        helper.make_node("Tanh", ["hs"], ["h_out"]),
        helper.make_node("Slice", ["x", "st", "en", "ax"], ["mx"]), helper.make_node("Softmax", ["mx"], ["gates"], axis=1),
    ]
    inits = [helper.make_tensor(n, TensorProto.FLOAT, a.shape, a.flatten()) for n, a in (("w", w), ("wh", wh))]
    inits += [helper.make_tensor(n, TensorProto.INT64, [1], [v]) for n, v in (("st", dim - mods), ("en", dim), ("ax", 1))]
    g = helper.make_graph(nodes, "fusion", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, dim]),
                                            helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, hidden])],
                          [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in ("prob", "h_out", "gates")], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9  # onnxruntime cũ chỉ đọc tới IR 11
    helper.set_model_props(m, {"deploy_ok": "1", "model_cut": "0.001"} if meta is None else meta)
    onnx.save(m, path)


def test_fusion_scorer_streaming(tmp_path):
    sp = spec()
    p = tmp_path / "fusion.onnx"
    make_fusion_onnx(str(p), sp.dim)
    fs = FusionScorer(p, sp)
    h = fs.init_state()
    v = {n: 0.0 for n in sp.names}
    prob, reasons, h2 = fs.score(v, {"face": 1}, h)
    assert 0 <= prob <= 1 and h2.shape == h.shape and reasons[-1]["code"] == "MODEL"
    bad = tmp_path / "bad.onnx"
    make_fusion_onnx(str(bad), sp.dim + 3)
    with pytest.raises(ValueError):
        FusionScorer(bad, sp)


def test_fusion_never_below_rules(tmp_path):
    sp = spec()
    p = tmp_path / "fusion.onnx"
    make_fusion_onnx(str(p), sp.dim, meta={"deploy_ok": "1", "model_cut": "0.999999"})  # mô hình gần như không bao giờ kêu
    fs, rules = FusionScorer(p, sp), RuleScorer()
    rng = np.random.default_rng(0)
    for _ in range(300):
        v = dict(zip(sp.names, (rng.random(len(sp.names)) * sp.scales).tolist()))
        masks = {m: int(rng.random() < 0.7) for m in sp.modalities}
        score, reasons, _ = fs.score(v, masks, fs.init_state())
        assert score >= rules.score(v, masks)[0]
        assert "MODEL" not in [r["code"] for r in reasons]
    v = {n: 0.0 for n in sp.names}
    v["obj_phone"] = 0.9
    assert update_risk(0, fs.score(v, {"object": 1}, fs.init_state())[0]) >= 60


def test_fusion_calibration():
    cut = 0.9
    assert calibrate_model(0.9, cut) <= 0.3 + 1e-9 and calibrate_model(0.9001, cut) >= 0.6
    assert calibrate_model(1.0, cut) == pytest.approx(1.0) and calibrate_model(float("nan"), cut) == 0.0


@pytest.mark.parametrize("meta", [{}, {"deploy_ok": "0", "model_cut": "0.9"}, {"deploy_ok": "1"},
                                  {"deploy_ok": "1", "model_cut": "1.5"},
                                  {"deploy_ok": "1", "model_cut": "0.9", "features": "a,b"}])
def test_unvalidated_fusion_falls_back_to_rules(tmp_path, meta):
    sp = spec()
    p = tmp_path / "fusion.onnx"
    make_fusion_onnx(str(p), sp.dim, meta=meta)
    assert isinstance(load_scorer(p, sp), RuleScorer)


def make_yolo_onnx(path, names, n=6):
    nc = len(names)
    out = np.zeros((1, 4 + nc, n), np.float32)
    # hai người (2 hộp tách nhau) + một điện thoại
    out[0, :4, 0] = [100, 100, 80, 160]; out[0, 4 + 0, 0] = 0.9
    out[0, :4, 1] = [250, 100, 80, 160]; out[0, 4 + 0, 1] = 0.7
    out[0, :4, 2] = [102, 101, 80, 160]; out[0, 4 + 0, 2] = 0.85  # trùng hộp 0 -> bị NMS loại
    out[0, :4, 3] = [160, 200, 30, 50]; out[0, 4 + 1, 3] = 0.66
    nodes = [helper.make_node("ReduceMean", ["images"], ["m"], keepdims=0),
             helper.make_node("Mul", ["m", "zero"], ["z"]), helper.make_node("Add", ["const", "z"], ["output0"])]
    inits = [helper.make_tensor("const", TensorProto.FLOAT, out.shape, out.flatten()),
             helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])]
    g = helper.make_graph(nodes, "yolo", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
                          [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, n])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    helper.set_model_props(m, {"names": str(dict(enumerate(names))), "imgsz": "[320, 320]"})
    onnx.save(m, path)


def test_yolo_summary(tmp_path):
    import cv2

    from app.config import DEFAULT_YOLO_CLASSES
    from app.services.vision import YoloDetector

    p = tmp_path / "y.onnx"
    make_yolo_onnx(str(p), ["person", "cell phone", "book"])
    det = YoloDetector(p, DEFAULT_YOLO_CLASSES)
    jpg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    res = det.predict([jpg, b"not a jpeg", jpg])
    assert res[1] is None
    assert res[0]["obj_phone"] == pytest.approx(0.66) and res[0]["obj_person_extra"] == pytest.approx(0.7)
    assert res[0]["obj_book"] == 0.0 and "obj_headphone" not in res[0]

    # detect: cùng xác suất nhóm + hộp đã NMS, quy về ảnh gốc 320x240 (letterbox đệm 40 px trên/dưới)
    full = det.detect([jpg, b"not a jpeg"])
    assert full[1] == (None, [])
    summary, boxes = full[0]
    assert summary == res[0]
    assert json.loads(json.dumps(boxes)) == boxes  # được ghi ra file JSON cạnh ảnh bằng chứng
    assert [(b["group"], b["conf"]) for b in boxes] == [("obj_person_extra", 0.9), ("obj_person_extra", 0.7), ("obj_phone", 0.66)]
    phone = boxes[2]
    assert phone["label"] == "cell phone"
    assert phone["box"] == pytest.approx([145 / 320, 135 / 240, 175 / 320, 185 / 240], abs=1e-3)


def _pipeline_for_evidence(tmp_path):
    """Pipeline thật nhưng không chạy worker: chỉ dùng để gọi `_save_evidence`."""
    from app.services.bus import InMemoryBus
    from app.services.pipeline import Pipeline

    s = load_settings()
    s.evidence_frames = "flagged"
    s.data_dir = tmp_path
    s.evidence_dir.mkdir(parents=True, exist_ok=True)
    return Pipeline(s, InMemoryBus(100), None)


def test_evidence_clip_keeps_before_and_after(tmp_path, monkeypatch):
    """Đoạn ±10 giây: giữ cả phần TRƯỚC sự kiện, xếp theo thời gian, và phần sau tới muộn vẫn vào được."""
    from app.services.pipeline import AttemptState, Pipeline

    p = _pipeline_for_evidence(tmp_path)
    monkeypatch.setattr(p.s, "evidence_frames", "flagged", raising=False)
    st = AttemptState(attempt_id=7, exam_id=1, tier="mid", threshold=60.0)
    now = time.time()
    # sự kiện ở giây 100; phần trước 90..100, phần sau 100..110 — gửi lộn xộn như thực tế
    for t_rel in (100.4, 92.0, 100.0, 96.5, 90.0, 100.8):
        st.burst.append((now, t_rel, b"\xff\xd8jpeg" + str(t_rel).encode(), "w50-1", {}))
    names = p._save_evidence(st, flag_id=3)

    assert len(names) == 6, names
    # phần TRƯỚC sự kiện phải còn (bản cũ cắt theo 20 giây nhận-được nên vẫn có, nhưng thứ tự thì không)
    assert names == sorted(names), "tên file phải sắp xếp ra đúng thứ tự thời gian"
    assert "00090.00" in names[0] and "00100.80" in names[-1]
    from app.services.pipeline import evidence_folder

    folder = evidence_folder(p.s, 1, 7)
    assert {f.name for f in folder.glob("*.jpg")} == set(names)

    # phần SAU tới muộn, khi cờ vẫn mở: đệm KHÔNG bị xoá sạch nên lần ghi sau không mất khung cũ,
    # nhưng khung đã ghi rồi thì không ghi lại.
    st.flag_evidence = list(names)
    st.burst.append((now, 104.0, b"\xff\xd8sau", "w50-1", {}))
    more = p._save_evidence(st, flag_id=3)
    assert len(more) == 1 and "00104.00" in more[0]


def test_evidence_drops_frames_older_than_keep_window(tmp_path):
    """Khung đệm quá cũ (phiên trước, sự kiện khác) không được lẫn vào cờ mới."""
    from app.services.pipeline import AttemptState, EVIDENCE_KEEP_S

    p = _pipeline_for_evidence(tmp_path)
    st = AttemptState(attempt_id=8, exam_id=1, tier="mid", threshold=60.0)
    now = time.time()
    st.burst.append((now - EVIDENCE_KEEP_S - 10, 10.0, b"\xff\xd8cu", "old", {}))
    st.burst.append((now, 50.0, b"\xff\xd8moi", "new", {}))
    names = p._save_evidence(st, flag_id=1)
    assert len(names) == 1 and "cnew" in names[0]
    assert len(st.burst) == 1, "khung quá cũ phải bị loại khỏi đệm"


def test_forget_writes_pending_evidence_before_dropping_state(tmp_path):
    """Nộp bài: khung còn trong đệm phải xuống đĩa và vào `evidence_json`, không biến mất theo trạng thái."""
    import json as _json

    from app import db as dbmod
    from app.models import Attempt, Candidate, Exam, Flag, Registration
    from app.services.pipeline import AttemptState

    p = _pipeline_for_evidence(tmp_path)
    dbmod.init_engine(f"sqlite:///{tmp_path / 'ev.db'}")
    dbmod.create_all()
    with dbmod.SessionLocal() as db:
        ex = Exam(code="EV1", title="x", duration_minutes=10, status="open")
        c = Candidate(code="C1", full_name="x")
        db.add_all([ex, c])
        db.flush()
        reg = Registration(exam_id=ex.id, candidate_id=c.id, access_code="AAAAAA")
        db.add(reg)
        db.flush()
        att = Attempt(registration_id=reg.id, pseudonym="P1", watermark="W1")
        db.add(att)
        db.flush()
        f = Flag(attempt_id=att.id, start_t=10.0, end_t=12.0, score=70.0, evidence_json='["cu.jpg"]')
        db.add(f)
        db.commit()
        attempt_id, flag_id = att.id, f.id

    st = AttemptState(attempt_id=attempt_id, exam_id=1, tier="mid", threshold=60.0)
    st.open_flag = flag_id
    st.burst.append((time.time(), 18.0, b"\xff\xd8con-trong-dem", "w9-1", {}))
    p.states[attempt_id] = st

    p.forget(attempt_id)

    assert attempt_id not in p.states
    with dbmod.SessionLocal() as db:
        names = _json.loads(db.get(Flag, flag_id).evidence_json)
    assert names[0] == "cu.jpg" and len(names) == 2, names
    from app.services.pipeline import evidence_folder

    assert (evidence_folder(p.s, 1, attempt_id) / names[1]).exists()


def test_server_detection_asks_client_for_a_clip():
    """Server thấy điện thoại -> vừa cảnh báo vừa xin máy thí sinh gửi đoạn bằng chứng."""
    from app.services.bus import InMemoryBus
    from app.services.pipeline import AttemptState, Pipeline

    s = load_settings()
    p = Pipeline(s, InMemoryBus(100), None)
    st = AttemptState(attempt_id=9, exam_id=1, tier="mid", threshold=60.0)
    now, phone = time.time(), [{"code": "PHONE", "label": "x"}]
    msgs = p._server_warnings(st, phone, [], now) + p._clip_requests(st, phone, [], now)
    kinds = [m[1]["type"] for m in msgs]
    assert "warning" in kinds and "clip" in kinds
    assert next(m[1]["why"] for m in msgs if m[1]["type"] == "clip") == "PHONE"
    assert not p._clip_requests(st, phone, [], now + 1)  # còn trong thời gian chờ
    st.features.update(clips=False)                      # tắt clip: vẫn xin chùm khung ảnh
    assert p._clip_requests(st, phone, [], now + 60)
    st.features.update(objects=False)                    # tắt cả hai: không xin gì
    assert not p._clip_requests(st, phone, [], now + 120)


def test_schema_contract():
    s = load_settings().schema
    names = [f["name"] for f in s["features"]]
    assert len(names) == len(set(names)) == 54 and len(s["modalities"]) == 8
    mods = [f["modality"] for f in s["features"]]
    assert mods == sorted(mods, key=s["modalities"].index)  # nhóm liền nhau (mask theo khối)
    assert json.dumps(s, ensure_ascii=False)


def test_evidence_meta_sidecar(tmp_path):
    """Khung bằng chứng trong thư mục theo kỳ thi phải đọc lại được đúng hộp và lý do đã ghi cạnh nó."""
    import time

    from app.services.pipeline import AttemptState, evidence_meta

    p = _pipeline_for_evidence(tmp_path)
    st = AttemptState(7, 1, "mid", 60.0)
    box = {"group": "obj_phone", "label": "cell phone", "conf": 0.9, "box": [0.1, 0.1, 0.2, 0.2]}
    st.burst.append((time.time(), 12.5, b"\xff\xd8x", "w6-1", {"why": "PHONE", "faces": [], "detections": [box]}))
    name, = p._save_evidence(st, flag_id=3)
    meta = evidence_meta(p.s, 7, name, 1)
    assert meta["t"] == 12.5 and meta["why"] == "PHONE" and meta["detections"] == [box]


def test_confirm_objects():
    """Khung mờ không xóa phát hiện trước đó; một khung nhận nhầm lẻ loi không được tính."""
    from app.services.pipeline import confirm_objects

    def run(confs, step=2.0):
        seq = [(100 + i * step, {"obj_phone": c}) for i, c in enumerate(confs)]
        return confirm_objects(seq, seq[-1][0])["obj_phone"]

    assert run([0.8, 0.7, 0.1]) == 0.7           # trước đây khung cuối ghi đè thành 0,1
    assert run([0.0, 0.9, 0.0]) == 0.0           # nhầm một khung
    assert run([0.9, 0.9, 0.0, 0.0, 0.0, 0.0]) == 0.0  # cất đi rồi thì hết sau ~6 giây
    assert run([0.0, 0.9]) == 0.9                # chưa đủ khung để đối chiếu
    assert run([0.9, 0.0], step=20) == 0.0       # quá OBJECT_TTL thì bỏ
    burst = [(100.0, {"obj_phone": c}) for c in [0.9, 0.8] + [0.0] * 8]
    assert confirm_objects(burst, 100.0)["obj_phone"] == 0.8   # cả đoạn 10 khung tới cùng lúc


def test_confirm_objects_matches_notebook():
    import importlib.util
    from pathlib import Path

    from app.services import pipeline

    path = Path(__file__).resolve().parents[2] / "notebooks" / "eg_common.py"
    spec = importlib.util.spec_from_file_location("eg_common_test", path)
    eg = importlib.util.module_from_spec(spec)
    import os
    cwd = os.getcwd()
    os.chdir(path.parent)
    try:
        spec.loader.exec_module(eg)
    finally:
        os.chdir(cwd)
    rng = random.Random(0)
    for _ in range(200):
        t, seq = 0.0, []
        for _ in range(rng.randrange(1, 12)):
            t += rng.uniform(0.1, 8)
            seq.append((t, {"obj_phone": rng.random(), "obj_book": rng.random()}))
        assert eg.confirm_objects(seq, t) == pipeline.confirm_objects(seq, t)
    from app.services import vision
    e2e, raw = np.random.default_rng(0).random((9, 6)).astype(np.float32), np.random.default_rng(1).random((7, 40))
    for o in (e2e, raw, raw.T):
        assert np.array_equal(eg.yolo_raw(o, 3), vision.yolo_raw(o, 3))
    assert eg.merge_faces([(0.45, 0.24, 0.16, 0.21), (0.35, 0.3, 0.29, 0.38)]) == [1]
    assert len(eg.merge_faces([(0.35, 0.3, 0.29, 0.38), (0.62, 0.3, 0.2, 0.27)])) == 2


def test_yolo26_output_layouts(tmp_path):
    """Mô hình xuất kiểu không cần NMS ([N, 6] xyxy) phải cho kết quả y hệt dạng thô; bản notebook cũng vậy."""
    import cv2

    from app.config import DEFAULT_YOLO_CLASSES
    from app.services.vision import YoloDetector, yolo_raw

    names = ["person", "cell phone", "book"]
    p = tmp_path / "raw.onnx"
    make_yolo_onnx(str(p), names)
    # cùng các vật như make_yolo_onnx (trừ hộp trùng, đầu này tự bỏ), dòng cuối là đệm toàn 0
    rows = np.array([[60, 20, 140, 180, 0.9, 0], [210, 20, 290, 180, 0.7, 0], [145, 175, 175, 225, 0.66, 1], [0] * 6], np.float32)
    m = onnx.load(str(p))
    m.graph.initializer[0].CopyFrom(helper.make_tensor("const", TensorProto.FLOAT, [1, 4, 6], rows.flatten()))
    m.graph.output[0].CopyFrom(helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4, 6]))
    helper.set_model_props(m, {"names": str(dict(enumerate(names))), "imgsz": "[480, 480]", "end2end": "True"})
    q = tmp_path / "e2e.onnx"
    onnx.save(m, str(q))
    jpg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    a, b = (YoloDetector(x, DEFAULT_YOLO_CLASSES).detect([jpg])[0] for x in (p, q))
    assert a[0] == pytest.approx(b[0])
    assert [(x["group"], x["conf"], x["box"]) for x in a[1]] == [(x["group"], x["conf"], x["box"]) for x in b[1]]

    # mô hình 2 lớp: cả hai dạng đều có chiều 6, chỉ metadata phân biệt được
    raw = np.zeros((6, 9), np.float32)
    assert yolo_raw(raw, 2) is raw and yolo_raw(raw.T, 2).shape == (6, 9)
    assert yolo_raw(rows, 2, end2end=True)[5, 2] == pytest.approx(0.66)
    assert yolo_raw(np.zeros((0, 6), np.float32), 3).shape == (7, 0)


def test_frame_width_follows_model():
    from app.services.vision import YoloDetector

    det = YoloDetector.__new__(YoloDetector)
    for size, want in ((320, 320), (480, 480), (640, 480), (256, 320)):
        det.size = size
        assert det.frame_width == want
