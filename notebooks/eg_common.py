"""Mã dùng chung cho các notebook ExamGuard (được nhúng vào notebook bằng %%writefile để chạy độc lập trên Colab).

Các hàm đặc trưng ở đây là bản Python của frontend/src/monitor/features.ts — PHẢI giữ khớp công thức,
vì mô hình huấn luyện ở notebook sẽ chạy trên đặc trưng do trình duyệt thí sinh tính.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- schema
_HERE = Path(__file__).resolve().parent
SCHEMA_PATH = next(p for p in (_HERE / "feature_schema.json", _HERE.parent / "shared" / "feature_schema.json") if p.exists())
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
FEATURES = [f["name"] for f in SCHEMA["features"]]
MODALITIES = SCHEMA["modalities"]
SCALES = np.array([float(f["scale"]) for f in SCHEMA["features"]], np.float32)
MOD_OF = {f["name"]: f["modality"] for f in SCHEMA["features"]}
MOD_SLICES = {}
for _m in MODALITIES:
    _idx = [i for i, f in enumerate(SCHEMA["features"]) if f["modality"] == _m]
    MOD_SLICES[_m] = slice(_idx[0], _idx[-1] + 1)
DIM = len(FEATURES) + len(MODALITIES)
WINDOW_S = SCHEMA["window_seconds"]


def model_input(values: dict, masks: dict) -> np.ndarray:
    """Giống backend FeatureSpec.model_input: clip(x/scale) * mask + mask."""
    x = np.array([float(values.get(n, 0.0) or 0.0) for n in FEATURES], np.float32)
    x = np.clip(x / SCALES, -5, 5)
    m = np.array([1.0 if masks.get(mod) else 0.0 for mod in MODALITIES], np.float32)
    for k, mod in enumerate(MODALITIES):
        x[MOD_SLICES[mod]] *= m[k]
    return np.concatenate([x, m]).astype(np.float32)


# ----------------------------------------------------------------------------- khuôn mặt
def head_pose(kps) -> tuple[float, float]:
    """kps: 6 điểm BlazeFace chuẩn hóa [(x,y)...]: mắt phải, mắt trái, mũi, miệng, tai phải, tai trái."""
    if kps is None or len(kps) < 4:
        return 0.0, 0.0
    re, le, nose, mouth = [np.asarray(k[:2], float) for k in kps[:4]]
    mid = (re + le) / 2
    eye = max(float(np.hypot(*(le - re))), 1e-6)
    roll = math.atan2(le[1] - re[1], le[0] - re[0])
    c, s = math.cos(-roll), math.sin(-roll)

    def rot(p):
        d = p - mid
        return np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c])

    n, m = rot(nose), rot(mouth)
    yaw = math.degrees(math.atan(n[0] / eye / 0.6))
    pitch = (n[1] / max(m[1], 1e-6) - 0.55) * 120
    return float(np.clip(yaw, -90, 90)), float(np.clip(pitch, -60, 60))


SAME_FACE_OVERLAP = 0.15   # khớp frontend/src/monitor/features.ts


def merge_faces(boxes: list) -> list[int]:
    """boxes: [(x, y, w, h)]. BlazeFace hay trả hai hộp cho cùng một đầu; trả chỉ số các hộp giữ lại (lớn trước).

    Khớp features.ts::mergeFaces. Chỉ dùng để ĐẾM mặt; làm mờ thì vẫn phải che mọi hộp gốc."""
    keep: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: -boxes[k][2] * boxes[k][3]):
        x, y, w, h = boxes[i]
        for j in keep:
            X, Y, W, H = boxes[j]
            iw, ih = min(x + w, X + W) - max(x, X), min(y + h, Y + H) - max(y, Y)
            if iw > 0 and ih > 0 and iw * ih >= SAME_FACE_OVERLAP * w * h:
                break
        else:
            keep.append(i)
    return keep


OBJECT_TTL, OBJECT_CONFIRM_S = 15.0, 6.0   # khớp backend/app/services/pipeline.py


def confirm_objects(recent, now: float) -> dict[str, float]:
    """recent: [(giây, {nhóm: xác suất})] theo thời gian. Bản sao của pipeline.confirm_objects: vật phải có ở ≥ 2 khung."""
    live = [(t, r) for t, r in recent if 0 <= now - t <= OBJECT_TTL]
    fresh = [r for t, r in live if now - t <= OBJECT_CONFIRM_S]
    use = fresh if len(fresh) >= 3 else [r for _, r in live[-3:]]
    out = {}
    for g in {g for r in use for g in r}:
        confs = sorted((r.get(g, 0.0) for r in use), reverse=True)
        out[g] = confs[1] if len(confs) >= 3 else confs[0]
    return out


def face_window(samples: list[dict]) -> dict:
    """samples: [{count, yaw, pitch, cx, cy, size, conf}] trong một cửa sổ 2 giây."""
    n = len(samples) or 1
    pres = [s for s in samples if s["count"] > 0]
    yaws = [s["yaw"] for s in pres]
    pit = [s["pitch"] for s in pres]
    shift = sum(math.hypot(pres[i]["cx"] - pres[i - 1]["cx"], pres[i]["cy"] - pres[i - 1]["cy"]) for i in range(1, len(pres)))
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0  # noqa: E731
    return {
        "face_count_mean": float(np.mean([s["count"] for s in samples])) if samples else 0.0,
        "face_count_max": max([s["count"] for s in samples], default=0),
        "face_missing_ratio": (len(samples) - len(pres)) / n if samples else 0.0,
        "yaw_mean": float(np.mean(yaws)) if yaws else 0.0, "yaw_std": sd(yaws),
        "pitch_mean": float(np.mean(pit)) if pit else 0.0, "pitch_std": sd(pit),
        "head_away_ratio": (sum(1 for s in pres if abs(s["yaw"]) > 30 or abs(s["pitch"]) > 25) / len(pres)) if pres else 0.0,
        "box_shift": shift,
        "face_size": float(np.mean([s["size"] for s in pres])) if pres else 0.0,
        "face_conf": float(np.mean([s["conf"] for s in pres])) if pres else 0.0,
    }


# ----------------------------------------------------------------------------- nhịp gõ
def key_timings(events: list[tuple]) -> tuple[list, list, int, int]:
    """events: [(t_ms, 'down'|'up', code, ime_bool)] -> dwell, flight, số phím, số phím sửa."""
    down, dwell, flight = {}, [], []
    last, keys, edits = None, 0, 0
    for t, typ, code, ime in events:
        if ime:
            continue
        if typ == "down":
            if code in down:
                continue
            down[code] = t
            keys += 1
            if code in ("Backspace", "Delete"):
                edits += 1
            if last is not None:
                flight.append(t - last)
            last = t
        else:
            t0 = down.pop(code, None)
            if t0 is not None:
                dwell.append(t - t0)
    return [d for d in dwell if 0 < d < 2000], [f for f in flight if 0 < f < 30000], keys, edits


def keystroke_window(events, compositions: int, inserted_chars: int, seconds: float, base: dict | None) -> dict:
    dwell, flight, keys, edits = key_timings(events)
    fl = [f for f in flight if f < 5000]
    dm = float(np.mean(dwell)) if dwell else 0.0
    fm = float(np.mean(fl)) if fl else 0.0
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0  # noqa: E731
    return {
        "keys": keys,
        "dwell_rel": (dm / base["dwell"] if base and dm else (1.0 if dm else 0.0)),
        "dwell_cv": sd(dwell) / dm if dm else 0.0,
        "flight_rel": (fm / base["flight"] if base and fm else (1.0 if fm else 0.0)),
        "flight_cv": sd(fl) / fm if fm else 0.0,
        "burst_ratio": sum(f < 150 for f in flight) / len(flight) if flight else 0.0,
        "pause_ratio": sum(f > 2000 for f in flight) / len(flight) if flight else 0.0,
        "backspace_ratio": edits / keys if keys else 0.0,
        "compositions": compositions,
        "chars_per_sec": inserted_chars / max(seconds, 1e-3),
    }


PRIVATE_KEYSTROKE = ["dwell_rel", "dwell_cv", "flight_rel", "flight_cv", "burst_ratio", "pause_ratio"]


def privatize(v: dict, epsilon: float, step: float = 0.05, rng: np.random.Generator | None = None) -> dict:
    """Lượng tử hóa + nhiễu Laplace(b = step/ε) như trên máy thí sinh. ε = inf -> chỉ lượng tử hóa."""
    rng = rng or np.random.default_rng()
    out = dict(v)
    for k in PRIVATE_KEYSTROKE:
        if k in out:
            noise = 0.0 if not np.isfinite(epsilon) else rng.laplace(0, step / max(epsilon, 1e-6))
            out[k] = max(0.0, round((out[k] + noise) / step) * step)
    return out


_NON_CHAR = {"backspace", "delete", "shift", "shiftleft", "shiftright", "control", "controlleft", "controlright", "ctrl",
             "alt", "altleft", "altright", "meta", "metaleft", "metaright", "tab", "enter", "capslock", "escape", "esc",
             "arrowup", "arrowdown", "arrowleft", "arrowright", "home", "end", "pageup", "pagedown", "insert"}


def is_char_key(code) -> bool:
    c = str(code).lower()
    return c not in _NON_CHAR and not c.startswith(("f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9"))


def session_keystroke_windows(events: list[tuple], warmup_s: float = 60, epsilon: float = float("inf"),
                              window_s: float = WINDOW_S, rng=None) -> list[dict]:
    """Cắt chuỗi phím (t_ms tuyệt đối) thành cửa sổ 2 giây với chuẩn hóa theo đoạn khởi động, như trình duyệt."""
    if not events:
        return []
    events = sorted(events, key=lambda e: e[0])
    t0 = events[0][0]
    base, warm_d, warm_f = None, [], []
    out, cur, k = [], [], 0
    end = events[-1][0]
    w_start = t0
    i = 0
    while w_start <= end:
        w_end = w_start + window_s * 1000
        cur = []
        while i < len(events) and events[i][0] < w_end:
            cur.append(events[i])
            i += 1
        if base is None:
            d, f, _, _ = key_timings(cur)
            warm_d += d
            warm_f += [x for x in f if x < 5000]
            if (w_end - t0) / 1000 >= warmup_s and len(warm_d) >= 30 and len(warm_f) >= 30:
                base = {"dwell": float(np.median(warm_d)), "flight": float(np.median(warm_f))}
        chars = sum(1 for e in cur if e[1] == "down" and not e[3] and is_char_key(e[2]))
        w = keystroke_window(cur, 0, chars, window_s, base)
        w = privatize(w, epsilon, rng=rng) if epsilon is not None else w
        d, f, _, _ = key_timings(cur)
        # thời gian tuyệt đối (ms): chỉ dùng để đánh giá rủi ro tái nhận dạng ở notebook 04 — trình duyệt KHÔNG gửi
        w["_dwell_ms"] = float(np.mean(d)) if d else 0.0
        w["_flight_ms"] = float(np.mean([x for x in f if x < 5000])) if f else 0.0
        w["_dwell_ms_std"] = float(np.std(d)) if len(d) > 1 else 0.0
        out.append(w)
        w_start = w_end
        k += 1
    return out


# ----------------------------------------------------------------------------- âm thanh
def audio_window(speech_flags: list[bool], rms: list[float]) -> dict:
    onsets = sum(1 for i, s in enumerate(speech_flags) if s and (i == 0 or not speech_flags[i - 1]))
    r = float(np.mean(rms)) if rms else 0.0
    return {"speech_ratio": float(np.mean(speech_flags)) if speech_flags else 0.0, "speech_segments": onsets,
            "audio_energy": float(np.clip((20 * math.log10(r) + 60) / 60, 0, 1)) if r > 0 else 0.0}


def time_vs_expected(seconds: float, expected: float) -> float:
    return float(np.clip((seconds - expected) / (0.5 * expected), -5, 5)) if expected else 0.0


# ----------------------------------------------------------------------------- baseline luật ngưỡng (khớp backend)
RULES = [
    ("MULTI_FACE", "face", 0.60, lambda v: v["face_count_max"] >= 2),
    ("NO_FACE", "face", 0.25, lambda v: v["face_missing_ratio"] >= 0.99),
    ("HEAD_AWAY", "face", 0.15, lambda v: v["head_away_ratio"] >= 0.5),
    ("ID_MISMATCH", "identity", 0.70, lambda v: v["id_mismatch"] >= 1),
    ("PHONE", "object", 0.60, lambda v: v["obj_phone"] >= 0.5),
    ("PERSON_EXTRA", "object", 0.50, lambda v: v["obj_person_extra"] >= 0.5),
    ("HEADPHONE", "object", 0.35, lambda v: v["obj_headphone"] >= 0.5),
    ("BOOK", "object", 0.30, lambda v: v["obj_book"] >= 0.5),
    ("SCREEN", "object", 0.30, lambda v: v["obj_screen"] >= 0.5),
    ("SPEECH", "audio", 0.20, lambda v: v["speech_ratio"] >= 0.3),
    ("TAB_AWAY", "browser", 0.40, lambda v: v["hidden_sec"] > 0 or v["tab_switches"] > 0),
    ("BLUR", "browser", 0.20, lambda v: v["blur_sec"] >= 1),
    ("FULLSCREEN_EXIT", "browser", 0.20, lambda v: v["fullscreen_exits"] > 0 or v["not_fullscreen_sec"] >= 2),
    ("WINDOW_SMALL", "browser", 0.15, lambda v: v["window_small"] >= 1),
    ("EXTENDED_SCREEN", "browser", 0.20, lambda v: v["screen_extended"] >= 1),
    ("PASTE", "browser", 0.40, lambda v: v["paste_attempts"] > 0 or v["drop_attempts"] > 0),
    ("COPY", "browser", 0.25, lambda v: v["copy_attempts"] > 0),
    ("TYPE_AFTER_RETURN", "browser", 0.40, lambda v: v["chars_after_return"] >= 20),
    ("TRANSCRIBE_RHYTHM", "keystroke", 0.20, lambda v: v["keys"] >= 10 and v["pause_ratio"] < 0.02
     and v["backspace_ratio"] < 0.02 and v["burst_ratio"] > 0.6 and v["flight_cv"] < 0.5),
    ("FAST_ANSWER", "answer", 0.15, lambda v: v["time_vs_expected"] <= -2.5),
]


def rule_score(values: dict, masks: dict) -> float:
    v = {n: float(values.get(n, 0.0)) for n in FEATURES}
    p = 1.0
    for _, mod, w, test in RULES:
        if masks.get(mod) and test(v):
            p *= 1 - w
    return 1 - p


def rule_score_matrix(X: np.ndarray) -> np.ndarray:
    """X: [N, DIM] (đầu vào mô hình) -> điểm luật. Giải chuẩn hóa bằng scale."""
    out = np.zeros(len(X), np.float32)
    for i, x in enumerate(X):
        vals = dict(zip(FEATURES, (x[:len(FEATURES)] * SCALES).tolist()))
        masks = {m: x[len(FEATURES) + k] > 0.5 for k, m in enumerate(MODALITIES)}
        out[i] = rule_score(vals, masks)
    return out


# ----------------------------------------------------------------------------- đánh giá
def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    y, s = np.asarray(y).astype(bool), np.asarray(s, float)
    neg = np.sort(s[~y])[::-1]
    if not len(neg) or not y.any():
        return float("nan")
    k = int(np.floor(fpr * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    return float((s[y] > thr).mean())


def summarize(y, s) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return {"n": len(y), "pos": int(y.sum())}
    return {"n": len(y), "pos": int(y.sum()), "auc": round(roc_auc_score(y, s), 4), "ap": round(average_precision_score(y, s), 4),
            "recall@fpr1%": round(recall_at_fpr(y, s, 0.01), 4), "recall@fpr5%": round(recall_at_fpr(y, s, 0.05), 4)}


# ----------------------------------------------------------------------------- mô hình hợp nhất (PyTorch)
def build_fusion_model(hidden: int = 64, d: int = 32, dropout: float = 0.1):
    import torch
    from torch import nn

    class FusionGRU(nn.Module):
        """Encoder riêng từng phương thức -> cổng (gated fusion, che phương thức thiếu) -> GRU nhân quả -> xác suất.

        Một bước = một cửa sổ 2 giây; trạng thái ẩn h mang thông tin quá khứ (streaming)."""

        def __init__(self):
            super().__init__()
            self.slices = [MOD_SLICES[m] for m in MODALITIES]
            self.enc = nn.ModuleList([nn.Sequential(nn.Linear(s.stop - s.start, d), nn.GELU(), nn.Linear(d, d))
                                      for s in self.slices])
            self.gate = nn.Linear(len(MODALITIES) * d, len(MODALITIES))
            self.drop = nn.Dropout(dropout)
            self.gru = nn.GRUCell(d, hidden)
            self.head = nn.Sequential(nn.Linear(hidden + d, hidden), nn.GELU(), nn.Linear(hidden, 1))
            self.hidden = hidden
            self.recon = nn.Linear(hidden + d, len(FEATURES))  # cho tiền huấn luyện tự giám sát

        def fuse(self, x):
            feats = x[..., :len(FEATURES)]
            mask = x[..., len(FEATURES):]
            z = torch.stack([enc(feats[..., s]) for enc, s in zip(self.enc, self.slices)], dim=-2)  # [..., M, d]
            logits = self.gate(z.flatten(-2)) + (mask - 1) * 1e4  # phương thức thiếu -> cổng = 0
            g = torch.softmax(logits, dim=-1)
            g = g * (mask.sum(-1, keepdim=True) > 0)
            fused = (g.unsqueeze(-1) * z).sum(-2)
            return self.drop(fused), g

        def step(self, x, h):
            fused, g = self.fuse(x)
            h2 = self.gru(fused, h)
            out = torch.cat([h2, fused], -1)
            return torch.sigmoid(self.head(out)).squeeze(-1), h2, g

        def forward(self, xs):  # xs: [B, T, D] -> logits [B, T], gates [B, T, M], recon [B, T, F]
            B, T, _ = xs.shape
            h = xs.new_zeros(B, self.hidden)
            logits, gates, recs = [], [], []
            for t in range(T):
                fused, g = self.fuse(xs[:, t])
                h = self.gru(fused, h)
                out = torch.cat([h, fused], -1)
                logits.append(self.head(out).squeeze(-1))
                gates.append(g)
                recs.append(self.recon(out))
            return torch.stack(logits, 1), torch.stack(gates, 1), torch.stack(recs, 1)

    return FusionGRU()


def export_fusion_onnx(model, path: str) -> None:
    """Xuất MỘT BƯỚC streaming: x[1,D], h[1,H] -> prob[1], h_out[1,H], gates[1,M] (đúng tên backend đọc)."""
    import torch

    class Step(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, h):
            return self.m.step(x, h)

    model.eval()
    step = Step(model)
    x = torch.zeros(1, DIM)
    h = torch.zeros(1, model.hidden)
    torch.onnx.export(step, (x, h), path, input_names=["x", "h"], output_names=["prob", "h_out", "gates"],
                      opset_version=17, dynamo=False)
    import onnx

    m = onnx.load(path)
    m.ir_version = min(m.ir_version, 9)  # onnxruntime trên server có thể là bản cũ
    m.metadata_props.add(key="schema_version", value=str(SCHEMA["version"]))
    m.metadata_props.add(key="features", value=",".join(FEATURES))
    onnx.save(m, path)


def check_onnx_parity(model, path: str, xs: np.ndarray, atol: float = 1e-4) -> float:
    """Chạy chuỗi bằng ONNX từng bước, so với PyTorch chạy cả chuỗi."""
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    model.eval()
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.from_numpy(xs[None]).float())[0])[0].numpy()
    h = np.zeros((1, model.hidden), np.float32)
    got = []
    for x in xs:
        p, h, _ = sess.run(None, {"x": x[None].astype(np.float32), "h": h})
        got.append(float(np.asarray(p).reshape(-1)[0]))
    err = float(np.max(np.abs(np.array(got) - ref)))
    assert err < atol, err
    return err


# ----------------------------------------------------------------------------- phiên thi tổng hợp
def ks_window(kind: str, rng, ks_bona=None, ks_copy=None) -> np.ndarray:
    pool = ks_bona if kind == "bona" else ks_copy
    if pool is not None and len(pool):
        return np.array(pool[rng.integers(len(pool))], np.float32)
    # mô phỏng: [keys, dwell_rel, dwell_cv, flight_rel, flight_cv, burst, pause, backspace, compositions, cps]
    # hai phân bố cố ý chồng lấn: người gõ nhanh, thẳng mạch trông giống người chép
    if kind == "bona":
        k = rng.poisson(16 if rng.random() < .15 else 8)
        return np.array([k, rng.normal(1, .12), rng.uniform(.2, .7), rng.normal(1, .25), rng.uniform(.35, 1.4),
                         rng.uniform(.1, .7), max(0, rng.uniform(-.05, .15)), max(0, rng.uniform(-.03, .15)), 0, k / 2], np.float32)
    k = rng.poisson(13)
    return np.array([k, rng.normal(.95, .12), rng.uniform(.2, .55), rng.normal(.85, .18), rng.uniform(.3, 1.0),
                     rng.uniform(.25, .8), max(0, rng.uniform(-.05, .08)), max(0, rng.uniform(-.03, .08)), 0, k / 2], np.float32)


EPISODES = ["tab_lookup", "phone", "second_person", "whisper", "paste", "second_screen", "llm_transcribe",
            "screenshot", "copy_question", "impostor", "headphone", "notes", "split_screen"]
# Hành vi vô hại trông giống gian lận (nhãn 0): số lần trung bình trong 15 phút
DISTRACTORS = {"notification": 1.5, "short_away": .15, "fs_exit": .3, "passerby": .08, "noise_speech": .8, "look_down": 1.5,
               "look_aside": 1.0, "scratch_paper": .25, "phone_like": .1, "headphone_like": .15, "screen_like": .15,
               "person_like": .08, "paste_slip": .15, "drop_slip": .07, "shortcut_slip": .15, "right_click": .15,
               "monitor_change": .06, "window_resize": .1}
OBJECT_COLS = ["obj_phone", "obj_book", "obj_headphone", "obj_person_extra", "obj_screen"]


def to_model_inputs(V: np.ndarray, M: np.ndarray) -> np.ndarray:
    """model_input cho cả phiên: V [T,F] giá trị thô, M [T,số phương thức] mask."""
    widths = [MOD_SLICES[m].stop - MOD_SLICES[m].start for m in MODALITIES]
    X = np.clip(V / SCALES, -5, 5) * np.repeat(M, widths, axis=1)
    return np.concatenate([X, M], axis=1).astype(np.float32)


def synth_session(sid: int, T: int, cheat: bool, tier: str, rng, ks_bona=None, ks_copy=None) -> dict:
    """Một phiên tổng hợp: nền bình thường + hành vi vô hại dễ nhầm + (nếu cheat) 1–3 đoạn gian lận.

    Chỉ để BỔ TRỢ huấn luyện các hành vi OEP không có, không dùng làm bằng chứng hiệu quả. Quy ước:
    - không đặc trưng nào chỉ khác 0 ở cửa sổ gian lận;
    - hành vi gian lận không phải lúc nào cũng lộ tín hiệu;
    - giá trị nằm trong miền mà trình duyệt / server thật tạo ra được.
    """
    FI = {n: i for i, n in enumerate(FEATURES)}
    V = np.zeros((T, len(FEATURES)), np.float32)
    y = np.zeros(T, np.int64)
    t_all = np.arange(T)
    # --- trạng thái ẩn; được chuyển thành đặc trưng ở cuối hàm
    n_samples = np.where(rng.random(T) < {"low": .67, "mid": .1, "high": .02}[tier], 1, 2)  # số mẫu mặt mỗi cửa sổ
    faces = (rng.random((T, 2)) > {"low": .10, "mid": .04, "high": .02}[tier]).astype(int)
    yaw = rng.normal(rng.normal(0, 6), 7, (T, 2))
    pitch = rng.normal(rng.normal(5, 5), 6, (T, 2))
    objs = np.clip(rng.exponential(.025, (T, len(OBJECT_COLS))), 0, .3)  # YOLO hiếm khi cho đúng 0
    objs[:, OBJECT_COLS.index("obj_person_extra")] = 0                   # trừ người thứ hai: chỉ có khi > 0,25 sau NMS
    speech = np.where(rng.random(T) < .015, rng.uniform(.05, .4, T), 0)
    energy = rng.normal(rng.uniform(.05, .2), .03, T)
    impostor = np.zeros(T, bool)
    copying = np.zeros(T, bool)
    typing = rng.random(T) < .35
    returned = np.zeros(T, bool)
    fast = np.zeros(T, bool)

    def span(lo, hi):
        L = min(int(rng.integers(lo, hi + 1)), max(1, T // 2))
        a = int(rng.integers(min(5, T - L), T - L + 1))
        return slice(a, a + L)

    def add(name, at, value):
        V[at, FI[name]] = np.maximum(V[at, FI[name]], value)

    def look(sl, axis, lo=22, hi=48, p=.85):
        arr = yaw if axis == "yaw" else pitch
        L = sl.stop - sl.start
        on = rng.random((L, 2)) < p
        sign = rng.choice([-1, 1]) if axis == "yaw" else 1
        arr[sl] = np.where(on, sign * rng.uniform(lo, hi) + rng.normal(0, 5, (L, 2)), arr[sl])

    def see(group, sl, lo, hi, p=.7):
        L = sl.stop - sl.start
        j = OBJECT_COLS.index(group)
        objs[sl, j] = np.maximum(objs[sl, j], rng.uniform(lo, hi, L) * (rng.random(L) < p))

    def talk(sl, lo, hi, p=.8):
        L = sl.stop - sl.start
        r = rng.uniform(lo, hi, L) * (rng.random(L) < p)
        speech[sl] = np.maximum(speech[sl], r)
        energy[sl] += r * .3

    def away(sl, hidden: bool):
        add("hidden_sec" if hidden else "blur_sec", sl, 2.0)
        V[sl.start, FI["hidden_sec" if hidden else "blur_sec"]] = rng.uniform(.3, 2.0)
        back = min(sl.stop, T - 1)
        add("tab_switches", sl.start if hidden else back, 1)  # ẩn tab đếm lúc rời, mất focus đếm lúc quay lại
        returned[back:back + 5] = True

    def leave_fullscreen(sl):
        add("fullscreen_exits", sl.start, 1)
        add("not_fullscreen_sec", sl, 2.0)

    # --- nền và hành vi vô hại
    if rng.random() < .04:
        V[:, FI["not_fullscreen_sec"]] = 2            # trình duyệt không cho toàn màn hình
    if rng.random() < .025:
        V[:, FI["screen_extended"]] = 1               # quên rút màn hình ngoài
    if rng.random() < .03:
        V[:, FI["window_small"]] = 1
    if rng.random() < .03:
        see("obj_screen", slice(0, T), .3, .75, .5)   # tivi ở phía sau
    for kind, rate in DISTRACTORS.items():
        for _ in range(rng.poisson(rate * T / 450)):
            if kind == "notification":
                w = span(1, 2)
                d = rng.uniform(.3, 1.8)
                add("blur_sec", w.start, d)
                if d >= 1:
                    add("tab_switches", w.start, 1)
                    returned[w.start:w.start + 5] = True
            elif kind == "short_away":
                away(span(1, 8), rng.random() < .5)
            elif kind == "fs_exit":
                leave_fullscreen(span(1, 15))
            elif kind == "passerby":
                w = span(1, 6)
                faces[w] = np.maximum(faces[w], 1 + (rng.random((w.stop - w.start, 2)) < .6))
                see("obj_person_extra", w, .3, .85, .5)
            elif kind == "noise_speech":
                talk(span(1, 12), .1, .65)
            elif kind == "look_down":
                look(span(1, 15), "pitch")
            elif kind == "look_aside":
                look(span(1, 8), "yaw")
            elif kind == "scratch_paper":
                w = span(5, 40)
                see("obj_book", w, .2, .8, .6)
                look(w, "pitch", p=.4)
            elif kind == "phone_like":
                see("obj_phone", span(1, 15), .25, .68, .6)
            elif kind == "headphone_like":
                see("obj_headphone", span(5, 80), .25, .8, .6)
            elif kind == "screen_like":
                see("obj_screen", span(3, 30), .25, .8, .6)
            elif kind == "person_like":
                see("obj_person_extra", span(2, 20), .26, .7, .6)
            elif kind == "paste_slip":
                add("paste_attempts", span(1, 1), 1)
            elif kind == "drop_slip":
                add("drop_attempts", span(1, 1), 1)
            elif kind == "shortcut_slip":
                add("copy_attempts", span(1, 1), 1)   # gồm cả nhận nhầm phím chụp màn hình
            elif kind == "right_click":
                add("contextmenu", span(1, 1), 1)
            elif kind == "monitor_change":
                w = span(5, 40)
                add("screen_changes", w.start, 1)
                add("screen_extended", w, 1)
            elif kind == "window_resize":
                w = span(2, 20)
                add("window_small", w, 1)
                leave_fullscreen(w)

    # --- đoạn gian lận
    kinds = []
    if cheat:
        for _ in range(rng.choice([1, 2, 3], p=[.6, .25, .15])):
            kind = EPISODES[rng.integers(len(EPISODES))]
            kinds.append(kind)
            w = span(3, 45)
            if kind == "tab_lookup":
                away(w, rng.random() < .6)
                if rng.random() < .25:
                    leave_fullscreen(w)
                after = slice(w.stop, min(T, w.stop + int(rng.integers(0, 8))))
                typing[after] = copying[after] = True
                y[after] = 1
            elif kind == "phone":
                if rng.random() < .85:
                    look(w, "pitch", p=.7)
                if rng.random() < .7:
                    see("obj_phone", w, .25, .95, .6)
                if rng.random() < .2:
                    talk(w, .15, .7)
            elif kind == "second_person":
                if rng.random() < .65:
                    faces[w] = np.maximum(faces[w], 1 + (rng.random((w.stop - w.start, 2)) < .5))
                if rng.random() < .7:
                    see("obj_person_extra", w, .3, .95, .6)
                if rng.random() < .7:
                    talk(w, .15, .8)
            elif kind == "whisper":
                talk(w, .05, .6, .7)
                if rng.random() < .3:
                    look(w, "yaw", p=.5)
            elif kind == "paste":
                w = slice(w.start, min(T, w.start + 3))
                add("drop_attempts" if rng.random() < .2 else "paste_attempts", w.start, rng.integers(1, 3))
            elif kind == "second_screen":
                if rng.random() < .6:
                    add("screen_extended", w, 1)
                    if rng.random() < .5:
                        add("screen_changes", w.start, 1)
                if rng.random() < .85:
                    look(w, "yaw", p=.7)
                if rng.random() < .4:
                    see("obj_screen", w, .25, .9, .5)
            elif kind == "llm_transcribe":
                typing[w] = rng.random(w.stop - w.start) < .85
                copying[w] = True
                if rng.random() < .5:
                    look(w, str(rng.choice(["yaw", "pitch"])), p=.3)
                fast[w.stop - 1] = rng.random() < .7
            elif kind == "screenshot":
                w = slice(w.start, min(T, w.start + 3))
                if rng.random() < .9:                 # ứng dụng chụp ngoài thì trang web không thấy
                    add("copy_attempts", w.start, 1)
                if rng.random() < .4:
                    add("blur_sec", w.start, rng.uniform(.5, 2))
            elif kind == "copy_question":
                w = slice(w.start, min(T, w.start + int(rng.integers(3, 15))))
                add("copy_attempts", w.start, rng.integers(1, 4))
                if rng.random() < .3:
                    add("contextmenu", w.start, 1)
                if rng.random() < .5 and w.stop - w.start > 1:
                    away(slice(w.start + 1, w.stop), rng.random() < .6)
            elif kind == "impostor":
                w = span(60, 250)                     # thấy được chỉ khi có một lần xác thực lại rơi vào đoạn này
                impostor[w] = True
            elif kind == "headphone":
                w = span(15, 120)
                if rng.random() < .8:
                    see("obj_headphone", w, .25, .95, .65)
                if rng.random() < .5:
                    talk(w, .05, .5, .3)
            elif kind == "notes":
                if rng.random() < .85:
                    look(w, "pitch", p=.6)
                if rng.random() < .7:
                    see("obj_book", w, .25, .9, .6)
            elif kind == "split_screen":
                leave_fullscreen(w)
                if rng.random() < .8:
                    add("window_small", w, 1)
                if rng.random() < .5:
                    away(slice(w.start, w.start + max(1, (w.stop - w.start) // 3)), False)
            y[w] = 1

    # --- khuôn mặt: cùng công thức face_window
    two = n_samples == 2
    present = faces > 0
    present[:, 1] &= two
    np_s = np.maximum(present.sum(1), 1)
    both = present.all(1)
    off = ((np.abs(yaw) > 30) | (np.abs(pitch) > 25)) & present
    seen = present.any(1)
    face = {
        "face_count_mean": (faces[:, 0] + faces[:, 1] * two) / n_samples,
        "face_count_max": np.maximum(faces[:, 0], faces[:, 1] * two),
        "face_missing_ratio": (n_samples - present.sum(1)) / n_samples,
        "yaw_mean": np.clip((yaw * present).sum(1) / np_s, -90, 90), "yaw_std": np.abs(yaw[:, 0] - yaw[:, 1]) / math.sqrt(2) * both,
        "pitch_mean": np.clip((pitch * present).sum(1) / np_s, -60, 60),
        "pitch_std": np.abs(pitch[:, 0] - pitch[:, 1]) / math.sqrt(2) * both,
        "head_away_ratio": off.sum(1) / np_s,
        "box_shift": np.abs(rng.normal(.01, .012, T)) * both,
        "face_size": rng.normal(rng.uniform(.05, .16), .006, T) * seen,
        "face_conf": rng.uniform(.65, .98, T) * seen,
    }
    for name, val in face.items():
        V[:, FI[name]] = val

    # --- danh tính: chỉ đổi ở các lần xác thực lại (lần đầu 20–40 giây, sau đó 60–180 giây)
    id_mask = np.zeros(T)
    if rng.random() < .8:
        base = rng.uniform(.5, .82)
        k = int(rng.integers(10, 21))
        while k < T:
            if faces[k, 0] == 1:                      # cần đúng một khuôn mặt
                bad = rng.random() < (.85 if impostor[k] else .006)
                V[k, FI["id_checked"]] = 1
                V[k:, FI["id_score"]] = rng.uniform(.05, .45) if bad else np.clip(base + rng.normal(0, .05), .3, .95)
                V[k:, FI["id_mismatch"]] = float(bad)
                id_mask[k:] = 1
                k += int(rng.integers(30, 91))
            else:
                k += 8

    # --- vật thể: khung mẫu ~2 giây (mỗi cửa sổ một khung), server chỉ tính vật có ở ≥ 2 trong 3 khung cuối
    obj_mask = np.zeros(T)
    if rng.random() < .7:
        age = rng.uniform(0, 2.0, T)
        age[0] = 30                                   # chưa có khung nào trong cửa sổ đầu
        prev = lambda k: np.vstack([np.zeros((k, objs.shape[1])), objs[:max(T - k, 0)]])[:T]  # noqa: E731
        trio = np.sort(np.stack([objs, prev(1), prev(2)]), axis=0)
        for j, g in enumerate(OBJECT_COLS):
            V[1:, FI[g]] = trio[1, 1:, j]             # điểm cao thứ hai trong 3 khung cuối
        V[:, FI["obj_age"]] = age
        obj_mask = (age < 30).astype(float)

    # --- âm thanh (20 khung 100 ms mỗi cửa sổ)
    V[:, FI["speech_ratio"]] = np.round(np.clip(speech, 0, 1) * 20) / 20
    V[:, FI["speech_segments"]] = (V[:, FI["speech_ratio"]] > 0) * rng.integers(1, 4, T)
    V[:, FI["audio_energy"]] = np.clip(energy, 0, 1)

    # --- nhịp gõ
    ime = rng.random() < .5
    for t in np.where(typing)[0]:
        ks = ks_window("copy" if copying[t] and rng.random() < .8 else "bona", rng, ks_bona, ks_copy)
        V[t, MOD_SLICES["keystroke"]] = ks
        if ime:
            V[t, FI["compositions"]] = rng.poisson(1.2)
        if returned[t]:
            V[t, FI["chars_after_return"]] = round(float(ks[-1]) * WINDOW_S)

    # --- bài làm: time_vs_expected chỉ khác 0 đúng cửa sổ vừa lưu câu trả lời; miền thật là [-2, 5]
    since = np.zeros(T)
    last_q = 0
    k = int(rng.integers(3, 50))
    while k < T:
        V[k, FI["question_switches"]] = 1
        since[last_q:k] = t_all[:k - last_q] * WINDOW_S
        if k and rng.random() < .85:
            fast[k - 1] |= rng.random() < .06         # câu dễ, làm nhanh thật
            V[k - 1, FI["answer_changes"]] = 1
            V[k - 1, FI["time_vs_expected"]] = rng.uniform(-2, -1.2) if fast[k - 1] else np.clip(rng.normal(-.2, .9), -2, 5)
        last_q = k
        k += int(rng.integers(8, 70))
    since[last_q:] = t_all[:T - last_q] * WINDOW_S
    for t in np.where(fast)[0]:
        if not V[t, FI["answer_changes"]]:
            V[t, FI["answer_changes"]] = 1
            V[t, FI["time_vs_expected"]] = rng.uniform(-2, -1.2)
    V[:, FI["time_on_question"]] = since
    V[:, FI["progress"]] = np.floor(np.linspace(0, rng.uniform(.6, 1), T) * 12) / 12

    # --- hệ thống
    lag = {"low": 120, "mid": 40, "high": 15}[tier]
    V[:, FI["lag_ms"]] = np.abs(rng.normal(lag, lag / 2, T))
    V[:, FI["offline"]] = rng.random(T) < .003
    V[:, FI["monitor_load"]] = np.abs(rng.normal({"low": .12, "mid": .05, "high": .02}[tier], .015, T))

    M = np.ones((T, len(MODALITIES)), np.float32)
    M[:, MODALITIES.index("identity")] = id_mask
    M[:, MODALITIES.index("object")] = obj_mask
    M[:, MODALITIES.index("audio")] = float(rng.random() < .85)
    return {"id": f"syn:{sid}", "X": to_model_inputs(V, M), "y": y, "tier": tier, "source": "synthetic", "kinds": kinds}


def make_synthetic_sessions(n: int, T: int, rng, cheat_rate: float = 0.5, tiers=("low", "mid", "high"),
                            tier_p=(0.3, 0.5, 0.2), ks_bona=None, ks_copy=None) -> list[dict]:
    return [synth_session(i, T, cheat=rng.random() < cheat_rate, tier=rng.choice(list(tiers), p=list(tier_p)), rng=rng,
                          ks_bona=ks_bona, ks_copy=ks_copy) for i in range(n)]


def with_benign_background(X: np.ndarray, rng, ks_bona=None) -> np.ndarray:
    """Ghép nền trình duyệt / gõ phím / bài làm / hệ thống VÔ HẠI cho phiên OEP (vốn chỉ có mặt, vật thể, âm thanh),
    để mask giống phiên thi thật và không lộ nguồn dữ liệu. Không đụng tới ba phương thức gốc của OEP."""
    out = synth_session(0, len(X), False, "mid", rng, ks_bona=ks_bona)["X"].copy()
    for m in ("face", "object", "audio"):
        k = len(FEATURES) + MODALITIES.index(m)
        out[:, MOD_SLICES[m]] = X[:, MOD_SLICES[m]]
        out[:, k] = X[:, k]
    return out


# ----------------------------------------------------------------------------- YOLO (khớp backend/app/services/vision.py)
YOLO_GROUPS = {
    "obj_phone": ["cell phone", "phone", "mobile"],
    "obj_book": ["book", "paper", "notebook"],
    "obj_headphone": ["headphone", "headphones", "earphone", "earbuds", "headset"],
    "obj_person_extra": ["person"],
    "obj_screen": ["laptop", "tv", "monitor", "screen", "tablet"],
}


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5) -> list[int]:
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        if not rest.size:
            break
        x1, y1 = np.maximum(boxes[i, 0], boxes[rest, 0]), np.maximum(boxes[i, 1], boxes[rest, 1])
        x2, y2 = np.minimum(boxes[i, 2], boxes[rest, 2]), np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        order = rest[inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9) < iou]
    return keep


def yolo_raw(o: np.ndarray, nc: int, end2end: bool = False) -> np.ndarray:
    """Đưa đầu ra một ảnh về [4 + nc, N] (cx, cy, w, h, điểm từng lớp), dù mô hình xuất kiểu nào.

    YOLO11 và YOLO26 mặc định đã là dạng đó. YOLO26 xuất kiểu không cần NMS (`nms=False`, hoặc bản Ultralytics đầu tiên
    có YOLO26) trả [N, 6] = x1, y1, x2, y2, điểm, lớp. Mô hình đúng 2 lớp thì hai dạng cùng có số 6: dựa vào metadata.
    """
    o = np.asarray(o)
    rows = 4 + nc
    if o.shape[1] == 6 and (end2end or rows not in (6, o.shape[0])):
        out = np.zeros((rows, len(o)), np.float32)
        out[0], out[1] = (o[:, 0] + o[:, 2]) / 2, (o[:, 1] + o[:, 3]) / 2
        out[2], out[3] = o[:, 2] - o[:, 0], o[:, 3] - o[:, 1]
        c = o[:, 5].astype(int)
        ok = np.flatnonzero((c >= 0) & (c < nc))
        out[4 + c[ok], ok] = o[ok, 4]
        return out
    return o.T if o.shape[0] != rows and o.shape[1] == rows else o   # một số bản xuất ONNX để [N, 4+nc]


def yolo_summarize(o: np.ndarray, names: dict[int, str], end2end: bool = False) -> dict[str, float]:
    """Đầu ra thô một ảnh [4+nc, N] -> xác suất theo nhóm. Người thứ hai: phải NMS, nếu không một người thành nhiều người."""
    o = yolo_raw(o, len(names), end2end)
    boxes, cls = o[:4].T, o[4:]
    res = {}
    for g, labels in YOLO_GROUPS.items():
        ids = [i for i, n in names.items() if n in labels]
        if not ids:
            continue
        if g != "obj_person_extra":
            res[g] = float(cls[ids].max()) if cls.size else 0.0
            continue
        sc = cls[ids].max(axis=0)
        m = sc > 0.25
        res[g] = 0.0
        if m.sum() >= 2:
            b = boxes[m]
            xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
            confs = sorted((float(sc[m][k]) for k in nms(xyxy, sc[m])), reverse=True)
            if len(confs) > 1:
                res[g] = confs[1]
    return res


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return canvas


class YoloOnnx:
    def __init__(self, path):
        import ast

        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.input_name = inp.name
        self.names = {int(k): str(v).lower() for k, v in ast.literal_eval(meta["names"]).items()}
        self.end2end = meta.get("end2end", "").lower() == "true"
        self.size = int(inp.shape[2] if isinstance(inp.shape[2], int) else ast.literal_eval(meta.get("imgsz", "[640]"))[0])

    def predict(self, bgr: np.ndarray) -> dict[str, float]:
        x = letterbox(bgr, self.size)[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return yolo_summarize(np.asarray(self.sess.run(None, {self.input_name: x})[0][0]), self.names, self.end2end)


def browser_frame(bgr: np.ndarray, boxes: list[tuple[float, float, float, float]] | None = None,
                  width: int = 320, blur_faces: bool = False) -> np.ndarray:
    """Giống cameraFrame (face.ts) rồi server giải mã: thu nhỏ 320 -> JPEG 0,7. boxes: x,y,w,h chuẩn hóa.

    Từ 12/2026 trình duyệt KHÔNG còn làm mờ mặt, nên mặc định `blur_faces=False`. Đặt True chỉ để tái lập số liệu cũ
    (khối 6×8 trên hộp mặt nới 1,5×1,7 — cách trình duyệt làm trước đây)."""
    import cv2

    h0, w0 = bgr.shape[:2]
    W, H = width, int(h0 / w0 * width + 0.5)
    img = cv2.resize(bgr, (W, H))
    for x, y, w, h in (boxes or []) if blur_faces else []:
        cx, cy, bw, bh = (x + w / 2) * W, (y + h / 2) * H, w * W * 1.5, h * H * 1.7
        x0, y0 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
        x1, y1 = int(min(W, x0 + bw)), int(min(H, y0 + bh))
        if x1 > x0 and y1 > y0:
            tiny = cv2.resize(img[y0:y1, x0:x1], (6, 8), interpolation=cv2.INTER_LINEAR)
            img[y0:y1, x0:x1] = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------- ghép mô hình với mức sàn luật
FLAG_SCORE = 0.6        # ngưỡng cờ mặc định của server (60/100)
MODEL_BELOW_CUT = 0.3   # dưới ngưỡng riêng của mô hình thì điểm mô hình không bao giờ tự gây cờ


def calibrate_model(p: np.ndarray, cut: float) -> np.ndarray:
    """Đưa xác suất mô hình (chưa hiệu chỉnh) về thang điểm luật. Khớp backend/app/services/risk.py."""
    p = np.asarray(p, np.float64)
    return np.where(p > cut, FLAG_SCORE + (1 - FLAG_SCORE) * (p - cut) / (1 - cut), MODEL_BELOW_CUT * p / cut)


def hybrid_score(rule: np.ndarray, p: np.ndarray, cut: float) -> np.ndarray:
    """Điểm server dùng: không bao giờ thấp hơn luật."""
    return np.maximum(rule, calibrate_model(p, cut))


def cut_at_fpr(neg: np.ndarray, fpr: float) -> float:
    """Ngưỡng nhỏ nhất c sao cho tỉ lệ neg > c không vượt fpr."""
    neg = np.sort(np.asarray(neg, np.float64))[::-1]
    c = float(neg[min(int(np.floor(fpr * len(neg))), len(neg) - 1)]) if len(neg) else 0.5
    return float(np.clip(c, 1e-6, 1 - 1e-7))


def flag_threshold_at_fpr(clean_peaks: np.ndarray, fpr: float) -> float | None:
    """Ngưỡng 0..100 (1 chữ số) để tỉ lệ phiên sạch có đỉnh >= ngưỡng không vượt fpr; None nếu không đạt được."""
    s = np.sort(np.asarray(clean_peaks, np.float64))[::-1]
    if not len(s):
        return None
    thr = (math.floor(s[min(int(np.floor(fpr * len(s))), len(s) - 1)] * 10) + 1) / 10   # luôn làm tròn LÊN
    return max(thr, 100 * MODEL_BELOW_CUT) if thr <= 100 else None


def bootstrap_ap_diff(y, a, b, group, n_boot: int = 1000, seed: int = 0) -> dict:
    """AP(a) - AP(b) và khoảng tin cậy 95%, lấy mẫu lại theo NGƯỜI (các cửa sổ của một người không độc lập)."""
    y = np.asarray(y).astype(np.float64)
    g = np.unique(np.asarray(group), return_inverse=True)[1]
    n = int(g.max()) + 1

    def prep(s):
        s = np.asarray(s, np.float64)
        o = np.argsort(-s, kind="stable")
        return o, np.r_[np.where(np.diff(s[o]))[0], len(s) - 1]  # điểm bằng nhau thì gộp làm một ngưỡng

    def ap(p, w):
        o, last = p
        tp, total = np.cumsum((w * y)[o])[last], np.cumsum(w[o])[last]
        if tp[-1] <= 0:
            return np.nan
        prec = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        return float(np.sum(np.diff(tp, prepend=0.0) * prec) / tp[-1])

    pa, pb = prep(a), prep(b)
    one = np.ones(len(y))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(np.float64)
        d.append(ap(pa, w) - ap(pb, w))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"diff": round(ap(pa, one) - ap(pb, one), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def set_onnx_metadata(path: str, meta: dict) -> None:
    import onnx

    m = onnx.load(path)
    kept = {p.key: p.value for p in m.metadata_props}
    kept.update({k: str(v) for k, v in meta.items()})
    onnx.helper.set_model_props(m, kept)
    onnx.save(m, path)


# ----------------------------------------------------------------------------- dữ liệu nhịp gõ công khai
# Dùng chung cho notebook 01 (thí nghiệm lẻ) và 08 (chạy luân phiên xuyên đêm) — giữ một bản duy nhất.
VI_LABEL = {("normal", "1"): "B", ("normal", "2"): "P", ("normal", "3"): "T", ("attack", "2"): "FP", ("attack", "3"): "FT"}
VI_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1NdT6VrEq26uF2DigYAlRVg1wT-xFlSHT"
VI_USERS_EXPECTED = 45     # bài gốc có 45 người; thấy ít hơn là TẢI THIẾU, không phải tập con có chủ ý
# Bản đã "Add shortcut to Drive" — đọc trực tiếp, không qua gdown nên không có giới hạn số file.
VI_DRIVE_COPIES = ("/content/drive/MyDrive/examguard/Attack4", "/content/drive/MyDrive/Attack4")
EN_REPO_URL = "https://github.com/ijcb-2024/keystroke-llm-plagiarism"


def _run(cmd, **kw) -> None:
    """Chạy lệnh ngoài, nuốt cả lỗi "không có lệnh" — vòng chạy xuyên đêm không được chết vì thiếu gdown/git."""
    import subprocess

    try:
        subprocess.run(cmd, check=False, **kw)
    except OSError as e:
        print("⚠️ Không chạy được", cmd[0], ":", e)


def download_keystroke_datasets(data_dir, vi_local=None) -> tuple[Path, Path]:
    """Tải bộ tiếng Việt (Dong et al., ICTAI 2026) và tiếng Anh (Kundu et al., IJCB 2024) vào `data_dir`.

    Trả về `(vi_dir, en_dir)`. Chạy lại được: phần nào đã có thì bỏ qua. **Không raise** — chỉ in cảnh báo,
    để vòng chạy xuyên đêm không chết vì Drive hết lượt tải hay Git LFS hết băng thông. Người gọi phải tự
    kiểm tra số người nhận được (xem `VI_USERS_EXPECTED`): hàm này in ra, không chặn.

    **Cái bẫy đã thực sự xảy ra (đêm 2026-12-02):** `gdown` trước 6.1 chỉ lấy được **50 file đầu** của một
    thư mục Drive rồi thoát với mã 0 — không lỗi, không cảnh báo ở tầng shell. Bộ tiếng Việt có ~2 file/người
    nên cả đêm chỉ train trên `User1`…`User21` thay vì 45 người. Colab cài sẵn gdown cũ và
    `pip install gdown` thấy "đã có" nên **không** nâng cấp: phải `pip install --upgrade gdown`.
    Đường chắc chắn nhất là mở `VI_DRIVE_FOLDER` -> "Add shortcut to Drive" một lần, rồi hàm này đọc thẳng
    từ Drive đã mount (`VI_DRIVE_COPIES`), không qua gdown.
    """
    import zipfile

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    vi_dir, en_repo, en_dir = data_dir / "Attack4", data_dir / "keystroke-llm-plagiarism", data_dir / "en"

    def vi_users(d) -> int:
        """Số thư mục người thật sự có file JSON — không đếm thư mục rỗng do tải dở."""
        return sum(1 for p in Path(d).glob("User*") if p.is_dir() and any(p.glob("*.json")))

    # 1) Bản có sẵn trên Drive đã mount (sau "Add shortcut to Drive"): không qua gdown, không giới hạn file.
    if vi_users(vi_dir) < VI_USERS_EXPECTED:
        for cand in ([vi_local] if vi_local else []) + list(VI_DRIVE_COPIES):
            if cand and vi_users(cand) > vi_users(vi_dir):
                print(f"Dùng bộ tiếng Việt có sẵn trên Drive: {cand} ({vi_users(cand)} người)")
                vi_dir = Path(cand)
                break

    # 2) Vẫn thiếu thì tải bằng gdown — cảnh báo trước nếu phiên bản còn giới hạn 50 file.
    if vi_users(vi_dir) < VI_USERS_EXPECTED:
        try:
            import gdown

            print("gdown", gdown.__version__)
            if tuple(int(x) for x in gdown.__version__.split(".")[:2]) < (6, 1):
                print("⚠️ gdown < 6.1 chỉ tải 50 file đầu của thư mục Drive và KHÔNG báo lỗi."
                      " Chạy `pip install --upgrade gdown`, khởi động lại runtime, xóa", vi_dir, "rồi tải lại.")
        except Exception as e:
            print("Không đọc được phiên bản gdown:", e)
        _run(["gdown", "--folder", VI_DRIVE_FOLDER, "-O", str(vi_dir)])

    n_vi = vi_users(vi_dir)
    print(f"Bộ tiếng Việt: {n_vi}/{VI_USERS_EXPECTED} người tại {vi_dir}")
    if n_vi == 0:
        print("⚠️ Chưa có bộ tiếng Việt. Mở", VI_DRIVE_FOLDER, '-> "Add shortcut to Drive" rồi chép vào', vi_dir)
    elif n_vi < VI_USERS_EXPECTED:
        print(f"⚠️ THIẾU {VI_USERS_EXPECTED - n_vi} người — gần như chắc chắn do gdown cũ dừng ở 50 file."
              " Số đo trên phần dữ liệu này KHÔNG so sánh được với bản đủ.")
    if not en_repo.exists():
        _run(["git", "clone", "--depth", "1", EN_REPO_URL, str(en_repo)])
        _run(["git", "lfs", "pull"], cwd=en_repo)
    zips = sorted((en_repo / "Datasets").glob("*.zip")) if (en_repo / "Datasets").is_dir() else []
    for z in zips:
        if z.stat().st_size < 1000:
            print("⚠️", z.name, "vẫn là con trỏ Git LFS (hết băng thông?). Tải tay từ GitHub và giải nén vào", en_dir)
            continue
        target = en_dir / z.stem.replace(" ", "_")
        if target.exists():
            continue
        with zipfile.ZipFile(z) as f:
            f.extractall(target)
    if not zips:
        print("⚠️ Chưa có bộ tiếng Anh trong", en_repo / "Datasets")
    got = sorted(p.name for p in en_dir.iterdir()) if en_dir.is_dir() else []
    print("Bộ tiếng Anh:", ", ".join(got) if got else "(chưa có)")
    if got and not any("buffalo" in g.lower() for g in got):
        print("⚠️ Thiếu phần Buffalo — bộ 'en' sẽ gần như chỉ còn SBU (free vs chép đoạn văn cho sẵn).")
    return vi_dir, en_dir


def load_vietnamese_keystrokes(root) -> list[dict]:
    """Bộ tiếng Việt: `{"keystrokes": [{key, code, event, timestamp, question_index "phiên.câu"}]}`.

    Phiên 1 = B (tự viết), 2 = P (diễn đạt lại câu trả lời LLM), 3 = T (chép LLM); file `*_attack.json`:
    phiên 2 = FP, 3 = FT (có thao túng nhịp gõ). Phím ảo của Unikey đã được tác giả loại bỏ.
    """
    from collections import defaultdict

    samples = []
    for user_dir in sorted(Path(root).glob("User*")):
        for f in sorted(user_dir.glob("*.json")):
            kind = "attack" if "attack" in f.name else "normal"
            phase = "2" if f.name.startswith("second") else "1"
            data = json.loads(f.read_text(encoding="utf-8"))
            by_q = defaultdict(list)
            for e in data.get("keystrokes", []):
                qi = str(e.get("question_index", ""))
                if "." not in qi:
                    continue
                sess, q = qi.split(".", 1)
                lab = VI_LABEL.get((kind, sess))
                if lab is None or (kind == "attack" and sess == "1"):
                    continue
                typ = "down" if str(e.get("event", "")).lower() == "keydown" else "up"
                by_q[(lab, q)].append((float(e["timestamp"]), typ, e.get("code") or e.get("key"), False))
            for (lab, q), ev in by_q.items():
                samples.append({"lang": "vi", "user": user_dir.name, "question": f"{phase}.{q}", "label": lab, "events": ev})
    return samples


def _en_rows(v):
    if isinstance(v, str):
        v = json.loads(v)
    if isinstance(v, dict):
        v = v.get("keyboard_data", v.get("data", []))
    return v


def load_english_keystrokes(root) -> list[dict]:
    """Bộ tiếng Anh: `{id: {"keyboard_data": [[KD|KU, phím, t], ...]}}` (một số file lưu chuỗi JSON, một số đảo cột).

    `free` = tự viết (B), `fixed` = chép văn bản cho sẵn (T).
    """
    samples = []
    for f in sorted(Path(root).rglob("*")):
        if not f.is_file() or f.suffix.lower() not in (".json", ".txt"):
            continue
        name = f.name.lower()
        if "fixed" in name:
            lab = "T"
        elif "free" in name:
            lab = "B"
        else:
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            continue
        source = "buffalo" if "buffalo" in name else "sbu" if "raw_temp" in name else "proposed"
        for key, val in data.items():
            ev = []
            for r in _en_rows(val):
                if len(r) < 3:
                    continue
                a, b = str(r[0]).upper(), str(r[1]).upper()
                if a in ("KD", "KU"):
                    typ, k = a, r[1]
                elif b in ("KD", "KU"):
                    typ, k = b, r[0]
                else:
                    continue
                ev.append((float(r[2]), "down" if typ == "KD" else "up", str(k).lower(), False))
            if len(ev) >= 20:
                user = f"{source}:" + str(key).split("_")[0]
                samples.append({"lang": "en", "user": user, "question": str(key), "label": lab, "events": ev, "source": source})
    return samples


def keystroke_window_rows(samples: list[dict], warmup_s: float = 60, epsilon: float = float("inf"), rng=None) -> list[dict]:
    """Cắt mọi mẫu thành cửa sổ 2 giây (bỏ cửa sổ không có phím) -> các dòng để dựng DataFrame."""
    rows = []
    for sid, s in enumerate(samples):
        for t, w in enumerate(session_keystroke_windows(s["events"], warmup_s=warmup_s, epsilon=epsilon, rng=rng)):
            if w["keys"] == 0:
                continue
            rows.append({"sample": sid, "t": t, "lang": s["lang"], "user": s["user"], "label": s["label"], **w})
    return rows


# ----------------------------------------------------------------------------- tiến độ và tải file về máy (notebook 02, 03)
def hms(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}g{sec % 3600 // 60:02d}p" if sec >= 3600 else f"{sec // 60}p{sec % 60:02d}s"


def download_to_pc(files: list, zip_name: str, root: Path, enabled: bool = True) -> Path | None:
    """Gói các file (đường dẫn tương đối với `root`) thành `root/tai_ve/<zip_name>` rồi bảo trình duyệt tải về.

    Kaggle không có API tải về máy: ô hiện một liên kết và tự bấm liên kết đó, nên chỉ có tác dụng khi đang mở tab.
    Hỏng thì chỉ báo, không dừng: nhiều giờ huấn luyện không được mất vì một tiện ích.
    """
    import html
    import os
    import time
    import zipfile

    try:
        root = Path(root)
        files = [Path(p) for p in files if Path(p).exists()]
        if not enabled or not files:
            return None
        z = root / "tai_ve" / zip_name
        z.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:   # trọng số và .npz gần như không nén thêm được
            for p in files:
                zf.write(p, p.relative_to(root).as_posix())
        print(f"Đã gói {z} ({z.stat().st_size / 1e6:.1f} MB)")
        if not Path("/kaggle/working").is_dir():
            try:
                from google.colab import files as colab_files
            except ImportError:
                return z
            colab_files.download(str(z))
            return z
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") != "Interactive":   # Save & Run All: không có trình duyệt
            return z
        from IPython.display import HTML, display

        # Liên kết phải tương đối với thư mục notebook thì Kaggle mới mở được. Chờ 2 giây để trang kịp gắn địa chỉ thật.
        # localStorage + hạn 12 giờ: mở lại notebook đã lưu không tải lại lần nữa.
        now, name = int(time.time() * 1000), html.escape(zip_name)
        href = html.escape(os.path.relpath(z, Path.cwd()).replace(os.sep, "/"))
        display(HTML(f'''<a id="eg{now}" href="{href}" download="{name}">Tải {name}</a>
<script>setTimeout(function () {{
  var a = document.getElementById("eg{now}");
  if (!a || Date.now() - {now} > 12 * 3600e3) return;
  try {{ if (localStorage.getItem("eg{now}")) return; localStorage.setItem("eg{now}", "1"); }} catch (e) {{}}
  a.click();
}}, 2000);</script>'''))
        return z
    except Exception as e:  # noqa: BLE001
        print("Không tự tải được", zip_name, "->", repr(e), "- lấy file ở panel Output.")
        return None


class ProgressTable:
    """Bảng tiến độ cập nhật tại chỗ; lỗi hiển thị không bao giờ làm dừng việc đang chạy."""

    def __init__(self, names: list[str], log: Path, unit: str = "phần", eta: bool = False):
        import time

        self.rows = {n: {"state": "chờ", "frac": 0.0, "note": ""} for n in names}
        self.log, self.unit, self.eta, self.t0, self.last = Path(log), unit, eta, time.time(), 0.0
        self.handle = None
        try:
            from IPython.display import HTML, display

            self.handle = display(HTML(self.render()), display_id=True)
        except Exception as e:  # noqa: BLE001
            print("Không hiện được bảng tiến độ:", repr(e))

    def render(self) -> str:
        import html
        import time

        done = sum(r["frac"] for r in self.rows.values()) / max(len(self.rows), 1)
        used = time.time() - self.t0
        cell = "padding:4px 10px;text-align:left"
        out = [f"<b>Tiến độ chung: {done:.0%}</b> ({sum(r['state'] == 'xong' for r in self.rows.values())}/{len(self.rows)} "
               f"{html.escape(self.unit)} xong)"]
        if self.eta and 0 < done < 1:
            out.append(f" · đã {hms(used)} · còn ~{hms(used / done - used)}")
        out.append("<table>")
        for n, r in self.rows.items():
            bar = (f'<div style="width:220px;height:12px;background:#8884;border-radius:6px"><div style="width:{r["frac"]:.1%};'
                   'height:12px;background:#2e7d32;border-radius:6px"></div></div>')
            out.append(f'<tr><td style="{cell}">{html.escape(n)}</td><td style="{cell}">{html.escape(r["state"])}</td>'
                       f'<td style="{cell}">{bar}</td><td style="{cell}">{r["frac"]:.0%}</td>'
                       f'<td style="{cell}">{html.escape(r["note"])}</td></tr>')
        return "".join(out) + "</table>"

    def set(self, name: str, force: bool = True, **kw) -> None:
        import time

        self.rows[name].update(kw)
        if self.handle and (force or time.time() - self.last > 2):   # không vẽ lại ở mọi bước, làm chậm trình duyệt
            self.last = time.time()
            try:
                from IPython.display import HTML

                self.handle.update(HTML(self.render()))
            except Exception as e:  # noqa: BLE001
                self.handle = None
                print("Bảng tiến độ ngừng cập nhật:", repr(e))

    def say(self, line: str) -> None:
        """Một dòng vào log của ô và vào file, để chạy bằng Save & Run All vẫn theo dõi được."""
        import time

        print(line, flush=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + line + "\n")
