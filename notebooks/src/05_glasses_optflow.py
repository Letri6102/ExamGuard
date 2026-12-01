# %% [markdown]
# # 05 · Tái lập pipeline quang học của bài báo HotMobile '26 và đo báo nhầm
#
# Tái lập **Ye, Hu, Gorlatova — "No Guide, No Cheat: Detecting Smart Glasses via AR Optical Signatures"**,
# HotMobile '26, DOI `10.1145/3789514.3792055` (CC BY 4.0):
#
# ```
# quét quanh đầu  →  SAM 2.1 tách mặt nạ tròng kính  →  RAFT optical flow trong RoI
#                 →  K-means + silhouette  →  ≥ 2 cụm ⇒ "fragmentation" ⇒ kính AI
# ```
#
# **Bài báo không công bố code, không công bố dữ liệu, và KHÔNG CÓ BƯỚC HUẤN LUYỆN NÀO.** SAM 2.1 và RAFT đều là
# mô hình pretrained dùng zero-shot; K-means không học tham số. Vì vậy notebook này là **tái lập pipeline suy luận**,
# không phải huấn luyện lại. Không có mô hình nào để xuất ONNX.
#
# ## Notebook này tái lập được gì
#
# | | |
# |---|---|
# | Chạy đúng pipeline trên dữ liệu của mình | **Được** |
# | Tái lập con số 80% detection / 25% FP của bài báo | **Không** — thiếu 180 clip gốc, thiếu phần cứng kính AI, và bài báo bỏ trống 6 lựa chọn thiết kế (mục 4) |
# | Đo **báo nhầm (false positive) trên người thật** | **Được, không cần kính AI** — đây là mục tiêu chính của giai đoạn 0 |
#
# Bài báo chỉ thử trên **ma-nơ-canh và mặt nạ in 3D**, và tự nêu rằng đánh giá tương lai nên dùng mô hình mặt gần
# giải phẫu người thật hơn. Notebook này làm đúng việc đó, nên con số FP ở đây **không so sánh trực tiếp** được với
# 25% của bài báo — nó là một phép đo khác, trên phân bố khó hơn.
#
# **Đầu vào:** file `scan_*.webm` + `scan_*.json` do `tools/glasses_capture/index.html` thu, đặt trong
# `MyDrive/examguard/glasses_raw/`.
#
# **Đầu ra:** `glasses_optflow_frames.csv`, `glasses_optflow_clips.csv`, `glasses_optflow_fp.csv` và các hình.
#
# Thời gian: ~2–4 phút mỗi clip 20 giây trên GPU T4 (SAM 2.1 small từng khung là phần tốn nhất).

# %%
!pip -q install "torch" "torchvision" scikit-learn opencv-python-headless pandas matplotlib tqdm
!pip -q install "git+https://github.com/facebookresearch/sam2.git" || echo "SAM 2 không cài được -> notebook tự chuyển sang MASK_MODE='box'"

# %%
from pathlib import Path

OUT = Path("/content/examguard")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/examguard")
except Exception as e:
    print("Không mount được Drive:", e)
OUT.mkdir(parents=True, exist_ok=True)
RAW = OUT / "glasses_raw"
RAW.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figs_glasses"
FIG.mkdir(parents=True, exist_ok=True)

# ---- 6 lựa chọn bài báo BỎ TRỐNG, ở đây phơi ra thành tham số (xem mục 4 của notebook) ----
MASK_MODE = "sam"          # "sam" = SAM 2.1 small với box prompt từ YuNet | "box" = chỉ dùng box (suy giảm)
FEATURE_MODE = "uv"        # "uv" = vector flow thô | "uv_xy" = thêm toạ độ | "hsv" = màu của ảnh flow
K_RANGE = (2, 3, 4, 5)     # các k thử cho K-means
SIL_MIN = 0.55             # silhouette tối thiểu để coi là "cụm phân biệt"
MIN_CLUSTER_FRAC = 0.08    # cụm nhỏ nhất phải chiếm ≥ tỉ lệ này diện tích RoI, nếu không thì là nhiễu
FRAME_STRIDE = 2           # cặp khung (t, t+STRIDE)
MIN_FLOW_MAG = 0.35        # px: RoI gần như bất động -> flow không xác định -> bỏ khung
CLIP_FRAC = 0.05           # tỉ lệ khung có fragmentation để kết luận cả clip là kính AI

MAX_PIXELS = 3000          # lấy mẫu pixel trong RoI trước khi cụm (tốc độ)
SEED = 0

# %% [markdown]
# ## 1. Nạp clip quét và siêu dữ liệu
# Mỗi clip đi kèm một `.json` ghi mã người tham gia (giả danh), loại mắt kính, điều kiện đèn, trạng thái màn hình AR,
# và các mốc thời gian của hiệu lệnh quay đầu.

# %%
import json

import cv2
import numpy as np
import pandas as pd

scans = []
for j in sorted(RAW.glob("scan_*.json")):
    vid = next((j.with_suffix(ext) for ext in (".webm", ".mp4", ".mkv") if j.with_suffix(ext).exists()), None)
    if vid is None:
        print("Thiếu video cho", j.name)
        continue
    m = json.loads(j.read_text(encoding="utf-8"))
    scans.append({"video": vid, "meta": m, "clip": vid.stem,
                  "eyewear": m.get("eyewear", "?"), "light": m.get("light", "?"),
                  "subject": m.get("subject", "?"), "ar": m.get("ar_display", "na"),
                  "label": 1 if m.get("eyewear") == "smart" else 0})
print(f"{len(scans)} clip")
if scans:
    display(pd.DataFrame([{k: s[k] for k in ("clip", "subject", "eyewear", "light", "ar", "label")} for s in scans]))
assert scans, f"Chưa có clip nào trong {RAW}. Thu bằng tools/glasses_capture/index.html rồi chép vào đây."


def read_frames(path: Path, max_frames: int = 600) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:  # một số bản OpenCV không đọc được VP9
        import imageio.v3 as iio
        frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in iio.imiter(path, plugin="pyav")][:max_frames]
    return frames

# %% [markdown]
# ## 2. Mặt nạ vùng tròng kính
#
# Bài báo chỉ nói "mặt nạ kính được sinh ra bằng SAM" mà **không nói prompt bằng gì** — SAM 2.1 bắt buộc phải có
# prompt (điểm / box / text). Ở đây: dò mặt bằng **YuNet** (OpenCV Zoo, MIT — cùng mô hình notebook 02 dùng),
# lấy 5 điểm mốc, dựng box quanh vùng hai mắt, rồi dùng box đó làm prompt cho SAM.
#
# Đây là một trong những chỗ chắc chắn lệch với bài báo. `MASK_MODE="box"` cho đường lùi khi không cài được SAM:
# dùng thẳng box làm mặt nạ, kém hơn vì lẫn da và lông mi vào RoI.

# %%
import urllib.request

YUNET = Path("/content/face_detection_yunet_2023mar.onnx")
if not YUNET.exists():
    urllib.request.urlretrieve(
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        YUNET)
face_det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.55)


def detect_face(img: np.ndarray):
    """-> (box 4, kps 5×2) của mặt lớn nhất, hoặc None. YuNet kps: mắt phải, mắt trái, mũi, khoé miệng phải, trái."""
    h, w = img.shape[:2]
    face_det.setInputSize((w, h))
    _, faces = face_det.detect(img)
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    return f[:4].astype(float), f[4:14].reshape(5, 2).astype(float)


def lens_box(kps, shape) -> tuple[int, int, int, int]:
    """Box quanh vùng tròng kính, suy từ hai mắt. Rộng 2.6× khoảng hai mắt, cao 1.1×."""
    h, w = shape[:2]
    re, le = kps[0], kps[1]
    mid = (re + le) / 2
    d = max(float(np.hypot(*(le - re))), 4.0)
    bw, bh = 2.6 * d, 1.1 * d
    x0, y0 = mid[0] - bw / 2, mid[1] - bh / 2
    return (int(max(0, x0)), int(max(0, y0)), int(min(w, x0 + bw)), int(min(h, y0 + bh)))


sam = None
if MASK_MODE == "sam":
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-small")
        print("SAM 2.1 small đã nạp")
    except Exception as e:
        print("Không nạp được SAM 2.1 (%s) -> MASK_MODE='box'" % e)
        MASK_MODE = "box"


def glasses_mask(img_bgr: np.ndarray, box) -> np.ndarray:
    """-> mặt nạ bool cùng kích thước ảnh, True ở vùng tròng kính."""
    x0, y0, x1, y1 = box
    box_mask = np.zeros(img_bgr.shape[:2], bool)
    box_mask[y0:y1, x0:x1] = True
    if MASK_MODE == "box" or sam is None:
        return box_mask
    sam.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    masks, scores, _ = sam.predict(box=np.array([x0, y0, x1, y1], np.float32)[None], multimask_output=True)
    masks = np.asarray(masks).reshape(-1, *img_bgr.shape[:2])
    best = masks[int(np.argmax(np.asarray(scores).reshape(-1)))].astype(bool) & box_mask
    return best if best.sum() >= 200 else box_mask  # SAM trượt -> lùi về box

# %% [markdown]
# ## 3. Optical flow bằng RAFT
#
# Bài báo dùng RAFT huấn luyện trên **FlyingChairs**. Trọng số của `torchvision` huấn luyện trên
# **Chairs + Things** (`C_T_V2`) — **lệch nhẹ so với bài báo**, phải nêu trong phần hạn chế. Muốn đúng y bài báo thì
# tải checkpoint `raft-chairs.pth` của `princeton-vl/RAFT`.
#
# Flow được tính trên một crop có đệm quanh vùng tròng kính (nhanh hơn chạy cả ảnh), rồi mới áp mặt nạ.

# %%
import torch
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_w = Raft_Small_Weights.C_T_V2
raft = raft_small(weights=_w, progress=True).to(DEV).eval()
_tf = _w.transforms()
print("RAFT trên", DEV, "| trọng số", _w)


def pad8(n: int) -> int:
    return int(np.ceil(n / 8) * 8)


@torch.inference_mode()
def flow_pair(a: np.ndarray, b: np.ndarray, box, pad: float = 0.35) -> tuple[np.ndarray, tuple]:
    """-> (flow HxWx2 của crop, crop box). Crop nới `pad` quanh box tròng kính."""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    cx0, cy0 = int(max(0, x0 - dx)), int(max(0, y0 - dy))
    cx1, cy1 = int(min(w, x1 + dx)), int(min(h, y1 + dy))
    ca, cb = a[cy0:cy1, cx0:cx1], b[cy0:cy1, cx0:cx1]
    ch, cw = ca.shape[:2]
    th, tw = max(pad8(ch), 64), max(pad8(cw), 64)
    ra = cv2.resize(ca, (tw, th)); rb = cv2.resize(cb, (tw, th))
    t = lambda im: torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None]  # noqa: E731
    ta, tb = _tf(t(ra), t(rb))
    fl = raft(ta.to(DEV), tb.to(DEV))[-1][0].permute(1, 2, 0).cpu().numpy()
    fl = cv2.resize(fl, (cw, ch))
    fl[..., 0] *= cw / tw; fl[..., 1] *= ch / th   # trả về thang pixel của crop
    return fl, (cx0, cy0, cx1, cy1)


def flow_rgb(fl: np.ndarray) -> np.ndarray:
    """Biểu diễn màu quy ước: hue = hướng, value = độ lớn (Figure 3 của bài báo)."""
    mag, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1])
    hsv = np.zeros((*fl.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

# %% [markdown]
# ## 4. Fragmentation: K-means + silhouette
#
# Lập luận của bài báo: eye glow / rainbow pattern xuất hiện rồi tắt trong vài khung ⇒ vi phạm **giả định hằng độ
# sáng** `I(x,y,t) = I(x+Δx, y+Δy, t+Δt)` ⇒ sinh số hạng dư độ sáng ⇒ các mảng màu lạ (fragmentation) giữa vùng flow
# vốn đồng màu. Nếu có ≥ 2 cụm phân biệt trong RoI ⇒ kết luận là kính AI.
#
# **Những gì bài báo không nói, phải tự quyết (cấu hình ở ô 2):**
#
# | # | Chỗ bỏ trống | Tham số |
# |---|---|---|
# | 1 | Cụm trên đặc trưng gì? Vector `(u,v)`? Có toạ độ? Hay màu của ảnh flow? | `FEATURE_MODE` |
# | 2 | Thử k trong khoảng nào? (silhouette không định nghĩa được ở k=1) | `K_RANGE` |
# | 3 | "Cụm phân biệt" là gì? Ngưỡng silhouette? Diện tích tối thiểu? | `SIL_MIN`, `MIN_CLUSTER_FRAC` |
# | 4 | Cặp khung nào — liên tiếp hay bỏ khung? | `FRAME_STRIDE` |
# | 5 | Tổng hợp khung → clip ra sao? | `CLIP_FRAC` |
# | 6 | SAM được prompt bằng gì? | mục 2 |
#
# Thêm một tham số bài báo không nhắc: khi đầu gần như bất động thì flow ≈ 0 ở mọi pixel, cụm chỉ còn là nhiễu —
# `MIN_FLOW_MAG` bỏ những khung đó. Không có cửa này thì FP tăng vọt một cách vô nghĩa.
#
# `CLIP_FRAC` là tham số **quan trọng nhất và bài báo không công bố**: rainbow pattern chỉ xuất hiện ở 1,7–21% khung,
# nên chính lựa chọn này quyết định toàn bộ trade-off detection/FP. Mục 6 quét nó thay vì chọn cứng một giá trị.

# %%
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(SEED)


def frag_features(fl: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(ys) < 200:
        return None
    if len(ys) > MAX_PIXELS:
        sel = rng.choice(len(ys), MAX_PIXELS, replace=False)
        ys, xs = ys[sel], xs[sel]
    u, v = fl[ys, xs, 0], fl[ys, xs, 1]
    if FEATURE_MODE == "uv":
        X = np.stack([u, v], 1)
    elif FEATURE_MODE == "uv_xy":
        X = np.stack([u, v, xs.astype(float), ys.astype(float)], 1)
    elif FEATURE_MODE == "hsv":
        rgb = flow_rgb(fl)[ys, xs].astype(float)
        hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        hrad = hsv[:, 0] * np.pi / 90
        X = np.stack([np.cos(hrad) * hsv[:, 1] / 255, np.sin(hrad) * hsv[:, 1] / 255, hsv[:, 2] / 255], 1)
    else:
        raise ValueError(FEATURE_MODE)
    return StandardScaler().fit_transform(X)


def fragmentation(fl: np.ndarray, mask: np.ndarray) -> dict:
    """-> {sil, k, min_frac, frag, mag} cho một cặp khung. frag=1 khi có ≥2 cụm phân biệt."""
    mag = float(np.median(np.hypot(fl[..., 0], fl[..., 1])[mask])) if mask.any() else 0.0
    out = {"sil": 0.0, "k": 1, "min_frac": 0.0, "frag": 0, "mag": round(mag, 3), "skipped": 0}
    if mag < MIN_FLOW_MAG:
        out["skipped"] = 1          # RoI bất động: flow không xác định, không kết luận
        return out
    X = frag_features(fl, mask)
    if X is None:
        out["skipped"] = 1
        return out
    best = (-1.0, 1, 0.0)
    for k in K_RANGE:
        if k >= len(X):
            continue
        lab = KMeans(k, n_init=4, random_state=SEED).fit_predict(X)
        if len(np.unique(lab)) < 2:
            continue
        s = float(silhouette_score(X, lab, sample_size=min(1500, len(X)), random_state=SEED))
        frac = float(np.bincount(lab, minlength=k).min() / len(lab))
        if s > best[0]:
            best = (s, k, frac)
    out.update(sil=round(best[0], 4), k=best[1], min_frac=round(best[2], 4))
    out["frag"] = int(best[0] >= SIL_MIN and best[2] >= MIN_CLUSTER_FRAC)
    return out

# %% [markdown]
# ## 5. Chạy toàn bộ clip

# %%
from tqdm.auto import tqdm

rows = []
preview = {}
for s in tqdm(scans, desc="clip"):
    frames = read_frames(s["video"])
    for i in range(0, len(frames) - FRAME_STRIDE, FRAME_STRIDE):
        a, b = frames[i], frames[i + FRAME_STRIDE]
        det = detect_face(a)
        if det is None:
            rows.append({"clip": s["clip"], "i": i, "no_face": 1, "frag": 0, "skipped": 1, "sil": 0.0,
                         "k": 1, "min_frac": 0.0, "mag": 0.0})
            continue
        box = lens_box(det[1], a.shape)
        fl, crop = flow_pair(a, b, box)
        m_full = glasses_mask(a, box)
        cx0, cy0, cx1, cy1 = crop
        m = m_full[cy0:cy1, cx0:cx1]
        r = fragmentation(fl, m)
        rows.append({"clip": s["clip"], "i": i, "no_face": 0, **r})
        if r["frag"] and s["clip"] not in preview:
            preview[s["clip"]] = (a[cy0:cy1, cx0:cx1].copy(), flow_rgb(fl), m.copy(), r)

frames_df = pd.DataFrame(rows)
meta_df = pd.DataFrame([{k: s[k] for k in ("clip", "subject", "eyewear", "light", "ar", "label")} for s in scans])
frames_df = frames_df.merge(meta_df, on="clip", how="left")
frames_df.to_csv(OUT / "glasses_optflow_frames.csv", index=False)
print(len(frames_df), "cặp khung |", int(frames_df.skipped.sum()), "bị bỏ (bất động/không thấy mặt)")
frames_df.head()

# %% [markdown]
# ## 6. Tổng hợp lên mức clip và quét ngưỡng
#
# Vì bài báo không công bố luật tổng hợp, ta **quét** nó: với mỗi `(SIL_MIN, CLIP_FRAC)` tính tỉ lệ clip bị kết luận
# là kính AI. Trên dữ liệu toàn negative của giai đoạn 0, con số đó **chính là false positive rate**.

# %%
import matplotlib.pyplot as plt

judged = frames_df[frames_df.skipped == 0]
per_clip = (judged.groupby(["clip", "eyewear", "light", "subject", "label"])
            .agg(n=("frag", "size"), frag_frac=("frag", "mean"), sil_p95=("sil", lambda x: float(np.percentile(x, 95))))
            .reset_index())
per_clip["predict"] = (per_clip.frag_frac >= CLIP_FRAC).astype(int)
per_clip.to_csv(OUT / "glasses_optflow_clips.csv", index=False)
display(per_clip)

sweep = []
for sil_min in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
    f = judged.assign(frag=((judged.sil >= sil_min) & (judged.min_frac >= MIN_CLUSTER_FRAC)).astype(int))
    g = f.groupby(["clip", "label"], as_index=False).frag.mean()
    for clip_frac in (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
        pred = g.frag >= clip_frac
        neg, pos = g.label == 0, g.label == 1
        sweep.append({"sil_min": sil_min, "clip_frac": clip_frac,
                      "fp_rate": round(float(pred[neg].mean()), 4) if neg.any() else np.nan,
                      "detect_rate": round(float(pred[pos].mean()), 4) if pos.any() else np.nan,
                      "n_neg": int(neg.sum()), "n_pos": int(pos.sum())})
sweep_df = pd.DataFrame(sweep)
sweep_df.to_csv(OUT / "glasses_optflow_fp.csv", index=False)

piv = sweep_df.pivot(index="sil_min", columns="clip_frac", values="fp_rate")
fig, ax = plt.subplots(figsize=(7, 3.6))
im = ax.imshow(piv.values, cmap="magma", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
ax.set_yticks(range(len(piv.index)), [f"{r:g}" for r in piv.index])
ax.set_xlabel("CLIP_FRAC (tỉ lệ khung có fragmentation)"); ax.set_ylabel("SIL_MIN")
ax.set_title("Báo nhầm trên clip negative (kính thường / không kính)")
for (i, j), val in np.ndenumerate(piv.values):
    if np.isfinite(val):
        ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                color="w" if val > .5 else "k", fontsize=9)
fig.colorbar(im, label="FP rate"); fig.tight_layout()
fig.savefig(FIG / "optflow_fp_sweep.png", dpi=150)
plt.show()
sweep_df[sweep_df.sil_min == SIL_MIN]

# %% [markdown]
# ## 7. Báo nhầm tách theo nhóm — điều kiện để được triển khai
#
# FP cao của phương pháp này đánh **trúng riêng người đeo kính thuốc**. Không tách được FP theo nhóm thì không được
# đưa tín hiệu này vào chấm rủi ro. Cùng tinh thần với thống kê C5 (công bằng theo hạng máy) đã có trên trang giám thị.

# %%
if len(per_clip):
    by_eyewear = per_clip[per_clip.label == 0].groupby("eyewear").agg(
        n_clip=("predict", "size"), fp_rate=("predict", "mean"), frag_frac_mean=("frag_frac", "mean")).round(4)
    by_light = per_clip[per_clip.label == 0].groupby("light").agg(
        n_clip=("predict", "size"), fp_rate=("predict", "mean"), frag_frac_mean=("frag_frac", "mean")).round(4)
    display(by_eyewear, by_light)
    by_eyewear.to_csv(OUT / "glasses_optflow_fp_by_eyewear.csv")
    by_light.to_csv(OUT / "glasses_optflow_fp_by_light.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, tab, title in ((axes[0], by_eyewear, "theo loại mắt kính"), (axes[1], by_light, "theo điều kiện đèn")):
        ax.bar(tab.index.astype(str), tab.fp_rate.values, color="#5b8cff")
        ax.set_ylim(0, 1); ax.set_ylabel("FP rate"); ax.set_title(f"Báo nhầm {title}")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(FIG / "optflow_fp_groups.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Xem mắt: khung nào bị coi là fragmentation và vì sao
# Với dữ liệu negative, mỗi hình dưới đây là **một lần báo nhầm**. Xem để biết nguồn gốc: phản xạ đèn trần trên tròng
# kính, lông mi, hay mặt nạ SAM ăn vào da.

# %%
for clip, (crop, frgb, m, r) in list(preview.items())[:6]:
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
    axes[0].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); axes[0].set_title("khung gốc (crop)")
    axes[1].imshow(frgb); axes[1].set_title("optical flow (hue=hướng)")
    ov = frgb.copy(); ov[~m] = (ov[~m] * 0.25).astype(np.uint8)
    axes[2].imshow(ov); axes[2].set_title(f"RoI · sil={r['sil']:.2f} k={r['k']}")
    for a in axes:
        a.axis("off")
    fig.suptitle(clip, fontsize=9); fig.tight_layout()
    fig.savefig(FIG / f"optflow_case_{clip}.png", dpi=130); plt.show()

# %% [markdown]
# ## 9. Kết luận cần ghi vào bài
#
# Điền sau khi chạy:
#
# - Số clip negative: ___ (___ người, ___ loại mắt kính, ___ điều kiện đèn), tất cả trên **người thật**.
# - Báo nhầm ở cấu hình gần bài báo nhất (`SIL_MIN`, `CLIP_FRAC` mặc định ô 2): **___%**.
# - So với 25% bài báo báo trên ma-nơ-canh/mặt nạ in 3D: ___. **Không phải so sánh trực tiếp** — khác phân bố
#   (người thật, da có phản xạ thứ cấp, có lông mi, có chuyển động vi mô), khác thiết bị thu (webcam thay vì
#   iPhone 17 Pro), khác trọng số RAFT (C+T thay vì chỉ FlyingChairs), và khác 6 lựa chọn ở mục 4.
# - Báo nhầm cao nhất ở nhóm: ___ → nêu rõ nguy cơ phân biệt đối xử với người đeo kính thuốc.
# - Giới hạn phải nêu: chưa có mẫu positive nào (chưa có phần cứng kính AI) nên notebook này **không** báo cáo
#   detection rate. Mọi ô `detect_rate` còn trống cho tới giai đoạn 1.
#
# Giai đoạn 1 (khi có kính): thu positive cùng người / cùng đèn / cùng webcam, chạy lại ô 5–6 — `sweep_df` sẽ tự điền
# `detect_rate` và khi đó mới vẽ được ROC so sánh với notebook 06 và 07.
