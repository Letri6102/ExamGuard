# %% [markdown]
# # 07 · Vệt sáng cố định theo đầu (head-fixed glint)
#
# **Đề xuất riêng của ExamGuard, không có trong bài báo HotMobile '26.**
#
# Một quan sát hình học rất đơn giản:
#
# > Nguồn sáng trong phòng **cố định theo thế giới**. Màn hình AR của kính **cố định theo đầu**.
#
# Khi thí sinh quay đầu, phản xạ của đèn trần / cửa sổ **chạy ngang qua** tròng kính, vì điều kiện phản xạ gương đòi
# hỏi góc tới bằng góc phản xạ — điểm phản xạ phải dịch khi pháp tuyến bề mặt quay. Còn eye glow của màn hình AR,
# cùng vệt sáng do light engine trong càng kính, **ở nguyên vị trí** tương đối với tròng kính, bất kể đầu quay hướng
# nào. Một vệt sáng *đứng yên trong hệ quy chiếu của đầu* là **bất thường về mặt vật lý** nếu không có nguồn sáng
# gắn trên đầu.
#
# ## Cách đo
#
# 1. Mỗi khung: dò mặt, lấy 5 điểm mốc, tính **yaw/pitch bằng đúng công thức production**
#    (`eg_common.head_pose`, bản Python của `frontend/src/monitor/features.ts`) — nên tín hiệu này dùng lại hạ tầng
#    head pose đã có và đã test của ExamGuard, không thêm mô hình mới.
# 2. Tìm các điểm sáng chói (specular blob) trong vùng tròng kính / quanh mắt.
# 3. Chuyển vị trí blob sang **hệ toạ độ gắn đầu**: gốc = trung điểm hai mắt, khử nghiêng (roll), chia cho khoảng
#    cách hai mắt. Đây đúng là phép biến đổi `head_pose` đang dùng bên trong.
# 4. Ghép blob thành **track** qua các khung, rồi hồi quy toạ độ-trong-hệ-đầu theo yaw.
#    **Độ dốc ≈ 0 ⇒ gắn đầu ⇒ đáng nghi. Độ dốc lớn ⇒ gắn thế giới ⇒ bình thường.**
#
# Điểm mạnh: dùng chung đúng thao tác quay đầu với notebook 05 và 06 (không thêm việc gì cho thí sinh), không cần
# nguồn sáng chủ động, và chỉ cần vài con số tính trên máy.
#
# Điểm yếu phải nêu thẳng: **chỉ bắt được khi màn hình AR đang bật**, và bài báo mẫu cho thấy eye glow chỉ xuất hiện
# ở 8–15% khung, nên track sẽ bị **đứt đoạn** — đó là lý do mục 5 lấy *track tốt nhất* chứ không lấy trung bình, và
# là lý do `MIN_YAW_SPAN` phải để thấp.
#
# **Đầu vào:** `scan_*.webm` + `scan_*.json` (chế độ A của `tools/glasses_capture/index.html`) — **cùng dữ liệu với
# notebook 05**, không cần thu thêm.
#
# **Đầu ra:** `glint_tracks.csv`, `glint_clips.csv`, `glint_thresholds.csv` và các hình.

# %%
!pip -q install opencv-python-headless scipy pandas matplotlib tqdm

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
FIG = OUT / "figs_glasses"
FIG.mkdir(parents=True, exist_ok=True)

GLINT_PCTL = 99.3      # phân vị độ sáng trong RoI để coi là điểm chói
GLINT_MIN_AREA = 6     # px, loại nhiễu muối tiêu
GLINT_MAX_AREA = 900   # px, loại cả vùng cháy sáng lớn (không phải vệt điểm)
GATE = 0.09            # bán kính ghép track, tính theo đơn vị "khoảng cách hai mắt"
MIN_TRACK_LEN = 8      # số khung tối thiểu của một track
MIN_YAW_SPAN = 8.0     # độ: track phải trải qua ít nhất bấy nhiêu yaw mới hồi quy được
SEED = 0

# %% [markdown]
# ## 1. Nạp clip quét

# %%
import json

import cv2
import numpy as np
import pandas as pd

scans = []
for j in sorted(RAW.glob("scan_*.json")):
    vid = next((j.with_suffix(e) for e in (".webm", ".mp4", ".mkv") if j.with_suffix(e).exists()), None)
    if vid is None:
        continue
    m = json.loads(j.read_text(encoding="utf-8"))
    scans.append({"video": vid, "clip": vid.stem, "subject": m.get("subject", "?"),
                  "eyewear": m.get("eyewear", "?"), "light": m.get("light", "?"),
                  "ar": m.get("ar_display", "na"), "label": 1 if m.get("eyewear") == "smart" else 0})
print(len(scans), "clip")
assert scans, f"Chưa có clip nào trong {RAW}. Thu bằng chế độ A của tools/glasses_capture/index.html."
display(pd.DataFrame([{k: s[k] for k in ("clip", "subject", "eyewear", "light", "ar", "label")} for s in scans]))


def read_frames(path: Path, max_frames: int = 600) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        import imageio.v3 as iio
        frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in iio.imiter(path, plugin="pyav")][:max_frames]
    return frames

# %% [markdown]
# ## 2. Head pose bằng đúng công thức production, và hệ toạ độ gắn đầu
#
# `eg_common.head_pose` nhận 6 điểm BlazeFace đã chuẩn hoá theo thứ tự *mắt phải, mắt trái, mũi, miệng, tai phải,
# tai trái*. YuNet trả 5 điểm *mắt phải, mắt trái, mũi, khoé miệng phải, khoé miệng trái* — nên lấy trung điểm hai
# khoé miệng làm điểm "miệng". Giữ đúng công thức production là điều kiện để tín hiệu này đưa được vào
# `frontend/src/monitor/` ở giai đoạn 2 mà không phải cài lại lần nữa.

# %%
import math
import urllib.request

from eg_common import head_pose

YUNET = Path("/content/face_detection_yunet_2023mar.onnx")
if not YUNET.exists():
    urllib.request.urlretrieve(
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        YUNET)
face_det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.55)


def landmarks(img: np.ndarray):
    """-> (kps5 px, yaw, pitch) của mặt lớn nhất, hoặc None."""
    h, w = img.shape[:2]
    face_det.setInputSize((w, h))
    _, faces = face_det.detect(img)
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    k = f[4:14].reshape(5, 2).astype(float)
    mouth = (k[3] + k[4]) / 2
    norm = [[k[0][0] / w, k[0][1] / h], [k[1][0] / w, k[1][1] / h], [k[2][0] / w, k[2][1] / h],
            [mouth[0] / w, mouth[1] / h]]
    yaw, pitch = head_pose(norm)
    return k, yaw, pitch


def head_frame(p: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Đưa điểm ảnh p sang hệ gắn đầu: gốc = trung điểm hai mắt, khử roll, chia khoảng hai mắt.
    Cùng phép biến đổi `rot()` bên trong eg_common.head_pose."""
    re, le = kps[0], kps[1]
    mid = (re + le) / 2
    eye = max(float(np.hypot(*(le - re))), 1e-6)
    roll = math.atan2(le[1] - re[1], le[0] - re[0])
    c, s = math.cos(-roll), math.sin(-roll)
    d = p - mid
    return np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c]) / eye

# %% [markdown]
# ## 3. Tìm điểm chói trong vùng tròng kính
# Ngưỡng theo **phân vị trong RoI** (không phải ngưỡng cứng) để không phụ thuộc độ sáng tuyệt đối của phòng.
# Chỉ giữ blob nhỏ gọn: vệt phản xạ điểm, không phải cả vùng má bị cháy sáng.

# %%
def glints(img: np.ndarray, kps: np.ndarray) -> list[dict]:
    h, w = img.shape[:2]
    re, le = kps[0], kps[1]
    mid = (re + le) / 2
    d = max(float(np.hypot(*(le - re))), 4.0)
    x0, y0 = int(max(0, mid[0] - 1.5 * d)), int(max(0, mid[1] - 0.7 * d))
    x1, y1 = int(min(w, mid[0] + 1.5 * d)), int(min(h, mid[1] + 0.7 * d))
    roi = img[y0:y1, x0:x1]
    if roi.size < 400:
        return []
    v = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = float(np.percentile(v, GLINT_PCTL))
    if thr < 90:                       # RoI không có điểm chói nào thực sự
        return []
    bw = (v >= thr).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (GLINT_MIN_AREA <= area <= GLINT_MAX_AREA):
            continue
        px = np.array([cents[i][0] + x0, cents[i][1] + y0])
        m = lab == i
        bgr = roi[m].mean(axis=0)
        out.append({"px": px, "hf": head_frame(px, kps), "area": area,
                    "bgr": [round(float(c), 1) for c in bgr],
                    "sat": round(float(cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0, 1]), 1)})
    return out

# %% [markdown]
# ## 4. Ghép thành track và hồi quy theo yaw
#
# Ghép tham lam theo khoảng cách gần nhất trong **hệ gắn đầu** (không phải trong hệ ảnh — trong hệ ảnh thì mọi thứ
# dịch theo đầu nên không phân biệt được gì). Mỗi track: hồi quy `x` trong hệ đầu theo `yaw`.
#
# | | độ dốc `|dx/dyaw|` | nghĩa |
# |---|---|---|
# | Phản xạ đèn trần, cửa sổ | **lớn** | gắn thế giới — bình thường |
# | Eye glow / light engine của kính | **≈ 0** | gắn đầu — đáng nghi |

# %%
from tqdm.auto import tqdm


def track_clip(frames: list[np.ndarray]) -> list[list[dict]]:
    tracks: list[list[dict]] = []
    active: list[int] = []
    for fi, img in enumerate(frames):
        lm = landmarks(img)
        if lm is None:
            active = []
            continue
        kps, yaw, pitch = lm
        obs = glints(img, kps)
        for o in obs:
            o.update(frame=fi, yaw=yaw, pitch=pitch)
        used = set()
        still = []
        for ti in active:
            last = tracks[ti][-1]
            best, bd = None, GATE
            for k, o in enumerate(obs):
                if k in used:
                    continue
                dist = float(np.hypot(*(o["hf"] - last["hf"])))
                if dist < bd:
                    best, bd = k, dist
            if best is not None:
                used.add(best)
                tracks[ti].append(obs[best])
                still.append(ti)
        for k, o in enumerate(obs):
            if k not in used:
                tracks.append([o])
                still.append(len(tracks) - 1)
        active = still
    return tracks


def track_rows(clip: str, tracks: list[list[dict]]) -> list[dict]:
    rows = []
    for ti, tr in enumerate(tracks):
        if len(tr) < MIN_TRACK_LEN:
            continue
        yaw = np.array([o["yaw"] for o in tr], float)
        x = np.array([o["hf"][0] for o in tr], float)
        y = np.array([o["hf"][1] for o in tr], float)
        span = float(yaw.max() - yaw.min())
        if span < MIN_YAW_SPAN:
            continue
        slope, intercept = np.polyfit(yaw, x, 1)
        pred = slope * yaw + intercept
        ss_tot = float(((x - x.mean()) ** 2).sum())
        r2 = float(1 - ((x - pred) ** 2).sum() / ss_tot) if ss_tot > 1e-12 else 0.0
        rows.append({"clip": clip, "track": ti, "n": len(tr), "yaw_span_deg": round(span, 2),
                     "slope_x_per_deg": round(float(slope), 6), "abs_slope": round(abs(float(slope)), 6),
                     "r2": round(r2, 4), "x_std": round(float(x.std()), 5), "y_std": round(float(y.std()), 5),
                     "area_mean": round(float(np.mean([o["area"] for o in tr])), 1),
                     "sat_mean": round(float(np.mean([o["sat"] for o in tr])), 1)})
    return rows


all_rows, tracks_by_clip = [], {}
for s in tqdm(scans, desc="clip"):
    tr = track_clip(read_frames(s["video"]))
    tracks_by_clip[s["clip"]] = tr
    all_rows += track_rows(s["clip"], tr)

tracks_df = pd.DataFrame(all_rows)
meta_df = pd.DataFrame([{k: s[k] for k in ("clip", "subject", "eyewear", "light", "ar", "label")} for s in scans])
tracks_df = tracks_df.merge(meta_df, on="clip", how="left") if len(tracks_df) else tracks_df
tracks_df.to_csv(OUT / "glint_tracks.csv", index=False)
print(len(tracks_df), "track dùng được")
tracks_df.sort_values("abs_slope").head(12)

# %% [markdown]
# ## 5. Tổng hợp lên mức clip
#
# Đặc trưng của clip = **độ dốc nhỏ nhất** trong các track đủ điều kiện, không phải trung bình: ta đang tìm *có hay
# không* một vệt sáng gắn đầu, giữa rất nhiều vệt gắn thế giới. Một track gắn đầu là đủ.

# %%
if len(tracks_df):
    per_clip = (tracks_df.groupby(["clip", "subject", "eyewear", "light", "ar", "label"], as_index=False)
                .agg(n_tracks=("track", "size"), min_abs_slope=("abs_slope", "min"),
                     median_abs_slope=("abs_slope", "median"), max_yaw_span=("yaw_span_deg", "max")))
    per_clip.to_csv(OUT / "glint_clips.csv", index=False)
    display(per_clip)
else:
    per_clip = pd.DataFrame()
    print("Không có track nào đủ điều kiện — kiểm tra lại: đầu có quay đủ rộng không, RoI có điểm chói không, "
          f"và thử hạ GLINT_PCTL (hiện {GLINT_PCTL}) hoặc MIN_YAW_SPAN (hiện {MIN_YAW_SPAN}).")

# %% [markdown]
# ## 6. Ngưỡng từ dữ liệu negative
#
# Ở đây **giá trị THẤP là đáng nghi**, nên ngưỡng lấy ở **phân vị 1%** của negative ⇒ FP mục tiêu 1%:
# clip bị báo khi `min_abs_slope < ngưỡng`.

# %%
import matplotlib.pyplot as plt

thresholds = {}
if len(per_clip):
    negc = per_clip[per_clip.label == 0]
    if len(negc):
        thr = float(np.quantile(negc.min_abs_slope, 0.01))
        thresholds = {"min_abs_slope_p1": round(thr, 6), "n_neg_clip": int(len(negc)),
                      "neg_median": round(float(negc.min_abs_slope.median()), 6)}
        print("Ngưỡng (FP mục tiêu 1%):", json.dumps(thresholds, ensure_ascii=False))
        pd.Series(thresholds).to_csv(OUT / "glint_thresholds.csv")

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
        axes[0].hist(negc.min_abs_slope, bins=24, color="#5b8cff")
        axes[0].axvline(thr, color="#e05a5a", ls="--", label="p1 = ngưỡng")
        axes[0].set_xlabel("min |dx/dyaw| trong hệ gắn đầu (đơn vị khoảng hai mắt / độ)")
        axes[0].set_ylabel("số clip"); axes[0].set_title("Negative: vệt sáng đều GẮN THẾ GIỚI"); axes[0].legend()

        tn = tracks_df[tracks_df.label == 0]
        axes[1].scatter(tn.yaw_span_deg, tn.abs_slope, s=14, alpha=.6, color="#5b8cff")
        axes[1].axhline(thr, color="#e05a5a", ls="--")
        axes[1].set_xlabel("độ trải yaw của track (độ)"); axes[1].set_ylabel("|dx/dyaw|")
        axes[1].set_title("Từng track (negative)")
        fig.tight_layout(); fig.savefig(FIG / "glint_negative_slopes.png", dpi=150); plt.show()

        by = negc.groupby(["eyewear", "light"]).agg(
            n=("min_abs_slope", "size"), min_abs_slope_median=("min_abs_slope", "median"),
            fp=("min_abs_slope", lambda v: float((v < thr).mean()))).round(5)
        display(by)
        by.to_csv(OUT / "glint_fp_by_group.csv")

# %% [markdown]
# ## 7. Xem mắt: quỹ đạo vệt sáng trong hệ gắn đầu
# Với negative, mọi đường phải **nghiêng** (vệt chạy khi đầu quay). Một đường **nằm ngang** là dấu hiệu nguồn sáng
# gắn trên đầu — tức là cái ta đi tìm.

# %%
# chú ý: phải dùng per_clip["clip"], vì per_clip.clip là phương thức DataFrame.clip
show = (per_clip.sort_values("min_abs_slope")["clip"].head(4).tolist() if len(per_clip) else [])
for clip in show:
    rows = {r["track"]: r for r in track_rows(clip, tracks_by_clip.get(clip, []))}
    if not rows:
        continue
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for ti, r in sorted(rows.items(), key=lambda kv: kv[1]["abs_slope"])[:8]:
        t = tracks_by_clip[clip][ti]
        ax.plot([o["yaw"] for o in t], [o["hf"][0] for o in t], ".-", ms=4, lw=1,
                label=f"track {ti}: |slope|={r['abs_slope']:.4f}")
    ax.set_xlabel("yaw của đầu (độ)"); ax.set_ylabel("x của vệt sáng trong hệ gắn đầu")
    ax.set_title(clip, fontsize=9); ax.grid(alpha=.25)
    ax.legend(fontsize=7, loc="best"); fig.tight_layout()
    fig.savefig(FIG / f"glint_tracks_{clip}.png", dpi=140); plt.show()

# %% [markdown]
# ## 8. Kết luận cần ghi vào bài
#
# Điền sau khi chạy:
#
# - ___ clip negative, ___ track đủ điều kiện (≥ `MIN_TRACK_LEN` khung và ≥ `MIN_YAW_SPAN`° trải yaw).
# - `min_abs_slope` của negative: trung vị ___, phân vị 1% = ___ → ngưỡng ở FP 1%.
# - Khẳng định hình học cần kiểm chứng: **không có** track negative nào có độ dốc ≈ 0. Nếu có, nêu nguyên nhân
#   (nguồn sáng ở rất xa và gần trùng trục quay, hay blob bị ghép sai qua các khung).
# - Giới hạn phải nêu:
#   1. chỉ phát hiện được khi màn hình AR **đang bật** (bù lại bằng notebook 06, hoạt động cả khi tắt);
#   2. cần ít nhất một lần quay đầu ≥ `MIN_YAW_SPAN`° — ở ExamGuard thì precheck có, giữa giờ phải chủ động yêu cầu;
#   3. eye glow chỉ xuất hiện ở ~8–15% khung (số của bài báo mẫu) nên track bị đứt đoạn, đây là nguồn bỏ sót chính;
#   4. chưa có mẫu positive nên notebook **không** báo cáo detection rate.
#
# Giai đoạn 1 (khi có kính): thu scan với màn hình AR **bật**, chạy lại — `label=1` tự gán từ `eyewear="smart"`,
# và `per_clip` sẽ có cột positive để tính detection rate. Khi đó vẽ ROC chung của ba notebook 05 / 06 / 07 trên
# **cùng một dataset** để so sánh công bằng.
