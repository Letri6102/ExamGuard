# %% [markdown]
# # 06 · Thăm dò quang học chủ động bằng chính màn hình thí sinh
#
# **Đề xuất riêng của ExamGuard, không có trong bài báo HotMobile '26.**
#
# Bài báo mẫu phải chịu đựng ánh đèn trần *không biết trước* — và đó chính là nguồn gốc 25% báo nhầm của họ:
# tròng kính thường bóng, phản xạ đèn cũng vi phạm giả định hằng độ sáng. Nhưng trong một kỳ thi trực tuyến,
# **ta sở hữu nguồn sáng**: màn hình laptop là nguồn lập trình được, biết trước phổ, biết trước vị trí, biết trước
# thời điểm bật/tắt. Khai thác điều đó thì phân chia *phản chiếu gương* và *nhiễu xạ* trở thành bài toán **vật lý**,
# không còn là bài toán đoán của mô hình.
#
# ## Hai đặc trưng phân biệt
#
# Ảnh vi sai `D = (mẫu bật) − (mẫu tắt)` cô lập đúng phần phản xạ do màn hình gây ra, loại hết đèn trần và nền.
# Trong `D`, ở vùng tròng kính:
#
# | | Tròng kính thường (phản chiếu gương) | Cách tử nhiễu xạ của waveguide |
# |---|---|---|
# | **Độ bão hoà màu dưới mẫu TRẮNG** (`hl_sat`) | Phản chiếu trắng ⇒ **gần như vô sắc** | Chỉ một dải phổ hẹp thoát ra ⇒ **bão hoà cao, có màu rõ** |
# | **Tách màu không gian** (`chroma_split`) | Đỉnh kênh R và kênh B **trùng nhau** | Tán sắc theo λ ⇒ đỉnh R và B **lệch nhau** |
# | **Số vệt sáng** (`n_orders`) | Một ảnh phản chiếu duy nhất | Có thể thấy bậc m=0 và m=−1 cùng lúc |
#
# Phương trình cách tử: `d·(sin θ_m − sin θ_i) = m·λ`. Góc lệch phụ thuộc λ ⇒ chiếu trắng thì vệt xoè thành phổ;
# chiếu từng màu thuần thì **vệt dịch vị trí dù nguồn không dịch**. Kính thường tuyệt đối không có hiện tượng này.
# Đây là đặc trưng **gần như nhị phân**, không phải "khác biệt thống kê".
#
# > **Mục 7 đã sửa lại thứ tự ưu tiên của ba đặc trưng này.** Khi tính phương trình cách tử ra số thật, bậc thoát
# > được ra không khí là **m = −1** và nó nằm ở góc **rất lệch trục (−8° … −78°)**, cách bậc 0 hàng trăm pixel —
# > nên nó *không* hiện ra thành "nhiều đỉnh cách đều trong cùng một RoI nhỏ". Vì vậy `n_orders` yếu hơn dự kiến,
# > còn `hl_sat` (bão hoà màu) là đặc trưng mạnh nhất. Đọc mục 7 trước khi chỉnh ngưỡng.
#
# Ưu điểm so với bài báo mẫu: chạy được ở **góc chính diện** (không cần người quét quanh đầu, hết biến thiên thao
# tác), hoạt động **cả khi màn hình AR tắt**, dùng đúng phần cứng thí sinh đã có, và chỉ cần gửi vài con số tính
# trên máy — khớp nguyên tắc "dữ liệu thô không rời máy" của ExamGuard.
#
# **Đầu vào:** cặp `probe_*__*__{on,off}.png` + `probe_*.json` do `tools/glasses_capture/index.html` thu (chế độ B),
# đặt trong `MyDrive/examguard/glasses_raw/`.
#
# **Đầu ra:** `activeprobe_features.csv`, `activeprobe_orders.csv`, `activeprobe_sensitivity.csv` và các hình.
#
# Mục 7 **mô phỏng** bậc nhiễu xạ tiêm vào ảnh negative thật để trả lời câu hỏi then chốt của giai đoạn 0:
# *tín hiệu phải mạnh bao nhiêu thì webcam bắt được?* — không cần có kính AI vẫn trả lời được.
# Lưu ý khi viết bài: kết quả mô phỏng **không** phải bằng chứng hiệu quả, chỉ là phân tích độ nhạy.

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

TOP_FRAC = 0.02        # lấy 2% pixel sáng nhất trong RoI của ảnh vi sai làm "vệt sáng" (cho chroma_split)
MIN_DIFF = 12          # mức vi sai tối thiểu (0..255) để coi là có phản xạ từ màn hình
PEAK_REL = 0.30        # đỉnh phụ phải cao ≥ 30% đỉnh chính mới tính là một bậc nhiễu xạ
# Ngưỡng tương đối để một vùng được coi là "sáng" trong highlight_color. ĐÂY LÀ SÀN PHÁT HIỆN của hl_sat:
# vệt nhiễu xạ mờ hơn REGION_REL × đỉnh gương thì không được coi là vùng nào cả, nên không bao giờ bị xét màu.
# Mục 7b cho thấy đường cong độ nhạy có một vách đúng ở α ≈ REGION_REL — vách đó là tham số này, không phải vật lý.
# Hạ xuống nếu giai đoạn 1 bỏ sót positive; hạ quá thì nhiễu cảm biến thành "vùng" và FP tăng.
REGION_REL = 0.12
SEED = 0

# %% [markdown]
# ## 1. Nạp cặp khung bật/tắt
# Mỗi cặp được bắt **liền nhau trong vài trăm ms** (công cụ thu chờ 2 lần `requestAnimationFrame` + 180 ms lắng),
# nên hiệu hai ảnh gần như chỉ còn phần do màn hình gây ra.

# %%
import json

import cv2
import numpy as np
import pandas as pd

probes = []
for j in sorted(RAW.glob("probe_*.json")):
    m = json.loads(j.read_text(encoding="utf-8"))
    for rec in m.get("frames", []):
        on, off = RAW / rec["on"], RAW / rec["off"]
        if on.exists() and off.exists():
            probes.append({"session": j.stem, "subject": m.get("subject", "?"), "eyewear": m.get("eyewear", "?"),
                           "eyewear_model": m.get("eyewear_model", ""), "light": m.get("light", "?"),
                           "ar": m.get("ar_display", "na"), "pose": rec["pose"], "pattern": rec["pattern"],
                           "on": on, "off": off, "label": 1 if m.get("eyewear") == "smart" else 0,
                           "wb_locked": m.get("camera", {}).get("whiteBalanceMode") == "manual"})
print(len(probes), "cặp khung")
assert probes, f"Chưa có cặp probe nào trong {RAW}. Chạy chế độ B của tools/glasses_capture/index.html."
pd.DataFrame(probes).groupby(["eyewear", "light", "pattern"]).size().head(20)

# %% [markdown]
# ## 2. Vùng tròng kính và ảnh vi sai
# Dò mặt bằng YuNet (cùng mô hình notebook 02 và 05) trên ảnh **tắt** — ảnh bật có thể bị vệt sáng làm nhiễu bộ dò.
# `inter_eye` (khoảng cách hai mắt, px) dùng để chuẩn hoá mọi khoảng cách, nên kết quả không phụ thuộc độ phân giải
# webcam hay khoảng cách ngồi.

# %%
import urllib.request

YUNET = Path("/content/face_detection_yunet_2023mar.onnx")
if not YUNET.exists():
    urllib.request.urlretrieve(
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        YUNET)
face_det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.55)


def eyes(img: np.ndarray):
    h, w = img.shape[:2]
    face_det.setInputSize((w, h))
    _, faces = face_det.detect(img)
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    kps = f[4:14].reshape(5, 2).astype(float)
    return kps[0], kps[1]      # mắt phải, mắt trái (của người trong ảnh)


def lens_roi(re, le, shape, wide: float = 2.6, high: float = 1.1):
    h, w = shape[:2]
    mid = (re + le) / 2
    d = max(float(np.hypot(*(le - re))), 4.0)
    x0, y0 = mid[0] - wide * d / 2, mid[1] - high * d / 2
    return (int(max(0, x0)), int(max(0, y0)), int(min(w, x0 + wide * d)), int(min(h, y0 + high * d))), d


def differential(on_path: Path, off_path: Path):
    """-> (D float32 HxWx3 trong RoI, inter_eye px, lệch tâm RoI so với tâm ảnh) hoặc None."""
    on = cv2.imread(str(on_path)); off = cv2.imread(str(off_path))
    if on is None or off is None or on.shape != off.shape:
        return None
    e = eyes(off) or eyes(on)
    if e is None:
        return None
    (x0, y0, x1, y1), d = lens_roi(e[0], e[1], off.shape)
    if x1 - x0 < 24 or y1 - y0 < 12:
        return None
    D = on[y0:y1, x0:x1].astype(np.float32) - off[y0:y1, x0:x1].astype(np.float32)
    h, w = off.shape[:2]
    # hướng xuyên tâm của ống kính, tính từ tâm ảnh đến tâm RoI: dùng để loại sai sắc ngang
    roi_off = np.array([(x0 + x1) / 2 - w / 2, (y0 + y1) / 2 - h / 2])
    return np.clip(D, 0, 255), d, roi_off   # chỉ giữ phần SÁNG LÊN khi bật mẫu

# %% [markdown]
# ## 3. Đặc trưng 1 — tách màu không gian (`chroma_split`)
#
# Trong **một** ảnh vi sai của mẫu trắng: tính tâm khối của kênh đỏ và tâm khối của kênh xanh dương, trên các pixel
# sáng nhất. Phản chiếu gương ⇒ hai tâm trùng nhau. Cách tử tán sắc trắng thành phổ ⇒ hai tâm lệch nhau.
#
# Dùng **một** khung duy nhất nên không có vấn đề căn chỉnh khi đầu hơi động giữa các mẫu — ưu điểm so với cách
# so sánh chéo giữa các mẫu màu.
#
# **Nhiễu cần trừ:** sai sắc ngang (lateral chromatic aberration) của ống kính webcam cũng làm lệch tâm R và B.
# Nhưng sai sắc đó **hướng xuyên tâm từ tâm ảnh**, còn tán sắc của cách tử hướng theo **vector cách tử** của kính.
# Vì vậy ta ghi cả độ lớn `chroma_split` và **góc** giữa hướng lệch và hướng xuyên tâm (`radial_cos`): lệch do ống
# kính có `radial_cos` ≈ ±1, lệch do cách tử thì không.

# %%
def bright_mask(D: np.ndarray, top_frac: float = TOP_FRAC) -> np.ndarray:
    lum = D.max(axis=2)
    if lum.max() < MIN_DIFF:
        return np.zeros(lum.shape, bool)
    thr = np.quantile(lum, 1 - top_frac)
    return lum >= max(thr, MIN_DIFF)


def centroid(w: np.ndarray, mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    wt = w[ys, xs].astype(float)
    s = wt.sum()
    if s <= 1e-6:
        return None
    return np.array([float((xs * wt).sum() / s), float((ys * wt).sum() / s)])


SRC_HUE = {"red": 0.0, "green": 120.0, "blue": 240.0}   # hue OpenCV×2, mẫu nguồn trên màn hình


def _sat_hue(bgr: np.ndarray) -> tuple[float, float]:
    """Bão hoà (0..1) và hue (độ) của một màu BGR trung bình. Chuẩn hoá về đỉnh 255 trước khi đổi hệ —
    bão hoà bất biến với tỉ lệ, nên việc này chỉ để tránh lượng tử hoá ở mức sáng thấp."""
    v = float(np.max(bgr))
    if v < 1e-6:
        return np.nan, np.nan
    px = np.uint8([[np.clip(bgr / v * 255, 0, 255)]])
    hsv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0]
    return float(hsv[1]) / 255, float(hsv[0]) * 2


def highlight_color(D: np.ndarray, pattern: str, rel: float = REGION_REL) -> dict:
    """Màu của các vùng sáng trong ảnh vi sai.

    Trả về **bão hoà LỚN NHẤT trong các vùng sáng**, không phải bão hoà của 2% pixel sáng nhất: vệt bậc −1 do
    nhiễu xạ thì *mờ hơn nhưng có màu rõ*, nằm cạnh vệt phản chiếu gương *sáng hơn nhưng vô sắc*. Lấy theo vùng
    sáng nhất thì vệt gương át mất tín hiệu — đúng cái bẫy mà mục 7a chỉ ra.

    `rel` (= `REGION_REL`): ngưỡng tương đối so với đỉnh để một vùng được coi là "sáng". Đây là **sàn phát hiện**:
    vệt mờ hơn mức này không được xét màu. Xem chú thích ở ô cấu hình.
    """
    out = {"hl_sat": np.nan, "hl_hue": np.nan, "hue_err_deg": np.nan, "hl_sat_peak_region": np.nan, "n_regions": 0}
    lum = D.max(axis=2)
    if lum.max() < MIN_DIFF:
        return out
    bw = (lum >= max(rel * lum.max(), float(MIN_DIFF))).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    best = (-1.0, np.nan)      # (bão hoà lớn nhất, hue của vùng đó)
    peak_lab = int(lab[np.unravel_index(int(np.argmax(lum)), lum.shape)])
    regions = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 8:
            continue
        regions += 1
        s, h = _sat_hue(D[lab == i].mean(axis=0))
        if np.isfinite(s) and s > best[0]:
            best = (s, h)
        if i == peak_lab:
            out["hl_sat_peak_region"] = round(s, 4) if np.isfinite(s) else np.nan
    out["n_regions"] = regions
    if best[0] < 0:
        return out
    out["hl_sat"] = round(best[0], 4)
    out["hl_hue"] = round(best[1], 1) if np.isfinite(best[1]) else np.nan
    if pattern in SRC_HUE and np.isfinite(best[1]):
        dh = abs(best[1] - SRC_HUE[pattern]) % 360
        out["hue_err_deg"] = round(min(dh, 360 - dh), 1)
    return out


def chroma_split(D: np.ndarray, inter_eye: float, roi_center_offset=None) -> dict:
    m = bright_mask(D)
    out = {"peak_diff": float(D.max()), "n_bright": int(m.sum()), "chroma_split": np.nan, "radial_cos": np.nan}
    if m.sum() < 12:
        return out
    cb = centroid(D[..., 0], m)   # BGR: kênh 0 = xanh dương
    cr = centroid(D[..., 2], m)   # kênh 2 = đỏ
    if cb is None or cr is None:
        return out
    v = cr - cb
    out["chroma_split"] = round(float(np.hypot(*v) / max(inter_eye, 1e-6)), 5)
    if roi_center_offset is not None and np.hypot(*roi_center_offset) > 1e-6 and np.hypot(*v) > 1e-6:
        r = roi_center_offset / np.hypot(*roi_center_offset)
        out["radial_cos"] = round(float(abs(np.dot(v / np.hypot(*v), r))), 4)
    return out

# %% [markdown]
# ## 4. Đặc trưng 2 — bậc nhiễu xạ (`n_orders`, `order_regularity`)
#
# Mẫu **dải sáng hẹp** là nguồn gần như một chiều. Tròng kính thường trả về **một** vệt. Cách tử trả về **nhiều bản
# sao cách đều** theo bậc m. Lấy profile 1-D của ảnh vi sai theo hướng vuông góc với dải, tìm đỉnh, rồi đo:
#
# - `n_orders`: số đỉnh cao ≥ `PEAK_REL` × đỉnh chính;
# - `order_regularity`: độ đều của khoảng cách giữa các đỉnh — `1 − std/mean`. Bậc nhiễu xạ cách **gần đều**
#   (ở góc nhỏ, `sin θ_m ≈ m·λ/d`), nên giá trị gần 1 là dấu hiệu mạnh; phản xạ ngẫu nhiên từ nhiều đèn thì thấp.

# %%
from scipy.signal import find_peaks


def orders(D: np.ndarray, bar_dir: str) -> dict:
    """bar_dir 'h' = dải ngang -> các bậc tách theo trục DỌC; 'v' -> theo trục ngang."""
    lum = cv2.GaussianBlur(D.max(axis=2), (0, 0), 1.2)
    prof = lum.mean(axis=1) if bar_dir == "h" else lum.mean(axis=0)
    out = {"n_orders": 0, "order_regularity": np.nan, "order_spacing_px": np.nan, "profile_peak": float(prof.max())}
    if prof.max() < MIN_DIFF:
        return out
    pk, props = find_peaks(prof, height=PEAK_REL * prof.max(), distance=3, prominence=0.12 * prof.max())
    out["n_orders"] = int(len(pk))
    if len(pk) >= 3:
        dd = np.diff(np.sort(pk)).astype(float)
        out["order_spacing_px"] = round(float(dd.mean()), 2)
        out["order_regularity"] = round(float(max(0.0, 1 - dd.std() / max(dd.mean(), 1e-6))), 4)
    elif len(pk) == 2:
        out["order_spacing_px"] = float(abs(pk[1] - pk[0]))
    return out

# %% [markdown]
# ## 5. Chạy trên toàn bộ cặp khung

# %%
from tqdm.auto import tqdm

rows = []
examples = {}
for p in tqdm(probes, desc="cặp"):
    r = differential(p["on"], p["off"])
    if r is None:
        continue
    D, d, roi_off = r
    feat = {k: p[k] for k in ("session", "subject", "eyewear", "eyewear_model", "light", "ar", "pose",
                              "pattern", "label", "wb_locked")}
    feat["inter_eye_px"] = round(float(d), 1)
    feat.update(chroma_split(D, d, roi_center_offset=roi_off))
    feat.update(highlight_color(D, p["pattern"]))
    if p["pattern"].startswith("bar_"):
        feat.update(orders(D, "h" if p["pattern"].startswith("bar_h") else "v"))
    rows.append(feat)
    key = (p["eyewear"], p["pattern"])
    if key not in examples and D.max() >= MIN_DIFF:
        examples[key] = D.copy()

feat_df = pd.DataFrame(rows)
feat_df.to_csv(OUT / "activeprobe_features.csv", index=False)
print(len(feat_df), "cặp dùng được |", int((~feat_df.wb_locked).sum()), "cặp KHÔNG khoá được cân bằng trắng")
feat_df.head()

# %% [markdown]
# ## 6. Phân bố trên dữ liệu negative — đặt ngưỡng
#
# Giai đoạn 0 chỉ có negative, nên hai bảng dưới **chính là đường cơ sở báo nhầm**: `chroma_split` và `n_orders`
# của tròng kính thường phải nhỏ. Ngưỡng chọn ở phân vị 99% của negative ⇒ FP mục tiêu 1%.

# %%
import matplotlib.pyplot as plt

neg = feat_df[feat_df.label == 0]
color_rows = neg[neg.pattern.isin(["white", "red", "green", "blue"])].dropna(subset=["chroma_split"])
white_rows = neg[(neg.pattern == "white")].dropna(subset=["hl_sat"])
bar_rows = neg[neg.pattern.str.startswith("bar_", na=False)]

thresholds = {}
if len(color_rows):
    thresholds["chroma_split_p99"] = round(float(np.quantile(color_rows.chroma_split, 0.99)), 5)
if len(white_rows):
    thresholds["hl_sat_white_p99"] = round(float(np.quantile(white_rows.hl_sat, 0.99)), 4)
if len(bar_rows):
    thresholds["n_orders_p99"] = float(np.quantile(bar_rows.n_orders, 0.99))
    reg = bar_rows.order_regularity.dropna()
    thresholds["order_regularity_p99"] = round(float(np.quantile(reg, 0.99)), 4) if len(reg) else np.nan
print("Ngưỡng ở phân vị 99% của negative (FP mục tiêu 1%):", json.dumps(thresholds, ensure_ascii=False))
pd.Series(thresholds).to_csv(OUT / "activeprobe_thresholds.csv")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
if len(white_rows):
    axes[0].hist(white_rows.hl_sat, bins=25, color="#35c08a")
    axes[0].axvline(thresholds.get("hl_sat_white_p99", np.nan), color="#e05a5a", ls="--", label="p99")
    axes[0].set_title("hl_sat dưới mẫu TRẮNG (negative)")
    axes[0].set_xlabel("bão hoà vệt sáng (0 = vô sắc)"); axes[0].set_xlim(0, 1); axes[0].legend()
if len(color_rows):
    axes[1].hist(color_rows.chroma_split, bins=30, color="#5b8cff")
    axes[1].axvline(thresholds.get("chroma_split_p99", np.nan), color="#e05a5a", ls="--", label="p99")
    axes[1].set_title("chroma_split (negative)"); axes[1].set_xlabel("lệch tâm R–B / khoảng hai mắt"); axes[1].legend()
if len(bar_rows):
    axes[2].hist(bar_rows.n_orders, bins=range(0, 10), color="#5b8cff", align="left", rwidth=.85)
    axes[2].set_title("n_orders (negative, mẫu dải sáng)"); axes[2].set_xlabel("số đỉnh")
for a in axes:
    a.set_ylabel("số cặp khung")
fig.tight_layout(); fig.savefig(FIG / "activeprobe_negatives.png", dpi=150); plt.show()

by = neg.groupby(["eyewear", "light"]).agg(
    n=("chroma_split", "size"), chroma_split_mean=("chroma_split", "mean"),
    peak_diff_mean=("peak_diff", "mean"), n_orders_max=("n_orders", "max")).round(4)
display(by)
by.to_csv(OUT / "activeprobe_orders.csv")

# %% [markdown]
# ## 7. Phương trình cách tử — bậc nào thực sự thoát ra, và ở góc nào
#
# Không có kính AI vẫn trả lời được câu hỏi quan trọng nhất của giai đoạn 0:
# **webcam có bắt được bậc nhiễu xạ ở hình học ngồi thi không?**
#
# `d·(sin θ_m − sin θ_i) = m·λ`. Một bậc chỉ **lan truyền ra không khí** khi `|sin θ_m| ≤ 1`; ngoài khoảng đó nó là
# *evanescent* và không đi tới camera. Ô dưới quét bước cách tử `d`, góc tới `θ_i` và cả bốn bậc m = ±1, ±2, rồi
# báo bậc nào thoát, ở góc nào, và khoảng tách R–B quy ra pixel.
#
# Ô này đã **đổi thiết kế của mục 3–4**, nên đọc kỹ ba kết luận ở cuối.

# %%
def order_angle_deg(d_nm: float, lam_nm: float, inc_deg: float, m: int) -> float:
    """Góc bậc m (độ), hoặc nan nếu bậc đó evanescent (|sin θ| > 1 ⇒ không lan truyền ra không khí)."""
    s = np.sin(np.deg2rad(inc_deg)) + m * lam_nm / d_nm
    return float(np.degrees(np.arcsin(s))) if abs(s) <= 1 else np.nan


LAMBDAS = {"B": 450.0, "G": 550.0, "R": 650.0}
PITCHES_NM = (380, 420, 460, 500, 560, 620, 700, 800)
INCIDENCES = (0, 15, 30, 45)     # góc tới từ màn hình tới tròng kính: 0° = ngồi thẳng, lớn hơn = đầu đã quay
CAM_HFOV_DEG, CAM_W_PX = 60.0, 1920
px_per_deg = CAM_W_PX / CAM_HFOV_DEG

rows = []
for d_nm in PITCHES_NM:
    for inc in INCIDENCES:
        for m in (-2, -1, 1, 2):
            a = {k: order_angle_deg(d_nm, lam, inc, m) for k, lam in LAMBDAS.items()}
            n_esc = sum(np.isfinite(v) for v in a.values())
            if not n_esc:
                continue
            sep = (abs(a["R"] - a["B"]) if np.isfinite(a["R"]) and np.isfinite(a["B"]) else np.nan)
            rows.append({"pitch_nm": d_nm, "inc_deg": inc, "m": m, "n_lambda_escape": n_esc,
                         **{f"theta_{k}_deg": (None if np.isnan(v) else round(v, 1)) for k, v in a.items()},
                         "RB_sep_deg": None if np.isnan(sep) else round(sep, 1),
                         "RB_sep_px": None if np.isnan(sep) else round(sep * px_per_deg)})
grating = pd.DataFrame(rows)
grating.to_csv(OUT / "activeprobe_grating_prediction.csv", index=False)
display(grating[grating.m == -1].reset_index(drop=True))

print("Bước cách tử tối thiểu để ĐỎ 650 nm thoát được ở bậc m=-1:")
for inc in INCIDENCES:
    print(f"  góc tới {inc:>2}° -> d >= {650 / (1 + np.sin(np.deg2rad(inc))):.0f} nm")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
sub = grating[grating.m == -1]
for k, col in (("B", "#5b8cff"), ("G", "#35c08a"), ("R", "#e05a5a")):
    s = sub.dropna(subset=[f"theta_{k}_deg"])
    axes[0].scatter(s.pitch_nm, s[f"theta_{k}_deg"], c=col, s=26, label=f"{k} ({LAMBDAS[k]:.0f} nm)")
axes[0].axhspan(-10, 10, color="#949ab0", alpha=.18)
axes[0].text(390, 0, "vùng gần chính diện: không có bậc nào", fontsize=8, color="#949ab0", va="center")
axes[0].set_xlabel("bước cách tử d (nm)"); axes[0].set_ylabel("góc bậc m=-1 (độ)")
axes[0].set_title("Bậc thoát ra chỉ tồn tại ở góc rất lệch trục"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)

esc = grating[grating.m == -1].pivot_table(index="pitch_nm", columns="inc_deg", values="n_lambda_escape",
                                           aggfunc="max").fillna(0)
im = axes[1].imshow(esc.values, cmap="viridis", aspect="auto", vmin=0, vmax=3)
axes[1].set_xticks(range(len(esc.columns)), [f"{c}°" for c in esc.columns])
axes[1].set_yticks(range(len(esc.index)), [str(i) for i in esc.index])
axes[1].set_xlabel("góc tới (đầu quay)"); axes[1].set_ylabel("bước cách tử d (nm)")
axes[1].set_title("Số bước sóng (trên 3) thoát được ở m=-1")
for (i, j), v in np.ndenumerate(esc.values):
    axes[1].text(j, i, f"{int(v)}", ha="center", va="center", color="w" if v < 2 else "k", fontsize=9)
fig.colorbar(im, ax=axes[1]); fig.tight_layout()
fig.savefig(FIG / "activeprobe_grating_orders.png", dpi=150); plt.show()

# %% [markdown]
# ### 7a. Ba kết luận — và chúng sửa lại thiết kế ở mục 3–4
#
# **1. Bậc thoát ra là m = −1, và nó nằm ở góc rất lệch trục (−8° … −78°), không bao giờ gần chính diện.**
# Đây là **suy ra từ vật lý đúng y quan sát trung tâm của bài báo mẫu**: eye glow và rainbow pattern "chỉ thấy được
# ở vài góc nhìn hẹp, không thấy từ chính diện". Một xác nhận độc lập, đáng viết vào bài.
#
# **2. Hệ quả thiết kế: thăm dò ở đúng chính diện là chưa đủ.** Góc tới càng lớn thì càng nhiều bước sóng thoát
# được và ở góc càng nhỏ (xem bản đồ nhiệt). Vì vậy:
# - các thế đầu `yaw_right` / `yaw_left` / `pitch_up` trong công cụ thu **không phải tuỳ chọn** — chúng là điều kiện
#   cần để bậc nhiễu xạ rơi vào trường nhìn của webcam;
# - mẫu dải sáng ở vị trí **30% và 70%** (lệch khỏi tâm màn hình) tạo góc tới xiên, tốt hơn mẫu ở chính giữa.
#
# **3. Hệ quả thiết kế quan trọng hơn: `n_orders` yếu hơn dự kiến, `hl_sat` mới là đặc trưng mạnh nhất.**
# Tách R–B khi bậc thoát được là **15–37°**, tức **hàng trăm pixel** — nghĩa là các bậc *không* hiện ra thành "nhiều
# đỉnh cách đều trong cùng một RoI tròng kính nhỏ"; chúng ở những hướng nhìn hoàn toàn khác nhau. Nên:
# - đếm đỉnh trong một RoI (`n_orders`) chỉ bắt được trường hợp m=0 và m=−1 tình cờ cùng nằm trong RoI — giữ lại
#   vì rẻ, nhưng **không** coi là đặc trưng chính;
# - cái thực sự phân biệt là **màu**: chỉ một dải phổ hẹp thoát ra ở mỗi góc, nên vệt sáng dưới mẫu **trắng** sẽ
#   **bão hoà màu cao** (`hl_sat`), trong khi phản chiếu gương của màn hình trắng thì **vô sắc**. Đó là lý do mục 3
#   đã thêm `hl_sat` và mục 6 đặt ngưỡng cho nó.
#
# Cảnh báo về mô hình: ô trên dùng phương trình cách tử truyền qua cho một cách tử lý tưởng, chu kỳ đơn. Waveguide
# thật có cách tử nhiều chu kỳ, làm việc ở chế độ phản xạ, và có lớp phủ; nên đây là **ước lượng bậc nhất về hình
# học**, không phải mô phỏng quang học đầy đủ. Dùng nó để quyết định hình học thu dữ liệu, không để tiên đoán biên độ.

# %% [markdown]
# ### 7b. Tiêm tín hiệu tổng hợp vào ảnh negative thật → đường cong độ nhạy
#
# Lấy ảnh vi sai **thật** của kính thường (đã chứa đúng nhiễu của webcam, da, lông mi, đèn phòng), cộng thêm **một
# vệt bậc m = −1 tổng hợp** rồi chạy lại cả ba bộ phát hiện. Kết quả cho biết tín hiệu phải mạnh bao nhiêu để bắt
# được ở mức FP đã chọn.
#
# Theo mục 7a, vệt tiêm được dựng **đúng như vật lý nói**, không như phiên bản đầu của notebook này:
# - **một** vệt (không phải chuỗi bậc cách đều) — vì các bậc ở những hướng nhìn cách nhau hàng trăm pixel;
# - **lệch khỏi vệt phản chiếu gương**, vì bậc −1 ở góc khác bậc 0;
# - **bão hoà màu cao**: chỉ một dải phổ hẹp thoát ra ở mỗi góc, nên trọng tâm năng lượng dồn vào một kênh, kèm
#   lệch R–B nhỏ do tán sắc trong dải đó.
#
# **Đây là phân tích độ nhạy, KHÔNG phải bằng chứng hiệu quả** — vệt tổng hợp được dựng quanh chính những đặc trưng
# mà bộ phát hiện dùng. Cùng nguyên tắc đã ghi cho dữ liệu tổng hợp của notebook 03.

# %%
rng = np.random.default_rng(SEED)

ORDER_OFFSET_PX = 26.0   # khoảng lệch của bậc -1 so với vệt gương; lấy từ bảng mục 7 cho hình học của bạn
ORDER_SIGMA_PX = 4.0
BAND_RB_PX = 3.0         # tán sắc trong dải phổ hẹp thoát ra -> sinh chroma_split


def inject_order(D: np.ndarray, alpha: float, hue_channel: int = 1, offset_px: float = ORDER_OFFSET_PX,
                 sigma: float = ORDER_SIGMA_PX, rb_px: float = BAND_RB_PX,
                 direction: tuple[float, float] = (0.8, -0.6)) -> np.ndarray:
    """Cộng MỘT vệt bậc -1: lệch khỏi đỉnh gương, bão hoà màu cao, có tán sắc nhỏ trong dải.
    hue_channel: kênh BGR chiếm phần lớn năng lượng (0=xanh dương, 1=xanh lá, 2=đỏ)."""
    out = D.copy()
    lum = cv2.GaussianBlur(D.max(axis=2), (0, 0), 1.2)
    p0 = np.unravel_index(int(np.argmax(lum)), lum.shape)
    amp = alpha * float(lum.max())
    yy, xx = np.mgrid[0:D.shape[0], 0:D.shape[1]].astype(np.float32)
    ux, uy = direction
    cy0, cx0 = p0[0] + offset_px * uy, p0[1] + offset_px * ux
    weights = {hue_channel: 1.0, (hue_channel + 1) % 3: 0.18, (hue_channel + 2) % 3: 0.18}
    shift = {0: -rb_px / 2, 1: 0.0, 2: rb_px / 2}       # B lệch một đầu, R lệch đầu kia
    for ch, w in weights.items():
        cy, cx = cy0 + shift[ch] * uy, cx0 + shift[ch] * ux
        g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
        out[..., ch] += amp * w * g
    return np.clip(out, 0, 255)


base = [(p, differential(p["on"], p["off"])) for p in probes if p["label"] == 0]
base = [(p, r[0], r[1]) for p, r in base if r is not None and r[0].max() >= MIN_DIFF]
print(len(base), "ảnh vi sai negative dùng làm nền tiêm")

thr_sat = thresholds.get("hl_sat_white_p99", np.inf)
thr_chr = thresholds.get("chroma_split_p99", np.inf)
thr_ord = max(3, thresholds.get("n_orders_p99", 3))

# Lưới α mịn quanh REGION_REL, vì đó là nơi đường cong có vách (xem chú thích REGION_REL ở ô cấu hình).
sens = []
for alpha in (0.0, 0.04, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50, 0.80):
    hit = {"hl_sat": 0, "chroma_split": 0, "n_orders": 0, "any": 0}
    for p, D, d in base:
        Di = D if alpha == 0 else inject_order(D, alpha, hue_channel=int(rng.integers(0, 3)))
        c = chroma_split(Di, d)
        col = highlight_color(Di, p["pattern"])
        h_sat = bool(np.isfinite(col["hl_sat"]) and col["hl_sat"] > thr_sat)
        h_chr = bool(np.isfinite(c["chroma_split"]) and c["chroma_split"] > thr_chr)
        h_ord = False
        if p["pattern"].startswith("bar_"):
            o = orders(Di, "h" if p["pattern"].startswith("bar_h") else "v")
            h_ord = o["n_orders"] >= thr_ord
        hit["hl_sat"] += h_sat; hit["chroma_split"] += h_chr; hit["n_orders"] += h_ord
        hit["any"] += (h_sat or h_chr or h_ord)
    n = max(len(base), 1)
    sens.append({"alpha": alpha, "n": n, **{f"hit_{k}": round(v / n, 4) for k, v in hit.items()}})
sens_df = pd.DataFrame(sens)
sens_df.to_csv(OUT / "activeprobe_sensitivity.csv", index=False)
display(sens_df)

fig, ax = plt.subplots(figsize=(6.8, 3.6))
for col, style, lab in (("hit_hl_sat", "o-", "bão hoà màu (hl_sat)"),
                        ("hit_chroma_split", "s-", "tách màu (chroma_split)"),
                        ("hit_n_orders", "^-", "đếm đỉnh (n_orders)"),
                        ("hit_any", "d--", "hợp cả ba")):
    ax.plot(sens_df.alpha, sens_df[col], style, label=lab)
ax.set_xlabel("α — biên độ vệt bậc -1 tiêm / đỉnh vệt gương thật"); ax.set_ylabel("tỉ lệ phát hiện")
ax.set_title("Độ nhạy trên nền negative thật (α=0 ⇒ chính là FP)")
ax.set_ylim(-0.03, 1.03); ax.grid(alpha=.25); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "activeprobe_sensitivity.png", dpi=150); plt.show()

if base:
    p0, D0, d0 = base[0]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.5))
    for ax, a in zip(axes, (0.0, 0.1, 0.3, 0.8)):
        Di = D0 if a == 0 else inject_order(D0, a, hue_channel=1)
        axes_img = (Di / max(Di.max(), 1) * 255).astype(np.uint8)
        ax.imshow(cv2.cvtColor(axes_img, cv2.COLOR_BGR2RGB)); ax.axis("off")
        ax.set_title(f"α = {a:g}", fontsize=9)
    fig.suptitle("Vệt bậc -1 tổng hợp trên nền negative thật", fontsize=10); fig.tight_layout()
    fig.savefig(FIG / "activeprobe_injection.png", dpi=140); plt.show()

# %% [markdown]
# ## 8. Xem mắt: ảnh vi sai của từng mẫu sáng
# Với negative, mỗi ảnh phải cho **một** vệt sáng, **giữ nguyên màu nguồn**. Thấy nhiều vệt hoặc thấy xoè phổ trên
# kính thường nghĩa là một trong hai điều: camera chưa khoá cân bằng trắng, hoặc cặp bật/tắt bị lệch do đầu động.

# %%
for (eyewear, pattern), D in list(examples.items())[:9]:
    vis = (D / max(D.max(), 1) * 255).astype(np.uint8)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.6))
    axes[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); axes[0].set_title(f"{eyewear} · {pattern} · vi sai")
    lum = D.max(axis=2)
    prof = lum.mean(axis=1) if pattern.startswith("bar_h") else lum.mean(axis=0)
    axes[1].plot(prof, color="#5b8cff"); axes[1].set_title("profile 1-D (đỉnh = bậc)")
    axes[1].axhline(PEAK_REL * prof.max(), color="#e05a5a", ls="--", lw=1)
    axes[0].axis("off"); fig.tight_layout()
    fig.savefig(FIG / f"activeprobe_{eyewear}_{pattern}.png", dpi=130); plt.show()

# %% [markdown]
# ## 9. Kết luận cần ghi vào bài
#
# Điền sau khi chạy:
#
# - Trên ___ cặp khung negative (___ người, ___ loại kính, ___ điều kiện đèn): `hl_sat` dưới mẫu trắng phân vị
#   99% = ___ (xác nhận phản chiếu gương là **vô sắc**), `chroma_split` phân vị 99% = ___ (≈ ___ px ở khoảng hai
#   mắt trung vị), `n_orders` lớn nhất = ___.
# - **Kết quả phân tích vật lý (mục 7), độc lập với dữ liệu:** bậc thoát ra là m = −1 và chỉ tồn tại ở góc
#   **−8° … −78°**, không bao giờ gần chính diện — suy ra từ phương trình cách tử đúng y quan sát trung tâm của bài
#   báo mẫu ("chỉ thấy ở vài góc nhìn hẹp, không thấy từ chính diện"). Với góc tới 0° và bước cách tử < 460 nm thì
#   **không bậc nào thoát**; cần góc tới ≥ 15–30° (tức đầu phải quay) để ___ trên 3 bước sóng thoát được.
# - **Hệ quả đã áp vào thiết kế:** các thế đầu `yaw_right`/`yaw_left`/`pitch_up` là bắt buộc, không phải tuỳ chọn;
#   và đặc trưng chính là **`hl_sat`** chứ không phải `n_orders` — vì tách R–B là 15–37°, tức hàng trăm pixel, nên
#   các bậc không nằm cùng một RoI tròng kính.
# - Phân tích độ nhạy (mục 7b): cần α ≥ ___ để đạt tỉ lệ phát hiện 90% ở FP 1%; đặc trưng nhạy nhất là ___.
# - Số cặp **không khoá được cân bằng trắng**: ___ → nếu nhiều, đây là hạn chế triển khai phải nêu, vì AWB làm méo
#   màu vệt phản xạ và `hl_sat` phụ thuộc trực tiếp vào màu.
# - Giới hạn: chưa có mẫu positive (chưa có phần cứng kính AI waveguide), nên notebook **không** báo cáo detection
#   rate thật; mục 7b là phân tích độ nhạy trên tín hiệu tổng hợp, không phải bằng chứng hiệu quả. Mục 7 dùng
#   phương trình cách tử truyền qua, chu kỳ đơn — ước lượng bậc nhất về hình học, không phải mô phỏng quang học
#   đầy đủ của waveguide thật.
#
# Giai đoạn 1 (khi có kính): thu probe với màn hình AR **bật** và **tắt** riêng; `label=1` tự được gán từ
# `eyewear="smart"` và các bảng mục 6 sẽ có cột positive để tính detection rate + ROC.
