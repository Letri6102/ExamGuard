# %% [markdown]
# # 03 · Mô hình hợp nhất đa phương thức theo thời gian (C1)
#
# **Mục tiêu:** từ vector 54 đặc trưng mỗi 2 giây (khuôn mặt, danh tính, vật thể, âm thanh, trình duyệt, nhịp gõ, bài làm,
# hệ thống) dự đoán xác suất gian lận **theo dòng thời gian (streaming)**, học được từ **nhãn yếu** (chỉ biết đoạn/phiên có
# gian lận), và **chịu được khi thiếu phương thức** (máy yếu, không có micro, chưa có YOLO…).
#
# **Kiến trúc** (`eg_common.build_fusion_model`): encoder riêng từng phương thức → cổng hợp nhất (che phương thức thiếu)
# → GRU nhân quả (mỗi bước = một cửa sổ) → xác suất. Xuất ONNX **một bước** (`x, h → prob, h_out, gates`) để server chạy
# streaming; cổng `gates` dùng làm giải thích cho giám thị.
#
# **Dữ liệu:**
# 1. **OEP** (Atoum et al., 24 người, video webcam + nhãn khoảng thời gian gian lận) — **thước đo chính**. Trích đặc trưng
#    khuôn mặt (BlazeFace), âm thanh (Silero VAD), vật thể (YOLO từ notebook 02) bằng đúng công thức của trình duyệt và server.
#    Trang gốc: cvlab.cse.msu.edu/oep-dataset.html — hãy trích dẫn bài báo OEP khi dùng.
# 2. **Phiên thi tổng hợp** — **chỉ bổ trợ huấn luyện** các hành vi OEP không có (trình duyệt, chụp màn hình, thi hộ…), kèm
#    các tình huống vô hại dễ báo nhầm. **Không dùng số đo trên dữ liệu này làm kết quả trong bài báo.**
# 3. (Tùy chọn) Dữ liệu xuất từ trang giám thị ExamGuard (đặc trưng + nhãn xác nhận/bác cờ, mã giả danh) để tinh chỉnh.
#
# **Đánh giá:** chia theo người trên OEP; mốc so sánh = luật ngưỡng (thô và đã làm trơn như server); khoảng tin cậy lấy mẫu
# lại theo người. **Chỉ xuất `fusion_gru.onnx` khi mô hình hơn luật trên OEP**; không đạt thì file mang tên
# `fusion_gru.KHONG_TRIEN_KHAI.onnx` và server từ chối nạp. Khi được nạp, điểm cuối = max(luật, mô hình đã hiệu chỉnh).
#
# **Kết quả:** mỗi lần chạy ghi vào một thư mục mới `fusion_v2/<thời điểm>/`, không ghi đè lần chạy trước.
# Cuối notebook có ô **"TÓM TẮT"** để sao chép gửi đi.
#
# **Tiến độ và tự tải về máy:** ba bước lâu (trích đặc trưng OEP, đánh giá chéo, mô hình cuối) đều có bảng tiến độ kèm
# thời gian còn lại; mỗi bước cũng ghi vào `tien_do.txt`. Trình duyệt tự tải `oep_dac_trung.zip` ngay sau khi trích xong và
# `notebook03_ket_qua.zip` ở ô cuối — phải đang mở tab, hỏi thì chọn **Cho phép**. **Save & Run All** không có trình duyệt nên
# không tự tải được: lấy ở tab Output của phiên bản đó. Tắt bằng `AUTO_DOWNLOAD = False`.
#
# **Chạy được trên cả Kaggle và Colab.**
#
# | | Kaggle | Colab |
# |---|---|---|
# | OEP | notebook **tự lấy** bằng `kagglehub` (gắn vào Input, không cần khóa API). Tự *+ Add Input* bộ `raajanwankhade/oep-dataset` cũng được | tải từ Kaggle một lần rồi lưu lên Drive |
# | File ra | `/kaggle/working/` — **nhớ Save Version**, thư mục này bị xoá khi phiên kết thúc | `MyDrive/examguard/` |
# | Phải bật trước | *Settings → Accelerator → GPU* **và *Internet → On*** (pip + tải BlazeFace) | runtime GPU |
# | `proctor_yolo.onnx` | *+ Add Input → Upload* thành một dataset (để Private) | đặt trong `MyDrive/examguard/` |
#
# **Trên Kaggle, đặc trưng OEP đã trích (`oep_features_v2_<mã>.npz`) cũng mất khi phiên kết thúc.** Lần chạy sau tải
# file đó lên thành dataset rồi Add Input là bỏ được 30–60 phút trích lại — ô mục 2 tự tìm trong `/kaggle/input`.
#
# Thời gian: trích đặc trưng OEP ~30–60 phút (chỉ lần đầu), sau đó huấn luyện và đánh giá chéo trên GPU.

# %%
!pip -q install -U kaggle  # bản mới mới đọc được API token dạng KGAT_...
!pip -q install kagglehub mediapipe silero-vad onnx onnxruntime opencv-python-headless pyarrow

# %%
import hashlib
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# eg_common.py và feature_schema.json do HAI ô `%%writefile` ở đầu notebook ghi ra. Chạy lẻ ô này từ giữa notebook
# (hoặc quên Run All) là thiếu chúng, nên tìm luôn cả các dataset đã Add Input trên Kaggle.
_common = next((d for d in (Path.cwd(), Path("/kaggle/working"), Path("/content")) if (d / "eg_common.py").exists()),
               None)
if _common is None and Path("/kaggle/input").is_dir():
    _hit = next(iter(sorted(Path("/kaggle/input").glob("*/eg_common.py"))
                     + sorted(Path("/kaggle/input").glob("*/*/eg_common.py"))), None)
    if _hit is not None:
        _common = _hit.parent
        print("Tìm thấy eg_common.py ở", _common)
if _common is None:
    raise SystemExit(
        "DỪNG: chưa có eg_common.py trong thư mục làm việc.\n"
        "Cuộn lên ĐẦU notebook: ngay sau ô `!pip ... install` có HAI ô bắt đầu bằng\n"
        "  %%writefile feature_schema.json\n"
        "  %%writefile eg_common.py\n"
        "Chạy cả hai (chỉ ghi file, xong trong 1 giây) rồi chạy lại ô này. Nhanh nhất là Run All (Ctrl+F9).")
if str(_common) not in sys.path:
    sys.path.insert(0, str(_common))

from eg_common import (ProgressTable, download_to_pc, hms, confirm_objects, merge_faces, DIM, EPISODES, FEATURES, FLAG_SCORE, MOD_OF, MOD_SLICES, MODALITIES, SCALES, SCHEMA, WINDOW_S,
                       YoloOnnx, audio_window, bootstrap_ap_diff, browser_frame, build_fusion_model, check_onnx_parity,
                       cut_at_fpr, export_fusion_onnx, face_window, flag_threshold_at_fpr, head_pose, hybrid_score,
                       make_synthetic_sessions, model_input, rule_score_matrix, set_onnx_metadata, summarize,
                       with_benign_background)

ON_KAGGLE = Path("/kaggle/working").is_dir() or Path("/kaggle/input").is_dir()
AUTO_DOWNLOAD = True      # xong bước nào thì trình duyệt tự tải kết quả bước đó về máy

if ON_KAGGLE:
    OUT = Path("/kaggle/working")
    DATA = OUT / "data"
    try:    # BlazeFace tải trong lúc chạy; tắt mạng là mục 2 chết giữa đường sau khi đã cài xong thư viện
        socket.create_connection(("storage.googleapis.com", 443), timeout=8).close()
    except OSError:
        raise SystemExit(
            "DỪNG: Kaggle đang TẮT Internet, không tải được BlazeFace.\n"
            "Bật ở panel bên phải: Settings -> Internet -> On (Kaggle đòi xác thực số điện thoại), rồi Run All lại.")
    print("Nền tảng: Kaggle. NHỚ Save Version trước khi đóng phiên — /kaggle/working bị xoá khi phiên kết thúc.")
else:
    OUT = Path("/content/examguard")
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/examguard")
    except Exception as e:
        print("Không mount được Drive:", e, "-> file ra nằm ở", OUT, "và MẤT khi runtime chết.")
    DATA = Path("/content/data") if Path("/content").exists() else Path("data")

OUT.mkdir(parents=True, exist_ok=True)
RUN_DIR = OUT / "fusion_v2" / time.strftime("%Y%m%d-%H%M%S")
RUN_DIR.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


def find_input(fname: str):
    """Tìm một file đầu vào: thư mục kết quả trước, rồi các dataset đã Add Input trên Kaggle.

    `/kaggle/input` là read-only nhưng onnxruntime, numpy và pyarrow đều đọc trực tiếp được — không cần chép tay.
    """
    if (OUT / fname).exists():
        return OUT / fname
    if Path("/kaggle/input").is_dir():
        for pat in (f"*/{fname}", f"*/*/{fname}", f"*/*/*/{fname}"):
            hit = next(iter(sorted(Path("/kaggle/input").glob(pat))), None)
            if hit is not None:
                return hit
    return None


PROGRESS_LOG = RUN_DIR / "tien_do.txt"
print("Thư mục kết quả:", RUN_DIR)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
random.seed(SEED)
FI = {n: i for i, n in enumerate(FEATURES)}
print("Thiết bị:", DEV, "| đầu vào mô hình:", DIM, "chiều")

# %% [markdown]
# ## 1. OEP: tải từ Kaggle một lần, lưu trên Google Drive
#
# **Trên Kaggle không phải làm gì:** ô dưới dùng bộ đã Add Input nếu có, chưa có thì tự lấy bằng `kagglehub` (cần
# Internet: On, không cần khóa API). Nếu tự lấy không được thì bấm *+ Add Input*, tìm `raajanwankhade/oep-dataset`, Add. (Bản trên Kaggle là **bản đăng lại của người thứ ba, License: Unknown**; bản chính thức ở
# `cvlab.cse.msu.edu/oep-dataset.html` và phải trích dẫn Atoum et al. khi viết bài.)
#
# Phần dưới đây dành cho **Colab**:
# - **Lần đầu:** cần khóa Kaggle. Cách dễ nhất: Kaggle → ảnh đại diện → Settings → API → **Generate New Token**, bấm nút
#   sao chép mã `KGAT_...`, rồi dán vào ô nhập hiện ra khi chạy ô dưới (ô nhập ẩn ký tự) và Enter.
#   Cách khác: thêm secret tên `KAGGLE_API_TOKEN` ở biểu tượng 🔑 bên trái Colab (bật "Notebook access"), hoặc để trống
#   ô nhập rồi Enter để tải file `kaggle.json` kiểu cũ.
#   Ô này tải bộ OEP (~12 GB nén), chỉ giữ phần cần dùng (video webcam `*1.avi`, âm thanh `*.wav`, nhãn `gt.txt`, ~4 GB)
#   và chép vào `MyDrive/examguard_data/oep/`. Khóa Kaggle được lưu vào `MyDrive/examguard_data/` để lần sau khỏi nhập lại.
# - **Các lần sau:** chép từ Drive về ổ máy Colab (nhanh hơn tải lại), không cần Kaggle nữa.
# - Cần ~5 GB trống trên Drive. Video đeo kính (`*2.avi`, ~8 GB) không dùng nên không lưu; đặt `KEEP_WEARCAM = True` nếu cần.
# - Đặc trưng đã trích được lưu ở `MyDrive/examguard/oep_features_v2_<mã>.npz`. Mã đổi theo công thức trích và file YOLO,
#   nên đổi YOLO thì notebook tự trích lại (~30–60 phút); file `oep_features.npz` của bản cũ không còn được dùng.
#
# Không có khóa Kaggle thì đặt `USE_OEP = False` (vẫn huấn luyện được trên phiên tổng hợp, nhưng kết quả **không** đủ cho bài báo).

# %%
import shutil
import zipfile

USE_OEP = True
KEEP_WEARCAM = False
DRIVE_DATA = OUT.parent / "examguard_data"  # MyDrive/examguard_data khi đã mount Drive
DRIVE_OEP = DRIVE_DATA / "oep"
DRIVE_OK = str(OUT).startswith("/content/drive")
OEP_DIR = DATA / "oep"

OEP_DATASET = "raajanwankhade/oep-dataset"


def first_gt(root) -> Path | None:
    return next(iter(sorted(Path(root).rglob("gt.txt"))), None)


if ON_KAGGLE and USE_OEP:   # đã Add Input thì dùng luôn; chưa thì nhờ kagglehub gắn vào, không phải tải qua khóa API
    hit = first_gt("/kaggle/input")
    if hit is None:
        print("Chưa Add Input bộ OEP, đang lấy bằng kagglehub (~12 GB, có thể mất vài phút)...")
        try:
            import kagglehub

            hit = first_gt(kagglehub.dataset_download(OEP_DATASET))
        except Exception as e:
            print("kagglehub không lấy được:", repr(e))
    if hit is None:
        raise SystemExit(
            "DỪNG: không có bộ OEP. Panel bên phải -> '+ Add Input' -> ô tìm kiếm gõ 'oep-dataset'"
            " -> chọn 'raajanwankhade/oep-dataset' -> Add. Rồi chạy lại ô này.")
    OEP_DIR = hit.parent.parent     # .../<bộ dữ liệu>/subjectN/gt.txt -> .../<bộ dữ liệu>
    print("OEP ở:", OEP_DIR)


def _keep(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].lower()
    if base in ("gt.txt", "read_me.txt") or base.endswith(".wav") or base.endswith("1.avi"):
        return True
    return KEEP_WEARCAM and base.endswith(".avi")


def _kaggle_ready() -> bool:
    """Tìm khóa Kaggle: biến môi trường / Colab Secrets / file trong ~/.kaggle / bản lưu trên Drive / hỏi người dùng."""
    home = Path.home() / ".kaggle"
    home.mkdir(exist_ok=True)
    tok_file, kj = home / "access_token", home / "kaggle.json"
    saved_tok, saved_kj = DRIVE_DATA / "access_token", DRIVE_DATA / "kaggle.json"
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        try:
            from google.colab import userdata
            token = (userdata.get("KAGGLE_API_TOKEN") or "").strip()
        except Exception:
            pass
    for src, dst in ((saved_tok, tok_file), (saved_kj, kj)):
        if not dst.exists() and src.exists():
            shutil.copy(src, dst)
    if not token and tok_file.exists():
        token = tok_file.read_text().strip()
    if not token and not kj.exists():
        from getpass import getpass
        token = getpass("Dán API token Kaggle (KGAT_...) rồi Enter; để trống để tải file kaggle.json: ").strip()
        if not token:
            try:
                from google.colab import files
                print("Chọn file kaggle.json")
                up = files.upload()
                kj.write_bytes(up["kaggle.json"])
            except Exception as e:
                print("Không có khóa Kaggle:", e)
                return False
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        tok_file.write_text(token)
        tok_file.chmod(0o600)
    if kj.exists():
        kj.chmod(0o600)
    if DRIVE_OK:
        DRIVE_DATA.mkdir(parents=True, exist_ok=True)
        for src, dst in ((tok_file, saved_tok), (kj, saved_kj)):
            if src.exists() and not dst.exists():
                shutil.copy(src, dst)
                print("Đã lưu khóa Kaggle vào", dst)
    return True


def _drive_has_oep() -> bool:
    return (DRIVE_OEP / "_done").exists()


if USE_OEP and not any(OEP_DIR.rglob("gt.txt")):
    if DRIVE_OK and _drive_has_oep():
        print("Chép OEP từ Drive về máy Colab...")
        shutil.copytree(DRIVE_OEP, OEP_DIR, dirs_exist_ok=True)
    elif _kaggle_ready():
        zpath = DATA / "oep-dataset.zip"
        if not zpath.exists():
            print("Tải OEP từ Kaggle (~12 GB, khoảng 5–15 phút)...")
            os.system(f"kaggle datasets download -d {OEP_DATASET} -p {DATA} -q")
        if zpath.exists():
            with zipfile.ZipFile(zpath) as z:
                members = [m for m in z.namelist() if not m.endswith("/") and _keep(m)]
                print("Giải nén", len(members), "file cần dùng...")
                for m in members:
                    rel = Path(*Path(m).parts[1:]) if len(Path(m).parts) > 1 else Path(m)  # bỏ thư mục "OEP database/"
                    dst = OEP_DIR / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(m) as src, open(dst, "wb") as f:
                        shutil.copyfileobj(src, f, 1 << 24)
            zpath.unlink()  # giải phóng ổ Colab
            if DRIVE_OK:
                print("Chép vào Drive:", DRIVE_OEP, "(vài phút)...")
                shutil.copytree(OEP_DIR, DRIVE_OEP, dirs_exist_ok=True)
                (DRIVE_OEP / "_done").write_text("ok")
            else:
                print("Không có Drive: dữ liệu chỉ nằm trên máy Colab, sẽ mất khi ngắt phiên.")
        else:
            print("Tải thất bại. Khóa Kaggle sai hoặc hết hạn: tạo token mới trên Kaggle rồi chạy lại ô này để nhập lại.")
            for f in (Path.home() / ".kaggle" / "access_token", Path.home() / ".kaggle" / "kaggle.json",
                      DRIVE_DATA / "access_token", DRIVE_DATA / "kaggle.json"):
                f.unlink(missing_ok=True)
            os.environ.pop("KAGGLE_API_TOKEN", None)
subjects = sorted({p.parent for p in OEP_DIR.rglob("gt.txt")}) if USE_OEP else []
USE_OEP = USE_OEP and len(subjects) > 0
print("OEP:", len(subjects), "người", "(TẮT — chỉ dùng dữ liệu tổng hợp)" if not USE_OEP else "")
if subjects:   # nhánh âm thanh chỉ có nếu bản đăng lại giữ cả .wav; thiếu thì masks[audio]=0, không phải lỗi
    n_wav = sum(1 for s in subjects for _ in s.glob("*.wav"))
    n_cam = sum(1 for s in subjects for f in s.glob("*1.avi") if f.is_file())
    print(f"  video webcam: {n_cam} file | âm thanh: {n_wav} file")
    if n_wav == 0:
        print("  ⚠️ Không có .wav — nhánh âm thanh sẽ trống (mask audio = 0). Ghi rõ điều này khi báo cáo.")
if subjects:
    print("Ví dụ gt.txt:", (subjects[0] / "gt.txt").read_text()[:200])

# %% [markdown]
# ### Đọc nhãn `gt.txt`
# Mỗi dòng: `bắt_đầu kết_thúc loại`. Thời gian dạng `MMSS` (vd `0123` = 1 phút 23 giây) hoặc `mm:ss` hoặc giây.
# Ô dưới **dừng lại** nếu quá 5% số dòng không đọc được, thay vì âm thầm bỏ qua.

# %%
def parse_time(tok: str) -> float:
    tok = tok.strip()
    if ":" in tok:
        parts = [float(x) for x in tok.split(":")]
        return sum(v * 60 ** (len(parts) - 1 - i) for i, v in enumerate(parts))
    if tok.isdigit() and len(tok) in (3, 4):
        if int(tok[-2:]) >= 60:
            raise ValueError(f"{tok} không phải MMSS")
        return int(tok[:-2]) * 60 + int(tok[-2:])
    return float(tok)


def parse_gt(path: Path) -> tuple[list[tuple[float, float, str]], list[str]]:
    """-> (các khoảng, các dòng không đọc được)."""
    out, bad = [], []
    for line in path.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        toks = line.replace(",", " ").split()
        try:
            a, b = parse_time(toks[0]), parse_time(toks[1])
            if b < a:
                raise ValueError("kết thúc trước bắt đầu")
        except (ValueError, IndexError):
            bad.append(line)
            continue
        out.append((a, max(b, a + 1), toks[2] if len(toks) > 2 else "?"))
    return out, bad


GT = {}
gt_info = {}
if USE_OEP:
    bad_lines = []
    for s in subjects:
        GT[s.name], bad = parse_gt(s / "gt.txt")
        bad_lines += [f"{s.name}: {b}" for b in bad]
    all_iv = [iv for v in GT.values() for iv in v]
    gt_info = {"intervals": len(all_iv), "bad_lines": bad_lines[:10],
               "types": pd.Series([iv[2] for iv in all_iv], dtype=object).value_counts().to_dict(),
               "example": (subjects[0] / "gt.txt").read_text(errors="ignore").splitlines()[:4]}
    print(gt_info)
    if len(bad_lines) > 0.05 * max(len(all_iv), 1):
        raise ValueError("gt.txt không đúng định dạng dự kiến; gửi các dòng trên để sửa parse_gt trước khi huấn luyện.")

# %% [markdown]
# ## 2. Trích đặc trưng OEP bằng đúng công thức của trình duyệt và server
# - Khuôn mặt: MediaPipe BlazeFace short-range, 1 khung/giây → `face_window` (6 điểm mốc → yaw/pitch).
# - Vật thể: khung 320 px (không làm mờ mặt từ 12/2026), JPEG như trình duyệt, gửi mỗi 2 giây; YOLO hậu xử lý như server (letterbox giữa,
#   **NMS trước khi đếm người thứ hai**); giữ kết quả 15 giây.
# - Âm thanh: Silero VAD từng khung 512 mẫu, lấy xác suất mới nhất mỗi 100 ms, ngưỡng 0,6 như trình duyệt.
# - Danh tính / trình duyệt / nhịp gõ / bài làm: OEP không có → mask = 0. Mục 5 tạo thêm bản **ghép nền vô hại** cho các
#   phương thức này để huấn luyện và đánh giá giống phiên thi thật.

# %%
import subprocess
import urllib.request

import cv2

BLAZE = DATA / "blaze_face_short_range.tflite"
if USE_OEP and not BLAZE.exists():
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite", BLAZE)
YOLO_ONNX = find_input("proctor_yolo.onnx")  # từ notebook 02; trên Kaggle là dataset đã Add Input
HAS_YOLO = YOLO_ONNX is not None
if USE_OEP and not HAS_YOLO:
    print("CẢNH BÁO: không tìm thấy proctor_yolo.onnx (đã tìm", OUT, "và /kaggle/input)."
          " Thiếu nhánh vật thể thì điều kiện 'có YOLO' ở mục 7 KHÔNG đạt, mô hình sẽ không được triển khai.")
    print("  Trên Kaggle: '+ Add Input' -> tab Upload -> tải file lên thành một dataset (để Private).")
else:
    print("Mô hình vật thể:", YOLO_ONNX)
EXTRACT_VERSION = "v2.3"   # v2.3: khung rõ mặt như trình duyệt từ 12/2026; v2.2: gộp hộp mặt trùng, khung vật thể mỗi 2 giây + xác nhận 2/3 khung


def make_face_detector():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    return vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(BLAZE)), min_detection_confidence=0.5)), mp


def vad_frames(video: Path) -> tuple[np.ndarray, np.ndarray]:
    """Cờ có tiếng nói + RMS mỗi 100 ms, như audio.ts. OEP ghi micro thành .wav riêng; không có thì lấy tiếng trong video."""
    from silero_vad import load_silero_vad
    src = next(iter(sorted(video.parent.glob("*.wav"))), video)
    wav = DATA / f"{video.parent.name}_16k.wav"
    wav.unlink(missing_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(wav)], check=False)
    if not wav.exists():
        return np.zeros(0, bool), np.zeros(0)
    import soundfile as sf
    audio, sr = sf.read(str(wav), dtype="float32")
    model = load_silero_vad()
    model.reset_states()
    with torch.no_grad():
        probs = np.array([float(model(torch.from_numpy(audio[a:a + 512]), sr).item())
                          for a in range(0, len(audio) - 511, 512)])
    ends = np.arange(1600, len(audio) + 1, 1600)
    if not len(probs) or not len(ends):
        return np.zeros(0, bool), np.zeros(0)
    last = ends // 512 - 1                                   # khung VAD đã xong gần nhất tại thời điểm lấy mẫu
    flags = probs[np.clip(last, 0, len(probs) - 1)] >= 0.6
    rms = np.array([np.sqrt(np.mean(audio[e - 341:e] ** 2) + 1e-12) for e in ends])  # 1024 mẫu @48 kHz của AnalyserNode
    return flags, rms


def extract_oep(subject: Path, yolo, on_step=lambda frac, note: None) -> dict | None:
    vids = sorted(subject.glob("*1.avi")) or sorted(subject.glob("*.avi"))  # *1.avi = webcam
    if not vids:
        return None
    video = vids[0]
    det, mp = make_face_detector()
    pick = random.Random(subject.name)  # lịch lấy khung cố định theo người
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps
    T = int(dur // WINDOW_S)
    face_samples = [[] for _ in range(T)]
    frames = []  # (giây, kết quả YOLO)
    next_frame = pick.randint(1, 2)
    for sec in range(int(dur)):
        on_step(0.95 * sec / max(int(dur), 1), f"khung hình {hms(sec)}/{hms(dur)}")
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        H, W = frame.shape[:2]
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        dets = sorted(res.detections, key=lambda d: -d.bounding_box.width * d.bounding_box.height)
        if dets:
            b = dets[0].bounding_box
            yaw, pitch = head_pose([(k.x, k.y) for k in dets[0].keypoints])
            n_faces = len(merge_faces([(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width,
                                        d.bounding_box.height) for d in dets]))
            s = {"count": n_faces, "yaw": yaw, "pitch": pitch, "cx": (b.origin_x + b.width / 2) / W,
                 "cy": (b.origin_y + b.height / 2) / H, "size": b.width * b.height / (W * H), "conf": dets[0].categories[0].score}
        else:
            s = {"count": 0, "yaw": 0, "pitch": 0, "cx": 0, "cy": 0, "size": 0, "conf": 0}
        k = int(sec // WINDOW_S)
        if k < T:
            face_samples[k].append(s)
        if yolo and sec >= next_frame:
            boxes = [(d.bounding_box.origin_x / W, d.bounding_box.origin_y / H, d.bounding_box.width / W,
                      d.bounding_box.height / H) for d in dets]
            frames.append((sec, yolo.predict(browser_frame(frame, boxes, min(480, max(320, yolo.size))))))
            next_frame = sec + 2
    cap.release()
    det.close()
    on_step(0.95, "âm thanh")
    flags, rms = vad_frames(video)
    gt = GT[subject.name]
    X, y, kind = [], [], []
    j = -1
    for k in range(T):
        t0, t1 = k * WINDOW_S, (k + 1) * WINDOW_S
        v = face_window(face_samples[k]) if face_samples[k] else {}
        a0, a1 = int(t0 * 10), int(t1 * 10)
        has_audio = len(flags) >= a1
        if has_audio:
            v.update(audio_window(list(flags[a0:a1]), list(rms[a0:a1])))
        while j + 1 < len(frames) and frames[j + 1][0] <= t1:
            j += 1
        has_obj = j >= 0 and t1 - frames[j][0] <= 30
        if has_obj:
            age = t1 - frames[j][0]
            v.update({**{g: 0.0 for g in frames[j][1]}, **confirm_objects(frames[max(0, j - 15):j + 1], t1)})
            v["obj_age"] = age
        masks = {"face": bool(face_samples[k]), "audio": has_audio, "object": has_obj}
        X.append(model_input(v, masks))
        hit = [typ for a, b, typ in gt if a < t1 and b > t0]
        y.append(int(bool(hit)))
        kind.append(hit[0] if hit else "")
    return {"id": f"oep:{subject.name}", "X": np.stack(X), "y": np.array(y, np.int64), "kind": np.array(kind, dtype=str),
            "tier": "mid", "source": "oep"}


oep_sessions = []
if USE_OEP:
    fp = hashlib.sha256(json.dumps([EXTRACT_VERSION, SCHEMA["features"], sorted(GT.items())], sort_keys=True).encode())
    if HAS_YOLO:
        fp.update(YOLO_ONNX.read_bytes())
    cache_name = f"oep_features_v2_{fp.hexdigest()[:12]}.npz"
    # Trích đặc trưng mất 30–60 phút và /kaggle/working bị xoá cuối phiên, nên nhận cả bản đã tải lên làm dataset.
    cache = find_input(cache_name) or (OUT / cache_name)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            oep_sessions = [{"id": str(i), "X": z[f"X{k}"], "y": z[f"y{k}"], "kind": z[f"kind{k}"], "tier": "mid",
                             "source": "oep"} for k, i in enumerate(z["ids"])]
        print("Dùng đặc trưng đã trích:", cache.name)
    else:
        yolo = YoloOnnx(YOLO_ONNX) if HAS_YOLO else None
        progress = ProgressTable([s.name for s in subjects], PROGRESS_LOG, "người", eta=True)
        for s in subjects:
            t0 = time.time()
            r = extract_oep(s, yolo, lambda frac, note: progress.set(s.name, force=False, state="đang trích", frac=frac, note=note))
            if r:
                oep_sessions.append(r)
            note = f"{len(r['y'])} cửa sổ · hết {hms(time.time() - t0)}" if r else "không có video, bỏ qua"
            progress.set(s.name, state="xong", frac=1.0, note=note)
            progress.say(f"[OEP {s.name}] {note}")
        cache = OUT / cache_name    # /kaggle/input read-only: luôn ghi vào thư mục kết quả
        np.savez_compressed(cache, ids=np.array([s["id"] for s in oep_sessions]),
                            **{f"{f}{k}": s[f] for k, s in enumerate(oep_sessions) for f in ("X", "y", "kind")})
        # tải ngay: đây là phần lâu nhất, và lần sau đưa file .npz lên làm dataset là khỏi trích lại
        download_to_pc([cache], "oep_dac_trung.zip", OUT, AUTO_DOWNLOAD)
    print(len(oep_sessions), "phiên OEP; tỉ lệ cửa sổ gian lận:",
          round(float(np.mean(np.concatenate([s["y"] for s in oep_sessions]))), 3))
    if HAS_YOLO:
        Xo = np.concatenate([s["X"] for s in oep_sessions])
        print("Tỉ lệ cửa sổ báo người thứ hai (≥0,5):", round(float((Xo[:, FI["obj_person_extra"]] >= 0.5).mean()), 3),
              "— OEP đa số chỉ có một người, nên con số này phải nhỏ.")

# %% [markdown]
# ## 3. Phiên thi tổng hợp
# **Chỉ bổ trợ huấn luyện.** Mỗi phiên = chuỗi cửa sổ 2 giây. Hành vi bình thường có ca vô hại dễ nhầm (thông báo làm mất focus,
# người đi ngang, giấy nháp, nhận nhầm điện thoại…). Phiên gian lận có 1–3 đoạn thuộc `EPISODES`, không phải lúc nào
# cũng lộ tín hiệu. Cửa sổ nhịp gõ lấy từ dữ liệu thật
# (notebook 01: B cho bình thường; T/FT cho chép câu trả lời LLM) nếu có file `keystroke_windows.parquet`.

# %%
KS = find_input("keystroke_windows.parquet") or (OUT / "keystroke_windows.parquet")
KFEATS = [f for f in FEATURES if MOD_OF[f] == "keystroke"]
if KS.exists():
    kw = pd.read_parquet(KS)
    KS_BONA = kw[kw.label == "B"][KFEATS].values.astype(np.float32)
    KS_COPY = kw[kw.label.isin(["T", "FT", "P", "FP"])][KFEATS].values.astype(np.float32)
    print("Nhịp gõ thật:", len(KS_BONA), "cửa sổ bình thường,", len(KS_COPY), "cửa sổ có hỗ trợ LLM")
else:
    KS_BONA = KS_COPY = None
    print("Không có keystroke_windows.parquet: dùng nhịp gõ mô phỏng (chạy notebook 01 để có dữ liệu thật).")


N_SYN, T_SYN = 200, 450  # 200 phiên × 15 phút: chỉ bổ trợ, không lấn át OEP
syn_sessions = make_synthetic_sessions(N_SYN, T_SYN, rng, ks_bona=KS_BONA, ks_copy=KS_COPY)
# phiên sạch không dùng để huấn luyện: một nửa để đặt ngưỡng của mô hình, một nửa để kiểm tra báo nhầm
clean_rng = np.random.default_rng(SEED + 1000)
clean = make_synthetic_sessions(300, T_SYN, clean_rng, cheat_rate=0.0, ks_bona=KS_BONA, ks_copy=KS_COPY)
CLEAN_CALIB, CLEAN_CHECK = clean[:150], clean[150:]
print(len(syn_sessions), "phiên tổng hợp để huấn luyện; tỉ lệ cửa sổ gian lận",
      round(float(np.mean(np.concatenate([s["y"] for s in syn_sessions]))), 3))

# %% [markdown]
# ## 4. (Tùy chọn) Dữ liệu thật từ ExamGuard
# Trang **Thống kê → "Xuất đặc trưng + nhãn (giả danh)"** tạo CSV: mỗi dòng một cửa sổ; `window_label` = 1 (giám thị xác
# nhận cờ) / 0 (bác cờ hoặc phiên được rà soát là sạch) / trống (chưa biết). Tải CSV lên Drive rồi đặt đường dẫn.

# %%
PLATFORM_CSV = OUT / "features_exam.csv"
platform_sessions = []
if PLATFORM_CSV.exists():
    pdf = pd.read_csv(PLATFORM_CSV)
    for sid, g in pdf.groupby("session"):
        g = g.sort_values("t")
        vals = g[FEATURES].values.astype(np.float32)
        mk = g[[f"mask_{m}" for m in MODALITIES]].values.astype(np.float32)
        X = np.concatenate([np.clip(vals / SCALES, -5, 5) * np.repeat(mk, [MOD_SLICES[m].stop - MOD_SLICES[m].start for m in MODALITIES], 1), mk], 1)
        yl = g.window_label.values
        platform_sessions.append({"id": f"exam:{sid}", "X": X, "y": np.nan_to_num(yl.astype(float), nan=-1).astype(np.int64),
                                  "tier": g.tier.iloc[0], "source": "platform"})
    print(len(platform_sessions), "phiên thật từ ExamGuard (nhãn -1 = chưa biết)")

# %% [markdown]
# ## 5. Huấn luyện
# - **Tiền huấn luyện tự giám sát:** che ngẫu nhiên một phương thức, học tái tạo đặc trưng bị che (không cần nhãn).
# - **Tinh chỉnh MIL:** chia phiên thành đoạn 150 cửa sổ (5 phút). Mất mát = BCE theo cửa sổ (nơi có nhãn) + BCE mức túi
#   (túi dương nếu đoạn có gian lận, điểm túi = log-sum-exp mềm của điểm cửa sổ).
# - **Modality dropout:** mỗi đoạn tắt ngẫu nhiên từng phương thức với xác suất 0,3 (bắt buộc vì máy yếu / thiếu tín hiệu).
# - **Cân bằng nguồn:** mỗi người OEP trong tập huấn luyện có 1 bản gốc + 5 bản ghép nền vô hại, để OEP chiếm khoảng 40%.

# %%
from torch import nn

CHUNK = 150
BATCH = 32
NF = len(FEATURES)
MOD_WIDTH = [MOD_SLICES[m].stop - MOD_SLICES[m].start for m in MODALITIES]


def chunks(sess_list, chunk=CHUNK, stride=CHUNK // 2):
    xs, ys = [], []
    for s in sess_list:
        X, y = s["X"], s["y"]
        starts = list(range(0, max(1, len(X) - chunk + 1), stride))
        if len(X) > chunk and starts[-1] != len(X) - chunk:
            starts.append(len(X) - chunk)  # không bỏ phần cuối phiên
        for a in starts:
            xc, yc = X[a:a + chunk], y[a:a + chunk]
            if len(xc) < chunk:
                xc = np.concatenate([xc, np.zeros((chunk - len(xc), DIM), np.float32)])
                yc = np.concatenate([yc, -np.ones(chunk - len(yc), np.int64)])
            xs.append(xc)
            ys.append(yc)
    return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys))


def modality_dropout(x, p=0.3):
    if p <= 0:
        return x
    B = x.shape[0]
    drop = (torch.rand(B, 1, len(MODALITIES), device=x.device) < p).float()
    keep = 1 - drop
    feat_keep = torch.repeat_interleave(keep, torch.tensor(MOD_WIDTH, device=x.device), dim=-1)
    x = x.clone()
    x[..., :NF] *= feat_keep
    x[..., NF:] *= keep
    return x


PRE_EPOCHS, FT_EPOCHS = 3, 10


def pretrain(model, X, epochs=PRE_EPOCHS, lr=2e-3, on_epoch=lambda n, note: None):
    opt = torch.optim.AdamW(model.parameters(), lr)
    for ep in range(epochs):
        tot = 0
        for idx in torch.randperm(len(X)).split(BATCH):
            x = X[idx].to(DEV)
            m = torch.randint(0, len(MODALITIES), (len(x),), device=DEV)
            keep = torch.ones(len(x), 1, len(MODALITIES), device=DEV)
            keep[torch.arange(len(x)), 0, m] = 0
            feat_keep = torch.repeat_interleave(keep, torch.tensor(MOD_WIDTH, device=DEV), -1)
            xin = x.clone()
            xin[..., :NF] *= feat_keep
            xin[..., NF:] *= keep
            _, _, rec = model(xin)
            target_mask = (1 - feat_keep) * torch.repeat_interleave(x[..., NF:], torch.tensor(MOD_WIDTH, device=DEV), -1)
            loss = (((rec - x[..., :NF]) ** 2) * target_mask).sum() / target_mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        on_epoch(ep + 1, f"tiền huấn luyện {ep + 1}/{epochs} · mất mát {tot:.2f}")


def finetune(model, X, Y, epochs=FT_EPOCHS, lr=2e-3, p_drop=0.3, bag_w=1.0, on_epoch=lambda n, note: None):
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    pos = (Y == 1).float().sum()
    neg = (Y == 0).float().sum()
    pw = torch.tensor(float(neg / pos.clamp(min=1)), device=DEV).clamp(max=20)
    for ep in range(epochs):
        model.train()
        tot = 0
        for idx in torch.randperm(len(X)).split(BATCH):
            x, y = modality_dropout(X[idx].to(DEV), p_drop), Y[idx].to(DEV)
            logits, _, _ = model(x)
            lab = y >= 0
            w_loss = nn.functional.binary_cross_entropy_with_logits(logits[lab], y[lab].float(), pos_weight=pw) if lab.any() else 0
            bag_y = (y == 1).any(1).float()
            bag_known = lab.any(1)
            bag_logit = torch.logsumexp(logits.masked_fill(~lab, -1e4), 1) - math.log(CHUNK)
            b_loss = nn.functional.binary_cross_entropy_with_logits(bag_logit[bag_known], bag_y[bag_known]) if bag_known.any() else 0
            loss = w_loss + bag_w * b_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        on_epoch(ep + 1, f"tinh chỉnh {ep + 1}/{epochs} · mất mát {tot:.2f}")
    return model.eval()


@torch.no_grad()
def predict_session(model, X: np.ndarray) -> np.ndarray:
    """Streaming từ đầu đến cuối phiên (giống server)."""
    logits, _, _ = model(torch.tensor(X[None]).to(DEV))
    return torch.sigmoid(logits)[0].cpu().numpy()


@torch.no_grad()
def predict_many(model, sess_list) -> list[np.ndarray]:
    """Như predict_session, cho các phiên cùng độ dài: chạy theo lô cho nhanh."""
    out = []
    for a in range(0, len(sess_list), 64):
        logits, _, _ = model(torch.tensor(np.stack([s["X"] for s in sess_list[a:a + 64]])).to(DEV))
        out += list(torch.sigmoid(logits).cpu().numpy())
    return out


def server_risk(p: np.ndarray, decay=0.9) -> np.ndarray:
    """Giống backend: risk_t = max(decay·risk_{t-1}, 100·p_t)."""
    r, out = 0.0, []
    for v in p:
        r = max(decay * r, 100 * float(v))
        out.append(r)
    return np.array(out)

# %% [markdown]
# ## 6. Đánh giá trên OEP (chia theo người, 5 fold)
# - Người ở fold kiểm tra **không** có mặt lúc huấn luyện. Dữ liệu tổng hợp chỉ nằm ở phía huấn luyện.
# - Hai biến thể kiểm tra: **gốc** (chỉ mặt + vật thể + âm thanh) và **ghép nền** (đủ phương thức, giống phiên thi thật).
# - Mốc so sánh: điểm luật từng cửa sổ và điểm luật làm trơn như server. Mô hình phải hơn **cả hai**.
# - `RUN_ABLATIONS = True` chỉ cần cho bài báo (chậm hơn ~3 lần).

# %%
from sklearn.model_selection import GroupKFold

RUN_ABLATIONS = False
OEP_COPIES = 5          # số bản ghép nền mỗi người khi huấn luyện
ADD_WINDOW_FPR = 0.001  # tỉ lệ cửa sổ sạch OEP mà riêng mô hình được phép vượt ngưỡng cờ
ADD_SESSION_FPR = 0.02  # tỉ lệ phiên sạch mà riêng mô hình được phép gắn cờ
FULL = "Hợp nhất (OEP + tổng hợp)"
VARIANTS = ("gốc", "ghép nền")

configs = {FULL: {}, "Chỉ huấn luyện OEP": {"use_synth": False}}
if RUN_ABLATIONS:
    configs.update({"Bỏ tiền huấn luyện": {"pretrain_on": False}, "Bỏ modality dropout": {"p_drop": 0.0},
                    "Bỏ cổng hợp nhất": {"no_gate": True}})
    configs.update({f"Chỉ {m}": {"only_modality": m} for m in ("face", "object", "audio")})  # các nhánh OEP có


def augment_oep(sess_list, seed: int):
    r = np.random.default_rng(seed)
    out = list(sess_list)
    for s in sess_list:
        out += [{**s, "X": with_benign_background(s["X"], r, KS_BONA)} for _ in range(OEP_COPIES)]
    return out


bg_rng = np.random.default_rng(SEED + 2000)
oep_test = {"gốc": oep_sessions,
            "ghép nền": [{**s, "X": with_benign_background(s["X"], bg_rng, KS_BONA)} for s in oep_sessions]}


def restrict(sess_list, only_modality):
    if only_modality is None:
        return sess_list
    out = []
    for s in sess_list:
        X = s["X"].copy()
        for k, m in enumerate(MODALITIES):
            if m != only_modality:
                X[:, MOD_SLICES[m]] = 0
                X[:, NF + k] = 0
        out.append({**s, "X": X})
    return out


def train_model(oep_train, platform_train, seed: int, use_synth=True, pretrain_on=True, p_drop=0.3, only_modality=None,
                no_gate=False, progress=None, row=None):
    torch.manual_seed(seed)
    model = build_fusion_model().to(DEV)
    if no_gate:
        model.gate.weight.data.zero_()
        model.gate.bias.data.zero_()
        model.gate.requires_grad_(False)
    train_s = augment_oep(oep_train, seed) + (syn_sessions if use_synth else []) + platform_train
    Xc, Yc = chunks(restrict(train_s, only_modality))
    n_pre, t0, last = PRE_EPOCHS if pretrain_on else 0, time.time(), [""]

    def on_epoch(done, note):
        last[0] = note
        if progress:
            progress.set(row, state="đang huấn luyện", frac=0.98 * done / (n_pre + FT_EPOCHS), note=note)

    if pretrain_on:
        pretrain(model, Xc, on_epoch=on_epoch)
    finetune(model, Xc, Yc, p_drop=p_drop, on_epoch=lambda n, note: on_epoch(n_pre + n, note))
    if progress:
        progress.say(f"[{row}] huấn luyện xong, hết {hms(time.time() - t0)} | {last[0]}")
    return model


can_evaluate = len(oep_sessions) >= 5
n_folds = 5
oep_fold = np.zeros(len(oep_sessions), int)
if can_evaluate:
    groups = [s["id"] for s in oep_sessions]
    for fold, (_, te) in enumerate(GroupKFold(n_splits=n_folds).split(oep_sessions, groups=groups)):
        oep_fold[te] = fold
platform_fold = np.arange(len(platform_sessions)) % n_folds

oof = {c: {v: [None] * len(oep_sessions) for v in VARIANTS} for c in configs}
platform_oof = [None] * len(platform_sessions)
fold_clean_calib, fold_clean_check = [], []
if can_evaluate:
    progress = ProgressTable([f"Fold {f + 1}/{n_folds} · {c}" for f in range(n_folds) for c in configs], PROGRESS_LOG,
                             "lần huấn luyện", eta=True)
    for fold in range(n_folds):
        tr_oep = [s for s, f in zip(oep_sessions, oep_fold) if f != fold]
        tr_platform = [s for s, f in zip(platform_sessions, platform_fold) if f != fold]
        for name, cfg in configs.items():
            row = f"Fold {fold + 1}/{n_folds} · {name}"
            model = train_model(tr_oep, tr_platform, SEED + fold, **cfg, progress=progress, row=row)
            only = cfg.get("only_modality")
            for v in VARIANTS:
                for i in np.where(oep_fold == fold)[0]:
                    oof[name][v][i] = predict_session(model, restrict([oep_test[v][i]], only)[0]["X"])
            if name == FULL:
                fold_clean_calib.append(predict_many(model, CLEAN_CALIB))
                fold_clean_check.append(predict_many(model, CLEAN_CHECK))
                for i in np.where(platform_fold == fold)[0]:
                    platform_oof[i] = predict_session(model, platform_sessions[i]["X"])
            progress.set(row, state="xong", frac=1.0)
else:
    print("Không đủ dữ liệu OEP: không đánh giá được, mô hình sẽ KHÔNG được phép triển khai.")

# %% [markdown]
# ### Bảng kết quả chính (OEP)
# Chỉ dùng bảng này cho bài báo. Cột `ΔAP` so với mốc luật tốt nhất; chỉ kết luận "hơn luật" khi cận dưới khoảng tin cậy > 0.
# OEP không có phiên nào hoàn toàn sạch nên **không** báo cáo AUC / báo nhầm mức phiên trên OEP.

# %%
rows, comparisons, oep_eval = [], {}, {}
if can_evaluate:
    y_all = np.concatenate([s["y"] for s in oep_sessions])
    who = np.concatenate([[i] * len(s["y"]) for i, s in enumerate(oep_sessions)])
    type_all = np.concatenate([s["kind"] for s in oep_sessions])
    for v in VARIANTS:
        per = [rule_score_matrix(s["X"]).astype(np.float64) for s in oep_test[v]]
        scores = {"Luật ngưỡng": np.concatenate(per), "Luật ngưỡng + làm trơn": np.concatenate([server_risk(p) for p in per])}
        scores.update({c: np.concatenate(oof[c][v]) for c in configs})
        oep_eval[v] = scores
        ap = {name: summarize(y_all, sc) for name, sc in scores.items()}
        best_rule = max(("Luật ngưỡng", "Luật ngưỡng + làm trơn"), key=lambda n: ap[n]["ap"])
        comparisons[v] = {b: bootstrap_ap_diff(y_all, scores[FULL], scores[b], who)
                          for b in ("Luật ngưỡng", "Luật ngưỡng + làm trơn", *[c for c in configs if c != FULL])}
        for name, sc in scores.items():
            row = {"kiểm tra": v, "cấu hình": name, **{k: x for k, x in ap[name].items() if k not in ("n", "pos")}}
            if name in configs:
                d = bootstrap_ap_diff(y_all, sc, scores[best_rule], who)
                row.update({"ΔAP so luật": d["diff"], "KTC95": f"[{d['lo']}, {d['hi']}]"})
            rows.append(row)
report = pd.DataFrame(rows)
report.to_csv(RUN_DIR / "results_oep.csv", index=False)
report

# %% [markdown]
# ### Theo loại gian lận của OEP
# Recall ở ngưỡng có 5% cửa sổ sạch bị báo nhầm. Mã loại lấy nguyên từ `gt.txt` (ý nghĩa xem READ_ME của OEP).

# %%
type_rows = []
if can_evaluate:
    for name in ("Luật ngưỡng", FULL):
        sc = oep_eval["gốc"][name]
        thr = np.quantile(sc[y_all == 0], 0.95)
        for t in sorted(set(type_all[y_all == 1])):
            m = (y_all == 1) & (type_all == t)
            type_rows.append({"cấu hình": name, "loại": str(t), "cửa sổ": int(m.sum()),
                              "recall@fpr5%": round(float((sc[m] > thr).mean()), 3)})
pd.DataFrame(type_rows)

# %% [markdown]
# ## 7. Huấn luyện mô hình cuối, điều kiện triển khai, xuất ONNX
# Server (`backend/app/services/risk.py`) nhận: input `x[1, 62]`, `h[1, 64]` → output `prob`, `h_out`, `gates`, và chỉ nạp
# file có `deploy_ok=1` cùng `model_cut` trong metadata. Điểm cuối = **max(điểm luật, điểm mô hình đã hiệu chỉnh)**.
#
# Ngưỡng `model_cut` đặt đủ cao để riêng mô hình chỉ thêm rất ít báo nhầm. Khi đánh giá fold k, ngưỡng không dùng nhãn fold k.
#
# Điều kiện triển khai (**không nới để cho qua**):
# 1. Có YOLO và ít nhất 20 người OEP.
# 2. AP trên OEP hơn cả hai mốc luật ở cả hai biến thể (cận dưới KTC95 > 0).
# 3. Điểm ghép bắt được nhiều hơn luật ở ngưỡng cờ 60, báo nhầm cửa sổ tăng ≤ 0,5 điểm %.
# 4. Trên phiên sạch tổng hợp, số phiên bị gắn cờ tăng ≤ 5 điểm % so với luật.

# %%
def choose_cut(oof_neg, clean_preds) -> float:
    return max(cut_at_fpr(oof_neg, ADD_WINDOW_FPR),
               cut_at_fpr(np.array([p.max() for p in clean_preds]), ADD_SESSION_FPR))


def flagged_share(sess_list, preds, cut) -> tuple[float, float]:
    """Tỉ lệ phiên có ít nhất một cửa sổ đạt ngưỡng cờ: (luật, ghép)."""
    r, h = [], []
    for s, p in zip(sess_list, preds):
        rs = rule_score_matrix(s["X"]).astype(np.float64)
        r.append((rs >= FLAG_SCORE - 1e-6).any())
        h.append((hybrid_score(rs, p, cut) >= FLAG_SCORE - 1e-6).any())
    return float(np.mean(r)), float(np.mean(h))


progress = ProgressTable(["Mô hình cuối"], PROGRESS_LOG, "mô hình", eta=True)
final = train_model(oep_sessions, platform_sessions, SEED, progress=progress, row="Mô hình cuối")
progress.set("Mô hình cuối", state="xong", frac=1.0)
final_calib = predict_many(final, CLEAN_CALIB)
final_check = predict_many(final, CLEAN_CHECK)

checks, operating, clean_flags, fold_cuts = {}, {}, {}, []
checks["có YOLO"] = bool(HAS_YOLO)
checks["≥ 20 người OEP"] = len(oep_sessions) >= 20
model_cut = 1 - 1e-7
if can_evaluate:
    win_fold = np.concatenate([[f] * len(s["y"]) for s, f in zip(oep_sessions, oep_fold)])
    for fold in range(n_folds):
        other = (y_all == 0) & (win_fold != fold)
        neg = np.concatenate([oep_eval[v][FULL][other] for v in VARIANTS])
        fold_cuts.append(choose_cut(neg, fold_clean_calib[fold]))
    model_cut = choose_cut(np.concatenate([oep_eval[v][FULL][y_all == 0] for v in VARIANTS]), final_calib)
    for v in VARIANTS:
        rule = oep_eval[v]["Luật ngưỡng"]
        hyb = np.zeros_like(rule)
        for fold, cut in enumerate(fold_cuts):
            m = win_fold == fold
            hyb[m] = hybrid_score(rule[m], oep_eval[v][FULL][m], cut)
        r_on, h_on = rule >= FLAG_SCORE - 1e-6, hyb >= FLAG_SCORE - 1e-6
        operating[v] = {"recall luật": float(r_on[y_all == 1].mean()), "recall ghép": float(h_on[y_all == 1].mean()),
                        "báo nhầm luật": float(r_on[y_all == 0].mean()), "báo nhầm ghép": float(h_on[y_all == 0].mean())}
        for b in ("Luật ngưỡng", "Luật ngưỡng + làm trơn"):
            checks[f"AP hơn {b} ({v})"] = comparisons[v][b]["lo"] > 0
        checks[f"recall ghép hơn luật ({v})"] = operating[v]["recall ghép"] > operating[v]["recall luật"]
        checks[f"báo nhầm tăng ≤ 0,5 điểm % ({v})"] = operating[v]["báo nhầm ghép"] - operating[v]["báo nhầm luật"] <= 0.005
    shares = [flagged_share(CLEAN_CHECK, p, c) for p, c in zip(fold_clean_check, fold_cuts)]
    shares.append(flagged_share(CLEAN_CHECK, final_check, model_cut))
    clean_flags = {"luật": shares[-1][0], "ghép (tệ nhất)": max(h for _, h in shares)}
    checks["phiên sạch bị cờ tăng ≤ 5 điểm %"] = max(h - r for r, h in shares) <= 0.05
else:
    checks["có đánh giá trên OEP"] = False

DEPLOY_OK = all(checks.values())
for k, v in checks.items():
    print("ĐẠT     " if v else "KHÔNG ĐẠT", k)

final = final.cpu().eval()
onnx_path = str(RUN_DIR / ("fusion_gru.onnx" if DEPLOY_OK else "fusion_gru.KHONG_TRIEN_KHAI.onnx"))
export_fusion_onnx(final, onnx_path)
set_onnx_metadata(onnx_path, {"deploy_ok": int(DEPLOY_OK), "model_cut": repr(float(model_cut))})
err = check_onnx_parity(final, onnx_path, syn_sessions[0]["X"][:200])
print("Sai khác ONNX vs PyTorch:", err)
if DEPLOY_OK:
    print("ĐƯỢC triển khai. Chép file này vào ExamGuard/backend/models/fusion_gru.onnx:", onnx_path)
else:
    print("KHÔNG triển khai: giữ luật ngưỡng. Đừng đổi tên file này để chép vào server (server cũng sẽ từ chối).")
if ON_KAGGLE:
    print("\nKaggle: bấm Save Version NGAY — /kaggle/working (gồm cả", cache_name if USE_OEP else "file ONNX",
          ") mất khi phiên kết thúc.")

# %% [markdown]
# ## 8. Ngưỡng theo hạng máy (C5)
# **Chỉ** tính từ phiên sạch **thật** (CSV ở mục 4), cần ≥ 100 phiên sạch mỗi hạng máy. Không suy ngưỡng từ phiên tổng hợp.
# Chưa đủ dữ liệu thì giữ ngưỡng mặc định của server (low 70, mid 60, high 60).

# %%
TARGET_FPR = 0.05
MIN_CLEAN_PER_TIER = 100
tiers = {}
if DEPLOY_OK and platform_sessions:
    for tier in ("low", "mid", "high"):
        peaks = []
        for s, p, f in zip(platform_sessions, platform_oof, platform_fold):
            if s["tier"] != tier or not (s["y"] == 0).all():
                continue
            peaks.append(100 * float(hybrid_score(rule_score_matrix(s["X"]), p, fold_cuts[f]).max()))
        if len(peaks) < MIN_CLEAN_PER_TIER:
            print(f"{tier}: mới có {len(peaks)} phiên sạch thật, giữ mặc định")
            continue
        thr = flag_threshold_at_fpr(np.array(peaks), TARGET_FPR)
        if thr is None:
            print(f"{tier}: không đạt được mức báo nhầm mục tiêu, giữ mặc định")
            continue
        tiers[tier] = {"threshold": thr, "clean_sessions": len(peaks), "fpr@thr": float(np.mean(np.array(peaks) >= thr))}
if tiers:
    print("TIER_THRESHOLDS=" + ",".join(f"{k}:{v['threshold']}" for k, v in tiers.items()))
else:
    print("Giữ ngưỡng mặc định; không cần sửa backend/.env.")

# %% [markdown]
# ## TÓM TẮT — sao chép toàn bộ kết quả ô dưới để gửi đi

# %%
summary = {"deploy_ok": DEPLOY_OK, "checks": checks, "oep": report.to_dict(orient="records"),
           "by_type": type_rows, "comparisons": comparisons, "operating_at_60": operating, "clean_flags": clean_flags,
           "model_cut": model_cut, "tiers": tiers, "gt": gt_info,
           "n": {"oep": len(oep_sessions), "synthetic_train": len(syn_sessions), "platform": len(platform_sessions),
                 "keystroke_real": KS_BONA is not None, "yolo": HAS_YOLO},
           "synthetic_kinds": EPISODES}
with open(RUN_DIR / "fusion_report.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
print("===== TÓM TẮT NOTEBOOK 03 v2 =====")
print(report.to_string(index=False))
for key in ("by_type", "operating_at_60", "clean_flags", "checks", "gt", "n", "deploy_ok", "model_cut"):
    print(key, "=", json.dumps(summary[key], ensure_ascii=False, default=str))
print("Thư mục kết quả:", RUN_DIR)
download_to_pc(sorted(p for p in RUN_DIR.iterdir() if p.is_file()), "notebook03_ket_qua.zip", OUT, AUTO_DOWNLOAD)
