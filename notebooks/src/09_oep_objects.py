# %% [markdown]
# # 09 · Vật thể trên OEP: đo khoảng cách miền của YOLO và hiệu chỉnh ngưỡng
#
# Notebook 02 huấn luyện YOLO trên ảnh **COCO + Open Images (bản cũ mô phỏng làm mờ mặt; từ 12/2026 thì không)**. Nó chưa bao giờ thấy ảnh
# thật từ webcam phòng thi: độ phân giải thấp, nén JPEG 0,7, ánh sáng trong nhà. Notebook này
# đo **khoảng cách miền** đó trên OEP và đưa ra ngưỡng theo từng lớp.
#
# **Nhãn ở mức khung, không phải hộp — và đó là lựa chọn đúng, không phải cắt bớt.** Server chỉ tiêu thụ
# `obj_phone`, `obj_book`, `obj_headphone`, `obj_screen` dưới dạng **xác suất một con số cho cả khung**
# (`risk.py` so với 0,5), chứ không dùng toạ độ hộp. Chỉ `obj_person_extra` cần hộp, và cũng chỉ cần **đếm** được
# từ 2 người sau NMS. Vậy nhãn đúng để đo là: mỗi khung có những lớp nào + có mấy người. Gắn nhãn kiểu này nhanh
# hơn vẽ hộp khoảng 20 lần (~1–2 giây/khung) và đo đúng cái production dùng.
#
# **OEP không có nhãn vật thể.** Nhãn `gt.txt` của OEP là *khoảng thời gian + loại hành vi*. Nhãn vật thể sinh ra ở
# notebook này là **nhãn của chúng ta**, do người trong nhóm soát — phải nói rõ như vậy khi viết bài, và phải báo
# cáo số người gắn nhãn cùng mức đồng thuận nếu có hơn một người.
#
# **Bốn việc:**
# 1. Lấy khung theo **đúng nhịp và đúng cách xử lý của trình duyệt** (`browser_frame`: 320 px, không làm mờ mặt từ 12/2026, JPEG 70).
# 2. Gắn nhãn mức khung bằng công cụ soát trong notebook (nhãn giả từ YOLO hiện tại điền trước, người chỉ sửa).
# 3. Đo AP / recall ở FPR thấp **chia theo người**, so với ngưỡng 0,5 đang dùng trong `risk.py`.
# 4. Hiệu chỉnh ngưỡng từng lớp; tuỳ chọn tinh chỉnh YOLO bằng nhãn giả đã được người xác nhận.
#
# **Chạy được trên cả Kaggle và Colab.** Trên Kaggle thì bộ dữ liệu đã nằm sẵn ở `/kaggle/input/oep-dataset`,
# **không phải tải 12 GB** — đó là lý do nên chạy ở đây. Trên Colab thì tải qua Kaggle API như notebook 03.
#
# **Nguồn dữ liệu và giấy phép — đọc trước khi dùng cho bài báo.** Bộ trên Kaggle
# (`raajanwankhade/oep-dataset`, "MSU Online Exam Proctoring Dataset") đúng là dữ liệu OEP gốc: 24 thư mục
# `subject1`…`subject24`, mỗi thư mục 4 file, kèm `READ_ME.txt`, phần mô tả là nguyên văn abstract của bài gốc.
# Nhưng đây là **bản đăng lại bởi người thứ ba**, và Kaggle ghi **License: Unknown** — tức không có ai cấp quyền
# phát hành lại. Bản chính thức là `cvlab.cse.msu.edu/oep-dataset.html`. Dùng bản Kaggle để chạy thí nghiệm thì
# tiện, nhưng khi công bố: **trích dẫn Atoum et al.**, và nên xin bản chính thức từ trang MSU để chắc chắn về điều
# kiện sử dụng. Không phát hành lại khung ảnh OEP trong bất kỳ sản phẩm nào của repo này.
#
# **Chạy lại = tiếp tục.** Nhãn được ghi dần vào một file JSON theo khoá khung tiền định (người + mốc giây), nên
# đóng notebook giữa buổi gắn nhãn không mất gì. Tên file nhãn mang **dấu vân tay cấu hình lấy khung**: đổi nhịp
# lấy khung hay số khung mỗi người là tập khung khác, nhãn cũ không được coi là của tập mới.
#
# Thời gian: lấy khung ~15–25 phút cho 24 người; gắn nhãn ~20–40 phút cho ~960 khung; đo ~1 phút;
# tinh chỉnh (tuỳ chọn) ~20–40 phút trên GPU.

# %%
!pip -q install ultralytics onnx onnxruntime opencv-python-headless mediapipe ipywidgets

# %% [markdown]
# ## 1. Cấu hình, nhận nền tảng, tìm dữ liệu
#
# Ô này **dừng hẳn** nếu không thấy OEP ở đâu cả, thay vì chạy tiếp rồi ra bảng rỗng.
#
# Trên Colab: kết quả vào `MyDrive/examguard/oep_objects/`. Trên Kaggle: vào `/kaggle/working/oep_objects/`
# (nhớ **Save Version** để giữ lại, `/kaggle/working` mất khi phiên kết thúc).

# %%
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

SEED = 0
FRAMES_PER_SUBJECT = 40    # 24 người × 40 = 960 khung; giảm xuống 10 để chạy thử
FRAME_EVERY_S = 7.0        # nhịp lấy khung; production gửi khung mẫu ~2 s; ở đây thưa hơn để đỡ gắn nhãn
WIDTH = 320                # đúng kích thước trình duyệt gửi lên
JPEG_Q = 70                # đúng chất lượng của cameraFrame (face.ts)
TEST_SUBJECTS = 8          # số người để dành cho tập kiểm tra (chia theo NGƯỜI, không theo khung)
REQUIRE_ALL_SUBJECTS = True   # dừng nếu không đủ 24 người — tải thiếu là số liệu vô nghĩa
SUBJECTS_EXPECTED = 24

ON_KAGGLE = Path("/kaggle/input").is_dir()
ON_COLAB = "google.colab" in sys.modules or Path("/content").is_dir()

if ON_KAGGLE:
    OUT = Path("/kaggle/working")
    cands = sorted(Path("/kaggle/input").rglob("READ_ME.txt"))
    OEP_DIR = cands[0].parent if cands else None
    print("Nền tảng: Kaggle. Dữ liệu đã mount, không phải tải.")
else:
    OUT = Path("/content/examguard")
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/examguard")
    except Exception as e:
        raise SystemExit(
            "DỪNG: không mount được Drive (%s). Kết quả sẽ rơi vào /content và mất khi runtime chết."
            " Muốn chạy thử không cần Drive thì sửa ô này." % e)
    OEP_DIR = Path("/content/oep")
    if not any(OEP_DIR.rglob("gt.txt")):
        drive_oep = OUT.parent / "examguard_data" / "oep"
        if (drive_oep / "_done").exists():
            print("Chép OEP từ Drive...")
            shutil.copytree(drive_oep, OEP_DIR, dirs_exist_ok=True)
        else:
            raise SystemExit(
                "DỪNG: không thấy OEP. Cách nhanh nhất là chạy notebook này **trên Kaggle**"
                " (dataset raajanwankhade/oep-dataset đã mount sẵn, không phải tải 12 GB)."
                " Hoặc chạy mục 1 của notebook 03 trước để nó tải và cache OEP lên Drive.")
    print("Nền tảng: Colab.")

RUN = OUT / "oep_objects"
RUN.mkdir(parents=True, exist_ok=True)
FRAMES = RUN / "frames"
FRAMES.mkdir(exist_ok=True)

if OEP_DIR is None or not any(Path(OEP_DIR).rglob("gt.txt")):
    raise SystemExit("DỪNG: không tìm thấy OEP (không có file gt.txt nào).")

subjects = sorted((p for p in Path(OEP_DIR).iterdir() if p.is_dir() and any(p.glob("*.avi"))),
                  key=lambda p: int("".join(c for c in p.name if c.isdigit()) or 0))
print(f"OEP: {OEP_DIR}\nSố người: {len(subjects)}/{SUBJECTS_EXPECTED}")
if len(subjects) < SUBJECTS_EXPECTED:
    msg = (f"chỉ thấy {len(subjects)}/{SUBJECTS_EXPECTED} người. Chia theo người sẽ còn rất ít fold,"
           " và con số không so sánh được với notebook 03.")
    if REQUIRE_ALL_SUBJECTS:
        raise SystemExit("DỪNG: " + msg)
    print("⚠️", msg)

# Dấu vân tay cấu hình lấy khung: đổi nhịp/số khung là tập khung khác ⇒ nhãn cũ không còn là nhãn của tập này.
SAMP_SIG = hashlib.sha1(json.dumps(
    {"n": FRAMES_PER_SUBJECT, "every": FRAME_EVERY_S, "w": WIDTH, "q": JPEG_Q,
     "subjects": [s.name for s in subjects]}, sort_keys=True).encode()).hexdigest()[:8]
LABELS_JSON = RUN / f"labels_{SAMP_SIG}.json"
print(f"Dấu vân tay cách lấy khung: {SAMP_SIG} -> {LABELS_JSON.name}")

GROUPS = ["obj_phone", "obj_book", "obj_headphone", "obj_person_extra", "obj_screen"]
RULE_THR = 0.5   # ngưỡng đang dùng trong backend/app/services/risk.py cho MỌI lớp obj_*

# %% [markdown]
# ## 2. Lấy khung đúng như trình duyệt gửi lên
#
# Chỉ dùng **webcam** (`*1.avi`) — đúng camera mà ExamGuard có. OEP còn một `wearcam` gắn trên kính, hệ thống thật
# không có nên bỏ.
#
# Mỗi khung đi qua `eg_common.browser_frame`: thu nhỏ còn 320 px (từ 12/2026 **không** làm mờ mặt; hộp mặt
# BlazeFace short-range vẫn dò để vẽ bằng chứng; `blur_faces=True` để tái lập bản cũ) → nén JPEG chất lượng 70 → giải nén lại. Đây đúng
# là bức ảnh mà server nhìn thấy, không phải ảnh sạch.
#
# Khung được lấy ở các mốc **cách đều `FRAME_EVERY_S` giây** (tiền định, có seed) thay vì ngẫu nhiên 5–10 s như
# production: cần lấy lại đúng tập khung đó mỗi lần chạy để nhãn còn dùng được.

# %%
import urllib.request

import cv2

# Hai ô "Mã dùng chung" ở đầu notebook ghi eg_common.py vào thư mục làm việc. Bỏ qua chúng (hay chạy ô lẻ từ
# giữa notebook) thì import dưới hỏng với ModuleNotFoundError trống nghĩa — nói thẳng phải làm gì.
_common = next((d for d in (Path.cwd(), Path("/kaggle/working"), Path("/content")) if (d / "eg_common.py").exists()),
               None)
if _common is None:  # tìm rộng hơn: có người tải eg_common.py lên thành Kaggle Dataset rồi Add Data
    for _root in (Path("/kaggle/input"), Path("/kaggle")):
        if _root.is_dir():
            _hit = next(iter(sorted(_root.glob("*/eg_common.py")) + sorted(_root.glob("*/*/eg_common.py"))), None)
            if _hit is not None:
                _common = _hit.parent
                print("Tìm thấy eg_common.py ở", _common)
                break
if _common is None:
    raise SystemExit(
        "DỪNG: chưa có eg_common.py trong thư mục làm việc.\n"
        "Trên Kaggle: cuộn lên ĐẦU notebook. Ngay sau ô `!pip ... install` có HAI ô bắt đầu bằng\n"
        "  %%writefile feature_schema.json\n"
        "  %%writefile eg_common.py\n"
        "Chạy cả hai ô đó (chúng chỉ ghi file, chạy xong trong 1 giây), rồi chạy lại ô này.\n"
        "Nhanh nhất là Run All (Ctrl+F9) — ô này phụ thuộc vào chúng nên chạy lẻ từ giữa notebook sẽ luôn lỗi.")
if str(_common) not in sys.path:
    sys.path.insert(0, str(_common))

from eg_common import browser_frame

BLAZE = RUN / "blaze_face_short_range.tflite"
if not BLAZE.exists():
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/"
        "blaze_face_short_range.tflite", BLAZE)


def make_face_detector():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    return vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(BLAZE)), min_detection_confidence=0.5)), mp


def webcam_path(subject: Path) -> Path | None:
    """OEP: mỗi người có 2 video; webcam là file kết thúc bằng '1.avi'."""
    avis = sorted(subject.glob("*.avi"))
    for p in avis:
        if p.stem.endswith("1"):
            return p
    return avis[0] if avis else None


def face_boxes(det, mp, bgr) -> list[tuple[float, float, float, float]]:
    """Hộp mặt chuẩn hóa (x, y, w, h) để browser_frame làm mờ đúng chỗ."""
    h, w = bgr.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    out = []
    for d in det.detect(img).detections:
        b = d.bounding_box
        out.append((b.origin_x / w, b.origin_y / h, b.width / w, b.height / h))
    return out


def sample_frames() -> list[dict]:
    """-> [{'key', 'subject', 'sec', 'path'}]; bỏ qua khung đã lấy ở lần chạy trước."""
    det, mp = make_face_detector()
    rows = []
    for s in subjects:
        vid = webcam_path(s)
        if vid is None:
            print("⚠️ Không có video webcam:", s.name)
            continue
        cap = cv2.VideoCapture(str(vid))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_s = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(fps, 1e-6)
        # Bỏ 30 giây đầu (chuẩn bị, chỉnh camera) rồi lấy cách đều.
        start = min(30.0, max(0.0, total_s * 0.05))
        secs = [start + i * FRAME_EVERY_S for i in range(FRAMES_PER_SUBJECT)]
        secs = [t for t in secs if t < total_s - 1]
        for t in secs:
            key = f"{s.name}@{t:.1f}"
            dst = FRAMES / f"{key.replace('@', '_')}.jpg"
            if not dst.exists():
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                shot = browser_frame(frame, face_boxes(det, mp, frame), WIDTH)
                cv2.imwrite(str(dst), shot, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
            rows.append({"key": key, "subject": s.name, "sec": round(float(t), 1), "path": str(dst)})
        cap.release()
        print(f"  {s.name}: {len([r for r in rows if r['subject'] == s.name])} khung", flush=True)
    return rows


INDEX_JSON = RUN / f"frames_{SAMP_SIG}.json"
if INDEX_JSON.exists():
    frames = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    frames = [f for f in frames if Path(f["path"]).exists()]
    print(f"Dùng lại {len(frames)} khung đã lấy.")
else:
    frames = sample_frames()
    INDEX_JSON.write_text(json.dumps(frames, ensure_ascii=False), encoding="utf-8")
print(f"Tổng {len(frames)} khung, {len({f['subject'] for f in frames})} người.")

# %% [markdown]
# ## 3. Nhãn giả từ YOLO hiện tại
#
# Cần `proctor_yolo.onnx` của notebook 02. Không có thì mục này dừng — không có gì để đo khoảng cách miền của
# một mô hình không tồn tại.
#
# **Trên Kaggle không phải chép file đi đâu.** Đã có file sẵn thì bấm **+ Add Input → Upload**, tải nó lên thành
# một dataset (để **Private**) là xong: ô dưới tự tìm trong thư mục kết quả rồi trong `/kaggle/input/*/` và
# `/kaggle/input/*/*/`. `/kaggle/input` là read-only, nhưng onnxruntime đọc trực tiếp được. Có cả
# `proctor_yolo.pt` thì tải lên cùng dataset luôn — mục 7 cần nó để tinh chỉnh.
#
# Dò không ra (dataset nằm sâu hơn, tên khác) thì **không sửa code**: panel Input bên phải → chuột phải file →
# *Copy file path*, dán phần **thư mục** vào `MODEL_DIRS` ở đầu ô. Khi dò hỏng, ô này in ra mọi file `.onnx`/`.pt`
# nó thấy trong `/kaggle/input` để biết đường dẫn thật.
#
# Ô này vừa lấy **xác suất theo nhóm** (đúng cái server dùng, qua `yolo_summarize` nên **có NMS trước khi đếm
# người thứ hai**) vừa lấy **hộp thô** để dành cho phần tinh chỉnh tuỳ chọn ở mục 7.

# %%
import ast

import onnxruntime as ort

from eg_common import YOLO_GROUPS, letterbox, nms, yolo_raw, yolo_summarize

# Thư mục chứa mô hình, thử theo đúng thứ tự này TRƯỚC khi dò tự động. Dataset nằm chỗ lạ thì thêm vào đây:
# trên Kaggle, panel Input bên phải -> chuột phải file -> Copy file path, rồi dán phần THƯ MỤC vào danh sách.
MODEL_DIRS = [
    "/kaggle/input/datasets/lcngtr/proctor-yolo",
    "/kaggle/input/proctor-yolo",
    "/kaggle/input/proctor_yolo",
]


def find_model(fname: str):
    """Tìm file mô hình: MODEL_DIRS -> thư mục kết quả -> dò các dataset đã Add Data trên Kaggle.

    `/kaggle/input` là read-only nhưng onnxruntime và ultralytics đọc trực tiếp được, nên **không cần chép tay**
    sang `/kaggle/working`.
    """
    for d in MODEL_DIRS:
        if (Path(d) / fname).exists():
            return Path(d) / fname
    if (OUT / fname).exists():
        return OUT / fname
    if Path("/kaggle/input").is_dir():
        for pat in (f"*/{fname}", f"*/*/{fname}", f"*/*/*/{fname}"):
            hit = next(iter(sorted(Path("/kaggle/input").glob(pat))), None)
            if hit is not None:
                return hit
    return None


YOLO_ONNX = find_model("proctor_yolo.onnx")
if YOLO_ONNX is None:
    if Path("/kaggle/input").is_dir():
        print("Các file .onnx/.pt thấy được trong /kaggle/input:")
        for p in sorted(Path("/kaggle/input").rglob("*.onnx")) + sorted(Path("/kaggle/input").rglob("*.pt")):
            print("   ", p)
    raise SystemExit(
        "DỪNG: không tìm thấy proctor_yolo.onnx.\n"
        "- Đã có file sẵn: trên Kaggle bấm '+ Add Input' -> tab Upload, tải file lên thành một dataset (để"
        " Private), rồi chạy lại ô này. Ô này tự tìm trong /kaggle/input nên KHÔNG phải chép tay đi đâu;"
        " nếu danh sách in ở trên có file thì chép thư mục của nó vào MODEL_DIRS.\n"
        "- Chưa có mô hình: chạy notebook 02 trước (bản mới chạy được trên Kaggle, ghi ra /kaggle/working).")
print("Mô hình vật thể:", YOLO_ONNX)

_sess = ort.InferenceSession(str(YOLO_ONNX), providers=["CPUExecutionProvider"])
_inp = _sess.get_inputs()[0]
_meta = _sess.get_modelmeta().custom_metadata_map
NAMES = {int(k): str(v).lower() for k, v in ast.literal_eval(_meta["names"]).items()}
ISZ = int(_inp.shape[2] if isinstance(_inp.shape[2], int) else ast.literal_eval(_meta.get("imgsz", "[320]"))[0])
print("Lớp của mô hình:", NAMES, "| ảnh", ISZ)
if min(480, max(320, ISZ)) != WIDTH:   # giờ thi trình duyệt gửi khung theo cỡ ảnh mô hình (vision.py::frame_width)
    raise SystemExit(f"DỪNG: mô hình chạy ảnh {ISZ} px nhưng khung ở mục 1 lấy cỡ {WIDTH} px. Đặt WIDTH = {min(480, max(320, ISZ))} "
                     "rồi chạy lại từ đầu, nếu không số đo sẽ lệch giờ thi thật.")


def raw_output(bgr: np.ndarray) -> np.ndarray:
    x = letterbox(bgr, ISZ)[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return yolo_raw(_sess.run(None, {_inp.name: x})[0][0], len(NAMES), _meta.get("end2end", "").lower() == "true")


def boxes_of(o: np.ndarray, conf: float = 0.25) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    """-> [(class_id, score, (cx, cy, w, h) trong khung letterbox ISZ)] sau NMS từng lớp."""
    rows = 4 + len(NAMES)
    if o.shape[0] != rows and o.shape[1] == rows:
        o = o.T
    xywh, cls = o[:4].T, o[4:]
    out = []
    for cid in range(cls.shape[0]):
        sc = cls[cid]
        m = sc > conf
        if not m.any():
            continue
        b = xywh[m]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        for i in nms(xyxy, sc[m]):
            out.append((cid, float(sc[m][i]), tuple(float(v) for v in b[i])))
    return out


# Tên file mang mã của mô hình: thay proctor_yolo.onnx là dự đoán lại, không dùng nhầm kết quả của bản cũ.
PRED_JSON = RUN / f"pred_{SAMP_SIG}_{hashlib.sha1(Path(YOLO_ONNX).read_bytes()).hexdigest()[:8]}.json"
if PRED_JSON.exists():
    preds = json.loads(PRED_JSON.read_text(encoding="utf-8"))
else:
    preds = {}
    for i, f in enumerate(frames):
        img = cv2.imread(f["path"])
        if img is None:
            continue
        o = raw_output(img)
        probs = yolo_summarize(o, NAMES)
        n_person = sum(1 for cid, _, _ in boxes_of(o) if NAMES.get(cid) == "person")
        preds[f["key"]] = {"probs": {g: float(probs.get(g, 0.0)) for g in GROUPS},
                           "n_person": int(n_person),
                           "boxes": [[cid, sc, list(bb)] for cid, sc, bb in boxes_of(o)]}
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frames)}", flush=True)
    PRED_JSON.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
print(f"Đã có dự đoán cho {len(preds)} khung.")

# %% [markdown]
# ## 4. Gắn nhãn mức khung (người soát)
#
# Công cụ dưới hiện từng khung kèm **nhãn giả điền trước** từ YOLO; bạn chỉ sửa chỗ sai rồi bấm **Lưu & tiếp**.
# Nhãn ghi ngay xuống `labels_<dấu vân tay>.json` sau mỗi khung, nên đóng notebook giữa buổi không mất gì.
#
# Quy ước gắn nhãn — **thống nhất trước khi bắt đầu**, ghi lại khi viết bài:
# - `obj_phone`: có điện thoại/thiết bị cầm tay **nhìn thấy được trong khung**, dù đang dùng hay chỉ nằm trên bàn.
# - `obj_book`: sách, vở, tờ giấy có chữ. Giấy trắng để nháp **cũng tính** (server không phân biệt được).
# - `obj_headphone`: tai nghe trên đầu hoặc trong tai, nếu **nhìn thấy** — nếu chạy chế độ cũ `blur_faces=True` thì vùng mặt bị pixel hóa 6×8,
#   nên tai nghe nhỏ thường **không** nhìn thấy; lúc đó gắn nhãn 0 và đó chính là giới hạn của hệ thống, không
#   phải lỗi gắn nhãn.
# - `obj_screen`: màn hình/laptop/tablet thứ hai trong khung.
# - `n_person`: **đếm số người** nhìn thấy (kể cả một phần). `obj_person_extra` = 1 khi `n_person >= 2`.
# - Không chắc → bấm **Bỏ qua**; khung bỏ qua không vào bất kỳ phép đo nào.
#
# Không chạy được ipywidgets (một số môi trường Kaggle) thì dùng ô dự phòng ngay sau: nó xuất một CSV để điền tay.

# %%
labels: dict[str, dict] = {}
if LABELS_JSON.exists():
    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
print(f"Đã gắn nhãn {len(labels)}/{len(frames)} khung.")


def save_labels() -> None:
    tmp = LABELS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    tmp.replace(LABELS_JSON)


try:
    import ipywidgets as W
    from IPython.display import display

    todo = [f for f in frames if f["key"] not in labels]
    random.Random(SEED).shuffle(todo)   # trộn để nếu gắn nhãn dở thì vẫn phủ nhiều người
    state = {"i": 0}

    img_w = W.Image(width=480)
    info = W.HTML()
    boxes_w = {g: W.Checkbox(description=g.replace("obj_", ""), indent=False)
               for g in GROUPS if g != "obj_person_extra"}
    person_w = W.BoundedIntText(value=1, min=0, max=6, description="số người")
    btn_next = W.Button(description="Lưu & tiếp", button_style="success")
    btn_skip = W.Button(description="Bỏ qua")

    def show() -> None:
        if state["i"] >= len(todo):
            info.value = "<b>Hết khung cần gắn nhãn.</b>"
            img_w.value = b""
            return
        f = todo[state["i"]]
        img_w.value = Path(f["path"]).read_bytes()
        p = preds.get(f["key"], {"probs": {}, "n_person": 1})
        for g, w in boxes_w.items():
            w.value = p["probs"].get(g, 0.0) >= RULE_THR
        person_w.value = max(1, int(p.get("n_person", 1)))
        info.value = (f"<b>{f['subject']} @ {f['sec']}s</b> &nbsp; ({state['i'] + 1}/{len(todo)}, "
                      f"đã lưu {len(labels)})<br><small>YOLO: "
                      + ", ".join(f"{g.replace('obj_', '')}={p['probs'].get(g, 0):.2f}" for g in GROUPS)
                      + f", người={p.get('n_person', 0)}</small>")

    def on_next(_=None) -> None:
        if state["i"] < len(todo):
            f = todo[state["i"]]
            labels[f["key"]] = {"subject": f["subject"], "sec": f["sec"],
                                **{g: int(w.value) for g, w in boxes_w.items()},
                                "n_person": int(person_w.value),
                                "obj_person_extra": int(person_w.value >= 2)}
            save_labels()
            state["i"] += 1
        show()

    def on_skip(_=None) -> None:
        state["i"] += 1
        show()

    btn_next.on_click(on_next)
    btn_skip.on_click(on_skip)
    show()
    display(W.VBox([info, img_w, W.HBox(list(boxes_w.values())), person_w, W.HBox([btn_next, btn_skip])]))
except Exception as e:  # noqa: BLE001
    print("Không dựng được công cụ soát bằng ipywidgets:", e)
    print("Dùng ô dự phòng ngay dưới.")

# %% [markdown]
# ### Ô dự phòng: xuất CSV để điền tay
# Chỉ chạy khi công cụ trên không hiện. Mở `nhan_can_dien.csv`, điền 0/1 và `n_person`, tải lại vào `RUN`,
# rồi chạy ô này lần nữa để nạp.

# %%
import csv

CSV = RUN / f"nhan_can_dien_{SAMP_SIG}.csv"
cols = ["key", "subject", "sec", *[g for g in GROUPS if g != "obj_person_extra"], "n_person"]
if CSV.exists() and CSV.stat().st_size > 0:
    n0 = len(labels)
    with CSV.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("key") or row.get("n_person") in (None, ""):
                continue
            try:
                rec = {"subject": row["subject"], "sec": float(row["sec"]),
                       **{g: int(row[g] or 0) for g in GROUPS if g != "obj_person_extra"},
                       "n_person": int(row["n_person"])}
            except (KeyError, ValueError):
                continue
            rec["obj_person_extra"] = int(rec["n_person"] >= 2)
            labels[row["key"]] = rec
    save_labels()
    print(f"Nạp từ CSV: {len(labels) - n0} nhãn mới, tổng {len(labels)}.")
else:
    with CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for f in frames:
            if f["key"] in labels:
                continue
            p = preds.get(f["key"], {"probs": {}, "n_person": 1})
            wr.writerow({"key": f["key"], "subject": f["subject"], "sec": f["sec"],
                         **{g: int(p["probs"].get(g, 0.0) >= RULE_THR) for g in cols[3:-1]},
                         "n_person": max(1, int(p.get("n_person", 1)))})
    print("Đã xuất", CSV, "— điền rồi chạy lại ô này.")

# %% [markdown]
# ## 5. Đo khoảng cách miền, chia theo người
#
# Tập kiểm tra là `TEST_SUBJECTS` người **cuối** theo số thứ tự, không bao giờ dùng để chọn ngưỡng. Mọi con số
# báo cáo lấy trên tập này.
#
# Ô dưới **dừng** nếu một lớp có ít hơn 10 khung dương: AP trên 3 mẫu dương là con số vô nghĩa, thà không có.

# %%
import pandas as pd

if not labels:
    raise SystemExit("DỪNG: chưa có nhãn nào. Quay lại mục 4.")
rows = []
for k, v in labels.items():
    p = preds.get(k)
    if p is None:
        continue
    rows.append({"key": k, "subject": v["subject"], **{f"y_{g}": v.get(g, 0) for g in GROUPS},
                 **{f"p_{g}": p["probs"].get(g, 0.0) for g in GROUPS},
                 "y_n_person": v.get("n_person", 1), "p_n_person": p.get("n_person", 0)})
df = pd.DataFrame(rows)
subj_order = sorted(df.subject.unique(), key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
test_subj = set(subj_order[-TEST_SUBJECTS:])
df["split"] = np.where(df.subject.isin(test_subj), "test", "dev")
print(f"{len(df)} khung có nhãn | dev {int((df.split == 'dev').sum())} khung / "
      f"{df[df.split == 'dev'].subject.nunique()} người | test {int((df.split == 'test').sum())} khung / "
      f"{df[df.split == 'test'].subject.nunique()} người")


def ap_score(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (diện tích dưới PR, kiểu sklearn) — tự tính để không cần sklearn."""
    o = np.argsort(-s)
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def recall_at(y: np.ndarray, s: np.ndarray, fpr: float) -> tuple[float, float]:
    """-> (recall, ngưỡng) tại mức báo nhầm cho trước trên khung âm."""
    neg = s[y == 0]
    if not len(neg) or not (y == 1).any():
        return float("nan"), float("nan")
    thr = float(np.quantile(neg, 1 - fpr))
    return float((s[y == 1] > thr).mean()), thr


res = []
for g in GROUPS:
    for split in ("dev", "test"):
        d = df[df.split == split]
        y, s = d[f"y_{g}"].to_numpy(int), d[f"p_{g}"].to_numpy(float)
        n_pos = int(y.sum())
        r5, t5 = recall_at(y, s, 0.05)
        res.append({"lớp": g, "tập": split, "khung": len(d), "dương": n_pos,
                    "AP": round(ap_score(y, s), 3) if n_pos else None,
                    "recall@fpr5%": round(r5, 3) if n_pos else None,
                    "ngưỡng@fpr5%": round(t5, 3) if n_pos else None,
                    f"recall@thr{RULE_THR}": round(float((s[y == 1] > RULE_THR).mean()), 3) if n_pos else None,
                    f"fpr@thr{RULE_THR}": round(float((s[y == 0] > RULE_THR).mean()), 3) if (y == 0).any() else None})
tab = pd.DataFrame(res)
print(tab.to_string(index=False))

thin = tab[(tab["tập"] == "test") & (tab["dương"].fillna(0) < 10)]["lớp"].tolist()
if thin:
    print("\n⚠️ Lớp quá ít mẫu dương trên tập test, KHÔNG kết luận gì về chúng:", ", ".join(thin))
    print("   OEP chỉ có một số loại gian lận; lớp không xuất hiện thì notebook này không nói được gì"
          " — phải nói rõ như vậy trong bài, đừng báo cáo AP của chúng.")

# %% [markdown]
# ## 6. Ngưỡng theo từng lớp
#
# `risk.py` hiện dùng **một ngưỡng 0,5 cho mọi lớp** `obj_*`. Ô dưới chọn ngưỡng tốt nhất **trên tập dev** theo F1
# rồi đo lại **trên tập test** — đúng thứ tự, không chọn ngưỡng trên chính tập báo cáo.
#
# **Notebook này không tự sửa `risk.py`.** Ngưỡng vật thể ảnh hưởng tới điểm rủi ro của phiên thật, mà ở đây chưa
# có số báo nhầm **mức phiên** (OEP không có phiên sạch — đúng giới hạn đã ghi cho notebook 03). Con số dưới là
# **đề xuất**, người quyết định là bạn.

# %%
rec = []
for g in GROUPS:
    dev, test = df[df.split == "dev"], df[df.split == "test"]
    yd, sd = dev[f"y_{g}"].to_numpy(int), dev[f"p_{g}"].to_numpy(float)
    yt, st = test[f"y_{g}"].to_numpy(int), test[f"p_{g}"].to_numpy(float)
    if yd.sum() < 10 or yt.sum() < 10:
        continue
    best, best_f1 = RULE_THR, -1.0
    for thr in np.unique(np.round(np.linspace(0.05, 0.95, 91), 3)):
        tp = int(((sd > thr) & (yd == 1)).sum())
        fp = int(((sd > thr) & (yd == 0)).sum())
        fn = int(((sd <= thr) & (yd == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best, best_f1 = float(thr), f1

    def f1_of(y, s, thr):
        tp = int(((s > thr) & (y == 1)).sum())
        fp = int(((s > thr) & (y == 0)).sum())
        fn = int(((s <= thr) & (y == 1)).sum())
        return round(2 * tp / max(2 * tp + fp + fn, 1), 3)

    rec.append({"lớp": g, "ngưỡng đề xuất": best, "F1 dev": round(best_f1, 3),
                "F1 test (ngưỡng mới)": f1_of(yt, st, best),
                f"F1 test (ngưỡng {RULE_THR} hiện tại)": f1_of(yt, st, RULE_THR)})
thr_tab = pd.DataFrame(rec)
print(thr_tab.to_string(index=False) if len(thr_tab) else "Không lớp nào đủ mẫu để chọn ngưỡng.")

# %% [markdown]
# ## 7. (Tuỳ chọn) Tinh chỉnh YOLO bằng nhãn giả đã được người xác nhận
#
# **Đọc hạn chế trước khi chạy.** Chúng ta có nhãn **mức khung**, không có hộp người vẽ. Nên phần này dùng
# *nhãn giả*: giữ hộp mà YOLO dự đoán **ở những khung người soát xác nhận lớp đó có mặt**, và coi những khung
# người soát nói **không có** là nền (ảnh không có đối tượng của lớp đó).
#
# Hệ quả, phải nêu trong bài: cách này dạy được mô hình **bớt báo nhầm** trên miền ảnh thật, nhưng **không dạy
# được những vật thể YOLO đang bỏ sót** — hộp bị bỏ sót thì không có trong nhãn giả. Tức là nó hạ FP, không nâng
# được trần recall. Muốn nâng recall thì phải vẽ hộp bằng tay, và đó là việc khác.
#
# Cổng xuất giống notebook 03: chỉ ghi `proctor_yolo_oep.onnx` khi **AP mức khung trên tập test cao hơn** bản
# notebook 02 ở mọi lớp đủ mẫu; không đạt thì tên file là `proctor_yolo_oep.KHONG_TRIEN_KHAI.onnx` và **đừng**
# chép vào `backend/models/`.

# %%
DO_FINETUNE = False     # đặt True khi đã gắn nhãn xong và muốn thử
FT_EPOCHS = 25

if DO_FINETUNE:
    import yaml
    from ultralytics import YOLO

    YDIR = RUN / f"yolo_ft_{SAMP_SIG}"
    for sp in ("train", "val"):
        (YDIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (YDIR / "labels" / sp).mkdir(parents=True, exist_ok=True)
    cls_of_group = {g: [i for i, n in NAMES.items() if n in YOLO_GROUPS[g]] for g in GROUPS}
    n_box = n_img = 0
    for _, r in df.iterrows():
        sp = "val" if r.split == "test" else "train"
        src = FRAMES / f"{r.key.replace('@', '_')}.jpg"
        if not src.exists():
            continue
        keep = []
        for cid, sc, (cx, cy, w, h) in [(c, s, tuple(b)) for c, s, b in preds[r.key]["boxes"]]:
            grp = next((g for g, ids in cls_of_group.items() if cid in ids), None)
            if grp is None:
                continue
            # Lớp "person" phải xét theo SỐ NGƯỜI, không theo obj_person_extra (vốn chỉ bật khi >= 2 người):
            # nếu không, mọi khung một người sẽ dạy mô hình rằng ở đó không có người nào.
            present = r["y_n_person"] >= 1 if grp == "obj_person_extra" else bool(r[f"y_{grp}"])
            if not present:
                continue          # người soát nói lớp này không có trong khung -> bỏ hộp (thành nền)
            keep.append(f"{cid} {cx / ISZ:.6f} {cy / ISZ:.6f} {w / ISZ:.6f} {h / ISZ:.6f}")
        shutil.copy(src, YDIR / "images" / sp / src.name)
        (YDIR / "labels" / sp / f"{src.stem}.txt").write_text("\n".join(keep), encoding="utf-8")
        n_box += len(keep)
        n_img += 1
    (YDIR / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(YDIR), "train": "images/train", "val": "images/val",
         "names": {int(k): v for k, v in NAMES.items()}}, allow_unicode=True), encoding="utf-8")
    print(f"Tập tinh chỉnh: {n_img} ảnh, {n_box} hộp (hộp đã được người xác nhận ở mức khung).")
    if n_box < 200:
        print("⚠️ Quá ít hộp để tinh chỉnh có nghĩa. Gắn nhãn thêm khung trước.")
    elif find_model("proctor_yolo.pt") is None:
        print("⚠️ Không tìm thấy proctor_yolo.pt (đã tìm cả", OUT, "và /kaggle/input) — bỏ qua tinh chỉnh.")
        print("   Tinh chỉnh phải bắt đầu từ ĐÚNG trọng số của notebook 02; khởi tạo lại từ yolo11n.pt là mô hình")
        print("   khác, so sánh AP với bản notebook 02 sẽ vô nghĩa. Chạy lại mục 4 của notebook 02 (bản mới đã")
        print("   tự chép best.pt sang proctor_yolo.pt), hoặc tải file .pt lên cùng dataset với file .onnx.")
    else:
        m = YOLO(str(find_model("proctor_yolo.pt")))
        m.train(data=str(YDIR / "data.yaml"), epochs=FT_EPOCHS, imgsz=ISZ, seed=SEED,
                freeze=10, lr0=0.002, project=str(RUN), name="ft", exist_ok=True)
        p = Path(m.export(format="onnx", imgsz=ISZ, dynamic=True, simplify=True, opset=17))
        import onnx

        mod = onnx.load(p)
        mod.ir_version = min(mod.ir_version, 9)
        onnx.save(mod, p)
        # Đo lại trên đúng tập test, bằng đúng đường suy luận của server.
        s2 = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        i2 = s2.get_inputs()[0]
        ok = True
        for g in GROUPS:
            te = df[df.split == "test"]
            y = te[f"y_{g}"].to_numpy(int)
            if y.sum() < 10:
                continue
            new = []
            for k in te.key:
                img = cv2.imread(str(FRAMES / f"{k.replace('@', '_')}.jpg"))
                x = letterbox(img, ISZ)[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
                new.append(yolo_summarize(np.asarray(s2.run(None, {i2.name: x})[0][0]), NAMES).get(g, 0.0))
            a_old = ap_score(y, te[f"p_{g}"].to_numpy(float))
            a_new = ap_score(y, np.asarray(new, float))
            print(f"  {g}: AP {a_old:.3f} -> {a_new:.3f}")
            ok = ok and a_new >= a_old
        dst = RUN / ("proctor_yolo_oep.onnx" if ok else "proctor_yolo_oep.KHONG_TRIEN_KHAI.onnx")
        dst.write_bytes(p.read_bytes())
        print(("ĐỦ điều kiện: " if ok else "KHÔNG đủ điều kiện (đừng triển khai): ") + str(dst))
else:
    print("Bỏ qua tinh chỉnh (DO_FINETUNE = False).")

# %% [markdown]
# ## TÓM TẮT — sao chép ô dưới để gửi đi

# %%
print("=== 09 · Vật thể trên OEP ===")
print(f"Nền tảng: {'Kaggle' if ON_KAGGLE else 'Colab'} | dấu vân tay lấy khung: {SAMP_SIG}")
print(f"Khung: {len(frames)} lấy, {len(labels)} đã gắn nhãn, {len(df)} dùng được; "
      f"{df.subject.nunique()} người (test = {sorted(test_subj)})")
print(f"Xử lý khung: {WIDTH} px, không làm mờ mặt, JPEG {JPEG_Q} — đúng browser_frame\n")
print("Kết quả (ngưỡng hiện tại của risk.py = %.2f cho mọi lớp):" % RULE_THR)
print(tab[tab["tập"] == "test"].to_string(index=False))
if len(thr_tab):
    print("\nNgưỡng đề xuất (chọn trên dev, đo trên test):")
    print(thr_tab.to_string(index=False))
if thin:
    print("\nKhông kết luận được cho:", ", ".join(thin), "(ít hơn 10 khung dương trên test)")
print("""
Hạn chế phải nêu khi dùng số này:
- Nhãn vật thể là NHÃN CỦA CHÚNG TA, không phải của OEP. OEP chỉ có nhãn khoảng thời gian + loại hành vi.
  Ghi rõ số người gắn nhãn và quy ước ở mục 4.
- Nhãn ở mức khung, không phải hộp -> đo đúng cái server dùng, nhưng KHÔNG đo được chất lượng định vị.
- Chỉ khi chạy chế độ cũ (pixel hóa mặt 6x8): tai nghe nhỏ và kính về nguyên tắc không thể thấy. Nhãn 0 cho chúng là
  giới hạn của hệ thống, không phải sai sót gắn nhãn.
- OEP không có phiên sạch -> không suy ra được báo nhầm mức PHIÊN, nên không dùng số ở đây để đổi
  TIER_THRESHOLDS.
- Bộ OEP trên Kaggle là bản đăng lại của người thứ ba, Kaggle ghi License: Unknown. Trích dẫn Atoum et al.,
  và nên xin bản chính thức ở cvlab.cse.msu.edu/oep-dataset.html khi công bố.
""")
