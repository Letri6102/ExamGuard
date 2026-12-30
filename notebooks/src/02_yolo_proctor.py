# %% [markdown]
# # 02 · YOLO phát hiện vật thể trên khung camera 320 px
#
# Server ExamGuard chạy YOLO trên khung **320 px, JPEG 0,7** gửi từ máy thí sinh. Từ 12/2026 trình duyệt **không còn làm
# mờ mặt** (để giám thị xác nhận được hành vi), nên mặc định notebook chỉ thu nhỏ + nén giống trình duyệt.
# Đặt `PIXELATE_FACES = True` chỉ để tái lập mô hình cũ (làm mờ mặt khối 6×8, hộp mặt nới 1,5×1,7).
#
# **Lớp:** `person` (để đếm người thứ hai), `cell phone`, `book`, `laptop`, `tv` (màn hình phụ), `headphones`.
#
# **Dữ liệu (tự tải bằng FiftyOne):**
# - COCO 2017 — person, cell phone, book, laptop, tv (giấy phép ảnh theo Flickr, nhãn CC BY 4.0).
# - Open Images V7 — Headphones (COCO không có), Mobile phone và Book (nhãn CC BY 4.0).
# - FPI-Det (ICASSP 2026) — người đang dùng điện thoại, tải ~1,1 GB từ Google Drive. Ảnh là **khung người cắt từ camera
#   giám sát**, không phải webcam, nên mục 2b cắt lại quanh đầu + điện thoại cho gần khung webcam. Repo ghi giấy phép
#   MIT, nhưng ảnh gốc đến từ cuộc thi DataFountain 506: kiểm tra lại trước khi công bố bài hoặc dùng thương mại.
# - **Ảnh webcam tự quay** (mục 2c) — nguồn duy nhất đúng bối cảnh phòng thi, và là thước đo thật ở mục 6b.
#   Không có thì notebook vẫn chạy, nhưng **không biết được mô hình mới có khá hơn trên webcam hay không**.
#
# Vì sao thêm: đo 12/2026 trên một đoạn webcam thật cầm điện thoại (lưng máy hướng vào camera), mô hình cũ đạt ngưỡng
# 0,5 ở 0/93 khung. Lớp điện thoại khi đó chỉ học từ COCO.
#
# **Đầu ra:** `proctor_yolo.onnx` → chép vào `ExamGuard/backend/models/proctor_yolo.onnx` (server tự đọc tên lớp trong metadata).
#
# **Đầu ra đi đâu:** `proctor_yolo.onnx` (cho server) và `proctor_yolo.pt` (để notebook 09 tinh chỉnh).
#
# **Chạy được trên cả Kaggle và Colab.**
#
# | | Kaggle | Colab |
# |---|---|---|
# | File ra | `/kaggle/working/` — **nhớ Save Version**, thư mục này bị xoá khi phiên kết thúc | `MyDrive/examguard/` |
# | Phải bật trước | *Settings → Accelerator → GPU*, **và *Settings → Internet → On*** (Kaggle đòi xác thực số điện thoại) | chọn runtime GPU |
# | Vì sao cần Internet | FiftyOne **tải COCO + Open Images trong lúc chạy**; tắt mạng là mục 1 chết | |
#
# **So nhiều mô hình:** mục 4 huấn luyện lần lượt YOLO11n, YOLO26n, YOLO26s (danh sách `CANDIDATES`) trên cùng dữ liệu,
# mục 6b chọn bản tốt nhất và chỉ ghi đè `proctor_yolo.onnx` khi nó hơn bản cũ. Mỗi mô hình huấn luyện xong được lưu
# ngay vào `yolo_candidates/`, nên mất phiên thì chạy lại là làm tiếp, không huấn luyện lại từ đầu.
#
# **Tiến độ và tự tải về máy:** mục 4 có bảng tiến độ; mỗi mô hình xong thì trình duyệt tự tải trọng số về máy (mục 3b,
# tắt bằng `AUTO_DOWNLOAD = False`).
#
# Thời gian: bản một mô hình cũ mất 45–70 phút huấn luyện trên T4; nay nhiều ảnh hơn và 4 mô hình, nên có thể phải chạy
# nhiều phiên. Muốn nhanh thì bớt `CANDIDATES`, hoặc giảm `MAX_PER_CLASS` / `EPOCHS` để chạy thử.

# %%
!pip -q install -U ultralytics
!pip -q install fiftyone onnx onnxruntime opencv-python-headless "gdown>=6.1"

# %%
import os
import socket
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").is_dir() or Path("/kaggle/input").is_dir()

if ON_KAGGLE:
    OUT = Path("/kaggle/working")
    WORK = OUT / "yolo"
    # FiftyOne tải dữ liệu trong lúc chạy, nên không có mạng là mục 1 chết giữa đường sau khi đã
    # cài xong thư viện. Chặn ngay ở đây, kèm đúng chỗ phải bật.
    try:
        socket.create_connection(("pypi.org", 443), timeout=8).close()
    except OSError:
        raise SystemExit(
            "DỪNG: Kaggle đang TẮT Internet, FiftyOne sẽ không tải được COCO/Open Images.\n"
            "Bật ở panel bên phải: Settings -> Internet -> On (Kaggle đòi xác thực số điện thoại),"
            " rồi Run All lại.")
    # Giữ cả cơ sở dữ liệu của FiftyOne trong /kaggle/working để không phụ thuộc thư mục home.
    os.environ.setdefault("FIFTYONE_DATABASE_DIR", str(WORK / "fo_db"))
    print("Nền tảng: Kaggle. NHỚ Save Version trước khi đóng phiên — /kaggle/working bị xoá khi phiên kết thúc.")
else:
    OUT = Path("/content/examguard")
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/examguard")
    except Exception as e:
        print("Không mount được Drive:", e, "-> file ra nằm ở", OUT, "và MẤT khi runtime chết.")
    WORK = Path("/content/yolo") if Path("/content").exists() else Path("yolo_work")

OUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
print("Thư mục kết quả:", OUT, "| thư mục làm việc:", WORK)

CLASSES = ["person", "cell phone", "book", "laptop", "tv", "headphones"]
MAX_PER_CLASS = 2500       # số ảnh tối đa mỗi lớp lấy từ mỗi nguồn
EPOCHS = 60
SEED = 0

# (trọng số khởi đầu, cỡ ảnh). Cỡ ảnh cũng là bề ngang khung trình duyệt gửi: server tự báo cho máy thí sinh theo
# mô hình đang chạy (vision.py::frame_width, 320–480). Dòng đầu là mốc để so tốc độ.
CANDIDATES = [("yolo11n.pt", 320), ("yolo26n.pt", 320), ("yolo26s.pt", 320), ("yolo26n.pt", 480)]
MAX_COST = 2.5             # không chọn mô hình chậm hơn mốc quá số lần này: server chịu ít thí sinh đi đúng chừng đó lần
MAX_FALSE = 0.01           # tỉ lệ khung báo nhầm tối đa mỗi lớp trên webcam
# Phải khớp trình duyệt đang chạy: từ 12/2026 máy thí sinh gửi khung rõ mặt (face.ts::cameraFrame) -> False.
# True chỉ để tái lập mô hình cũ.
PIXELATE_FACES = False

# Huấn luyện xong mô hình nào thì trình duyệt tự tải trọng số của nó về máy (mục 3b). Chỉ có tác dụng khi đang mở tab.
AUTO_DOWNLOAD = True

USE_FPI = True
FPI_MAX_POS, FPI_MAX_NEG = 3000, 800      # ảnh có / không có điện thoại lấy từ FPI-Det (train)
FPI_MIN_W, FPI_MIN_PHONE = 200, 24        # bỏ ảnh quá hẹp, điện thoại quá nhỏ (pixel ảnh gốc)

WEB_TEST_FRAC = 0.25       # tỉ lệ NGƯỜI giữ riêng để kiểm tra, không bao giờ đưa vào huấn luyện
WEB_REPEAT = 3             # nhân bản ảnh webcam khi huấn luyện vì chúng ít hơn hẳn COCO
WEB_FRAME_S = 1.0          # lấy một khung mỗi bao nhiêu giây từ video tự quay

# %% [markdown]
# ## 1. Tải dữ liệu COCO + Open Images (chỉ những ảnh có lớp cần dùng)

# %%
import fiftyone as fo
import fiftyone.zoo as foz

COCO_CLASSES = ["person", "cell phone", "book", "laptop", "tv"]
OI_MAP = {"Headphones": "headphones", "Mobile phone": "cell phone", "Book": "book", "Laptop": "laptop",
          "Television": "tv", "Person": "person",
          # Open Images ghi nhãn cụ thể nhất: người thường là Man/Woman chứ không phải Person. Thiếu các dòng này thì
          # người trong ảnh trở thành "nền" và dạy sai lớp person.
          "Man": "person", "Woman": "person", "Boy": "person", "Girl": "person"}
OI_CLASSES = {"headphones": "Headphones", "phone": "Mobile phone", "book": "Book"}

parts = []
for split in ("train", "validation"):
    for c in COCO_CLASSES:
        n = MAX_PER_CLASS if split == "train" else MAX_PER_CLASS // 8
        if c == "person":
            n //= 2  # người rất nhiều trong COCO, lấy ít hơn để cân bằng
        ds = foz.load_zoo_dataset("coco-2017", split=split, label_types=["detections"], classes=[c], max_samples=n,
                                  shuffle=True, seed=SEED, dataset_name=f"coco-{split}-{c}")
        ds.tag_samples(split)
        parts.append(ds)
    for key, oi_class in OI_CLASSES.items():
        oi = foz.load_zoo_dataset("open-images-v7", split=split, label_types=["detections"], classes=[oi_class],
                                  max_samples=MAX_PER_CLASS if split == "train" else MAX_PER_CLASS // 8, shuffle=True,
                                  seed=SEED, dataset_name=f"oi-{split}-{key}")
        oi.tag_samples(split)
        parts.append(oi)
print({p.name: len(p) for p in parts})

# %% [markdown]
# ## 2. Gộp, đổi tên lớp, xuất định dạng YOLO

# %%
import shutil

merged = fo.Dataset("proctor-merged", overwrite=True)
seen = set()   # một ảnh COCO có cả người lẫn laptop nằm trong nhiều phần: chỉ lấy một lần
for p in parts:
    field = "ground_truth" if p.has_sample_field("ground_truth") else "detections"
    for s in p.iter_samples(progress=True):
        if s.filepath in seen:
            continue
        seen.add(s.filepath)
        dets = s[field].detections if s[field] else []
        keep = []
        for d in dets:
            lab = OI_MAP.get(d.label, d.label)
            if lab in CLASSES:
                d.label = lab
                keep.append(d)
        merged.add_sample(fo.Sample(filepath=s.filepath, tags=s.tags, gt=fo.Detections(detections=keep)))
print(merged.count_values("gt.detections.label"))

EXPORT = WORK / "export"
shutil.rmtree(EXPORT, ignore_errors=True)   # chạy lại ô này không được trộn với ảnh đã xử lý của lần trước
for split, tag in (("train", "train"), ("val", "validation")):
    merged.match_tags(tag).export(export_dir=str(EXPORT), dataset_type=fo.types.YOLOv5Dataset, label_field="gt",
                                  split=split, classes=CLASSES)
print((EXPORT / "dataset.yaml").read_text())

# %% [markdown]
# ## 2b. FPI-Det: người đang dùng điện thoại
# Bộ này chỉ có nhãn **mặt** và **điện thoại**. Người, laptop, sách trong ảnh không có nhãn; để nguyên thì YOLO học rằng
# chúng là nền. Mục 2d bù phần thiếu đó.

# %%
import json
import random
import re
import shutil
import subprocess
import urllib.request

import cv2
import numpy as np
from tqdm.auto import tqdm

PHONE, BOOK, HEADPHONES = (CLASSES.index(c) for c in ("cell phone", "book", "headphones"))
IMG_EXT = {".jpg", ".jpeg", ".png"}
VID_EXT = {".webm", ".mp4", ".avi", ".mov", ".mkv"}


def write_example(split: str, name: str, img: np.ndarray, boxes: list[tuple]) -> None:
    """Ghi một ảnh + nhãn vào bộ YOLO. boxes = [(lớp, x0, y0, x1, y1)] theo pixel; [] = ảnh nền."""
    h, w = img.shape[:2]
    lines = []
    for c, x0, y0, x1, y1 in boxes:
        x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
        y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            lines.append(f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    for kind in ("images", "labels"):
        (EXPORT / kind / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(EXPORT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (EXPORT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def read_labels(path: Path, w: int, h: int) -> list[tuple]:
    out = []
    for ln in (path.read_text().splitlines() if path.exists() else []):
        v = ln.split()
        if len(v) >= 5:
            cx, cy, bw, bh = (float(t) for t in v[1:5])
            out.append((int(v[0]), (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def crop_like_webcam(img: np.ndarray, heads: list, phones: list, rng: random.Random) -> tuple[np.ndarray, list]:
    """Cắt khung 4:3 chứa đầu + điện thoại, để người chiếm tỉ lệ gần giống ngồi trước webcam."""
    H, W = img.shape[:2]
    keep = phones + heads[:1]
    if not keep:
        return img, phones
    x0, y0 = min(b[0] for b in keep), min(b[1] for b in keep)
    x1, y1 = max(b[2] for b in keep), max(b[3] for b in keep)
    m = rng.uniform(0.25, 0.7) * max(x1 - x0, y1 - y0)
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + 2 * m, y1 - y0 + 2 * m
    w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    # tràn khỏi ảnh thì cắt bớt chứ không độn viền: YOLO tự letterbox
    a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    c, d = int(min(W, cx + w / 2 + 1)), int(min(H, cy + h / 2 + 1))
    return img[b:d, a:c], [(p[0] - a, p[1] - b, p[2] - a, p[3] - b) for p in phones]


FPI_COMMIT = "83c452d1a1e5b1bac88afe1a6834cb9c25e036eb"
FPI_DRIVE_ID = "1nObrvOSJfj2dzRcW9cGdV6yu6iurWcVo"


def add_fpi(root: Path, ann_dir: Path) -> dict:
    """Nạp FPI-Det đã giải nén ở `root`. Trả số ảnh mỗi loại."""
    files = {p.name: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT}
    stats = {}
    for split, src, cap_pos, cap_neg in (("train", "train2017", FPI_MAX_POS, FPI_MAX_NEG),
                                         ("val", "val2017", FPI_MAX_POS // 8, FPI_MAX_NEG // 8)):
        d = json.loads((ann_dir / f"instances_{src}.json").read_text(encoding="utf-8"))
        # Tên lớp trong file chỉ là class_0/class_1; Phone.yaml của họ ghi 0 = phone, 1 = face.
        boxes: dict[int, dict[int, list]] = {}
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            boxes.setdefault(a["image_id"], {0: [], 1: []})[a["category_id"]].append((x, y, x + w, y + h))
        rng = random.Random(SEED)
        images = sorted(d["images"], key=lambda i: i["file_name"])
        rng.shuffle(images)
        n = {"co": 0, "khong": 0, "thieu_anh": 0}
        for i in images:
            if n["co"] >= cap_pos and n["khong"] >= cap_neg:
                break
            b = boxes.get(i["id"], {0: [], 1: []})
            phones, heads = b[0], b[1]
            kind = "co" if phones else "khong"
            if n[kind] >= (cap_pos if phones else cap_neg) or i["width"] < FPI_MIN_W or not (phones or heads):
                continue
            # một điện thoại quá nhỏ là bỏ cả ảnh: giữ ảnh mà bỏ hộp thì thành dạy sai
            if any(max(p[2] - p[0], p[3] - p[1]) < FPI_MIN_PHONE for p in phones):
                continue
            path = files.get(i["file_name"])
            img = cv2.imread(str(path)) if path else None
            if img is None or abs(img.shape[1] - i["width"]) > 1 or abs(img.shape[0] - i["height"]) > 1:
                n["thieu_anh"] += 1
                continue
            crop, ph = crop_like_webcam(img, heads, phones, rng)
            write_example(split, f"fpi_{Path(i['file_name']).stem}", crop, [(PHONE, *p) for p in ph])
            n[kind] += 1
        stats[split] = n
    return stats


# %%
def download_fpi() -> tuple[Path, Path]:
    root = WORK / "fpi"
    root.mkdir(parents=True, exist_ok=True)
    for x in ("train2017", "val2017"):
        f = root / f"instances_{x}.json"
        if not f.exists():
            urllib.request.urlretrieve(
                f"https://raw.githubusercontent.com/KvCgRv/FPI-Det/{FPI_COMMIT}/annotations/instances_{x}.json", f)
    if not (root / "images.ok").exists():
        z = root / "fpi.zip"
        subprocess.run(["gdown", FPI_DRIVE_ID, "-O", str(z)], check=True)
        shutil.unpack_archive(str(z), str(root / "images"))
        z.unlink()
        (root / "images.ok").touch()
    return root / "images", root


if USE_FPI:
    try:
        fpi_dirs = download_fpi()
    except Exception as e:  # Drive hay giới hạn lượt tải; thiếu bộ này vẫn huấn luyện được
        print("!! KHÔNG tải được FPI-Det:", e, "\n!! Huấn luyện tiếp mà KHÔNG có bộ này.")
    else:
        st = add_fpi(*fpi_dirs)
        print("FPI-Det:", st)
        if st["train"]["co"] < 500:
            raise SystemExit("DỪNG: FPI-Det tải về nhưng gần như không khớp nhãn với ảnh. Kiểm tra cấu trúc file zip, "
                             "hoặc đặt USE_FPI = False.")

# %% [markdown]
# ## 2c. Ảnh webcam tự quay
# **Quay:** 15–20 người, bằng webcam laptop như lúc thi, có đồng thuận. Mỗi người vài đoạn 20–40 giây:
# - `co`: điện thoại **luôn** nằm trong khung: lưng máy, màn hình, áp tai, để thấp, che một phần, đang di chuyển.
# - `sach`: sách, vở hoặc tờ giấy luôn trong khung: cầm lên, mở trên bàn, đọc lén.
# - `tainghe`: đang đeo tai nghe: chụp tai, có dây, không dây; thử cả lúc quay đầu và lúc tóc che một phần.
# - `khong`: không có cả ba thứ trên: tay không, cốc, ví, máy tính bỏ túi. Phần này giúp giảm báo oan.
#
# **Đặt file** (Drive: `MyDrive/examguard/`; Kaggle: tải lên thành dataset rồi Add Input):
# ```
# phone_webcam/raw/P01/co/quay1.webm
# phone_webcam/raw/P01/sach/quay2.webm
# phone_webcam/raw/P01/tainghe/quay3.webm
# phone_webcam/raw/P01/khong/quay4.webm
# ```
# **Hai lượt chạy:**
# 1. Ô dưới tách khung, dùng YOLO-World **đề xuất** một hộp cho vật chính của đoạn, ghi ra `phone_webcam/can_soat/`.
# 2. Mở `can_soat` bằng CVAT, Label Studio hoặc labelImg (định dạng YOLO), **sửa từng hộp và vẽ đủ cả ba lớp** (quay
#    điện thoại mà đang đeo tai nghe thì phải vẽ cả tai nghe), lưu thành `phone_webcam/da_soat/` (giữ nguyên tên file và
#    có `classes.txt`), rồi chạy lại notebook. Lớp không có tên trong `classes.txt` thì coi như chưa soát và không đo.
#
# Chỉ `da_soat` được dùng để huấn luyện. Hộp máy đề xuất mà chưa ai soát thì không dùng: mô hình đó cũng có thể trượt
# đúng những góc cầm khó, là thứ ta đang muốn dạy.

# %%
def find_dir(rel: str) -> Path | None:
    roots = [OUT] + ([Path("/kaggle/input")] if ON_KAGGLE else [])
    for root in roots:
        if (root / rel).is_dir():
            return root / rel
    for root in roots[1:]:
        for p in root.rglob(Path(rel).name):
            if p.is_dir() and p.as_posix().endswith(rel):
                return p
    return None


def frames_of(path: Path):
    """Sinh (mili giây, ảnh), cách nhau WEB_FRAME_S giây, bỏ khung gần trùng khung trước."""
    if path.suffix.lower() in IMG_EXT:
        img = cv2.imread(str(path))
        if img is not None:
            yield 0, img
        return
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 30.0   # WebM của MediaRecorder hay báo fps vô lý
    n, due, last = 0, 0.0, None
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, img = cap.read()
        if not ok:
            break
        t = t if t > 0 else n / fps
        n += 1
        if t + 1e-6 < due:
            continue
        due = t + WEB_FRAME_S
        tiny = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 24), interpolation=cv2.INTER_AREA).astype(float)
        if last is not None and np.abs(tiny - last).mean() < 1.5:
            continue
        last = tiny
        yield int(t * 1000), img
    cap.release()


WEB_KINDS = {"co": PHONE, "sach": BOOK, "tainghe": HEADPHONES, "khong": None}   # thư mục quay -> vật luôn có mặt
WEB_CLASSES = [PHONE, BOOK, HEADPHONES]


def propose_webcam(raw: Path, dst: Path, detect) -> int:
    """raw/<người>/<loại>/* -> dst/{images,labels}. `detect(img, lớp)` trả hộp (x0,y0,x1,y1) hoặc None."""
    for kind in ("images", "labels"):
        (dst / kind).mkdir(parents=True, exist_ok=True)
    (dst / "classes.txt").write_text("\n".join(CLASSES[c] for c in WEB_CLASSES) + "\n")
    n = 0
    for person in sorted(p for p in raw.iterdir() if p.is_dir()):
        for kind, cls in WEB_KINDS.items():
            for f in sorted((person / kind).glob("*")):
                if f.suffix.lower() not in IMG_EXT | VID_EXT:
                    continue
                for ms, img in frames_of(f):
                    name = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{person.name.replace('__', '_')}__{kind}__{f.stem}_{ms:07d}")
                    b = detect(img, cls) if cls is not None else None
                    h, w = img.shape[:2]
                    line = "" if b is None else (f"{WEB_CLASSES.index(cls)} {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} "
                                                 f"{(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}")
                    cv2.imwrite(str(dst / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    (dst / "labels" / f"{name}.txt").write_text(line)
                    n += 1
    return n


def split_people(people: list[str]) -> set[str]:
    """Người dành cho kiểm tra. Dưới 4 người: tất cả để kiểm tra, vì huấn luyện trên 1–2 người chỉ là học thuộc mặt."""
    people = sorted(people)
    if len(people) < 4:
        return set(people)
    random.Random(SEED).shuffle(people)
    return set(people[:max(1, round(len(people) * WEB_TEST_FRAC))])


def load_reviewed(src: Path) -> tuple[list[tuple[str, set, Path, list]], set]:
    """-> ([(người, các lớp có mặt, file ảnh, hộp)], các lớp đã soát). Nhãn mâu thuẫn với thư mục quay thì dừng."""
    names = src / "classes.txt"
    if not names.exists():
        raise SystemExit(f"DỪNG: thiếu {names} nên không biết số thứ tự lớp nghĩa là gì.")
    ids = {i: CLASSES.index(c.strip().lower()) for i, c in enumerate(names.read_text(encoding="utf-8").split("\n"))
           if c.strip().lower() in CLASSES}
    done = set(ids.values()) & set(WEB_CLASSES)
    if PHONE not in done:
        raise SystemExit(f"DỪNG: {names} không có lớp 'cell phone'.")
    out, bad = [], []
    for f in sorted((src / "images").iterdir()):
        part = f.stem.split("__")
        if f.suffix.lower() not in IMG_EXT or len(part) < 3 or part[1] not in WEB_KINDS:
            continue
        want = WEB_KINDS[part[1]]
        if want is not None and want not in done:
            raise SystemExit(f"DỪNG: có ảnh quay '{part[1]}' nhưng {names} thiếu lớp '{CLASSES[want]}'.")
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = [(ids[b[0]], *b[1:]) for b in read_labels(src / "labels" / f"{f.stem}.txt", w, h) if b[0] in ids]
        has = {b[0] for b in boxes} & done
        if (want is None and has) or (want is not None and want not in has):
            bad.append(f.name)
            continue
        out.append((part[0], has, f, boxes))
    if bad:
        raise SystemExit(f"DỪNG: {len(bad)} ảnh có nhãn mâu thuẫn (thiếu hộp của vật chính, hoặc 'khong' mà có hộp), ví dụ "
                         f"{bad[:5]}. Vẽ thêm hộp, hoặc xóa ảnh nếu không thấy được vật.")
    return out, done


# %%
web_test: list[tuple[str, set, Path]] = []   # (người, các lớp có mặt, ảnh gốc) — chỉ dùng ở mục 6b
web_done: set[int] = set()                   # các lớp người soát đã vẽ đủ
reviewed, raw_dir = find_dir("phone_webcam/da_soat"), find_dir("phone_webcam/raw")
if reviewed:
    items, web_done = load_reviewed(reviewed)
    test_people = split_people(list({p for p, *_ in items}))
    n_train = 0
    for person, has, f, boxes in items:
        if person in test_people:
            web_test.append((person, has, f))
            continue
        img = cv2.imread(str(f))
        for k in range(WEB_REPEAT):
            write_example("train", f"web{k}_{f.stem}", img, boxes)
        n_train += 1
    print(f"Webcam: {n_train} ảnh huấn luyện (×{WEB_REPEAT}), {len(web_test)} ảnh kiểm tra của {sorted(test_people)}")
    print("Lớp đã soát:", [CLASSES[c] for c in sorted(web_done)])
    if not n_train:
        print("!! Chưa đủ 4 người: toàn bộ ảnh webcam chỉ dùng để KIỂM TRA, mô hình chưa học từ webcam.")
elif raw_dir:
    from ultralytics import YOLOWorld

    world = YOLOWorld("yolov8l-worldv2.pt")
    PROMPTS = [(PHONE, "cell phone"), (PHONE, "smartphone"), (PHONE, "back of a smartphone"), (BOOK, "book"),
               (BOOK, "notebook"), (BOOK, "sheet of paper"), (HEADPHONES, "headphones"), (HEADPHONES, "earphones")]
    world.set_classes([t for _, t in PROMPTS])

    def detect_main(img, cls):
        b = world.predict(img, conf=0.05, imgsz=640, verbose=False)[0].boxes
        found = [(cf, xy) for k, cf, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist()) if PROMPTS[int(k)][0] == cls]
        return max(found)[1] if found else None

    dst = OUT / "phone_webcam" / "can_soat"
    if dst.exists():
        print("Đã có", dst, "- không ghi đè, vì có thể đang soát dở. Xóa thư mục này nếu muốn tách khung lại.")
    else:
        print(propose_webcam(raw_dir, dst, detect_main), "khung cần soát ->", dst)
    print("!! Ảnh webcam CHƯA được dùng ở lượt này. Soát xong, lưu thành phone_webcam/da_soat rồi chạy lại.")
else:
    print("!! Chưa có ảnh webcam tự quay (phone_webcam/raw). Mục 6b sẽ không đo được kết quả trên webcam.")

# %% [markdown]
# ## 2d. Bù nhãn còn thiếu
# Open Images, FPI-Det và ảnh webcam không ghi nhãn đủ mọi lớp. YOLO coi vật không có nhãn là nền, nên thêm ảnh điện
# thoại mà không bù nhãn người sẽ làm **kém đi** lớp `person` (luật "người thứ hai"). YOLO11m gốc (học COCO) điền
# người, sách, laptop, tv. **Không** tự điền điện thoại (đó là lớp đang yếu) và không điền được tai nghe.

# %%
TEACHER_CLASSES = {0: "person", 62: "tv", 63: "laptop", 73: "book"}   # số thứ tự lớp COCO
IS_COCO = re.compile(r"^\d{12}(-\d+)?$")                             # COCO đã ghi nhãn đủ các lớp này


def iou(a: tuple, b: tuple) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def fill_missing(have: list[tuple], found: list[tuple]) -> list[tuple]:
    """Chỉ thêm hộp chưa có nhãn cùng lớp trùng chỗ; không bao giờ sửa nhãn sẵn có."""
    return have + [f for f in found if f[0] != PHONE and not any(f[0] == h[0] and iou(f[1:], h[1:]) > 0.5 for h in have)]


def fill_split(split: str, predict) -> int:
    """`predict([ảnh])` -> mỗi ảnh một list (lớp, x0, y0, x1, y1)."""
    todo = [p for p in sorted((EXPORT / "images" / split).glob("*.jpg")) if not IS_COCO.match(p.stem)]
    added = 0
    for k in tqdm(range(0, len(todo), 32)):
        batch = [(p, cv2.imread(str(p))) for p in todo[k:k + 32]]
        batch = [(p, im) for p, im in batch if im is not None]
        for (p, im), found in zip(batch, predict([im for _, im in batch])):
            lab = EXPORT / "labels" / split / f"{p.stem}.txt"
            h, w = im.shape[:2]
            have = read_labels(lab, w, h)
            if p.stem.startswith("web"):   # người soát đã vẽ đủ các lớp này, máy không được thêm
                found = [f for f in found if f[0] not in web_done]
            full = fill_missing(have, found)
            if len(full) > len(have):
                added += len(full) - len(have)
                lab.write_text("\n".join(f"{c} {(a + e) / 2 / w:.6f} {(b + f) / 2 / h:.6f} {(e - a) / w:.6f} {(f - b) / h:.6f}"
                                         for c, a, b, e, f in full))
    return added


# %%
from ultralytics import YOLO

teacher = YOLO("yolo11m.pt")


def teacher_predict(imgs):
    out = []
    for q in teacher.predict(imgs, imgsz=640, conf=0.45, classes=list(TEACHER_CLASSES), verbose=False):
        out.append([(CLASSES.index(TEACHER_CLASSES[int(c)]), *b) for c, b in zip(q.boxes.cls.tolist(), q.boxes.xyxy.tolist())])
    return out


for sp in ("train", "val"):
    print(sp, "- số hộp bù thêm:", fill_split(sp, teacher_predict))

# %% [markdown]
# ## 3. Thu nhỏ + JPEG 0,7 — giống hệt khung thí sinh gửi lên
# Tọa độ nhãn YOLO là tỉ lệ nên không đổi khi thu nhỏ ảnh.
# Khi `PIXELATE_FACES = True` (tái lập bản cũ): dò mặt bằng YuNet (OpenCV Zoo, MIT) rồi làm mờ. Điện thoại giơ trước mặt có thể bị xóa mất cùng khuôn mặt; khi đó nhãn của nó cũng phải bỏ, nếu không ta bắt mô hình
# "thấy" điện thoại trong một mảng ô vuông. Tai nghe nhét tai cũng vậy; tai nghe chụp to thì vẫn còn vệt nên giữ nhãn.
#
# Mỗi cỡ ảnh trong `CANDIDATES` có một bộ riêng (`export_320`, `export_480`), làm từ cùng ảnh gốc.

# %%
YUNET = WORK / "face_detection_yunet_2023mar.onnx"
if PIXELATE_FACES and not YUNET.exists():
    urllib.request.urlretrieve("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", YUNET)
detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6) if PIXELATE_FACES else None


def pixelate_faces(img: np.ndarray) -> tuple[np.ndarray, list[tuple]]:
    """Làm mờ tại chỗ; trả thêm các vùng đã bị xóa (x0, y0, x1, y1)."""
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    zones = []
    for f in (faces if faces is not None else []):
        x, y, fw, fh = f[:4]
        cx, cy = x + fw / 2, y + fh / 2
        bw, bh = fw * 1.5, fh * 1.7
        x0, y0 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
        x1, y1 = int(min(w, cx + bw / 2)), int(min(h, cy + bh / 2))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        roi = img[y0:y1, x0:x1]
        small = cv2.resize(roi, (6, 8), interpolation=cv2.INTER_AREA)
        img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        zones.append((x0, y0, x1, y1))
    return img, zones


def hidden_share(b: tuple, zones: list[tuple]) -> float:
    """Phần lớn nhất của hộp b nằm trong một vùng đã xóa."""
    area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return max((max(0, min(b[2], z[2]) - max(b[0], z[0])) * max(0, min(b[3], z[3]) - max(b[1], z[1])) / area for z in zones),
               default=0.0)


def erased(b: tuple, zones: list[tuple]) -> bool:
    """b = (lớp, x0, y0, x1, y1). Vật có bị việc làm mờ mặt xóa mất không?"""
    if hidden_share(b[1:], zones) < 0.7:
        return False
    if b[0] == PHONE:
        return True
    # mỗi vùng mờ còn 6×8 = 48 ô: tai nghe dưới 4 ô thì không còn hình gì để học
    biggest = max((z[2] - z[0]) * (z[3] - z[1]) for z in zones)
    return b[0] == HEADPHONES and (b[3] - b[1]) * (b[4] - b[2]) < 4 / 48 * biggest


def shrink(img: np.ndarray, size: int) -> np.ndarray:
    s = size / max(img.shape[:2])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def like_browser(img: np.ndarray, size: int) -> np.ndarray:
    """Đúng khung mà server nhận: (tùy chọn) mờ mặt, cạnh dài `size` px, JPEG 0,7."""
    if PIXELATE_FACES:
        img, _ = pixelate_faces(img)
    return cv2.imdecode(cv2.imencode(".jpg", shrink(img, size), [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)


# %%
SIZES = sorted({z for _, z in CANDIDATES})


def data_dir(size: int) -> Path:
    return WORK / f"export_{size}"


def build_sets() -> dict:
    """EXPORT (ảnh gốc) -> một bộ như trình duyệt gửi cho mỗi cỡ ảnh. Không đụng ảnh gốc nên chạy lại ô này được."""
    n = {"mặt": 0, "nhãn điện thoại bị che": 0, "nhãn tai nghe bị che": 0}
    for size in SIZES:
        shutil.rmtree(data_dir(size), ignore_errors=True)
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (data_dir(size) / kind / split).mkdir(parents=True)
        (data_dir(size) / "dataset.yaml").write_text(json.dumps(   # JSON cũng là YAML hợp lệ
            {"path": str(data_dir(size).resolve()), "train": "images/train", "val": "images/val",
             "names": CLASSES}))
    for p in tqdm(sorted((EXPORT / "images").rglob("*.jpg"))):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        lab = EXPORT / "labels" / p.parent.name / f"{p.stem}.txt"
        lines = [ln for ln in (lab.read_text().splitlines() if lab.exists() else []) if len(ln.split()) >= 5]
        zones = []
        if PIXELATE_FACES:
            img, zones = pixelate_faces(img)
        n["mặt"] += len(zones)
        keep = []
        for ln, b in zip(lines, read_labels(lab, w, h)):
            if zones and erased(b, zones):
                n["nhãn điện thoại bị che" if b[0] == PHONE else "nhãn tai nghe bị che"] += 1
            else:
                keep.append(ln)
        for size in SIZES:
            cv2.imwrite(str(data_dir(size) / "images" / p.parent.name / p.name), shrink(img, size), [cv2.IMWRITE_JPEG_QUALITY, 70])
            (data_dir(size) / "labels" / p.parent.name / f"{p.stem}.txt").write_text("\n".join(keep))
    return n


print(build_sets())

# %% [markdown]
# ## 3b. Bảng tiến độ và tự tải file về máy
# - **Tiến độ:** một bảng duy nhất ở đầu ô của mục 4, tự cập nhật: mô hình nào đang chạy, epoch, %, mAP50, thời gian còn lại.
#   Mỗi epoch cũng ghi một dòng vào `tien_do.txt`, để chạy bằng Save & Run All vẫn xem được trong log.
# - **Tự tải:** gói `.zip` nằm ở `tai_ve/`. Trình duyệt hỏi "cho phép tải nhiều file" thì chọn **Cho phép**. Không thấy tự
#   tải thì bấm vào liên kết hiện dưới ô, hoặc tải `tai_ve/` ở panel Output.
# - **Save & Run All** chạy trên máy Kaggle, không có trình duyệt nào mở nên không tự tải được: vào tab Output của phiên bản đó.

# %%
import html as html_lib
import time
import zipfile

from IPython.display import HTML, display

INTERACTIVE = not ON_KAGGLE or os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") == "Interactive"


def download_to_pc(files: list, zip_name: str) -> Path | None:
    """Gói các file (đường dẫn tương đối với OUT) thành một .zip rồi bảo trình duyệt tải về. Hỏng thì chỉ báo, không dừng."""
    try:
        files = [Path(p) for p in files if Path(p).exists()]
        if not AUTO_DOWNLOAD or not files:
            return None
        z = OUT / "tai_ve" / zip_name
        z.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:   # trọng số gần như không nén được
            for p in files:
                zf.write(p, p.relative_to(OUT).as_posix())
        print(f"Đã gói {z} ({z.stat().st_size / 1e6:.0f} MB)")
        if not INTERACTIVE:
            return z
        if not ON_KAGGLE:
            try:
                from google.colab import files as colab_files
            except ImportError:
                return z
            colab_files.download(str(z))
            return z
        # Liên kết phải tương đối với thư mục notebook thì Kaggle mới mở được. Chờ 2 giây để trang kịp gắn địa chỉ thật.
        # localStorage + hạn 12 giờ: mở lại notebook đã lưu không tải lại lần nữa.
        now, href = int(time.time() * 1000), html_lib.escape(os.path.relpath(z, Path.cwd()).replace(os.sep, "/"))
        display(HTML(f'''<a id="eg{now}" href="{href}" download="{html_lib.escape(zip_name)}">Tải {html_lib.escape(zip_name)}</a>
<script>setTimeout(function () {{
  var a = document.getElementById("eg{now}");
  if (!a || Date.now() - {now} > 12 * 3600e3) return;
  try {{ if (localStorage.getItem("eg{now}")) return; localStorage.setItem("eg{now}", "1"); }} catch (e) {{}}
  a.click();
}}, 2000);</script>'''))
        return z
    except Exception as e:  # tải về chỉ là tiện ích, không được làm hỏng nhiều giờ huấn luyện
        print("Không tự tải được", zip_name, "->", repr(e), "- lấy file ở panel Output.")
        return None


def hms(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}g{sec % 3600 // 60:02d}p" if sec >= 3600 else f"{sec // 60}p{sec % 60:02d}s"


class TrainProgress:
    """Bảng tiến độ của cả danh sách mô hình, cập nhật tại chỗ qua callback của Ultralytics."""

    def __init__(self, names: list[str]):
        self.rows = {n: {"state": "chờ", "frac": 0.0, "note": ""} for n in names}
        self.log = OUT / "tien_do.txt"
        self.handle = display(HTML(self.render()), display_id=True)
        self.last = 0.0

    def render(self) -> str:
        done = sum(r["frac"] for r in self.rows.values()) / max(len(self.rows), 1)
        cell = "padding:4px 10px;text-align:left"
        out = [f"<b>Tiến độ chung: {done:.0%}</b> ({sum(r['state'] == 'xong' for r in self.rows.values())}/{len(self.rows)} mô hình xong)",
               "<table>"]
        for n, r in self.rows.items():
            bar = (f'<div style="width:220px;height:12px;background:#8884;border-radius:6px"><div style="width:{r["frac"]:.1%};'
                   'height:12px;background:#2e7d32;border-radius:6px"></div></div>')
            out.append(f'<tr><td style="{cell}">{html_lib.escape(n)}</td><td style="{cell}">{html_lib.escape(r["state"])}</td>'
                       f'<td style="{cell}">{bar}</td><td style="{cell}">{r["frac"]:.0%}</td>'
                       f'<td style="{cell}">{html_lib.escape(r["note"])}</td></tr>')
        return "".join(out) + "</table>"

    def set(self, name: str, force: bool = True, **kw) -> None:
        self.rows[name].update(kw)
        if self.handle and (force or time.time() - self.last > 2):   # không vẽ lại ở mọi lô, làm chậm trình duyệt
            self.last = time.time()
            self.handle.update(HTML(self.render()))

    def say(self, line: str) -> None:
        print(line, flush=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + line + "\n")

    def attach(self, model, name: str) -> None:
        st = {"t0": time.time(), "batch": 0, "epoch": -1, "best": 0.0}

        def on_batch(tr):
            if tr.epoch != st["epoch"]:
                st.update(epoch=tr.epoch, batch=0)
            st["batch"] += 1
            part = min(st["batch"] / max(len(tr.train_loader), 1), 1.0)
            frac = (tr.epoch + part) / tr.epochs
            used = time.time() - st["t0"]
            self.set(name, force=False, state="đang huấn luyện", frac=min(frac, 0.99),
                     note=f"epoch {tr.epoch + 1}/{tr.epochs} · đã {hms(used)} · còn tối đa ~{hms(used / frac - used)}"
                          f" · mAP50 tốt nhất {st['best']:.3f}")

        def on_epoch(tr):
            if tr.epoch == st.get("said"):   # Ultralytics gọi thêm một lần sau khi huấn luyện xong
                return
            st["said"] = tr.epoch
            m = float((tr.metrics or {}).get("metrics/mAP50(B)", 0.0))
            st["best"] = max(st["best"], m)
            used = time.time() - st["t0"]
            left = used / (tr.epoch + 1) * (tr.epochs - tr.epoch - 1)
            self.say(f"[{name}] epoch {tr.epoch + 1}/{tr.epochs} | mAP50 {m:.3f} (tốt nhất {st['best']:.3f})"
                     f" | đã {hms(used)} | còn tối đa ~{hms(left)}")

        model.add_callback("on_train_batch_end", self.safe(on_batch))
        model.add_callback("on_fit_epoch_end", self.safe(on_epoch))

    @staticmethod
    def safe(fn):
        """Lỗi ở phần hiển thị không được làm dừng huấn luyện."""
        warned = []

        def run(tr):
            try:
                fn(tr)
            except Exception as e:
                if not warned:
                    warned.append(1)
                    print("Không cập nhật được tiến độ:", repr(e))
        return run


# %% [markdown]
# ## 4. Huấn luyện từng mô hình trong `CANDIDATES`
# Mỗi mô hình xong là lưu `.pt` + `.onnx` + điểm theo lớp vào `yolo_candidates/<mã dữ liệu>/`. Chạy lại với cùng dữ liệu
# thì bỏ qua mô hình đã xong. Mã dữ liệu đổi khi ảnh hoặc nhãn huấn luyện đổi, nên không bao giờ lẫn kết quả hai bộ.
# Trên Kaggle: tải cả thư mục `yolo_candidates` của phiên trước lên thành dataset rồi Add Input để làm tiếp.
#
# Xuất ONNX: batch động (server gom 32–64 khung/lần), tên lớp nằm trong metadata `names`.

# %%
import hashlib
import logging

import onnx
from ultralytics.utils import LOGGER

LOGGER.setLevel(logging.WARNING)   # bỏ log từng lô của Ultralytics để bảng tiến độ không bị đẩy trôi; lỗi vẫn hiện


def data_signature() -> str:
    """Không băm nhãn do YOLO11m bù: GPU khác có thể lệch vài số lẻ, làm mất khả năng chạy tiếp."""
    h = hashlib.sha256(json.dumps([PIXELATE_FACES, EPOCHS, SEED, CLASSES]).encode())
    for p in sorted((EXPORT / "images").rglob("*.jpg")):
        h.update(f"{p.parent.name}/{p.name}".encode())
    # Chỉ tính nhãn webcam dùng để HUẤN LUYỆN: thêm người chỉ để kiểm tra thì đo lại, không phải huấn luyện lại.
    train = [p for p in sorted((reviewed / "labels").glob("*.txt")) if p.stem.split("__")[0] not in test_people] if reviewed else []
    if train:
        h.update((reviewed / "classes.txt").read_bytes())
    for p in train:
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:10]


DATA_SIG = data_signature()
CAND_DIR = OUT / "yolo_candidates" / DATA_SIG
CAND_DIR.mkdir(parents=True, exist_ok=True)


def cand_name(base: str, size: int) -> str:
    return f"{Path(base).stem}_{size}"


def train_candidate(base: str, size: int) -> dict:
    name = cand_name(base, size)
    done = CAND_DIR / f"{name}.json"          # ghi SAU CÙNG: có file này nghĩa là .pt và .onnx đã đủ
    if not done.exists():
        prev = find_dir(f"yolo_candidates/{DATA_SIG}")
        if prev and prev != CAND_DIR and (prev / done.name).exists():
            for ext in ("pt", "onnx", "json"):
                shutil.copy(prev / f"{name}.{ext}", CAND_DIR / f"{name}.{ext}")
    if done.exists():
        print("Đã có", name, "- bỏ qua huấn luyện")
        progress.set(name, state="xong", frac=1.0, note="có sẵn từ lần chạy trước")
        return json.loads(done.read_text())
    data = str(data_dir(size) / "dataset.yaml")
    model = YOLO(base)
    progress.set(name, state="đang chuẩn bị")
    progress.attach(model, name)
    t0 = time.time()
    res = model.train(data=data, imgsz=size, epochs=EPOCHS, batch=64, seed=SEED, patience=15, project=str(WORK / "runs"),
                      name=name, exist_ok=True, mosaic=1.0, degrees=5, hsv_v=0.5, fliplr=0.5)
    progress.set(name, state="đang đo và xuất ONNX", frac=0.99, note=f"huấn luyện hết {hms(time.time() - t0)}")
    best = Path(res.save_dir) / "weights" / "best.pt"
    m = YOLO(best)
    met = m.val(data=data, imgsz=size, split="val", verbose=False)
    ap = {CLASSES[int(c)]: round(float(met.box.ap50[i]), 4) for i, c in enumerate(met.box.ap_class_index)}
    path = Path(m.export(format="onnx", imgsz=size, dynamic=True, simplify=True, opset=17))
    mod = onnx.load(path)
    mod.ir_version = min(mod.ir_version, 9)   # tương thích onnxruntime cũ hơn trên server
    onnx.save(mod, CAND_DIR / f"{name}.onnx")
    shutil.copy(best, CAND_DIR / f"{name}.pt")
    out = {"name": name, "size": size, "ap50": ap}
    done.write_text(json.dumps(out))
    progress.set(name, state="xong", frac=1.0,
                 note=f"hết {hms(time.time() - t0)} · AP50 điện thoại {ap.get('cell phone', 0):.3f}")
    progress.say(f"[{name}] XONG | AP50 " + ", ".join(f"{k} {v:.3f}" for k, v in ap.items()))
    # giữ đúng cấu trúc yolo_candidates/<mã>/ để đưa gói này lên làm dataset là chạy tiếp được
    download_to_pc([CAND_DIR / f"{name}.{e}" for e in ("pt", "onnx", "json")], f"{name}_{DATA_SIG}.zip")
    return out


cands = {}
progress = TrainProgress([cand_name(b, z) for b, z in CANDIDATES])
for base, size in CANDIDATES:
    try:
        c = train_candidate(base, size)
        cands[c["name"]] = c
    except Exception as e:  # một mô hình hỏng (hết bộ nhớ GPU…) không được làm mất các mô hình khác
        progress.set(cand_name(base, size), state="LỖI", note=repr(e)[:120])
        print("!! KHÔNG huấn luyện được", base, size, "->", repr(e))
if not cands:
    raise SystemExit("DỪNG: không huấn luyện được mô hình nào.")

# %% [markdown]
# ## 5. Điểm theo lớp trên ảnh đời thường (AP50)
# Mỗi mô hình đo ở đúng cỡ ảnh của nó. Bảng này chủ yếu là ảnh COCO/Open Images, **không** thay được mục 6b.

# %%
import pandas as pd

ap_table = pd.DataFrame({k: c["ap50"] for k, c in cands.items()}).reindex(CLASSES)
ap_table.to_csv(OUT / "results_yolo.csv")
ap_table

# %% [markdown]
# ## 6. Tốc độ trên CPU, so với mô hình đầu danh sách
# Chạy đúng cách server chạy (ONNX Runtime, theo lô). CPU ở đây khác server thật, nên chỉ **tỉ lệ** là dùng được: chậm
# gấp 2 thì server chịu được khoảng một nửa số thí sinh.

# %%
import time

import onnxruntime as ort


def ms_per_frame(path: Path, size: int, batch: int = 16) -> float:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((batch, 3, size, size), np.float32)
    name, t = sess.get_inputs()[0].name, []
    for _ in range(8):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        t.append(time.perf_counter() - t0)
    return float(np.median(t[2:]) / batch * 1000)


speed = {k: ms_per_frame(CAND_DIR / f"{k}.onnx", c["size"]) for k, c in cands.items()}
base_ms = speed.get(cand_name(*CANDIDATES[0]), min(speed.values()))
cost = {k: v / base_ms for k, v in speed.items()}
print(pd.DataFrame({"ms/khung": pd.Series(speed).round(1), "so với mốc": pd.Series(cost).round(2)}).to_string())

# %% [markdown]
# ## 6b. Đo trên webcam của người mô hình chưa từng thấy, rồi chọn
# Đây là con số quyết định có thay mô hình trên server hay không; AP ở mục 5 chủ yếu đo ảnh đời thường. Tính đúng như
# server: xác suất lớn nhất của lớp trong khung, so với ngưỡng 0,5 của `risk.py`.
#
# **Cách chọn:** trong các mô hình báo nhầm ≤ `MAX_FALSE` ở mọi lớp (hoặc không nhầm nhiều hơn bản cũ) và không chậm quá
# `MAX_COST` lần, lấy bản bắt được nhiều nhất, tính trung bình các lớp đã soát. Không hơn bản cũ thì **giữ bản cũ**.
# Chọn trên chính tập kiểm tra nên con số của bản thắng hơi lạc quan; muốn báo cáo thì đo lại trên người mới.
#
# Tai nghe nhét tai thường nằm trong vùng bị làm mờ, nên thấp ở đây là do khung gửi lên, không phải do mô hình.
#
# Mô hình cũ để so: `proctor_yolo_truoc.onnx` (tự chép ra khi `proctor_yolo.onnx` đã có trong thư mục kết quả; trên
# Kaggle thì tải file cũ lên thành dataset với tên đó).

# %%
from eg_common import YoloOnnx, cut_at_fpr

GROUP = {PHONE: "obj_phone", BOOK: "obj_book", HEADPHONES: "obj_headphone"}


def find_file(name: str) -> Path | None:
    if (OUT / name).exists():
        return OUT / name
    return next(iter(sorted(Path("/kaggle/input").rglob(name))), None) if ON_KAGGLE else None


def webcam_table(models: dict, items: list[tuple], classes: list[int]) -> pd.DataFrame:
    """models: {tên: (hàm predict, cỡ ảnh)}. Mỗi dòng là một mô hình × một lớp."""
    who = np.array([p for p, *_ in items])
    shots = {z: [like_browser(cv2.imread(str(f)), z) for *_, f in items] for z in {z for _, z in models.values()}}
    rows = []
    for name, (predict, size) in models.items():
        res = [predict(im) for im in shots[size]]
        for c in classes:
            has = np.array([c in h for _, h, _ in items], bool)
            if not has.any() or has.all():
                continue
            s = np.array([r.get(GROUP[c], 0.0) for r in res], float)
            cut, hit = cut_at_fpr(s[~has], MAX_FALSE), s >= 0.5
            rows.append({"mô hình": name, "lớp": CLASSES[c], "bắt được": round(float(hit[has].mean()), 3),
                         "báo nhầm": round(float(hit[~has].mean()), 4),
                         "người kém nhất": round(float(min(hit[has & (who == p)].mean() for p in set(who[has]))), 2),
                         f"bắt được khi nhầm ≤ {MAX_FALSE:.0%}": round(float((s[has] > cut).mean()), 3),
                         "khung có/không": f"{has.sum()}/{(~has).sum()}"})
    return pd.DataFrame(rows)


def choose(tab: pd.DataFrame, cost: dict) -> str | None:
    """Tên mô hình mới nên dùng, hoặc None nếu không bản nào hơn bản "cũ"."""
    def stats(name):
        t = tab[tab["mô hình"] == name].set_index("lớp")
        return t["bắt được"], t["báo nhầm"]

    old = stats("cũ") if "cũ" in set(tab["mô hình"]) else None
    best, top = None, (old[0].mean() if old else -1.0)
    for name, c in cost.items():
        hit, false = stats(name)
        limit = MAX_FALSE if old is None else old[1].reindex(false.index).clip(lower=MAX_FALSE)
        if c <= MAX_COST and (false <= limit).all() and hit.mean() > top:
            best, top = name, hit.mean()
    return best


final = OUT / "proctor_yolo.onnx"
# Bản đang có là mốc so sánh. Chỉ chép lần đầu, để chạy lại notebook không ghi đè mất mốc.
if final.exists() and not (OUT / "proctor_yolo_truoc.onnx").exists():
    shutil.copy(final, OUT / "proctor_yolo_truoc.onnx")
old_path = find_file("proctor_yolo_truoc.onnx")

web_tab = pd.DataFrame()
if web_test:
    models = {}
    for k, path in [*((k, CAND_DIR / f"{k}.onnx") for k in cands), *([("cũ", old_path)] if old_path else [])]:
        y = YoloOnnx(str(path))
        models[k] = (y.predict, y.size)
    web_tab = webcam_table(models, web_test, sorted(web_done))
if len(web_tab):
    web_tab.to_csv(OUT / "results_yolo_webcam.csv", index=False)
    print(web_tab.to_string(index=False))
    print("Các khung cùng một đoạn quay rất giống nhau: số NGƯỜI mới là cỡ mẫu thật, không phải số khung.")
    winner, proven = choose(web_tab, cost), True
else:
    weak = ap_table.loc[["cell phone", "book", "headphones"]].fillna(0).mean()
    winner, proven = max((k for k in cands if cost[k] <= MAX_COST), key=lambda k: weak[k], default=None), False
    print("!! CHƯA ĐO ĐƯỢC trên webcam. Tạm chọn theo AP mục 5 (điện thoại, sách, tai nghe); CHƯA biết có hơn bản cũ không.")
print("Chọn:", winner or "giữ bản cũ")

# %% [markdown]
# ## 6c. Ghi file cho server
# Chưa đo được trên webcam mà đã có bản cũ thì ghi tên `proctor_yolo.CHUA_KIEM_CHUNG.onnx`, không ghi đè bản đang dùng.

# %%
if winner is None:
    print("Không bản mới nào đạt điều kiện ở mục 6b. Giữ nguyên proctor_yolo.onnx đang dùng; các bản mới nằm ở", CAND_DIR)
else:
    stem = "proctor_yolo" if proven or old_path is None else "proctor_yolo.CHUA_KIEM_CHUNG"
    # Giữ cả .pt: ONNX không tinh chỉnh lại được, mà notebook 09 cần tinh chỉnh từ ĐÚNG trọng số này.
    for ext in ("onnx", "pt"):
        shutil.copy(CAND_DIR / f"{winner}.{ext}", OUT / f"{stem}.{ext}")
    print("Đã ghi", winner, "thành:")
    print("  ", OUT / f"{stem}.onnx", "-> chép vào ExamGuard/backend/models/proctor_yolo.onnx")
    print("  ", OUT / f"{stem}.pt", "-> notebook 09 cần file này để tinh chỉnh")
    if cands[winner]["size"] != 320:
        print("   Mô hình này dùng khung", cands[winner]["size"], "px: server tự báo cho máy thí sinh; ở notebook 09 đặt WIDTH bằng số đó.")
    print("   Thay mô hình xong thì chạy lại notebook 03, vì điểm vật thể đã đổi.")
    download_to_pc([OUT / f"{stem}.onnx", OUT / f"{stem}.pt", OUT / "results_yolo.csv", OUT / "results_yolo_webcam.csv"],
                   "proctor_yolo_ket_qua.zip")
if ON_KAGGLE:
    print("\nKaggle: bấm Save Version NGAY, nếu không mọi file trên mất cùng phiên.")
    print("Muốn dùng ở phiên khác thì tải các file này lên thành một Kaggle Dataset rồi Add Input.")

# %% [markdown]
# ## 7. Kiểm tra nhanh giống server: xác suất theo nhóm trên một khung
# Cùng logic với `backend/app/services/vision.py`: điện thoại/sách/tai nghe/màn hình = xác suất lớn nhất;
# "người thứ hai" = độ tin cậy của hộp người thứ HAI sau NMS.

# %%
show = winner or next(iter(cands))
y = YoloOnnx(str(CAND_DIR / f"{show}.onnx"))
print(show, "| lớp:", y.names, "| ảnh", y.size)
for p in sorted((data_dir(cands[show]["size"]) / "images" / "val").glob("*.jpg"))[:8]:
    print(p.name, {k: round(v, 2) for k, v in y.predict(cv2.imread(str(p))).items()})
