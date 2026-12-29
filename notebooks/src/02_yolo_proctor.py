# %% [markdown]
# # 02 · YOLO phát hiện vật thể trên khung hình đã làm mờ mặt
#
# Server ExamGuard chạy YOLO trên khung **320 px, mặt đã bị pixel hóa ngay trên máy thí sinh**. Để mô hình quen với đúng
# phân bố này, notebook làm mờ mặt trong ảnh huấn luyện bằng cùng cách (khối 6×8, hộp mặt nới 1,5×1,7) rồi nén JPEG chất lượng 0,7.
#
# **Lớp:** `person` (để đếm người thứ hai), `cell phone`, `book`, `laptop`, `tv` (màn hình phụ), `headphones`.
#
# **Dữ liệu (tự tải bằng FiftyOne):**
# - COCO 2017 — person, cell phone, book, laptop, tv (giấy phép ảnh theo Flickr, nhãn CC BY 4.0).
# - Open Images V7 — Headphones (COCO không có) và Mobile phone (nhãn CC BY 4.0).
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
# Thời gian: nhiều ảnh hơn bản cũ (45–70 phút trên T4 cho riêng phần huấn luyện), nên dự trù vài giờ cả tải dữ liệu.
# Giảm `MAX_PER_CLASS` / `EPOCHS` để chạy thử nhanh.

# %%
!pip -q install ultralytics fiftyone onnx onnxruntime opencv-python-headless "gdown>=6.1"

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
IMGSZ = 320                # đúng kích thước khung trình duyệt gửi lên
SEED = 0

BASE_MODEL = "yolo11n.pt"  # muốn thử "yolo11s.pt" thì đo lại tốc độ CPU của server trước
# Phải khớp trình duyệt đang chạy: main hiện pixel hóa mặt trước khi gửi (face.ts::blurredFrame) -> True.
# Bản trình duyệt gửi khung rõ mặt -> đặt False.
PIXELATE_FACES = True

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
OI_CLASSES = {"headphones": "Headphones", "phone": "Mobile phone"}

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

PHONE = CLASSES.index("cell phone")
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
# - `khong`: tay không, cốc, ví, máy tính bỏ túi, sổ. Phần này giúp giảm báo oan.
#
# **Đặt file** (Drive: `MyDrive/examguard/`; Kaggle: tải lên thành dataset rồi Add Input):
# ```
# phone_webcam/raw/P01/co/quay1.webm
# phone_webcam/raw/P01/khong/quay2.webm
# ```
# **Hai lượt chạy:**
# 1. Ô dưới tách khung, dùng YOLO-World **đề xuất** hộp điện thoại, ghi ra `phone_webcam/can_soat/`.
# 2. Mở `can_soat` bằng CVAT, Label Studio hoặc labelImg (định dạng YOLO), **sửa từng hộp**, lưu thành
#    `phone_webcam/da_soat/` (giữ nguyên tên file và có `classes.txt`), rồi chạy lại notebook.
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


def propose_webcam(raw: Path, dst: Path, detect) -> int:
    """raw/<người>/{co,khong}/* -> dst/{images,labels}. `detect(img)` trả hộp điện thoại (x0,y0,x1,y1) hoặc None."""
    for kind in ("images", "labels"):
        (dst / kind).mkdir(parents=True, exist_ok=True)
    (dst / "classes.txt").write_text("cell phone\n")
    n = 0
    for person in sorted(p for p in raw.iterdir() if p.is_dir()):
        for kind in ("co", "khong"):
            for f in sorted((person / kind).glob("*")):
                if f.suffix.lower() not in IMG_EXT | VID_EXT:
                    continue
                for ms, img in frames_of(f):
                    name = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{person.name.replace('__', '_')}__{kind}__{f.stem}_{ms:07d}")
                    b = detect(img) if kind == "co" else None
                    h, w = img.shape[:2]
                    line = "" if b is None else (f"0 {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} "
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


def load_reviewed(src: Path) -> list[tuple[str, bool, Path, list]]:
    """-> [(người, có điện thoại, file ảnh, hộp)]. Nhãn mâu thuẫn với thư mục quay thì dừng để người soát sửa."""
    names = src / "classes.txt"
    if not names.exists():
        raise SystemExit(f"DỪNG: thiếu {names} nên không biết số thứ tự lớp nghĩa là gì.")
    phone_ids = {i for i, c in enumerate(names.read_text(encoding="utf-8").split("\n")) if c.strip().lower() == "cell phone"}
    if not phone_ids:
        raise SystemExit(f"DỪNG: {names} không có lớp 'cell phone'.")
    out, bad = [], []
    for f in sorted((src / "images").iterdir()):
        part = f.stem.split("__")
        if f.suffix.lower() not in IMG_EXT or len(part) < 3 or part[1] not in ("co", "khong"):
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = [b for b in read_labels(src / "labels" / f"{f.stem}.txt", w, h) if b[0] in phone_ids]
        if bool(boxes) != (part[1] == "co"):
            bad.append(f.name)
            continue
        out.append((part[0], bool(boxes), f, [(PHONE, *b[1:]) for b in boxes]))
    if bad:
        raise SystemExit(f"DỪNG: {len(bad)} ảnh có nhãn mâu thuẫn ('co' mà không có hộp, hoặc 'khong' mà có hộp), ví dụ "
                         f"{bad[:5]}. Vẽ thêm hộp, hoặc xóa ảnh nếu điện thoại không thấy được.")
    return out


# %%
web_test: list[tuple[str, bool, Path]] = []   # (người, có điện thoại, ảnh gốc) — chỉ dùng ở mục 6b
reviewed, raw_dir = find_dir("phone_webcam/da_soat"), find_dir("phone_webcam/raw")
if reviewed:
    items = load_reviewed(reviewed)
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
    if not n_train:
        print("!! Chưa đủ 4 người: toàn bộ ảnh webcam chỉ dùng để KIỂM TRA, mô hình chưa học từ webcam.")
elif raw_dir:
    from ultralytics import YOLOWorld

    world = YOLOWorld("yolov8l-worldv2.pt")
    world.set_classes(["cell phone", "smartphone", "back of a smartphone"])

    def detect_phone(img):
        b = world.predict(img, conf=0.05, imgsz=640, verbose=False)[0].boxes
        return b.xyxy[int(b.conf.argmax())].tolist() if len(b) else None

    dst = OUT / "phone_webcam" / "can_soat"
    if dst.exists():
        print("Đã có", dst, "- không ghi đè, vì có thể đang soát dở. Xóa thư mục này nếu muốn tách khung lại.")
    else:
        print(propose_webcam(raw_dir, dst, detect_phone), "khung cần soát ->", dst)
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
# ## 3. Làm mờ mặt + thu nhỏ 320 px + JPEG 0,7 — giống hệt khung thí sinh gửi lên
# Dò mặt bằng YuNet (OpenCV Zoo, MIT). Tọa độ nhãn YOLO là tỉ lệ nên không đổi khi thu nhỏ ảnh.
# Điện thoại giơ trước mặt có thể bị xóa mất cùng khuôn mặt; khi đó nhãn của nó cũng phải bỏ, nếu không ta bắt mô hình
# "thấy" điện thoại trong một mảng ô vuông. `PIXELATE_FACES = False` thì bỏ qua bước làm mờ.

# %%
YUNET = WORK / "face_detection_yunet_2023mar.onnx"
if not YUNET.exists():
    urllib.request.urlretrieve("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", YUNET)
detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6)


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


def like_browser(img: np.ndarray) -> tuple[np.ndarray, list[tuple]]:
    """Đúng khung mà server nhận: (tùy chọn) mờ mặt, cạnh dài 320 px. Bước JPEG 0,7 nằm ở lúc ghi file."""
    zones = []
    if PIXELATE_FACES:
        img, zones = pixelate_faces(img)
    s = IMGSZ / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img, zones


# %%
faces_total = phones_hidden = 0
for p in tqdm(sorted((EXPORT / "images").rglob("*.jpg"))):
    img = cv2.imread(str(p))
    if img is None:
        continue
    h, w = img.shape[:2]
    img, zones = like_browser(img)
    faces_total += len(zones)
    if zones:
        lab = EXPORT / "labels" / p.parent.name / f"{p.stem}.txt"
        lines = lab.read_text().splitlines() if lab.exists() else []
        keep = [ln for ln, b in zip(lines, read_labels(lab, w, h)) if b[0] != PHONE or hidden_share(b[1:], zones) < 0.7]
        if len(keep) < len(lines):
            phones_hidden += len(lines) - len(keep)
            lab.write_text("\n".join(keep))
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
print("Đã làm mờ", faces_total, "khuôn mặt; bỏ", phones_hidden, "nhãn điện thoại bị che mất")

# %% [markdown]
# ## 4. Huấn luyện (mặc định YOLO11n: nhẹ, chạy CPU được trên server khi chưa có GPU)

# %%
model = YOLO(BASE_MODEL)  # khởi tạo từ trọng số COCO
res = model.train(data=str(EXPORT / "dataset.yaml"), imgsz=IMGSZ, epochs=EPOCHS, batch=64, seed=SEED, patience=15,
                  project=str(WORK / "runs"), name="proctor", exist_ok=True, mosaic=1.0, degrees=5, hsv_v=0.5, fliplr=0.5)
best = Path(res.save_dir) / "weights" / "best.pt"
# Giữ cả .pt: ONNX không tinh chỉnh lại được, mà notebook 09 cần tinh chỉnh từ ĐÚNG trọng số này
# (khởi tạo lại từ yolo11n.pt sẽ là mô hình khác, so sánh thành vô nghĩa).
shutil.copy(best, OUT / "proctor_yolo.pt")
print(best, "->", OUT / "proctor_yolo.pt")

# %% [markdown]
# ## 5. Đánh giá theo lớp, và theo độ phân giải thấp (mô phỏng máy yếu / mạng chậm)

# %%
import pandas as pd

m = YOLO(best)
rows = []
for sz in (320, 256, 192):
    met = m.val(data=str(EXPORT / "dataset.yaml"), imgsz=sz, split="val", verbose=False)
    for i, c in enumerate(CLASSES):
        rows.append({"imgsz": sz, "class": c, "AP50": round(float(met.box.ap50[i]), 4), "AP50-95": round(float(met.box.ap[i]), 4)})
table = pd.DataFrame(rows).pivot(index="class", columns="imgsz", values="AP50")
table.to_csv(OUT / "results_yolo.csv")
table

# %% [markdown]
# ## 6. Xuất ONNX cho server ExamGuard
# Batch động (server gom 32–64 khung/lần), ảnh 320 px. Tên lớp được ghi trong metadata `names`.

# %%
onnx_path = Path(m.export(format="onnx", imgsz=IMGSZ, dynamic=True, simplify=True, opset=17))
import onnx
import onnxruntime as ort

mod = onnx.load(onnx_path)
mod.ir_version = min(mod.ir_version, 9)  # tương thích onnxruntime cũ hơn trên server
onnx.save(mod, onnx_path)
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
print([(i.name, i.shape) for i in sess.get_inputs()], [(o.name, o.shape) for o in sess.get_outputs()])
print(sess.get_modelmeta().custom_metadata_map.get("names"))
final = OUT / "proctor_yolo.onnx"
# Bản đang có là mốc so sánh ở mục 6b. Chỉ chép lần đầu, để chạy lại notebook không ghi đè mất mốc.
if final.exists() and not (OUT / "proctor_yolo_truoc.onnx").exists():
    shutil.copy(final, OUT / "proctor_yolo_truoc.onnx")
final.write_bytes(onnx_path.read_bytes())
print("Xong hai file:")
print("  ", final, "-> chép vào ExamGuard/backend/models/proctor_yolo.onnx")
print("  ", OUT / "proctor_yolo.pt", "-> notebook 09 cần file này để tinh chỉnh")
if ON_KAGGLE:
    print("\nKaggle: bấm Save Version NGAY, nếu không hai file trên mất cùng phiên.")
    print("Muốn chạy notebook 09 trong một phiên khác thì tải hai file này lên thành một Kaggle Dataset"
          " rồi Add Data, và chép về /kaggle/working/ ở đầu notebook 09.")

# %% [markdown]
# ## 6b. Đo trên webcam của người mô hình chưa từng thấy
# Đây là con số quyết định có thay mô hình trên server hay không; AP ở mục 5 chủ yếu đo ảnh đời thường. Tính đúng như
# server: xác suất điện thoại lớn nhất trong khung, so với ngưỡng 0,5 của `risk.py`.
#
# Mô hình cũ để so: `proctor_yolo_truoc.onnx` (tự chép ra khi `proctor_yolo.onnx` đã có trong thư mục kết quả; trên
# Kaggle thì tải file cũ lên thành dataset với tên đó).

# %%
def phone_scores(predict, items: list[tuple]) -> np.ndarray:
    out = []
    for _, _, f in items:
        img, _ = like_browser(cv2.imread(str(f)))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)
        out.append(predict(img)["obj_phone"])
    return np.array(out, float)


def webcam_table(models: dict, items: list[tuple]) -> pd.DataFrame:
    has = np.array([h for _, h, _ in items], bool)
    who = np.array([p for p, *_ in items])
    rows = []
    for name, predict in models.items():
        s = phone_scores(predict, items)
        for thr in (0.5, 0.35, 0.25):
            hit = s >= thr
            per = [hit[has & (who == p)].mean() for p in sorted(set(who[has]))]
            rows.append({"mô hình": name, "ngưỡng": thr,
                         "bắt được": f"{hit[has].sum()}/{has.sum()}", "báo nhầm": f"{hit[~has].sum()}/{(~has).sum()}",
                         "người kém nhất": round(float(min(per)), 2) if per else None})
    return pd.DataFrame(rows)


def find_file(name: str) -> Path | None:
    if (OUT / name).exists():
        return OUT / name
    return next(iter(sorted(Path("/kaggle/input").rglob(name))), None) if ON_KAGGLE else None


if web_test:
    from eg_common import YoloOnnx

    compare = {"mới": YoloOnnx(str(final)).predict}
    old = find_file("proctor_yolo_truoc.onnx")
    if old:
        compare["cũ"] = YoloOnnx(str(old)).predict
    web_tab = webcam_table(compare, web_test)
    web_tab.to_csv(OUT / "results_yolo_webcam.csv", index=False)
    print(web_tab.to_string(index=False))
    print("Các khung cùng một đoạn quay rất giống nhau: số NGƯỜI mới là cỡ mẫu thật, không phải số khung.")
else:
    print("!! CHƯA ĐO ĐƯỢC trên webcam. Đừng kết luận mô hình mới tốt hơn chỉ từ bảng AP ở mục 5.")

# %% [markdown]
# ## 7. Kiểm tra nhanh giống server: xác suất theo nhóm trên một khung đã làm mờ
# Cùng logic với `backend/app/services/vision.py`: điện thoại/sách/tai nghe/màn hình = xác suất lớn nhất;
# "người thứ hai" = độ tin cậy của hộp người thứ HAI sau NMS.

# %%
val_imgs = sorted((EXPORT / "images" / "val").glob("*.jpg"))[:8]
for p in val_imgs:
    r = m.predict(str(p), imgsz=IMGSZ, conf=0.25, verbose=False)[0]
    by = {}
    for c, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        by.setdefault(CLASSES[int(c)], []).append(round(conf, 2))
    persons = sorted(by.get("person", []), reverse=True)
    print(p.name, {k: max(v) for k, v in by.items() if k != "person"}, "| người thứ hai:", persons[1] if len(persons) > 1 else 0)
