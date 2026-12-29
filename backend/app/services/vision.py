"""YOLO (ONNX, xuất bằng Ultralytics) trên khung camera 320 px gửi từ máy thí sinh (không làm mờ mặt từ 12/2026).

`predict` trả xác suất theo nhóm (điện thoại, sách, tai nghe, người thứ hai, màn hình phụ) — thứ duy nhất pipeline
chấm rủi ro dùng. `detect` trả thêm các hộp phát hiện (tọa độ chuẩn hóa theo ảnh gốc) để vẽ lên khung bằng chứng cho
giám thị xem. Khung hình được xử lý xong là bỏ (trừ khi giữ làm bằng chứng cho cờ, xem pipeline). Mô hình huấn luyện ở notebooks/02_yolo_proctor.ipynb;
mô hình COCO gốc (yolo11n.onnx, yolo26n.onnx) cũng dùng được cho điện thoại/sách/người/laptop.
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("examguard.vision")

BOX_CONF = 0.25      # ngưỡng hộp được vẽ cho giám thị (cùng ngưỡng đếm người ở _summarize)
MAX_BOXES = 12       # mỗi khung


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5) -> list[int]:
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        ovr = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][ovr < iou]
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


class YoloDetector:
    def __init__(self, path: Path, groups: dict[str, list[str]]):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        meta = self.sess.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.names = {int(k): str(v).lower() for k, v in names.items()}
        size = inp.shape[2] if isinstance(inp.shape[2], int) else int(ast.literal_eval(meta.get("imgsz", "[640]"))[0])
        self.size = int(size)
        self.end2end = meta.get("end2end", "").lower() == "true"
        self.dynamic_batch = not isinstance(inp.shape[0], int)
        self.dynamic_size = not isinstance(inp.shape[2], int)
        self.group_ids: dict[str, list[int]] = {}
        for g, labels in groups.items():
            ids = [i for i, n in self.names.items() if n in labels]
            if ids:
                self.group_ids[g] = ids
        self.person_ids = [i for i, n in self.names.items() if n == "person"]
        log.info("YOLO %s: %d lớp, ảnh %d, nhóm dùng được: %s", path.name, len(self.names), self.size, list(self.group_ids))

    @property
    def frame_width(self) -> int:
        """Bề ngang khung máy thí sinh nên gửi: bằng cỡ ảnh mô hình, trong khoảng 320–480 để giữ băng thông."""
        return min(480, max(320, self.size))

    def _letterbox(self, img: np.ndarray, size: int | None = None) -> np.ndarray:
        size = size or self.size
        h, w = img.shape[:2]
        s = size / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        canvas = np.full((size, size, 3), 114, np.uint8)
        top, left = (size - nh) // 2, (size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        return canvas

    def _run(self, jpegs: list[bytes], imgsz: int | None = None) -> tuple[list[np.ndarray | None], list[tuple[int, int] | None]]:
        """Giải mã + suy luận theo lô. Trả đầu ra thô của từng khung (None nếu ảnh hỏng) và kích thước gốc (h, w)."""
        imgs, sizes = [], []
        for data in jpegs:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            sizes.append(img.shape[:2] if img is not None else None)
            if img is not None:
                imgs.append(self._letterbox(img, imgsz))
        if not imgs:
            return [None] * len(jpegs), sizes
        x = np.stack(imgs)[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        if self.dynamic_batch:
            out = self.sess.run(None, {self.input_name: x})[0]
        else:
            out = np.concatenate([self.sess.run(None, {self.input_name: x[i:i + 1]})[0] for i in range(len(x))])
        it = iter(out)
        return [self._orient(next(it)) if sz else None for sz in sizes], sizes

    def predict(self, jpegs: list[bytes]) -> list[dict[str, float] | None]:
        outs, _ = self._run(jpegs)
        return [self._summarize(o) if o is not None else None for o in outs]

    def detect(self, jpegs: list[bytes], conf: float = BOX_CONF,
               imgsz: int | None = None) -> list[tuple[dict[str, float] | None, list[dict]]]:
        """Như `predict`, kèm danh sách hộp [{group, label, conf, box: [x1, y1, x2, y2] chuẩn hóa 0..1}] cho mỗi khung.

        `conf` và `imgsz` chỉ trang thử camera (routers/devtest.py) đổi; pipeline luôn dùng giá trị mặc định.
        """
        if not self.dynamic_size:
            imgsz = None
        outs, sizes = self._run(jpegs, imgsz)
        return [(self._summarize(o), self._boxes(o, sz, conf, imgsz)) if o is not None else (None, []) for o, sz in zip(outs, sizes)]

    def _orient(self, o: np.ndarray) -> np.ndarray:
        o = np.asarray(o)
        if not self.names:
            return o.T if o.shape[0] > o.shape[1] else o
        return yolo_raw(o, len(self.names), self.end2end)  # [4 + nc, N]

    def _boxes(self, o: np.ndarray, size: tuple[int, int], conf: float = BOX_CONF,
               imgsz: int | None = None) -> list[dict]:
        """Hộp của các lớp thuộc nhóm theo dõi, sau NMS từng nhóm, quy từ ảnh letterbox về ảnh gốc."""
        h, w = size
        side = imgsz or self.size
        s = side / max(h, w)
        top, left = (side - round(h * s)) // 2, (side - round(w * s)) // 2
        boxes_xywh, cls = o[:4].T, o[4:]
        out: list[dict] = []
        for g, ids in self.group_ids.items():
            sub = cls[ids]
            sc, best = sub.max(axis=0), sub.argmax(axis=0)
            m = sc > conf
            if not m.any():
                continue
            b = boxes_xywh[m]
            xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
            for k in nms(xyxy, sc[m]):
                x1, y1, x2, y2 = xyxy[k]
                box = [float(v) for v in ((x1 - left) / s / w, (y1 - top) / s / h, (x2 - left) / s / w, (y2 - top) / s / h)]
                out.append({"group": g, "label": self.names[ids[int(best[m][k])]], "conf": round(float(sc[m][k]), 3),
                            "box": [round(min(1.0, max(0.0, v)), 4) for v in box]})
        return sorted(out, key=lambda d: -d["conf"])[:MAX_BOXES]

    def _summarize(self, o: np.ndarray) -> dict[str, float]:
        boxes_xywh, cls = o[:4].T, o[4:]
        res = {}
        for g, ids in self.group_ids.items():
            if g == "obj_person_extra":
                continue
            res[g] = float(cls[ids].max()) if cls.size else 0.0
        if self.person_ids:
            sc = cls[self.person_ids].max(axis=0)
            m = sc > 0.25
            if m.sum() >= 2:
                b = boxes_xywh[m]
                xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
                keep = nms(xyxy, sc[m])
                confs = sorted((float(sc[m][k]) for k in keep), reverse=True)
                res["obj_person_extra"] = confs[1] if len(confs) > 1 else 0.0  # người thứ HAI
            else:
                res["obj_person_extra"] = 0.0
        return res


def load_detector(path: Path, groups: dict[str, list[str]]) -> YoloDetector | None:
    if not path or not Path(path).exists():
        log.warning("Chưa có mô hình YOLO (%s): bỏ qua phân tích vật thể. Xem notebooks/02_yolo_proctor.ipynb", path)
        return None
    try:
        return YoloDetector(Path(path), groups)
    except Exception as e:  # noqa: BLE001
        log.warning("Không nạp được YOLO (%s)", e)
        return None
