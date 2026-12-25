"""Optional YOLOv8/YOLOv11 ONNX building detector (via OpenCV cv2.dnn).

No PyTorch or ultralytics dependency is needed at runtime. Drop a standard
YOLOv8/YOLOv11 ONNX export at ``models/buildings.onnx`` together with its
class names (one per line) at ``models/buildings.txt`` and COCFARM will use
it automatically in :func:`farmbot.buildings.find`.

Optionally place ``models/buildings.json`` with ``{"imgsz": 640}`` (default
``1024``, matching JawadAhmadKhan04/COC's YOLOv8s export) or ``"conf"`` /
``"iou"`` thresholds.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

import cv2
import numpy as np

from farmbot.geometry import Point

log = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "buildings.onnx"
NAMES_PATH = MODEL_DIR / "buildings.txt"
META_PATH = MODEL_DIR / "buildings.json"

DEFAULT_IMGSZ = 1024
DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.45
ENABLED = True  # Controlled by config.bot.use_yolo

_LOCK = threading.RLock()
_STATE: dict[str, object] = {
    "stamp": None,
    "net": None,
    "names": [],
    "imgsz": DEFAULT_IMGSZ,
    "conf": DEFAULT_CONF,
    "iou": DEFAULT_IOU,
    "failed": False,
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def available(model_path: Path = MODEL_PATH) -> bool:
    """Whether YOLO building detection is enabled and an ONNX model file is present."""
    return ENABLED and model_path.is_file()


def _load(model_path: Path = MODEL_PATH, names_path: Path = NAMES_PATH, meta_path: Path = META_PATH) -> bool:
    """Load (or reload if changed) the ONNX network and class names."""
    if not model_path.is_file():
        return False
    try:
        stamp = (model_path.stat().st_mtime_ns,
                 names_path.stat().st_mtime_ns if names_path.is_file() else 0,
                 meta_path.stat().st_mtime_ns if meta_path.is_file() else 0)
    except OSError:
        return False
    if _STATE["stamp"] == stamp:
        return _STATE["net"] is not None

    _STATE["stamp"] = stamp
    _STATE["net"] = None
    _STATE["failed"] = False
    try:
        names: list[str] = []
        if names_path.is_file():
            names = [_slug(line) for line in names_path.read_text(encoding="utf-8", errors="replace").splitlines()
                     if line.strip()]
        imgsz, conf, iou = DEFAULT_IMGSZ, DEFAULT_CONF, DEFAULT_IOU
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            imgsz = int(meta.get("imgsz", imgsz))
            conf = float(meta.get("conf", conf))
            iou = float(meta.get("iou", iou))
        net = cv2.dnn.readNetFromONNX(str(model_path))
        _STATE["net"] = net
        _STATE["names"] = names
        _STATE["imgsz"] = max(320, imgsz)
        _STATE["conf"] = conf
        _STATE["iou"] = iou
        log.info("Loaded YOLO building model %s (%d classes, imgsz=%d)", model_path, len(names), _STATE["imgsz"])
        return True
    except Exception as exc:  # noqa: BLE001
        _STATE["failed"] = True
        log.warning("Could not load YOLO building model %s: %s", model_path, exc)
        return False


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = image.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx = (size - nw) // 2
    dy = (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, scale, dx, dy


def detect(screen: np.ndarray, conf_threshold: float | None = None) -> list[tuple[str, float, Point, int]]:
    """Run YOLO ONNX inference on ``screen``.

    Returns ``[(class_slug, score, (cx, cy), max_side_px), ...]`` sorted best first.
    Returns ``[]`` if no model is installed or inference fails.
    """
    if screen is None or screen.size == 0:
        return []
    with _LOCK:
        if not _load():
            return []
        net = _STATE["net"]
        names: list[str] = _STATE["names"]  # type: ignore[assignment]
        imgsz: int = _STATE["imgsz"]  # type: ignore[assignment]
        conf: float = float(_STATE["conf"] if conf_threshold is None else conf_threshold)  # type: ignore[arg-type]
        iou: float = float(_STATE["iou"])  # type: ignore[arg-type]

        padded, scale, dx, dy = _letterbox(screen, imgsz)
        blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (imgsz, imgsz), swapRB=True, crop=False)
        net.setInput(blob)  # type: ignore[union-attr]
        try:
            raw = net.forward()  # type: ignore[union-attr]
        except cv2.error as exc:
            log.warning("YOLO building inference failed: %s", exc)
            return []

    out = np.squeeze(raw)
    if out.ndim != 2:
        return []
    # YOLOv8/v11 outputs (4 + nc, N); transpose if (N, 4 + nc).
    if out.shape[0] < out.shape[1] and out.shape[0] >= 5:
        out = out.T
    if out.shape[1] < 5:
        return []

    boxes_xywh: list[list[int]] = []
    scores: list[float] = []
    class_ids: list[int] = []
    img_h, img_w = screen.shape[:2]

    cls_scores = out[:, 4:]
    ids = np.argmax(cls_scores, axis=1)
    best = cls_scores[np.arange(len(ids)), ids]
    keep = np.nonzero(best >= conf)[0]

    for idx in keep:
        cx, cy, bw, bh = out[idx, :4]
        x1 = (cx - bw / 2.0 - dx) / scale
        y1 = (cy - bh / 2.0 - dy) / scale
        w = bw / scale
        h = bh / scale
        if w <= 2 or h <= 2:
            continue
        x1 = max(0.0, min(float(img_w - 1), x1))
        y1 = max(0.0, min(float(img_h - 1), y1))
        boxes_xywh.append([int(round(x1)), int(round(y1)), int(round(w)), int(round(h))])
        scores.append(float(best[idx]))
        class_ids.append(int(ids[idx]))

    if not boxes_xywh:
        return []
    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf, iou)
    if len(indices) == 0:
        return []

    results: list[tuple[str, float, Point, int]] = []
    for i in np.asarray(indices).reshape(-1):
        bx, by, bw, bh = boxes_xywh[int(i)]
        cid = class_ids[int(i)]
        label = names[cid] if cid < len(names) else f"class_{cid}"
        results.append((label, scores[int(i)], (bx + bw // 2, by + bh // 2), max(bw, bh)))
    results.sort(key=lambda r: -r[1])
    return results


def find(screen: np.ndarray, target_slug: str, conf_threshold: float | None = None) -> list[tuple[float, Point, int]]:
    """Return detections whose normalized class name matches ``target_slug``."""
    want = _slug(target_slug)
    if not want or not available():
        return []
    return [(score, pt, size) for label, score, pt, size in detect(screen, conf_threshold)
            if label == want]
