"""
roi_utils.py
Utilidades para filtrado de anotaciones dentro del ROI y visualización.
"""

import cv2
import numpy as np
from pathlib import Path


# ROI definido para la cámara
ROI_POINTS = np.array([[400, 350], [810, 350], [1110, 720], [0, 720]], np.int32)

# Clases según obj.names de CVAT (orden exacto)
CLASS_NAMES = {
    0: "person",
    1: "car",
    2: "bicycle",
    3: "truck",
    4: "motorcycle",
}


def bbox_intersects_roi(
    cx: float, cy: float, bw: float, bh: float,
    roi: np.ndarray, img_w: int, img_h: int,
    min_overlap_ratio: float = 0.3
) -> bool:
    """
    Verifica si una bbox YOLO (cx, cy, bw, bh normalizados) tiene suficiente
    solapamiento con el ROI.
    """
    x1 = int((cx - bw / 2) * img_w)
    y1 = int((cy - bh / 2) * img_h)
    x2 = int((cx + bw / 2) * img_w)
    y2 = int((cy + bh / 2) * img_h)

    roi_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi], 255)

    bbox_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(img_w, x2), min(img_h, y2)
    bbox_mask[y1c:y2c, x1c:x2c] = 255

    intersection = cv2.bitwise_and(roi_mask, bbox_mask)
    inter_area = np.count_nonzero(intersection)
    bbox_area = max((x2c - x1c) * (y2c - y1c), 1)

    return (inter_area / bbox_area) >= min_overlap_ratio


def filter_labels_by_roi(
    label_path: Path,
    img_w: int,
    img_h: int,
    roi: np.ndarray = ROI_POINTS,
    min_overlap_ratio: float = 0.3,
) -> list:
    """
    Lee un archivo .txt YOLO y devuelve sólo las líneas
    cuyas bboxes se solapan con el ROI.
    """
    if not label_path.exists():
        return []

    kept = []
    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            if bbox_intersects_roi(cx, cy, bw, bh, roi, img_w, img_h, min_overlap_ratio):
                kept.append(line)
    return kept


def draw_roi_on_frame(frame: np.ndarray, roi: np.ndarray = ROI_POINTS, color=(0, 255, 0), thickness=2) -> np.ndarray:
    frame = frame.copy()
    cv2.polylines(frame, [roi.reshape((-1, 1, 2))], isClosed=True, color=color, thickness=thickness)
    return frame


def draw_detections(frame: np.ndarray, detections: list, class_names: dict = CLASS_NAMES) -> np.ndarray:
    frame = frame.copy()
    h, w = frame.shape[:2]
    colors = {
        0: (0, 255, 255),
        1: (255, 100, 0),
        2: (0, 200, 0),
        3: (0, 0, 255),
        4: (255, 0, 255),
    }
    for det in detections:
        cls_id = int(det[0])
        cx, cy, bw, bh = float(det[1]), float(det[2]), float(det[3]), float(det[4])
        conf = float(det[5]) if len(det) > 5 else 1.0
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        color = colors.get(cls_id, (200, 200, 200))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names.get(cls_id, str(cls_id))} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame
