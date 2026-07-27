"""
track_and_count.py

Pipeline de produccion para videos completos (segmentados).

Por cada carpeta de camara:
  1. Corre el modelo fine-tuned con ByteTrack sobre todos los segmentos
  2. Filtra detecciones dentro del ROI
  3. Detecta por QUE BORDE del ROI entro y por cual salio cada objeto
  4. Acumula heatmaps por clase y al final guarda SOLO el combinado
  5. Exporta counts.csv y tracks.csv con trayectorias

LOGICA DE BORDES (ROI = [[400,350],[810,350],[1110,720],[0,720]]):

  Borde SUPERIOR  (400,350)-(810,350)  horizontal:
      objeto baja (y aumenta) -> ENTRA
      objeto sube (y disminuye) -> SALE

  Borde IZQUIERDO (0,720)-(400,350)   oblicuo:
      objeto va a la derecha (x aumenta) -> ENTRA
      objeto va a la izquierda (x disminuye) -> SALE

  Borde DERECHO   (810,350)-(1110,720) oblicuo:
      objeto va a la derecha (x aumenta) -> SALE
      objeto va a la izquierda (x disminuye) -> ENTRA

  Borde INFERIOR  ignorado (es el suelo/borde de imagen).

CLASES: todas las del modelo fine-tuned (person, car, bicycle, truck, motorcycle)

USO:
    python track_and_count.py \
        --model ../runs/train/finetune_roi/weights/best.pt \
        --video_dir ../data/videos_completos/camara1 \
        --out_dir ../results/tracking/camara1 \
        --conf 0.3 \
        --save_video
"""

import argparse
import csv
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from roi_utils import ROI_POINTS, draw_roi_on_frame


VEHICLE_CLASSES = {"car", "truck", "bicycle", "motorcycle"}
PERSON_CLASSES  = {"person"}
ALL_CLASSES     = VEHICLE_CLASSES | PERSON_CLASSES

CLASS_COLORS = {
    "person":     (0, 255, 255),
    "car":        (255, 100, 0),
    "truck":      (0, 0, 255),
    "bicycle":    (0, 200, 0),
    "motorcycle": (255, 0, 255),
}

# Bordes del ROI
_P = ROI_POINTS.tolist()
BORDER_SUPERIOR  = (tuple(_P[0]), tuple(_P[1]))   # (400,350)-(810,350)
BORDER_DERECHO   = (tuple(_P[1]), tuple(_P[2]))   # (810,350)-(1110,720)
BORDER_IZQUIERDO = (tuple(_P[3]), tuple(_P[0]))   # (0,720)-(400,350)
# BORDER_INFERIOR ignorado


# ─────────────────────────────────────────────────────────────
# GEOMETRIA
# ─────────────────────────────────────────────────────────────
def _cross(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def segments_intersect(p1, p2, p3, p4):
    d1 = _cross(p3[0], p3[1], p4[0], p4[1], p1[0], p1[1])
    d2 = _cross(p3[0], p3[1], p4[0], p4[1], p2[0], p2[1])
    d3 = _cross(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
    d4 = _cross(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
    return (((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and
            ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)))


def detect_border_crossing(prev, curr):
    """
    Detecta que bordes del ROI cruza el segmento prev->curr.
    Retorna lista de strings: "entra_superior", "sale_derecho", etc.
    """
    events = []
    p, c = prev, curr

    if segments_intersect(p, c, BORDER_SUPERIOR[0], BORDER_SUPERIOR[1]):
        events.append("entra_superior" if c[1] > p[1] else "sale_superior")

    if segments_intersect(p, c, BORDER_IZQUIERDO[0], BORDER_IZQUIERDO[1]):
        events.append("entra_izquierdo" if c[0] > p[0] else "sale_izquierdo")

    if segments_intersect(p, c, BORDER_DERECHO[0], BORDER_DERECHO[1]):
        events.append("entra_derecho" if c[0] > p[0] else "sale_derecho")

    return events


def point_in_roi(x, y, roi=ROI_POINTS):
    return cv2.pointPolygonTest(roi, (float(x), float(y)), False) >= 0


# ─────────────────────────────────────────────────────────────
# PROCESAMIENTO DE UN SEGMENTO
# ─────────────────────────────────────────────────────────────
def process_video(model, video_path, roi, out_dir, conf=0.3,
                  save_video=False, frame_stride=1, device=0):

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [ERROR] No se pudo abrir: {video_path}")
        return None
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"  {video_path.name} | {w}x{h} | {fps:.1f}fps | {total} frames")

    model_names = model.names
    heatmaps    = {n: np.zeros((h, w), dtype=np.float32)
                   for n in model_names.values() if n in ALL_CLASSES}

    tracks       = defaultdict(list)   # tid -> [(cx, cy, cls_name), ...]
    track_events = defaultdict(list)   # tid -> ["entra_superior", ...]
    track_last   = {}                  # tid -> (cx, cy, in_roi)

    writer = None
    if save_video:
        out_vid = out_dir / f"{video_path.stem}_tracked.mp4"
        writer  = cv2.VideoWriter(str(out_vid),
                                  cv2.VideoWriter_fourcc(*"mp4v"),
                                  max(fps / max(frame_stride, 1), 1), (w, h))

    for res in model.track(
        source=str(video_path),
        conf=conf, iou=0.5,
        device=device,
        tracker="bytetrack.yaml",
        persist=True, stream=True,
        verbose=False,
        vid_stride=frame_stride,
    ):
        frame = res.orig_img
        boxes = res.boxes

        if boxes is not None and boxes.id is not None:
            ids   = boxes.id.cpu().numpy().astype(int)
            clss  = boxes.cls.cpu().numpy().astype(int)
            xywhn = boxes.xywhn.cpu().numpy()

            for tid, cls_id, (cxn, cyn, bwn, bhn) in zip(ids, clss, xywhn):
                cls_name = model_names.get(int(cls_id), str(cls_id))
                if cls_name not in ALL_CLASSES:
                    continue

                cx_px = cxn * w
                cy_px = cyn * h
                in_roi = point_in_roi(cx_px, cy_px, roi)
                tid_i  = int(tid)

                # Detectar cruce al cambiar estado dentro/fuera
                # Solo vehiculos, peatones excluidos
                if cls_name in VEHICLE_CLASSES and tid_i in track_last:
                    prev_cx, prev_cy, prev_in = track_last[tid_i]
                    if in_roi != prev_in:
                        events = detect_border_crossing(
                            (prev_cx, prev_cy), (cx_px, cy_px)
                        )
                        track_events[tid_i].extend(events)

                track_last[tid_i] = (cx_px, cy_px, in_roi)

                if in_roi:
                    tracks[tid_i].append((cx_px, cy_px, cls_name))
                    ix, iy = int(cx_px), int(cy_px)
                    if cls_name in heatmaps and 0 <= ix < w and 0 <= iy < h:
                        heatmaps[cls_name][iy, ix] += 1.0

        if save_video and writer is not None:
            vis = draw_roi_on_frame(frame.copy())
            if boxes is not None and boxes.id is not None:
                for tid, cls_id, (cxn, cyn, bwn, bhn) in zip(ids, clss, xywhn):
                    cls_name = model_names.get(int(cls_id), str(cls_id))
                    if cls_name not in ALL_CLASSES:
                        continue
                    if not point_in_roi(cxn * w, cyn * h, roi):
                        continue
                    x1 = int((cxn - bwn/2) * w)
                    y1 = int((cyn - bhn/2) * h)
                    x2 = int((cxn + bwn/2) * w)
                    y2 = int((cyn + bhn/2) * h)
                    color = CLASS_COLORS.get(cls_name, (200, 200, 200))
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis, f"{cls_name}#{int(tid)}", (x1, y1-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            writer.write(vis)

    if writer:
        writer.release()

    return {"video_name": video_path.name, "w": w, "h": h,
            "heatmaps": heatmaps, "tracks": tracks, "track_events": track_events}


# ─────────────────────────────────────────────────────────────
# RESUMEN DE TRACKS
# ─────────────────────────────────────────────────────────────
def summarize_tracks(tracks, track_events, video_name):
    class_counts = defaultdict(set)
    for tid, points in tracks.items():
        if points:
            class_counts[points[0][2]].add(tid)

    rows_count = [{"video": video_name, "clase": cls, "unicos": len(tids)}
                  for cls, tids in sorted(class_counts.items())]

    rows_tracks = []
    for tid, points in tracks.items():
        if not points:
            continue
        cls_name = points[0][2]
        if cls_name not in VEHICLE_CLASSES:
            continue  # peatones excluidos del CSV de trayectorias
        eventos     = track_events.get(tid, [])
        trayectoria = " -> ".join(eventos) if eventos else "sin_cruce_detectado"
        rows_tracks.append({
            "video":        video_name,
            "track_id":     tid,
            "clase":        cls_name,
            "n_frames_roi": len(points),
            "trayectoria":  trayectoria,
            "n_eventos":    len(eventos),
        })

    return rows_count, rows_tracks


# ─────────────────────────────────────────────────────────────
# HEATMAP
# ─────────────────────────────────────────────────────────────
def save_heatmap(heatmap, out_path, cls_name, roi, background=None):
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    smoothed = gaussian_filter(heatmap, sigma=14)
    if smoothed.max() > 0:
        smoothed /= smoothed.max()

    fig, ax = plt.subplots(figsize=(11, 6))
    if background is not None:
        ax.imshow(cv2.cvtColor(background, cv2.COLOR_BGR2RGB))
        ax.imshow(smoothed, cmap="jet", alpha=0.55, vmin=0, vmax=1)
    else:
        ax.imshow(smoothed, cmap="jet", vmin=0, vmax=1)

    pts = roi.reshape(-1, 2)
    ax.plot(np.append(pts[:, 0], pts[0, 0]),
            np.append(pts[:, 1], pts[0, 1]),
            color="lime", lw=2)

    ax.set_title(f"Heatmap combinado — {cls_name}", fontsize=13)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardado: {out_path.name}")


def get_bg_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        required=True)
    parser.add_argument("--video",        default=None)
    parser.add_argument("--video_dir",    default=None)
    parser.add_argument("--out_dir",      required=True)
    parser.add_argument("--conf",         type=float, default=0.3)
    parser.add_argument("--frame_stride", type=int,   default=1)
    parser.add_argument("--save_video",   action="store_true")
    args = parser.parse_args()

    device  = 0 if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    print("=" * 60)
    print(f"Modelo : {args.model}")
    print(f"Clases : {model.names}")
    if len(model.names) != 5:
        print("[ALERTA] El modelo no tiene 5 clases — verificar que sea el fine-tuned.")
    print(f"Device : {device}")
    print("=" * 60)

    if args.video:
        video_paths = [Path(args.video)]
    elif args.video_dir:
        video_paths = sorted(Path(args.video_dir).glob("*.mp4"))
        print(f"{len(video_paths)} segmentos encontrados\n")
    else:
        print("[ERROR] Especificar --video o --video_dir")
        return

    combined_heatmaps = {}
    all_count_rows    = []
    all_track_rows    = []
    bg_frame          = None

    for vpath in video_paths:
        print(f"\nProcesando: {vpath.name}")
        result = process_video(model, vpath, ROI_POINTS, out_dir,
                               conf=args.conf, save_video=args.save_video,
                               frame_stride=args.frame_stride, device=device)
        if result is None:
            continue

        if bg_frame is None:
            bg_frame = get_bg_frame(vpath)

        for cls_name, hm in result["heatmaps"].items():
            if cls_name not in combined_heatmaps:
                combined_heatmaps[cls_name] = hm.copy()
            else:
                combined_heatmaps[cls_name] += hm

        count_rows, track_rows = summarize_tracks(
            result["tracks"], result["track_events"], vpath.name)
        all_count_rows.extend(count_rows)
        all_track_rows.extend(track_rows)

        for r in count_rows:
            print(f"  {r['clase']:12s}: {r['unicos']} unicos")

    # Heatmaps combinados (solo uno por clase, de todos los segmentos)
    print("\nGuardando heatmaps combinados...")
    for cls_name, hm in combined_heatmaps.items():
        if hm.max() > 0:
            save_heatmap(hm, out_dir / f"heatmap_{cls_name}.png",
                         cls_name, ROI_POINTS, background=bg_frame)

    # counts.csv
    with open(out_dir / "counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "clase", "unicos"])
        w.writeheader(); w.writerows(all_count_rows)

    # tracks.csv con trayectorias
    with open(out_dir / "tracks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "video", "track_id", "clase", "n_frames_roi", "trayectoria", "n_eventos"])
        w.writeheader(); w.writerows(all_track_rows)

    print(f"\n✓ Resultados en: {out_dir}")
    print(f"  counts.csv  — objetos unicos por clase y video")
    print(f"  tracks.csv  — trayectoria de cada track (entra/sale por que borde)")
    print(f"  heatmap_*.png — uno por clase (combinado de todos los segmentos)")


if __name__ == "__main__":
    main()