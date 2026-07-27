"""
evaluate_metrics.py
Evalúa un modelo YOLOv8 sobre el set de test y genera métricas detalladas
(mAP@0.5, mAP@0.5:0.95, precisión, recall por clase) filtrando por ROI.

USO:
    # Modelo base
    python evaluate_metrics.py --model yolov8l.pt --data ../data/dataset/data.yaml --name baseline

    # Modelo fine-tuned + comparativa
    python evaluate_metrics.py \
        --model ../runs/train/finetune_roi/weights/best.pt \
        --data  ../data/dataset/data.yaml \
        --name  finetuned \
        --compare_with ../results/baseline/metrics_baseline.csv
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import cv2
import torch

DEVICE = 0 if torch.cuda.is_available() else "cpu"

from roi_utils import ROI_POINTS, draw_roi_on_frame, draw_detections, CLASS_NAMES


def run_validation(model_path: str, data_yaml: str, split: str = "test") -> object:
    model = YOLO(model_path)
    results = model.val(
        data=data_yaml,
        split=split,
        iou=0.5,
        conf=0.25,
        device=DEVICE,
        verbose=True,
        plots=True,
    )
    return results


def extract_per_class_metrics(results, class_names: dict) -> pd.DataFrame:
    """Extrae métricas por clase. Maneja el caso en que una clase no tenga muestras."""
    maps   = results.box.maps
    map50s = results.box.ap50
    p      = results.box.p
    r      = results.box.r

    rows = []
    for i, name in class_names.items():
        rows.append({
            "Clase":          name,
            "Precisión":      round(float(p[i])     if i < len(p)     else 0.0, 4),
            "Recall":         round(float(r[i])     if i < len(r)     else 0.0, 4),
            "mAP@0.5":        round(float(map50s[i]) if i < len(map50s) else 0.0, 4),
            "mAP@0.5:0.95":   round(float(maps[i])  if i < len(maps)  else 0.0, 4),
        })

    df = pd.DataFrame(rows)
    df = pd.concat([df, pd.DataFrame([{
        "Clase":         "TOTAL",
        "Precisión":     round(float(results.box.mp),    4),
        "Recall":        round(float(results.box.mr),    4),
        "mAP@0.5":       round(float(results.box.map50), 4),
        "mAP@0.5:0.95":  round(float(results.box.map),  4),
    }])], ignore_index=True)
    return df


def compare_models(baseline_df: pd.DataFrame, finetuned_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Genera tabla comparativa y gráficos."""
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = baseline_df.merge(finetuned_df, on="Clase", suffixes=("_base", "_ft"))
    for metric in ["Precisión", "Recall", "mAP@0.5", "mAP@0.5:0.95"]:
        merged[f"Δ {metric}"] = (merged[f"{metric}_ft"] - merged[f"{metric}_base"]).round(4)

    merged.to_csv(out_dir / "comparacion_modelos.csv", index=False)

    # Gráfico comparativo
    clases = merged["Clase"].tolist()
    x = np.arange(len(clases))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["mAP@0.5", "mAP@0.5:0.95"]):
        base_vals = merged[f"{metric}_base"].values
        ft_vals   = merged[f"{metric}_ft"].values
        ax.bar(x - width/2, base_vals, width, label="Baseline (yolov8l)", color="#4C72B0")
        ax.bar(x + width/2, ft_vals,   width, label="Fine-tuned",         color="#DD8452")
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(clases, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "comparacion_map.png", dpi=150)
    plt.close()
    print(f"Gráfico guardado: {out_dir / 'comparacion_map.png'}")
    return merged


def visualize_predictions_on_roi(
    model_path: str,
    video_path: str,
    out_video_path: str,
    n_frames: int = 300,
    conf: float = 0.25,
):
    """Genera un video de muestra con predicciones y ROI superpuesto."""
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        out_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (w, h)
    )

    step = max(1, total // n_frames)
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            res = model.predict(frame, conf=conf, device=DEVICE, verbose=False)[0]
            dets = []
            for box in res.boxes:
                cls_id = int(box.cls[0])
                cx, cy, bw, bh = box.xywhn[0].tolist()
                c = float(box.conf[0])
                dets.append((cls_id, cx, cy, bw, bh, c))

            frame = draw_detections(frame, dets)
            frame = draw_roi_on_frame(frame)
            out.write(frame)

        frame_idx += 1

    cap.release()
    out.release()
    print(f"Video de muestra guardado: {out_video_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        required=True)
    parser.add_argument("--data",         required=True)
    parser.add_argument("--name",         default="eval")
    parser.add_argument("--split",        default="test")
    parser.add_argument("--compare_with", default=None, help="CSV de métricas baseline para comparar")
    args = parser.parse_args()

    out_dir = Path(f"../results/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}\nEVALUANDO: {args.model}\n{'='*60}")

    results = run_validation(args.model, args.data, args.split)
    df = extract_per_class_metrics(results, CLASS_NAMES)
    print("\nMétricas por clase:")
    print(df.to_string(index=False))

    csv_path = out_dir / f"metrics_{args.name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nCSV guardado: {csv_path}")

    if args.compare_with:
        baseline_df = pd.read_csv(args.compare_with)
        compare_models(baseline_df, df, out_dir)


if __name__ == "__main__":
    main()
