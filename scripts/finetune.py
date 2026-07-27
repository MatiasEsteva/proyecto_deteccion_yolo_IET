"""
finetune.py
Fine-tuning de YOLOv8l sobre el dataset filtrado por ROI.

USO:
    python finetune.py --data ../data/dataset/data.yaml --epochs 50 --batch 16
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",    required=True, help="Ruta al data.yaml")
    parser.add_argument("--model",   default="yolov8l.pt", help="Modelo base (weights)")
    parser.add_argument("--epochs",  default=50,  type=int)
    parser.add_argument("--batch",   default=16,  type=int, help="Batch size (ajustar según VRAM)")
    parser.add_argument("--imgsz",   default=640, type=int)
    parser.add_argument("--lr0",     default=0.001, type=float, help="Learning rate inicial")
    parser.add_argument("--freeze",  default=10,  type=int, help="Capas iniciales a congelar")
    parser.add_argument("--name",    default="finetune_roi", help="Nombre del experimento")
    parser.add_argument("--patience",default=15,  type=int, help="Early stopping patience")
    args = parser.parse_args()

    print("=" * 60)
    print("FINE-TUNING YOLOv8l")
    print(f"  Data   : {args.data}")
    print(f"  Modelo : {args.model}")
    print(f"  Epochs : {args.epochs}")
    print(f"  Batch  : {args.batch}")
    print(f"  ImgSz  : {args.imgsz}")
    print(f"  Freeze : primeras {args.freeze} capas")
    print("=" * 60)

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=DEVICE,                     # GPU
        lr0=args.lr0,
        lrf=0.01,                     # lr final = lr0 * lrf
        freeze=args.freeze,           # Transfer learning: congelar backbone
        patience=args.patience,
        name=args.name,
        project=str(Path(__file__).resolve().parent.parent / "runs" / "train"),
        exist_ok=True,

        # Augmentación
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,

        # Checkpoints
        save=True,
        save_period=10,
        val=True,
        plots=True,
        verbose=True,
    )

    best_weights = Path(f"../runs/train/{args.name}/weights/best.pt")
    print(f"\n✓ Fine-tuning completado.")
    print(f"  Mejores pesos: {best_weights}")
    print(f"\nPara evaluar el modelo fine-tuned:")
    print(f"  python evaluate_metrics.py --model {best_weights} --data {args.data} --name finetuned")

    return results


if __name__ == "__main__":
    main()
