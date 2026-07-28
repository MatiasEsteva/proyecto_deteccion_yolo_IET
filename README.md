Este repositorio **no incluye** los siguientes archivos por razones de tamaño:

- `data/raw/` — videos originales y etiquetas exportadas desde CVAT
- `data/dataset/` — dataset procesado (imágenes extraídas + split train/val/test)
- `data/videos_completos/` — sesiones completas de producción (3 × ~1 hora)
- `runs/train/finetune_roi/weights/last.pt` — pesos del último checkpoint

Los únicos pesos incluidos son `runs/train/finetune_roi/weights/best.pt`.

Para reproducir el pipeline completo desde cero es necesario contar con:
1. Los videos originales y sus exportaciones de CVAT (formato YOLO 1.1)
2. Ejecutar `prepare_dataset.py` para regenerar el dataset
3. Ejecutar `finetune.py` para reentrenar (o usar `best.pt` directamente para inferencia)
# Detección de Vehículos y Peatones 

## Estructura de carpetas

```
pedestrian_detection/
│
├── data/
│   ├── raw/                        (segmentos originales etiquetados)
│   │   ├── video1/
│   │   │   ├── video1.mp4          
│   │   │   └── obj_train_data/
│   │   │       └── ...
│   │   ├── video2/
│   │   │   ├── video2.mp4
│   │   │   └── obj_train_data/
│   │   │       └── ...
│   │   └── video3/
│   │       ├── video3.mp4
│   │       └── obj_train_data/
│   │           └── ...
│   │
│   └── dataset/                    (generado por el script)
│       ├── data.yaml
│       ├── images/train|val|test/
│       └── labels/train|val|test/
│
├── scripts/
│   ├── roi_utils.py
│   ├── prepare_dataset.py
│   ├── finetune.py
│   └── evaluate_metrics.py
│   └── track_and_count.py

```

## Clases

| ID | Clase      |
|----|------------|
| 0  | person     |
| 1  | car        |
| 2  | bicycle    |
| 3  | truck      |
| 4  | motorcycle |

---

## Flujo completo

# Entorno virtual activado

```bash
# 1. Instalar dependencias
pip install ultralytics opencv-python pandas matplotlib tqdm pyyaml seaborn

# 2. Preparar dataset (extrae frames del video, filtra por ROI, hace split)
cd scripts/
python prepare_dataset.py --raw_dir ../data/raw --out_dir ../data/dataset

# 3. Evaluar baseline
python evaluate_metrics.py --model yolov8l.pt --data ../data/dataset/data.yaml --name baseline

# 4. Fine-tuning
python finetune.py --data ../data/dataset/data.yaml --batch 32 --epochs 50

# 5. Evaluar fine-tuned y comparar
python evaluate_metrics.py \
    --model ../runs/train/finetune_roi/weights/best.pt \
    --data  ../data/dataset/data.yaml \
    --name  finetuned \
    --compare_with ../results/baseline/metrics_baseline.csv

# 6. Procesar todos los videos completos
python track_and_count.py \
    --model ../runs/train/finetune_roi/weights/best.pt \
    --video_dir ../data/videos_completos/IMAE_2026-05-04_11-59 \
    --out_dir ../results/tracking/IMAE_2026-05-04_11-59 \
    --conf 0.3 \
    --save_video

python track_and_count.py \
    --model ../runs/train/finetune_roi/weights/best.pt \
    --video_dir ../data/videos_completos/IMAE_2026-06-05_08-30 \
    --out_dir ../results/tracking/IMAE_2026-06-05_08-30 \
    --conf 0.3 \
    --save_video

python track_and_count.py \
    --model ../runs/train/finetune_roi/weights/best.pt \
    --video_dir ../data/videos_completos/IMAE_2026-06-05_17-30 \
    --out_dir ../results/tracking/IMAE_2026-06-05_17-30 \
    --conf 0.3 \
    --save_video


```
