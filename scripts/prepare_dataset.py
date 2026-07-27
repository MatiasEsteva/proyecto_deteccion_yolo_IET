"""
prepare_dataset.py

Extrae los frames anotados del video usando los números de frame
que están en los nombres de los .txt de CVAT, filtra por ROI
y genera la estructura train/val/test para YOLOv8.

USO:
    python prepare_dataset.py \
        --raw_dir ../data/raw \
        --out_dir ../data/dataset \
        --split   0.7,0.2,0.1 \
        --overlap 0.3
"""

import argparse
import random
import shutil
import yaml
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from roi_utils import ROI_POINTS, filter_labels_by_roi


CLASS_NAMES = ["person", "car", "bicycle", "truck", "motorcycle"]


def get_frame_number(txt_path: Path) -> int:
    """
    Extrae el número de frame del nombre del archivo.
    Soporta tanto '000006.txt' como 'frame_000006.txt'.
    """
    stem = txt_path.stem
    # Eliminar prefijo 'frame_' si existe
    if stem.startswith("frame_"):
        stem = stem[len("frame_"):]
    return int(stem)


def extract_frame_from_video(cap: cv2.VideoCapture, frame_number: int):
    """
    Extrae un frame específico del video.
    Devuelve el frame o None si no se pudo leer.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    return frame if ret else None


def find_video_file(video_dir: Path) -> Path | None:
    """Busca el archivo de video en la carpeta del video."""
    for ext in [".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI"]:
        matches = list(video_dir.glob(f"*{ext}"))
        if matches:
            return matches[0]
    return None


def process_video(
    video_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    roi: np.ndarray,
    min_overlap_ratio: float,
) -> list:
    """
    Procesa un directorio de video:
    - Lee cada .txt de obj_train_data/
    - Extrae el frame correspondiente del video
    - Filtra anotaciones por ROI
    - Guarda imagen + label filtrado

    Devuelve lista de stems guardados exitosamente.
    """
    labels_dir = video_dir / "obj_train_data"
    if not labels_dir.exists():
        print(f"  [ERROR] No existe {labels_dir}")
        return []

    video_path = find_video_file(video_dir)
    if video_path is None:
        print(f"  [ERROR] No se encontró video en {video_dir}")
        return []

    print(f"  Video: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [ERROR] No se pudo abrir el video")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Resolución: {vid_w}x{vid_h} | FPS: {fps:.1f} | Total frames: {total_frames}")

    txt_files = sorted(labels_dir.glob("*.txt"))
    print(f"  Archivos .txt anotados: {len(txt_files)}")

    saved = []
    skipped_no_roi = 0
    skipped_bad_frame = 0

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    for txt_path in tqdm(txt_files, desc=f"  {video_dir.name}"):
        frame_num = get_frame_number(txt_path)

        # Filtrar anotaciones por ROI antes de extraer el frame (más rápido)
        kept_lines = filter_labels_by_roi(txt_path, vid_w, vid_h, roi, min_overlap_ratio)
        if not kept_lines:
            skipped_no_roi += 1
            continue

        # Extraer frame del video
        frame = extract_frame_from_video(cap, frame_num)
        if frame is None:
            skipped_bad_frame += 1
            continue

        # Nombre único: videoN_XXXXXX
        stem = f"{video_dir.name}_{frame_num:06d}"

        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(out_lbl_dir / f"{stem}.txt", "w") as f:
            f.write("\n".join(kept_lines))

        saved.append(stem)

    cap.release()
    print(f"  ✓ Guardados: {len(saved)} | Sin ROI: {skipped_no_roi} | Frame inválido: {skipped_bad_frame}")
    return saved


def generate_yaml(out_dir: Path, class_names: list):
    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    len(class_names),
        "names": class_names,
    }
    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    print(f"\ndata.yaml generado: {yaml_path}")
    return yaml_path


def split_and_copy(all_stems: list, out_dir: Path, split_ratios: tuple, seed: int):
    """Divide en train/val/test y mueve los archivos."""
    random.seed(seed)
    random.shuffle(all_stems)

    n = len(all_stems)
    n_train = int(n * split_ratios[0])
    n_val   = int(n * split_ratios[1])

    splits = {
        "train": all_stems[:n_train],
        "val":   all_stems[n_train:n_train + n_val],
        "test":  all_stems[n_train + n_val:],
    }

    # Los archivos ya fueron guardados en out_dir/images/_tmp y out_dir/labels/_tmp
    tmp_img = out_dir / "images" / "_tmp"
    tmp_lbl = out_dir / "labels" / "_tmp"

    for split_name, stems in splits.items():
        img_split = out_dir / "images" / split_name
        lbl_split = out_dir / "labels" / split_name
        img_split.mkdir(parents=True, exist_ok=True)
        lbl_split.mkdir(parents=True, exist_ok=True)

        for stem in stems:
            src_img = tmp_img / f"{stem}.jpg"
            src_lbl = tmp_lbl / f"{stem}.txt"
            if src_img.exists():
                shutil.move(str(src_img), str(img_split / f"{stem}.jpg"))
            if src_lbl.exists():
                shutil.move(str(src_lbl), str(lbl_split / f"{stem}.txt"))

        print(f"  {split_name:6s}: {len(stems)} imágenes")

    # Limpiar tmp
    if tmp_img.exists():
        shutil.rmtree(tmp_img)
    if tmp_lbl.exists():
        shutil.rmtree(tmp_lbl)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir",  default="../data/raw",     help="Directorio con los exports de CVAT")
    parser.add_argument("--out_dir",  default="../data/dataset", help="Directorio de salida del dataset")
    parser.add_argument("--split",    default="0.7,0.2,0.1",    help="Ratios train,val,test")
    parser.add_argument("--overlap",  default=0.3, type=float,  help="Solapamiento mínimo bbox/ROI")
    parser.add_argument("--seed",     default=42,  type=int)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    split_ratios = tuple(float(x) for x in args.split.split(","))

    print("=" * 60)
    print("PREPARACIÓN DEL DATASET")
    print(f"  Fuente  : {raw_dir}")
    print(f"  Salida  : {out_dir}")
    print(f"  Clases  : {CLASS_NAMES}")
    print(f"  Split   : train={split_ratios[0]}, val={split_ratios[1]}, test={split_ratios[2]}")
    print(f"  Overlap ROI: {args.overlap}")
    print("=" * 60)

    # Directorios temporales para acumular todo antes de hacer el split
    tmp_img = out_dir / "images" / "_tmp"
    tmp_lbl = out_dir / "labels" / "_tmp"

    all_stems = []

    video_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    if not video_dirs:
        print(f"[ERROR] No se encontraron subdirectorios en {raw_dir}")
        return

    for video_dir in video_dirs:
        print(f"\nProcesando: {video_dir.name}")
        stems = process_video(video_dir, tmp_img, tmp_lbl, ROI_POINTS, args.overlap)
        all_stems.extend(stems)

    print(f"\nTotal de frames procesados: {len(all_stems)}")

    if not all_stems:
        print("[ERROR] No se procesó ningún frame. Verificar estructura de carpetas.")
        return

    print("\nDividiendo en splits...")
    split_and_copy(all_stems, out_dir, split_ratios, args.seed)

    generate_yaml(out_dir, CLASS_NAMES)
    print("\n✓ Dataset listo en:", out_dir)


if __name__ == "__main__":
    main()
