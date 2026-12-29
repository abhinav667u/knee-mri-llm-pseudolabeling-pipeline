"""Phase 2A: Single-class YOLOv8n knee-joint localizer training script.

Extracts laterality-aligned middle slices for annotation, matches only valid
labeled image/annotation pairs (preventing unlabeled knee slices from becoming
false negative background examples), and splits at the StudyInstanceUID level
to prevent train/validation leakage.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

from src.phase2_dicom_preprocessing import normalize_laterality, read_dicom_pixel_array

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# LABEL VALIDATION, PAIRING & LEAK-FREE SPLITTING


def parse_yolo_label_file(label_path: str | Path) -> bool:
    """Validate that a YOLO label file contains at least one valid single-class box."""
    try:
        lines = [line.strip() for line in Path(label_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return False
    if not lines:
        return False

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            return False
        if parts[0] != "0":
            return False
        try:
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            return False
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            return False
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return False
    return True


def collect_labeled_pairs(image_dir: str | Path, labels_dir: str | Path) -> list[tuple[Path, Path]]:
    """Pair images with matching valid YOLO label files, excluding unlabeled slices."""
    img_root = Path(image_dir)
    lbl_root = Path(labels_dir)

    images = sorted(p for p in img_root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    pairs: list[tuple[Path, Path]] = []
    unlabeled_count = 0
    invalid_count = 0

    for img_path in images:
        lbl_path = lbl_root / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            unlabeled_count += 1
            continue
        if not parse_yolo_label_file(lbl_path):
            invalid_count += 1
            logger.warning("Skipping malformed YOLO label file: %s", lbl_path)
            continue
        pairs.append((img_path, lbl_path))

    logger.info(
        "Collected %d labeled pairs (excluded %d unlabeled images, %d malformed labels).",
        len(pairs),
        unlabeled_count,
        invalid_count,
    )
    return pairs


def split_labeled_pairs(
    pairs: list[tuple[Path, Path]],
    val_ratio: float = 0.2,
    seed: int = 42,
    series_to_study: dict[str, str] | None = None,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Split labeled (image, label) pairs into train/val with study-level grouping."""
    if not pairs:
        return [], []
    if val_ratio <= 0.0 or len(pairs) < 2:
        if val_ratio > 0.0:
            logger.warning("Fewer than 2 labeled pairs; placing all pairs into train split.")
        return list(pairs), []

    if series_to_study is None:
        logger.warning("No StudyInstanceUID mapping provided; falling back to series-level split.")

    groups: dict[str, list[tuple[Path, Path]]] = {}
    for pair in pairs:
        stem = pair[0].stem
        group_key = series_to_study.get(stem, stem) if series_to_study else stem
        groups.setdefault(group_key, []).append(pair)

    group_keys = sorted(groups.keys())
    if len(group_keys) < 2:
        logger.warning("Only 1 unique study group present; placing all pairs into train split.")
        return list(pairs), []

    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_val_groups = max(1, int(round(len(group_keys) * val_ratio)))
    n_val_groups = min(n_val_groups, len(group_keys) - 1)
    val_keys = set(group_keys[:n_val_groups])

    train_pairs: list[tuple[Path, Path]] = []
    val_pairs: list[tuple[Path, Path]] = []
    for key in sorted(groups.keys()):
        target = val_pairs if key in val_keys else train_pairs
        target.extend(groups[key])

    return train_pairs, val_pairs


# SLICE EXTRACTION & TRAINING


def extract_middle_slices(
    data_dir: str,
    out_dir: str,
    sample_size: int = 200,
    seed: int = 42,
) -> dict[str, str]:
    """Extract laterality-aligned middle MRI slices and return Series->Study mapping."""
    os.makedirs(out_dir, exist_ok=True)
    series_df = pd.read_csv(os.path.join(data_dir, "train_series.csv"))
    series_to_study = dict(
        zip(
            series_df["SeriesInstanceUID"].astype(str),
            series_df["StudyInstanceUID"].astype(str),
            strict=True,
        )
    )

    n_sample = min(sample_size, len(series_df))
    sample_series = series_df.sample(n_sample, random_state=seed)

    saved = 0
    failed = 0
    for _, row in sample_series.iterrows():
        study_id = str(row["StudyInstanceUID"])
        series_id = str(row["SeriesInstanceUID"])

        s_dir = None
        for sub in ("train_images", "train_series"):
            candidate = os.path.join(data_dir, sub, study_id, series_id)
            if os.path.exists(candidate):
                s_dir = candidate
                break
        if s_dir is None:
            failed += 1
            continue

        files = sorted(f for f in os.listdir(s_dir) if f.lower().endswith(".dcm"))
        if not files:
            failed += 1
            continue

        try:
            ds = pydicom.dcmread(os.path.join(s_dir, files[len(files) // 2]))
            img = normalize_laterality(read_dicom_pixel_array(ds), ds)
            img_min, img_max = float(img.min()), float(img.max())
            if img_max > img_min:
                u8 = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
            else:
                u8 = np.zeros_like(img, dtype=np.uint8)
            cv2.imwrite(os.path.join(out_dir, f"{series_id}.jpg"), u8)
            saved += 1
        except Exception as exc:
            failed += 1
            logger.debug("Failed to extract middle slice for %s/%s: %s", study_id, series_id, exc)

    logger.info("Saved %d middle slices to %s (%d skipped/failed).", saved, out_dir, failed)
    return series_to_study


def _copy_pairs(pairs: list[tuple[Path, Path]], img_dest: Path, lbl_dest: Path) -> None:
    img_dest.mkdir(parents=True, exist_ok=True)
    lbl_dest.mkdir(parents=True, exist_ok=True)
    for img_path, lbl_path in pairs:
        shutil.copy2(img_path, img_dest / img_path.name)
        shutil.copy2(lbl_path, lbl_dest / lbl_path.name)


def prepare_and_train(
    image_dir: str,
    labels_dir: str,
    work_dir: str,
    epochs: int = 40,
    val_ratio: float = 0.2,
    seed: int = 42,
    imgsz: int = 512,
    batch: int = 16,
    model_name: str = "yolov8n.pt",
    series_to_study: dict[str, str] | None = None,
) -> None:
    """Prepare a clean study-split YOLO dataset and fine-tune YOLOv8n."""
    pairs = collect_labeled_pairs(image_dir, labels_dir)
    if not pairs:
        raise ValueError(f"No valid labeled image/label pairs found in {image_dir} and {labels_dir}.")

    train_pairs, val_pairs = split_labeled_pairs(
        pairs,
        val_ratio=val_ratio,
        seed=seed,
        series_to_study=series_to_study,
    )
    logger.info("Dataset split: %d train pairs, %d val pairs (val_ratio=%.2f).", len(train_pairs), len(val_pairs), val_ratio)

    base_dir = Path(work_dir) / "knee_yolo_data"
    if base_dir.exists():
        shutil.rmtree(base_dir)

    _copy_pairs(train_pairs, base_dir / "images" / "train", base_dir / "labels" / "train")
    if val_pairs:
        _copy_pairs(val_pairs, base_dir / "images" / "val", base_dir / "labels" / "val")
        val_rel = "images/val"
    else:
        logger.warning("Training without a held-out validation split; metrics will reflect training data.")
        val_rel = "images/train"

    yaml_path = base_dir / "data.yaml"
    yaml_content = (
        f"path: {base_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: {val_rel}\n\n"
        f"nc: 1\n"
        f"names: ['joint']\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")

    from ultralytics import YOLO

    model = YOLO(model_name)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        project=os.path.join(work_dir, "yolo_knee"),
        name="knee_detector",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2A: YOLOv8n Knee-Joint Localizer")
    parser.add_argument("--data-dir", required=True, help="Path to RSNA competition dataset")
    parser.add_argument("--labels-dir", default="data/yolo_labels", help="Directory of YOLO .txt annotations")
    parser.add_argument("--work-dir", default="work_yolo", help="Working directory for slices, split, and runs")
    parser.add_argument("--sample-size", type=int, default=200, help="Number of series to sample for middle slices")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Study-level validation split fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and splitting")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=512, help="YOLO input image size")
    parser.add_argument("--batch", type=int, default=16, help="YOLO batch size")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO checkpoint")
    args = parser.parse_args(argv)

    if args.sample_size < 1:
        parser.error("--sample-size must be >= 1")
    if not (0.0 <= args.val_ratio < 1.0):
        parser.error("--val-ratio must be in [0.0, 1.0)")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    img_dir = os.path.join(args.work_dir, "raw_slices")
    series_to_study = extract_middle_slices(
        args.data_dir,
        img_dir,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    prepare_and_train(
        img_dir,
        args.labels_dir,
        args.work_dir,
        epochs=args.epochs,
        val_ratio=args.val_ratio,
        seed=args.seed,
        imgsz=args.imgsz,
        batch=args.batch,
        model_name=args.model,
        series_to_study=series_to_study,
    )


if __name__ == "__main__":
    main()
