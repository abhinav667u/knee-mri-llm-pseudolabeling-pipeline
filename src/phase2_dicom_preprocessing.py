"""Phase 2B: Parallelized 2.5D DICOM preprocessing pipeline.

Selects the optimal series per anatomical plane (Sagittal, Coronal, Axial),
sorts slices in 3D physical space using ImagePositionPatient projected onto
the ImageOrientationPatient slice normal, normalizes left/right laterality,
localizes the knee joint (optional YOLOv8n with morphological contour fallback),
crops to a consistent 150 mm physical FOV, and streams float16 (15, 3, 256, 256)
.npy tensors into compressed ZIP archives.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm

logger = logging.getLogger(__name__)

IMG_SIZE = 256
NUM_SLICES = 15
BATCH_SIZE = 1000
TARGET_CROP_MM = 150.0
CONTEXT_SCALE = 1.15
DEFAULT_CHUNK_SIZE = 4500
DEFAULT_YOLO_CONF = 0.25

_WORKER_YOLO_MODEL: Any = None
_WORKER_YOLO_CONF: float = DEFAULT_YOLO_CONF


# LATERALITY, INTENSITY & ANATOMICAL LOCALIZATION


def read_dicom_pixel_array(dcm: Any) -> np.ndarray:
    """Convert a DICOM dataset's pixels to float32 with rescale and polarity handling."""
    img = dcm.pixel_array.astype(np.float32)

    slope = getattr(dcm, "RescaleSlope", None)
    intercept = getattr(dcm, "RescaleIntercept", None)
    if slope is not None or intercept is not None:
        s = float(slope) if slope is not None else 1.0
        b = float(intercept) if intercept is not None else 0.0
        if np.isfinite(s) and np.isfinite(b) and s != 0.0:
            img = img * s + b

    if str(getattr(dcm, "PhotometricInterpretation", "")).strip().upper() == "MONOCHROME1":
        img = img.max() + img.min() - img
    return img


def normalize_laterality(image: np.ndarray, dcm: Any) -> np.ndarray:
    """Horizontally mirror left-knee scans so all studies share right-knee orientation."""
    laterality = getattr(dcm, "ImageLaterality", None) or getattr(dcm, "Laterality", None)
    return np.fliplr(image) if str(laterality).strip().upper() == "L" else image


def estimate_knee_center(image: np.ndarray) -> tuple[float, float] | None:
    """Estimate knee joint centroid via morphological foreground segmentation."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    norm = cv2.GaussianBlur(
        cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
        (5, 5),
        0,
    )
    thresh = max(10, int(np.percentile(norm, 5)))
    _, mask = cv2.threshold(norm, thresh, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return w / 2.0, h / 2.0

    valid = [c for c in contours if cv2.contourArea(c) >= 0.02 * h * w] or contours
    contour = max(valid, key=cv2.contourArea)
    m = cv2.moments(contour)
    if m["m00"] > 0:
        return float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])
    x, y, wb, hb = cv2.boundingRect(contour)
    return float(x + wb / 2.0), float(y + hb / 2.0)


def detect_knee_center_yolo(
    model: Any,
    image: np.ndarray,
    conf: float = DEFAULT_YOLO_CONF,
) -> tuple[float, float] | None:
    """Detect knee joint center with a trained YOLO model; return None if no box passes conf."""
    if model is None or image is None or image.size == 0:
        return None

    img_min = float(image.min())
    img_max = float(image.max())
    if img_max > img_min:
        u8 = ((image - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
    else:
        return None

    rgb = np.stack([u8, u8, u8], axis=-1)
    results = model.predict(source=rgb, conf=conf, verbose=False)
    if not results:
        return None

    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None

    best_idx = int(boxes.conf.argmax())
    x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[best_idx].tolist())
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def crop_localized_knee(
    image: np.ndarray,
    dcm: Any,
    center: tuple[float, float] | None,
    target_mm: float = TARGET_CROP_MM,
    context_scale: float = CONTEXT_SCALE,
) -> np.ndarray:
    """Crop around center to a target physical FOV (mm), staying strictly in image bounds.

    Handles anisotropic PixelSpacing independently along height and width so
    downstream resizing preserves true physical anatomy proportions.
    """
    if image is None or image.size == 0:
        return image
    h, w = image.shape[:2]
    cx, cy = (w / 2.0, h / 2.0) if center is None else center

    crop_h: int | None = None
    crop_w: int | None = None
    if hasattr(dcm, "PixelSpacing"):
        try:
            sy, sx = float(dcm.PixelSpacing[0]), float(dcm.PixelSpacing[1])
            if np.isfinite(sy) and np.isfinite(sx) and sy > 0 and sx > 0:
                crop_h = int(round((target_mm / sy) * context_scale))
                crop_w = int(round((target_mm / sx) * context_scale))
        except (TypeError, ValueError, IndexError):
            pass

    if crop_h is None or crop_w is None:
        crop_h, crop_w = int(round(h * 0.75)), int(round(w * 0.75))

    crop_h = min(max(min(64, h), crop_h), h)
    crop_w = min(max(min(64, w), crop_w), w)

    half_h, half_w = crop_h // 2, crop_w // 2
    x1, y1 = int(round(cx - half_w)), int(round(cy - half_h))
    x2, y2 = x1 + crop_w, y1 + crop_h

    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > w:
        x1 -= x2 - w
        x2 = w
    if y2 > h:
        y1 -= y2 - h
        y2 = h

    cropped = image[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    return cropped if cropped.size > 0 else image


# 3D DICOM SORTING & BEST-SERIES SELECTION


def get_sorted_dicom_paths(series_folder: str) -> list[str]:
    """Return readable DICOM paths sorted spatially along the slice normal vector.

    Fallback order:
    1. Dot product of ImagePositionPatient with cross(ImageOrientationPatient).
    2. SliceLocation.
    3. InstanceNumber.
    4. Lexicographic filename order (excluding unreadable files).
    """
    files = sorted(
        os.path.join(series_folder, f)
        for f in os.listdir(series_folder)
        if f.lower().endswith(".dcm")
    )
    headers: list[tuple[str, Any]] = []
    for fp in files:
        try:
            headers.append((fp, pydicom.dcmread(fp, stop_before_pixels=True)))
        except Exception:
            continue
    if not headers:
        return []

    if all(
        hasattr(h, "ImagePositionPatient")
        and hasattr(h, "ImageOrientationPatient")
        and len(h.ImagePositionPatient) == 3
        and len(h.ImageOrientationPatient) == 6
        for _, h in headers
    ):
        try:
            ori = headers[0][1].ImageOrientationPatient
            normal = np.cross(
                np.array(ori[:3], dtype=np.float32),
                np.array(ori[3:], dtype=np.float32),
            )
            if float(np.linalg.norm(normal)) > 1e-6:
                headers.sort(
                    key=lambda item: float(
                        np.dot(normal, np.array(item[1].ImagePositionPatient, dtype=np.float32))
                    )
                )
                return [fp for fp, _ in headers]
        except (TypeError, ValueError):
            pass

    for attr, cast in [("SliceLocation", float), ("InstanceNumber", int)]:
        if all(hasattr(h, attr) and getattr(h, attr) is not None for _, h in headers):
            try:
                headers.sort(key=lambda item: cast(getattr(item[1], attr)))
                return [fp for fp, _ in headers]
            except (TypeError, ValueError):
                pass

    return [fp for fp, _ in headers]


def get_best_series_per_study(series_df: pd.DataFrame) -> pd.DataFrame:
    """Select one optimal series per (StudyInstanceUID, Anatomical_Plane).

    Uses substring matching on SeriesDescription so protocol variants such as
    FSE, PDFS, and T2FS are captured. For Sagittal/Coronal, fluid-sensitive
    sequences are preferred over T1; for Axial, T2 is prioritized over T1.
    """
    if "Anatomical_Plane" not in series_df.columns:
        return series_df.copy()
    if "StudyInstanceUID" not in series_df.columns:
        raise ValueError("series_df must contain a 'StudyInstanceUID' column.")

    selected = []
    has_desc = "SeriesDescription" in series_df.columns
    has_series_uid = "SeriesInstanceUID" in series_df.columns
    fluid_kw = ("fs", "pd", "stir", "pdfs")

    for _, group in tqdm(series_df.groupby("StudyInstanceUID", sort=True), desc="Selecting Best Series"):
        for plane in ("sagittal", "coronal", "axial"):
            plane_df = group[
                group["Anatomical_Plane"].astype(str).str.lower().str.contains(plane[:3], na=False)
            ].copy()
            if plane_df.empty:
                continue

            if has_desc:
                def _score(desc: Any, _plane: str = plane) -> int:
                    d = str(desc).lower()
                    if _plane in ("sagittal", "coronal"):
                        return (10 if any(k in d for k in fluid_kw) else 0) - (5 if "t1" in d else 0)
                    return (10 if "t2" in d else 0) + (5 if "t1" in d else 0)

                plane_df["score"] = plane_df["SeriesDescription"].apply(_score)
            else:
                plane_df["score"] = 0

            sort_cols = ["score", "SeriesInstanceUID"] if has_series_uid else ["score"]
            ascending = [False, True] if has_series_uid else [False]
            best_row = plane_df.sort_values(sort_cols, ascending=ascending, kind="mergesort").iloc[0]
            selected.append(best_row.drop(labels=["score"]))

    return pd.DataFrame(selected).reset_index(drop=True) if selected else pd.DataFrame(columns=series_df.columns)


# SERIES WORKER & PARALLEL RUNNER


def _init_worker(yolo_weights: str | None, yolo_conf: float) -> None:
    """Lazily initialize an optional CPU YOLO model once per worker process."""
    global _WORKER_YOLO_MODEL, _WORKER_YOLO_CONF
    _WORKER_YOLO_CONF = yolo_conf
    if yolo_weights:
        from ultralytics import YOLO

        _WORKER_YOLO_MODEL = YOLO(yolo_weights)
    else:
        _WORKER_YOLO_MODEL = None


def _sample_slice_indices(n_slices: int, num_slices: int = NUM_SLICES) -> list[int]:
    """Sample num_slices evenly across the central 10%-90% depth, padding if series is short."""
    if n_slices <= 0:
        return []
    if n_slices == 1:
        return [0] * num_slices

    lo = int(0.1 * (n_slices - 1))
    hi = int(0.9 * (n_slices - 1))
    if hi <= lo:
        lo, hi = 0, n_slices - 1

    indices = np.unique(np.linspace(lo, hi, num_slices).round().astype(int)).tolist()
    while len(indices) < num_slices:
        indices.append(indices[-1])
    return indices[:num_slices]


def process_single_series(
    args: tuple[str, str, str, str, int],
    yolo_model: Any = None,
    yolo_conf: float | None = None,
) -> tuple[bool, str]:
    """Convert one 3D DICOM series into a normalized (15, 3, H, W) float16 .npy tensor."""
    study_id, series_id, comp_path, out_dir, img_size = args
    save_path = os.path.join(out_dir, f"{study_id}_{series_id}.npy")
    if os.path.exists(save_path):
        return True, f"{study_id}/{series_id} (cached)"

    series_folder = None
    for sub in ("train_images", "train_series"):
        candidate = os.path.join(comp_path, sub, str(study_id), str(series_id))
        if os.path.exists(candidate):
            series_folder = candidate
            break
    if series_folder is None:
        return False, f"{study_id}/{series_id} (Folder not found)"

    active_yolo = yolo_model if yolo_model is not None else _WORKER_YOLO_MODEL
    active_conf = yolo_conf if yolo_conf is not None else _WORKER_YOLO_CONF

    try:
        paths = get_sorted_dicom_paths(series_folder)
        if not paths:
            return False, f"{study_id}/{series_id} (No readable DICOMs)"

        n = len(paths)
        indices = _sample_slice_indices(n, NUM_SLICES)
        cache: dict[int, tuple[Any, np.ndarray]] = {}

        def _load_slice(idx: int) -> tuple[Any, np.ndarray]:
            if idx not in cache:
                dcm = pydicom.dcmread(paths[idx])
                img = normalize_laterality(read_dicom_pixel_array(dcm), dcm)
                cache[idx] = (dcm, img)
            return cache[idx]

        # Estimate a stable per-series knee center across up to 7 evenly spaced slices.
        loc_idx = np.unique(np.linspace(0, n - 1, min(7, n)).astype(int)).tolist()
        cx_list: list[float] = []
        cy_list: list[float] = []
        for idx in loc_idx:
            try:
                _, img = _load_slice(idx)
                center = detect_knee_center_yolo(active_yolo, img, conf=active_conf) if active_yolo is not None else None
                if center is None:
                    center = estimate_knee_center(img)
                if center is not None:
                    cx_list.append(center[0])
                    cy_list.append(center[1])
            except Exception:
                continue
        series_center = (float(np.median(cx_list)), float(np.median(cy_list))) if cx_list else None

        frames = []
        for idx in indices:
            window = []
            for off in (-1, 0, 1):
                clamped = max(0, min(n - 1, idx + off))
                dcm, img = _load_slice(clamped)
                cropped = crop_localized_knee(img, dcm, series_center)
                window.append(cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_LINEAR))
            frames.append(np.stack(window, axis=0))

        arr = np.stack(frames, axis=0).astype(np.float32)
        p1, p99 = np.percentile(arr, (1, 99))
        arr = np.clip(arr, p1, p99)
        arr = (arr - p1) / (p99 - p1) if p99 > p1 else np.zeros_like(arr)
        np.save(save_path, arr.astype(np.float16))
        return True, f"{study_id}/{series_id}"
    except Exception as exc:
        return False, f"{study_id}/{series_id} ({exc})"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2B: Parallel 2.5D DICOM Preprocessing")
    parser.add_argument("--data-dir", required=True, help="Path to RSNA competition dataset")
    parser.add_argument("--labels-glob", required=True, help="Glob pattern for Phase 1 pseudo-label CSVs")
    parser.add_argument("--part", type=int, choices=[1, 2, 3], default=1, help="Partition index (1-3)")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Series count per partition for parts 1 and 2 (part 3 processes the remainder)",
    )
    parser.add_argument("--output-dir", default="processed_output", help="Directory for ZIP and summary JSON")
    parser.add_argument(
        "--yolo-weights",
        default=None,
        help="Optional path to trained YOLOv8n weights (e.g. weights/yolo_knee_best.pt); falls back to contour centroid",
    )
    parser.add_argument("--yolo-conf", type=float, default=DEFAULT_YOLO_CONF, help="YOLO confidence threshold")
    parser.add_argument("--workers", type=int, default=None, help="Override ProcessPoolExecutor worker count")
    args = parser.parse_args(argv)

    if args.chunk_size < 1:
        parser.error("--chunk-size must be >= 1")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be >= 1")
    if not (0.0 < args.yolo_conf <= 1.0):
        parser.error("--yolo-conf must be in (0, 1]")
    if args.yolo_weights is not None and not os.path.isfile(args.yolo_weights):
        parser.error(f"--yolo-weights file not found: {args.yolo_weights}")
    return args


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    label_files = sorted(glob.glob(args.labels_glob))
    if not label_files:
        raise FileNotFoundError(f"No label CSV files matched pattern: {args.labels_glob}")

    labels = pd.concat([pd.read_csv(p) for p in label_files], ignore_index=True)
    labels = labels.drop_duplicates(subset=["StudyInstanceUID"]).reset_index(drop=True)
    series_df = pd.read_csv(os.path.join(args.data_dir, "train_series.csv"))
    valid_studies = set(labels["StudyInstanceUID"].dropna().unique())
    series_df = get_best_series_per_study(series_df[series_df["StudyInstanceUID"].isin(valid_studies)])

    start_idx = (args.part - 1) * args.chunk_size
    end_idx = None if args.part == 3 else args.part * args.chunk_size
    part_df = series_df.iloc[start_idx:end_idx]

    tmp_dir = os.path.join(args.output_dir, "tmp_npy")
    zip_path = os.path.join(args.output_dir, f"rsna-15slice-part{args.part}.zip")
    os.makedirs(tmp_dir, exist_ok=True)

    tasks = [
        (str(r["StudyInstanceUID"]), str(r["SeriesInstanceUID"]), args.data_dir, tmp_dir, IMG_SIZE)
        for _, r in part_df.iterrows()
    ]
    workers = args.workers if args.workers is not None else max(1, (os.cpu_count() or 4) - 1)
    logger.info(
        "Processing part %d (%d series, workers=%d, localizer=%s).",
        args.part,
        len(tasks),
        workers,
        args.yolo_weights or "contour_centroid",
    )

    succeeded = 0
    failures: list[str] = []

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for start in range(0, len(tasks), BATCH_SIZE):
            batch_tasks = tasks[start : start + BATCH_SIZE]
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(args.yolo_weights, args.yolo_conf),
            ) as ex:
                futs = [ex.submit(process_single_series, t) for t in batch_tasks]
                for f in tqdm(as_completed(futs), total=len(futs), desc=f"Part {args.part} Batch"):
                    ok, msg = f.result()
                    if ok:
                        succeeded += 1
                    else:
                        failures.append(msg)
                        logger.warning("Series failed: %s", msg)

            for fn in sorted(os.listdir(tmp_dir)):
                if fn.endswith(".npy"):
                    fp = os.path.join(tmp_dir, fn)
                    zipf.write(fp, arcname=fn)
                    os.remove(fp)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "part": args.part,
        "total": len(tasks),
        "succeeded": succeeded,
        "failed": len(failures),
        "yolo_weights": args.yolo_weights,
        "zip_path": zip_path,
        "failures": failures,
    }
    summary_path = os.path.join(args.output_dir, f"part{args.part}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info(
        "Finished Part %d -> %s (%d/%d succeeded, %d failed). Summary: %s",
        args.part,
        zip_path,
        succeeded,
        len(tasks),
        len(failures),
        summary_path,
    )


if __name__ == "__main__":
    main()
