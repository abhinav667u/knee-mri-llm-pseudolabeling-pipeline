import argparse
import glob
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm

IMG_SIZE = 256
NUM_SLICES = 15
BATCH_SIZE = 1000
TARGET_CROP_MM = 150.0
CONTEXT_SCALE = 1.15


# ============================================================
# LATERALITY & ANATOMICAL LOCALIZATION
# ============================================================

def normalize_laterality(image: np.ndarray, dcm) -> np.ndarray:
    laterality = getattr(dcm, "ImageLaterality", getattr(dcm, "Laterality", None))
    return np.fliplr(image) if str(laterality).upper() == "L" else image


def estimate_knee_center(image: np.ndarray):
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    norm = cv2.GaussianBlur(cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), (5, 5), 0)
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
        return m["m10"] / m["m00"], m["m01"] / m["m00"]
    x, y, wb, hb = cv2.boundingRect(contour)
    return x + wb / 2.0, y + hb / 2.0


def crop_localized_knee(image: np.ndarray, dcm, center, target_mm=TARGET_CROP_MM, context_scale=CONTEXT_SCALE):
    if image is None or image.size == 0:
        return image
    h, w = image.shape[:2]
    cx, cy = (w / 2.0, h / 2.0) if center is None else center

    crop_h = crop_w = None
    if hasattr(dcm, "PixelSpacing"):
        try:
            sy, sx = float(dcm.PixelSpacing[0]), float(dcm.PixelSpacing[1])
            if sy > 0 and sx > 0:
                crop_h, crop_w = int((target_mm / sy) * context_scale), int((target_mm / sx) * context_scale)
        except Exception:
            pass

    if crop_h is None or crop_w is None:
        crop_h, crop_w = int(h * 0.75), int(w * 0.75)

    crop_size = min(max(64, min(max(crop_h, crop_w), h, w)), h, w)
    half = crop_size // 2
    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = x1 + crop_size, y1 + crop_size

    if x1 < 0: x2 -= x1; x1 = 0
    if y1 < 0: y2 -= y1; y1 = 0
    if x2 > w: x1 -= (x2 - w); x2 = w
    if y2 > h: y1 -= (y2 - h); y2 = h

    cropped = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    return cropped if cropped.size > 0 else image


# ============================================================
# 3D DICOM SORTING & BEST-SERIES SELECTION
# ============================================================

def get_sorted_dicom_paths(series_folder: str) -> list:
    files = [os.path.join(series_folder, f) for f in os.listdir(series_folder) if f.lower().endswith(".dcm")]
    headers = []
    for fp in files:
        try:
            headers.append((fp, pydicom.dcmread(fp, stop_before_pixels=True)))
        except Exception:
            continue
    if not headers:
        return []

    if hasattr(headers[0][1], "ImagePositionPatient") and hasattr(headers[0][1], "ImageOrientationPatient"):
        try:
            ori = headers[0][1].ImageOrientationPatient
            normal = np.cross(np.array(ori[:3], dtype=np.float32), np.array(ori[3:], dtype=np.float32))
            headers.sort(key=lambda item: float(np.dot(normal, np.array(item[1].ImagePositionPatient, dtype=np.float32))))
            return [fp for fp, _ in headers]
        except Exception:
            pass

    for attr, cast in [("SliceLocation", float), ("InstanceNumber", int)]:
        if hasattr(headers[0][1], attr):
            try:
                headers.sort(key=lambda item: cast(getattr(item[1], attr, 0)))
                return [fp for fp, _ in headers]
            except Exception:
                pass
    return sorted(files)


def get_best_series_per_study(series_df: pd.DataFrame) -> pd.DataFrame:
    if "Anatomical_Plane" not in series_df.columns:
        return series_df.copy()

    selected = []
    has_desc = "SeriesDescription" in series_df.columns
    fluid_kw = ["fs", "pd", "stir", "pdfs"]

    for _, group in tqdm(series_df.groupby("StudyInstanceUID"), desc="Selecting Best Series"):
        for plane in ["sagittal", "coronal", "axial"]:
            plane_df = group[group["Anatomical_Plane"].astype(str).str.lower().str.contains(plane[:3], na=False)].copy()
            if plane_df.empty:
                continue
            if has_desc:
                def score(d):
                    d = str(d).lower()
                    if plane in ("sagittal", "coronal"):
                        return (10 if any(k in d for k in fluid_kw) else 0) - (5 if "t1" in d else 0)
                    return (10 if "t2" in d else 0) + (5 if "t1" in d else 0)
                plane_df["score"] = plane_df["SeriesDescription"].apply(score)
            else:
                plane_df["score"] = 0
            selected.append(plane_df.loc[plane_df["score"].idxmax()])

    return pd.DataFrame(selected).reset_index(drop=True) if selected else pd.DataFrame(columns=series_df.columns)


# ============================================================
# SERIES WORKER & PARALLEL RUNNER
# ============================================================

def process_single_series(args):
    study_id, series_id, comp_path, out_dir, img_size = args
    save_path = os.path.join(out_dir, f"{study_id}_{series_id}.npy")
    if os.path.exists(save_path):
        return True, f"{study_id}/{series_id}"

    for sub in ("train_images", "train_series"):
        candidate = os.path.join(comp_path, sub, str(study_id), str(series_id))
        if os.path.exists(candidate):
            series_folder = candidate
            break
    else:
        return False, f"{study_id}/{series_id} (Folder not found)"

    try:
        paths = get_sorted_dicom_paths(series_folder)
        if not paths:
            return False, f"{study_id}/{series_id} (No DICOMs)"

        n = len(paths)
        lo, hi = int(0.1 * (n - 1)), int(0.9 * (n - 1))
        indices = np.unique(np.linspace(lo, hi, NUM_SLICES).astype(int)).tolist() if hi > lo else [n // 2]
        while len(indices) < NUM_SLICES:
            indices.append(indices[-1])

        loc_idx = np.unique(np.linspace(0, n - 1, min(7, n)).astype(int)).tolist()
        cx_list, cy_list = [], []
        for idx in loc_idx:
            try:
                dcm = pydicom.dcmread(paths[idx])
                c = estimate_knee_center(normalize_laterality(dcm.pixel_array.astype(np.float32), dcm))
                if c: cx_list.append(c[0]); cy_list.append(c[1])
            except Exception:
                continue
        center = (float(np.median(cx_list)), float(np.median(cy_list))) if cx_list else None

        frames = []
        for idx in indices:
            window = []
            for off in (-1, 0, 1):
                dcm = pydicom.dcmread(paths[max(0, min(n - 1, idx + off))])
                img = normalize_laterality(dcm.pixel_array.astype(np.float32), dcm)
                img = crop_localized_knee(img, dcm, center)
                window.append(cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR))
            frames.append(np.stack(window, axis=0))

        arr = np.stack(frames, axis=0).astype(np.float32)
        p1, p99 = np.percentile(arr, (1, 99))
        arr = np.clip(arr, p1, p99)
        arr = (arr - p1) / (p99 - p1) if p99 > p1 else np.zeros_like(arr)
        np.save(save_path, arr.astype(np.float16))
        return True, f"{study_id}/{series_id}"
    except Exception as exc:
        return False, f"{study_id}/{series_id} ({exc})"


def main():
    parser = argparse.ArgumentParser(description="Phase 2B: Parallel 2.5D DICOM Preprocessing")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--labels-glob", required=True, help="Glob pattern for Phase 1 pseudo-label CSVs")
    parser.add_argument("--part", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--output-dir", default="processed_output")
    args = parser.parse_args()

    labels = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(args.labels_glob))], ignore_index=True)
    series_df = pd.read_csv(os.path.join(args.data_dir, "train_series.csv"))
    valid_studies = set(labels["StudyInstanceUID"].dropna().unique())
    series_df = get_best_series_per_study(series_df[series_df["StudyInstanceUID"].isin(valid_studies)])

    slices = {1: slice(0, 4500), 2: slice(4500, 9000), 3: slice(9000, None)}
    part_df = series_df.iloc[slices[args.part]]

    tmp_dir = os.path.join(args.output_dir, "tmp_npy")
    zip_path = os.path.join(args.output_dir, f"rsna-15slice-part{args.part}.zip")
    os.makedirs(tmp_dir, exist_ok=True)

    tasks = [(r["StudyInstanceUID"], r["SeriesInstanceUID"], args.data_dir, tmp_dir, IMG_SIZE) for _, r in part_df.iterrows()]
    workers = max(1, (os.cpu_count() or 4) - 1)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for start in range(0, len(tasks), BATCH_SIZE):
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(process_single_series, t) for t in tasks[start:start + BATCH_SIZE]]
                for f in tqdm(as_completed(futs), total=len(futs), desc=f"Part {args.part} Batch"):
                    f.result()
            for fn in os.listdir(tmp_dir):
                if fn.endswith(".npy"):
                    fp = os.path.join(tmp_dir, fn)
                    zipf.write(fp, arcname=fn)
                    os.remove(fp)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Finished Part {args.part} -> {zip_path}")


if __name__ == "__main__":
    main()
