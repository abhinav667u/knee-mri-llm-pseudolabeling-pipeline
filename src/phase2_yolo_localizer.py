import argparse
import os
import shutil
import cv2
import numpy as np
import pandas as pd
import pydicom
from ultralytics import YOLO


# ============================================================
# EXTRACT MIDDLE SLICES FOR ANNOTATION
# ============================================================

def extract_middle_slices(data_dir: str, out_dir: str, sample_size: int = 200):
    os.makedirs(out_dir, exist_ok=True)
    series_df = pd.read_csv(os.path.join(data_dir, "train_series.csv"))
    sample_series = series_df.sample(sample_size, random_state=42)

    saved = 0
    for _, row in sample_series.iterrows():
        s_dir = os.path.join(data_dir, "train_images", str(row["StudyInstanceUID"]), str(row["SeriesInstanceUID"]))
        if not os.path.exists(s_dir):
            s_dir = os.path.join(data_dir, "train_series", str(row["StudyInstanceUID"]), str(row["SeriesInstanceUID"]))
            if not os.path.exists(s_dir):
                continue

        files = sorted(f for f in os.listdir(s_dir) if f.endswith(".dcm"))
        if not files:
            continue

        try:
            ds = pydicom.dcmread(os.path.join(s_dir, files[len(files) // 2]))
            img = ds.pixel_array.astype(float)
            img = ((img - img.min()) / (img.max() - img.min()) * 255.0).astype(np.uint8) if img.max() > img.min() else np.zeros_like(img, dtype=np.uint8)
            if getattr(ds, "ImageLaterality", None) == "L":
                img = cv2.flip(img, 1)
            cv2.imwrite(os.path.join(out_dir, f"{row['SeriesInstanceUID']}.jpg"), img)
            saved += 1
        except Exception:
            continue

    print(f"Saved {saved} middle slices to {out_dir}")


# ============================================================
# PREPARE DATASET & TRAIN YOLOV8N
# ============================================================

def prepare_and_train(image_dir: str, labels_dir: str, work_dir: str, epochs: int = 40):
    base_dir = os.path.join(work_dir, "knee_yolo_data")
    os.makedirs(os.path.join(base_dir, "images/train"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "labels/train"), exist_ok=True)

    for f in os.listdir(image_dir):
        if f.endswith(".jpg"):
            shutil.copy(os.path.join(image_dir, f), os.path.join(base_dir, "images/train", f))
    for f in os.listdir(labels_dir):
        if f.endswith(".txt"):
            shutil.copy(os.path.join(labels_dir, f), os.path.join(base_dir, "labels/train", f))

    yaml_path = os.path.join(base_dir, "data.yaml")
    with open(yaml_path, "w") as fh:
        fh.write(f"train: {base_dir}/images/train\nval: {base_dir}/images/train\nnc: 1\nnames: ['joint']\n")

    model = YOLO("yolov8n.pt")
    model.train(data=yaml_path, epochs=epochs, imgsz=512, batch=16, project=os.path.join(work_dir, "yolo_knee"), name="knee_detector")


def main():
    parser = argparse.ArgumentParser(description="Phase 2A: YOLOv8n Knee-Joint Localizer")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--labels-dir", default="data/yolo_labels")
    parser.add_argument("--work-dir", default="work_yolo")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    img_dir = os.path.join(args.work_dir, "raw_slices")
    extract_middle_slices(args.data_dir, img_dir)
    prepare_and_train(img_dir, args.labels_dir, args.work_dir, args.epochs)


if __name__ == "__main__":
    main()
