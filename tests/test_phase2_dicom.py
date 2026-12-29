from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.phase2_dicom_preprocessing as prep


def test_read_dicom_pixel_array_handles_rescale_and_monochrome1():
    dcm = SimpleNamespace(
        pixel_array=np.array([[0, 10], [20, 30]], dtype=np.uint16),
        RescaleSlope=2.0,
        RescaleIntercept=5.0,
        PhotometricInterpretation="MONOCHROME1",
    )
    arr = prep.read_dicom_pixel_array(dcm)
    # Rescaled: [[5, 25], [45, 65]]; inverted: 70 - rescaled
    assert np.allclose(arr, np.array([[65.0, 45.0], [25.0, 5.0]], dtype=np.float32))


def test_normalize_laterality_flips_left_and_falls_back():
    img = np.array([[1, 2], [3, 4]], dtype=np.float32)
    expected_flip = np.array([[2, 1], [4, 3]], dtype=np.float32)

    assert np.array_equal(prep.normalize_laterality(img, SimpleNamespace(ImageLaterality="L")), expected_flip)
    assert np.array_equal(
        prep.normalize_laterality(img, SimpleNamespace(ImageLaterality="", Laterality=" l ")),
        expected_flip,
    )
    assert np.array_equal(prep.normalize_laterality(img, SimpleNamespace(ImageLaterality="R")), img)
    assert np.array_equal(prep.normalize_laterality(img, SimpleNamespace()), img)


def test_crop_localized_knee_bounds_and_anisotropic_spacing():
    img = np.zeros((512, 512), dtype=np.float32)
    # sy=1.0, sx=0.5 with 150mm * 1.15 = 172.5mm -> crop_h=172, crop_w=345
    dcm = SimpleNamespace(PixelSpacing=[1.0, 0.5])
    cropped = prep.crop_localized_knee(img, dcm, center=(5.0, 5.0))
    assert cropped.shape == (172, 345)

    small_img = np.zeros((40, 50), dtype=np.float32)
    small_cropped = prep.crop_localized_knee(small_img, SimpleNamespace(PixelSpacing=[0.5, 0.5]), center=(1.0, 1.0))
    assert small_cropped.shape == (40, 50)

    bad_spacing = prep.crop_localized_knee(img, SimpleNamespace(PixelSpacing=[0.0, float("nan")]), center=None)
    assert bad_spacing.shape == (384, 384)


def test_estimate_knee_center_locates_bright_region():
    img = np.zeros((200, 200), dtype=np.float32)
    img[60:140, 110:170] = 200.0
    center = prep.estimate_knee_center(img)
    assert center is not None
    cx, cy = center
    assert 130.0 <= cx <= 150.0
    assert 90.0 <= cy <= 110.0


def test_detect_knee_center_yolo_picks_highest_conf_box():
    class FakeTensor:
        def __init__(self, data: list):
            self._data = np.array(data, dtype=np.float32)

        def argmax(self) -> int:
            return int(self._data.argmax())

        def __getitem__(self, idx: int):
            return self._data[idx]

    class FakeBoxes:
        def __init__(self, conf, xyxy):
            self.conf = FakeTensor(conf)
            self.xyxy = FakeTensor(xyxy)

        def __len__(self) -> int:
            return len(self.conf._data)

    class FakeModel:
        def __init__(self, boxes):
            self._boxes = boxes

        def predict(self, source, conf, verbose=False):
            return [SimpleNamespace(boxes=self._boxes)]

    boxes = FakeBoxes(
        conf=[0.4, 0.9],
        xyxy=[[10, 10, 30, 30], [100, 80, 180, 160]],
    )
    img = np.linspace(0, 100, 200 * 200, dtype=np.float32).reshape(200, 200)
    assert prep.detect_knee_center_yolo(FakeModel(boxes), img, conf=0.25) == pytest.approx((140.0, 120.0))

    empty_boxes = FakeBoxes(conf=[], xyxy=[])
    assert prep.detect_knee_center_yolo(FakeModel(empty_boxes), img, conf=0.25) is None


def test_get_sorted_dicom_paths_spatial_fallback_and_skips_corrupt(tmp_path: Path, monkeypatch):
    for name in ("b.dcm", "a.dcm", "c.dcm", "corrupt.dcm"):
        (tmp_path / name).write_bytes(b"")

    meta = {
        "b.dcm": SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], ImagePositionPatient=[0, 0, 20]),
        "a.dcm": SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], ImagePositionPatient=[0, 0, 0]),
        "c.dcm": SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], ImagePositionPatient=[0, 0, 10]),
    }

    def fake_dcmread(fp: str, stop_before_pixels: bool = False):
        name = Path(fp).name
        if name == "corrupt.dcm":
            raise ValueError("corrupt file")
        return meta[name]

    monkeypatch.setattr(prep.pydicom, "dcmread", fake_dcmread)
    sorted_paths = prep.get_sorted_dicom_paths(str(tmp_path))
    assert [Path(p).name for p in sorted_paths] == ["a.dcm", "c.dcm", "b.dcm"]


def test_get_best_series_per_study_prefers_fluid_sensitive_and_is_deterministic():
    df = pd.DataFrame(
        [
            {"StudyInstanceUID": "st1", "SeriesInstanceUID": "s2", "Anatomical_Plane": "Sagittal", "SeriesDescription": "SAG T1"},
            {"StudyInstanceUID": "st1", "SeriesInstanceUID": "s3", "Anatomical_Plane": "Sagittal", "SeriesDescription": "SAG PD FS"},
            {"StudyInstanceUID": "st1", "SeriesInstanceUID": "s1", "Anatomical_Plane": "Sagittal", "SeriesDescription": "SAG STIR"},
            {"StudyInstanceUID": "st1", "SeriesInstanceUID": "a1", "Anatomical_Plane": "Axial", "SeriesDescription": "AX T1"},
            {"StudyInstanceUID": "st1", "SeriesInstanceUID": "a2", "Anatomical_Plane": "Axial", "SeriesDescription": "AX T2 FS"},
        ]
    )
    best = prep.get_best_series_per_study(df)
    picked = dict(zip(best["Anatomical_Plane"], best["SeriesInstanceUID"], strict=True))
    # s1 and s3 tie at score 10; deterministic SeriesInstanceUID tie-breaker picks s1.
    assert picked["Sagittal"] == "s1"
    assert picked["Axial"] == "a2"


def test_process_single_series_end_to_end_synthetic_and_caching(tmp_path: Path, monkeypatch):
    study_id, series_id = "study1", "series1"
    series_dir = tmp_path / "train_images" / study_id / series_id
    out_dir = tmp_path / "out"
    series_dir.mkdir(parents=True)
    out_dir.mkdir()

    for i in range(6):
        (series_dir / f"{i:02d}.dcm").write_bytes(b"")

    read_counts: dict[str, int] = {}

    def fake_dcmread(fp: str, stop_before_pixels: bool = False):
        name = Path(fp).name
        if not stop_before_pixels:
            read_counts[name] = read_counts.get(name, 0) + 1
        idx = int(Path(fp).stem)
        pixel = np.full((128, 128), idx * 10.0, dtype=np.float32)
        pixel[32:96, 32:96] = 100.0 + idx * 15.0
        return SimpleNamespace(
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            ImagePositionPatient=[0, 0, float(idx * 3)],
            PixelSpacing=[1.0, 1.0],
            ImageLaterality="L",
            pixel_array=pixel,
        )

    monkeypatch.setattr(prep.pydicom, "dcmread", fake_dcmread)
    ok, msg = prep.process_single_series((study_id, series_id, str(tmp_path), str(out_dir), 64))
    assert ok is True, msg

    arr = np.load(out_dir / f"{study_id}_{series_id}.npy")
    assert arr.shape == (15, 3, 64, 64)
    assert arr.dtype == np.float16
    assert float(arr.min()) >= 0.0
    assert float(arr.max()) <= 1.0
    # Per-series slice cache ensures each slice's pixel payload is decoded at most once.
    assert max(read_counts.values()) == 1


def test_process_single_series_missing_folder_returns_false(tmp_path: Path):
    ok, msg = prep.process_single_series(("missing_study", "missing_series", str(tmp_path), str(tmp_path), 64))
    assert ok is False
    assert "Folder not found" in msg


def test_sample_slice_indices_handles_short_series():
    assert prep._sample_slice_indices(1, 15) == [0] * 15
    assert len(prep._sample_slice_indices(2, 15)) == 15
    assert prep._sample_slice_indices(0, 15) == []
