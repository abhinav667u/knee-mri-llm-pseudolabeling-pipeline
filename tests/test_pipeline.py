from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.phase1_nlp_pseudolabeling import TARGETS, parse_response
from src.phase2_dicom_preprocessing import crop_localized_knee, normalize_laterality


# ============================================================
# PHASE 1: JSON PARSER TESTS
# ============================================================

def test_parse_response_valid_json():
    payload = "<thinking>ACL intact.</thinking>{" + ", ".join(f'"{t}": 0' for t in TARGETS) + "}"
    result, clean, status = parse_response(payload)
    assert clean is True
    assert status == "ok"
    assert all(result[t] == 0 for t in TARGETS)


def test_parse_response_catches_misspelled_keys():
    payload = '{"AoCL": 1, "MCL": 0}'
    _, clean, status = parse_response(payload)
    assert clean is False
    assert "unexpected_keys" in status


def test_parse_response_handles_missing_brackets():
    result, clean, status = parse_response("No JSON here")
    assert clean is False
    assert status == "no_brackets"
    assert pd.isna(result["ACL"])


# ============================================================
# PHASE 2: DICOM GEOMETRY TESTS
# ============================================================

def test_normalize_laterality_flips_left_only():
    img = np.array([[1, 2], [3, 4]], dtype=np.float32)
    left_dcm = SimpleNamespace(ImageLaterality="L")
    right_dcm = SimpleNamespace(ImageLaterality="R")

    assert np.array_equal(normalize_laterality(img, left_dcm), np.array([[2, 1], [4, 3]]))
    assert np.array_equal(normalize_laterality(img, right_dcm), img)


def test_crop_localized_knee_stays_in_bounds():
    img = np.zeros((256, 256), dtype=np.float32)
    dcm = SimpleNamespace(PixelSpacing=[0.5, 0.5])
    cropped = crop_localized_knee(img, dcm, center=(5.0, 5.0))
    assert cropped.shape[0] <= 256 and cropped.shape[1] <= 256
    assert cropped.size > 0
