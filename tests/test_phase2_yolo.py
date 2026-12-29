from __future__ import annotations

from pathlib import Path

import pytest

from src.phase2_yolo_localizer import (
    collect_labeled_pairs,
    parse_args,
    parse_yolo_label_file,
    split_labeled_pairs,
)


def test_committed_yolo_labels_are_all_valid():
    labels_dir = Path(__file__).resolve().parent.parent / "data" / "yolo_labels"
    label_files = sorted(labels_dir.glob("*.txt"))
    assert len(label_files) == 96
    for lbl in label_files:
        assert parse_yolo_label_file(lbl), f"Invalid YOLO label file: {lbl}"


@pytest.mark.parametrize(
    "content,expected",
    [
        ("0 0.5 0.5 0.4 0.3\n", True),
        ("0 0.5 0.5 0.4 0.3\n0 0.2 0.2 0.1 0.1\n", True),
        ("", False),
        ("1 0.5 0.5 0.4 0.3\n", False),
        ("0 0.5 0.5 0.0 0.3\n", False),
        ("0 1.2 0.5 0.4 0.3\n", False),
        ("0 0.5 0.5 0.4\n", False),
        ("0 abc 0.5 0.4 0.3\n", False),
    ],
)
def test_parse_yolo_label_file(tmp_path: Path, content: str, expected: bool):
    lbl = tmp_path / "sample.txt"
    lbl.write_text(content, encoding="utf-8")
    assert parse_yolo_label_file(lbl) is expected


def test_collect_labeled_pairs_excludes_unlabeled_and_invalid(tmp_path: Path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    for name in ("labeled_ok", "unlabeled", "malformed"):
        (img_dir / f"{name}.jpg").write_bytes(b"fake")
    (lbl_dir / "labeled_ok.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (lbl_dir / "malformed.txt").write_text("bad line\n", encoding="utf-8")

    pairs = collect_labeled_pairs(img_dir, lbl_dir)
    assert [p[0].stem for p in pairs] == ["labeled_ok"]


def test_split_labeled_pairs_has_zero_study_leakage(tmp_path: Path):
    pairs = []
    series_to_study = {}
    for study_idx in range(5):
        for series_idx in range(2):
            stem = f"study{study_idx}_series{series_idx}"
            img = tmp_path / f"{stem}.jpg"
            lbl = tmp_path / f"{stem}.txt"
            pairs.append((img, lbl))
            series_to_study[stem] = f"study_{study_idx}"

    train_a, val_a = split_labeled_pairs(pairs, val_ratio=0.2, seed=42, series_to_study=series_to_study)
    train_b, val_b = split_labeled_pairs(pairs, val_ratio=0.2, seed=42, series_to_study=series_to_study)

    assert train_a == train_b
    assert val_a == val_b
    assert train_a and val_a
    assert len(train_a) + len(val_a) == len(pairs)

    train_studies = {series_to_study[p[0].stem] for p in train_a}
    val_studies = {series_to_study[p[0].stem] for p in val_a}
    assert train_studies.isdisjoint(val_studies)


def test_split_labeled_pairs_zero_val_ratio(tmp_path: Path):
    pairs = [(tmp_path / f"s{i}.jpg", tmp_path / f"s{i}.txt") for i in range(4)]
    train, val = split_labeled_pairs(pairs, val_ratio=0.0, seed=7)
    assert len(train) == 4
    assert val == []


def test_parse_args_rejects_invalid_val_ratio():
    with pytest.raises(SystemExit):
        parse_args(["--data-dir", "/tmp/rsna", "--val-ratio", "1.0"])
