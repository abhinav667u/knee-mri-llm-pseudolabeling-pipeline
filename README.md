# Knee MRI — Multilingual LLM Pseudo-Labeling & 2.5D DICOM Pipeline

[![CI](https://github.com/abhinav667u/knee-mri-llm-pseudolabeling-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/abhinav667u/knee-mri-llm-pseudolabeling-pipeline/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An end-to-end medical data engineering pipeline for the RSNA Knee Abnormality Detection dataset. It turns 4,349 unlabeled English/Spanish radiology reports into quality-gated binary pseudo-labels and converts 24,371 raw 3D DICOM series into 13,221 training-ready `(15, 3, 256, 256)` `float16` 2.5D tensors.

## Pipeline Architecture

```mermaid
flowchart LR
    A["4,349 Unlabeled Reports<br/>(English & Spanish)"] --> B["4-bit Llama-3-8B<br/>CoT + Strict JSON"]
    B --> C["Gold Sanity Gate<br/>(n=58, Auto-Drop <70%)"]
    C --> D["Gated Pseudo-Labels<br/>+ Metrics JSON"]
    E["24,371 Raw DICOM Series"] --> F["Best-Series Selection<br/>(13,221 Optimal Series)"]
    F --> G["3D Spatial Sort,<br/>Rescale & Laterality Flip"]
    G --> H["Joint Localization<br/>(Contour / Optional YOLOv8n)<br/>+ 150 mm Physical FOV Crop"]
    H --> I["Float16 2.5D Tensors<br/>(15 x 3 x 256 x 256)"]
```

## Repository Structure

```text
├── .github/workflows/ci.yml         # Ruff lint + pytest on Python 3.11 (CPU PyTorch)
├── configs/yolo_knee.yaml           # Template YOLO config for study-level train/val split
├── data/yolo_labels/                # 96 manually annotated single-class knee-joint boxes
├── src/
│   ├── phase1_nlp_pseudolabeling.py # 4-bit LLM CoT extraction, strict validation & gold gate
│   ├── phase2_yolo_localizer.py     # Leak-free study-split YOLOv8n dataset prep & training
│   └── phase2_dicom_preprocessing.py# Parallel 3D DICOM sorting, localization & 2.5D packing
├── tests/
│   ├── test_phase1.py               # Parser, validator, gating & CLI argument tests
│   ├── test_phase2_yolo.py          # Label integrity, filtering & study-split leakage tests
│   └── test_phase2_dicom.py         # Rescale, laterality, FOV crop, sorting, caching & YOLO tests
├── weights/yolo_knee_best.pt        # Archived YOLOv8n prototype weights (6.2 MB)
├── pyproject.toml                   # Project metadata, pytest & ruff config
├── requirements.txt                 # Runtime & test dependencies
└── LICENSE                          # MIT License
```

## Phase 1: Multilingual LLM Pseudo-Labeling (`src/phase1_nlp_pseudolabeling.py`)

Only 58 of 4,407 training studies had ground-truth labels; the remaining 4,349 contained unstructured English and Spanish radiology reports.

- **Quantized weak supervision:** Extracted 12 binary targets from 4,349 bilingual reports using 4-bit NF4 `Meta-Llama-3-8B-Instruct` with Chain-of-Thought (`<thinking>` + strict JSON) prompting and automatic CUDA OOM fallback (batch size 2 → 1 → skip single pathological report) to fit 16 GB T4 VRAM.
- **Original run parse reliability:** Achieved **0/58** parse failures on the gold set and **~0.5%** parse failures across reported unlabeled chunks (e.g., `5/1,100` in Part 1, `5/1,049` in Part 4).
- **Strict schema & auditability:** Validates exact keys (catching misspelled and missing targets), ignores braces inside `<thinking>` blocks, enforces strict integer `0`/`1` values (rejecting booleans, floats, strings, and nulls), records `parse_status` per row, and writes a JSON metrics report (`accuracy`, `precision`, `recall`, `f1`, `cohen_kappa`, `parse_rate`, `support_pos`) alongside each chunk CSV.
- **Automated quality gating:** Evaluated extraction against all **58 gold-labeled studies** and automatically nulled out pseudo-labels below 70% accuracy (`PF OA`, `Synovitis`). Targets with zero valid parses explicitly fail the gate rather than bypassing a `NaN` comparison. *(Note: `n=58` is a small, class-imbalanced subset; accuracy is used as a coarse filter rather than a full benchmark.)*

| Target | Gold Accuracy (n=58) | Retained |
| :--- | :---: | :---: |
| ACL | 87.93% | Yes |
| MCL | 87.93% | Yes |
| Baker's | 86.21% | Yes |
| Fracture | 84.48% | Yes |
| Medial Meniscus | 79.31% | Yes |
| Lateral Meniscus | 79.31% | Yes |
| Contusion | 79.31% | Yes |
| Lateral OA | 75.86% | Yes |
| Medial OA | 74.14% | Yes |
| Effusion | 72.41% | Yes |
| PF OA | 65.52% | Dropped (<70%) |
| Synovitis | 65.52% | Dropped (<70%) |

### Sample Multilingual Extraction (Spanish Report → JSON)

> **Input snippet:** *"Esguince rodilla... No hay alteraciones de señal significativas de la médula ósea. Ligamentos cruzados y colaterales dentro de límites normales. Amputación marginal del cuerpo del menisco lateral..."*
>
> **Extracted JSON:** `{"ACL": 0, "MCL": 0, "Medial Meniscus": 0, "Lateral Meniscus": 1, "Medial OA": 0, "Lateral OA": 0, "PF OA": 0, "Effusion": 1, "Synovitis": 0, "Baker's": 0, "Contusion": 0, "Fracture": 0}`

## Phase 2: Anatomical Localization & 2.5D DICOM Preprocessing

### A. Single-Class YOLOv8n Knee-Joint Localizer (`src/phase2_yolo_localizer.py`)

- Extracted 200 laterality-aligned middle MRI slices and manually annotated **96 knee-joint bounding boxes** (`data/yolo_labels/`), validated by unit tests.
- Fine-tuned `YOLOv8n` for 40 epochs (`imgsz=512`, archived at `weights/yolo_knee_best.pt`), reaching `0.960 mAP50` on the prototype training split prior to introducing a held-out split.
- **Refactored training pipeline:** Now excludes unlabeled images (so unannotated knee slices are never treated as negative background samples), validates every label file, and enforces a deterministic `StudyInstanceUID`-grouped train/val split (`--val-ratio 0.2`) to prevent patient/study leakage.

### B. Parallelized 2.5D DICOM Pipeline (`src/phase2_dicom_preprocessing.py`)

- **Archived preprocessing run:** Processed **13,221 optimal MRI series** across 4,407 studies (filtered from 24,371 raw series to 1 best series per Sagittal, Coronal, and Axial plane, prioritizing fluid-sensitive sequences for Sagittal/Coronal and T2 for Axial). That archived run used the fast morphological contour-centroid heuristic; **YOLOv8n inference is now wired in** via `--yolo-weights weights/yolo_knee_best.pt` with automatic per-slice fallback to the contour heuristic when no box passes `--yolo-conf`.
- **3D spatial & physical standardization:** Sorts slices by projecting `ImagePositionPatient` onto the `ImageOrientationPatient` cross-product normal (with `SliceLocation`, `InstanceNumber`, and filename fallbacks while skipping corrupt files), applies `RescaleSlope`/`RescaleIntercept` and `MONOCHROME1` inversion when present, flips left knees for uniform laterality, and crops to a `150 mm` physical FOV (`1.15x` context) handling anisotropic `PixelSpacing` independently.
- **Throughput, disk safety & observability:** Samples 15 overlapping 3-slice windows (`10%-90%` depth) with 1st–99th percentile clipping into `float16` `.npy` tensors of shape **`(15, 3, 256, 256)`**. Per-series slice caching avoids re-decoding overlapping DICOMs, `ProcessPoolExecutor` streams tensors directly into ZIP archives to stay under disk quotas, and every worker result is tallied into `part{N}_summary.json` (total, succeeded, failed, and error details).

## Key Engineering Decisions

| Decision | Rationale | Trade-off |
| :--- | :--- | :--- |
| 4-bit NF4 `Llama-3-8B` + OOM fallback | Fits bilingual extraction inside a single 16 GB T4 GPU without dropping long reports | Slower than API batching; minor quantization noise vs. FP16 |
| `<thinking>` before strict JSON | Improves negation/laterality reasoning and isolates braces from final schema parsing | ~2–3x more output tokens per report |
| Physical `150 mm` FOV crop (vs. fixed px) | Keeps anatomical scale consistent across scanners with varying `PixelSpacing` | Depends on valid DICOM spacing tags (75% frame fallback) |
| 3D normal-vector slice sorting | Accurate even for oblique acquisitions where `InstanceNumber` may be unordered | Extra header-read pass before pixel decoding |
| Per-worker lazy YOLO + contour fallback | Avoids pickling models or CUDA fork bugs while preventing empty detections from dropping series | Optional CPU YOLO adds per-series latency vs. pure contour |
| Streaming ZIP output + `float16` | Keeps 13,221 2.5D volumes compact and within Kaggle disk limits | Requires reading entries from ZIP (see snippet below) |

## Quickstart

```bash
git clone https://github.com/abhinav667u/knee-mri-llm-pseudolabeling-pipeline.git
cd knee-mri-llm-pseudolabeling-pipeline
pip install -r requirements.txt

# 1. Run unit tests (and optional linter: pip install ruff)
pytest -v
ruff check src/ tests/

# 2. Phase 1: Chunked LLM pseudo-labeling (requires CUDA GPU + accepted Llama-3 license on HF)
# Gold studies are included by default; pass --skip-gold-in-output on later chunks to avoid duplicates.
export HF_TOKEN="your_huggingface_token"
python src/phase1_nlp_pseudolabeling.py \
  --data-dir /path/to/rsna --start 0 --end 1100 \
  --output data/labels/part1.csv

# 3. Phase 2A: Train YOLOv8n knee-joint localizer with study-level val split
python src/phase2_yolo_localizer.py \
  --data-dir /path/to/rsna --labels-dir data/yolo_labels --val-ratio 0.2

# 4. Phase 2B: Parallel 2.5D DICOM preprocessing (add --yolo-weights to enable YOLOv8n localization)
python src/phase2_dicom_preprocessing.py \
  --data-dir /path/to/rsna --labels-glob "data/labels/*.csv" --part 1 \
  --yolo-weights weights/yolo_knee_best.pt
```

## Downstream Usage

Load any preprocessed series straight from the output archive without unpacking all tensors to disk:

```python
import io, zipfile, numpy as np, torch

with zipfile.ZipFile("processed_output/rsna-15slice-part1.zip") as zf:
    name = zf.namelist()[0]
    tensor = torch.from_numpy(np.load(io.BytesIO(zf.read(name))))  # shape: (15, 3, 256, 256), float16
```

## Data & Compliance

Built on the public, de-identified RSNA Knee Abnormality Detection competition dataset. No raw DICOM files, radiology reports, or derived CSV labels are committed to this repository. Running Phase 1 requires accepting Meta's Llama-3 license on Hugging Face and supplying `HF_TOKEN` via environment variable.

## Limitations & What I'd Do Differently

- **Small validation gate (`n=58`):** Filtering pseudo-labels on 58 class-imbalanced studies is a coarse sanity check, not a tight benchmark. With a larger annotation budget, I would use stratified K-fold validation and gate on **F1-score / Cohen's Kappa** (now logged in the metrics JSON) rather than raw accuracy.
- **Prototype YOLOv8n checkpoint needs retraining on the new split:** `weights/yolo_knee_best.pt` was trained before the study-level validation split and unlabeled-image filter were added, so its `0.960 mAP50` reflects the training split. Next step is retraining via the updated `src/phase2_yolo_localizer.py` to record held-out study-level mAP50 and compare downstream crop accuracy against the contour heuristic.
- **Hard binary pseudo-labels vs. calibrated uncertainty:** Extracting strict `0/1` targets discards ambiguity in hedging phrases (e.g., *"possible mild tear"*). A stronger iteration would extract `0 / 1 / uncertain` or token log-probabilities to weight the downstream loss.
- **Single-model extraction bias:** Using only 4-bit `Llama-3-8B-Instruct` risks single-model hallucinations. Running a second model via `--model-id` (e.g., `Qwen2.5-7B-Instruct`) and flagging disagreements for manual review would further reduce label noise.
