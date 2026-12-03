# Knee MRI — Multilingual LLM Pseudo-Labeling & 2.5D DICOM Pipeline
![CI](https://github.com/abhinav667u/knee-mri-llm-pseudolabeling-pipeline/actions/workflows/ci.yml/badge.svg)

An end-to-end medical data engineering pipeline built for the RSNA Knee Abnormality Detection dataset. It converts 4,349 unlabeled English/Spanish radiology reports into gated binary pseudo-labels and standardizes 24,371 raw 3D DICOM series into 13,221 training-ready `(15, 3, 256, 256)` `float16` 2.5D tensors.

## Pipeline

```mermaid
flowchart LR
    A[4,349 Unlabeled Reports<br/>English & Spanish] --> B[4-bit Llama-3-8B<br/>CoT + Strict JSON]
    B --> C[Gold Sanity Gate<br/>n=58, Auto-Drop <70%]
    C --> D[Gated Pseudo-Labels]
    E[24,371 Raw DICOM Series] --> F[Best-Series Selection<br/>13,221 Optimal Series]
    F --> G[3D Spatial Sort &<br/>Laterality Alignment]
    G --> H[150mm Physical FOV Crop<br/>+ YOLOv8n Localizer]
    H --> I[Float16 2.5D Tensors<br/>15x3x256x256]
```

## Phase 1: Multilingual LLM Pseudo-Labeling (`src/phase1_nlp_pseudolabeling.py`)
Only 58 of 4,407 training studies had ground-truth labels; the remaining 4,349 contained unstructured English and Spanish radiology reports.

- **Labeled 4,349 bilingual reports** using 4-bit NF4 quantized `Meta-Llama-3-8B-Instruct` with Chain-of-Thought (`<thinking>` + strict JSON) prompting and automatic CUDA OOM fallback (batch size 2 -> 1) to fit 16 GB T4 VRAM.
- **Parse reliability:** Achieved **0/58** parse failures on the gold set and **~0.5%** parse failures across unlabeled chunks (e.g., `5/1,100` in Part 1, `5/1,049` in Part 4), with strict key validation catching misspelled targets.
- **Automated quality gating:** Evaluated extraction against all **58 gold-labeled studies** as a sanity-check gate and automatically nulled out pseudo-labels below 70% accuracy (`PF OA`, `Synovitis`) to limit label noise. *(Note: `n=58` is a small, class-imbalanced validation subset; accuracy is used here as a coarse filtering threshold rather than a full benchmark.)*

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

### Sample Multilingual Extraction (Spanish Report -> JSON)
> **Input snippet:** *"Esguince rodilla... No hay alteraciones de señal significativas de la médula ósea. Ligamentos cruzados y colaterales dentro de límites normales. Amputación marginal del cuerpo del menisco lateral..."*
>
> **Extracted JSON:** `{"ACL": 0, "MCL": 0, "Medial Meniscus": 0, "Lateral Meniscus": 1, "Medial OA": 0, "Lateral OA": 0, "PF OA": 0, "Effusion": 1, "Synovitis": 0, "Baker's": 0, "Contusion": 0, "Fracture": 0}`

## Phase 2: Anatomical Localization & 2.5D DICOM Preprocessing

### A. Single-Class YOLOv8n Knee-Joint Localizer (`src/phase2_yolo_localizer.py`)
- Extracted 200 laterality-aligned middle MRI slices and manually annotated **96 knee-joint bounding boxes** (`data/yolo_labels/`).
- Fine-tuned `YOLOv8n` for 40 epochs (`imgsz=512`, `weights/yolo_knee_best.pt`) as a lightweight single-class localizer, reaching `0.960 mAP50` on the training split (no held-out validation split was used for this quick localization prototype).

### B. Parallelized 2.5D DICOM Pipeline (`src/phase2_dicom_preprocessing.py`)
- **Processed 13,221 optimal MRI series with 0 failures** across 4,407 studies (filtered from 24,371 raw series to 1 best series per Sagittal, Coronal, and Axial plane).
- **3D spatial & anatomical standardization:** Sorted slices via the dot product of `ImagePositionPatient` and the `ImageOrientationPatient` cross-product normal (with `SliceLocation` and `InstanceNumber` fallbacks), normalized left/right laterality, and cropped to a consistent `150 mm` physical FOV (`1.15x` context) using `PixelSpacing`.
- **Downstream-ready tensor output:** Sampled 15 overlapping 3-slice windows (`10%-90%` depth) with 1st-99th percentile intensity clipping into compressed `float16` `.npy` tensors of shape **`(15, 3, 256, 256)`**, streamed directly into ZIP archives via `ProcessPoolExecutor` to stay within disk quotas.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run unit tests (JSON schema parser, laterality flip, crop bounds)
pytest tests/

# 2. Phase 1: Chunked LLM pseudo-labeling
export HF_TOKEN="your_huggingface_token"
python src/phase1_nlp_pseudolabeling.py --data-dir /path/to/rsna --start 0 --end 1100 --output part1.csv

# 3. Phase 2A: Train YOLOv8n knee-joint localizer
python src/phase2_yolo_localizer.py --data-dir /path/to/rsna --labels-dir data/yolo_labels

# 4. Phase 2B: Parallelized 2.5D DICOM preprocessing -> (15, 3, 256, 256) float16 .npy tensors
python src/phase2_dicom_preprocessing.py --data-dir /path/to/rsna --labels-glob "data/labels/*.csv" --part 1
```
## Limitations & What I'd Do Differently

- **Small validation gate (`n=58`):** Filtering pseudo-labels on 58 class-imbalanced studies is a coarse sanity check, not a statistically tight benchmark. With more annotation budget, I would use stratified K-fold validation and gate on **F1-score / Cohen's Kappa** instead of raw accuracy to better handle rare abnormalities.
- **No held-out validation split for YOLOv8n:** The `0.960 mAP50` localizer metric was measured on the training split of 96 annotated slices to unblock downstream preprocessing quickly. In production, I would enforce a strict study-level train/val split (e.g., 80/20) to verify generalization across scanners and planes.
- **Hard binary pseudo-labels vs. confidence calibration:** Extracting strict `0/1` labels discards uncertainty on ambiguous radiology phrasing (e.g., *"possible mild tear"*). Next iteration would extract a `0 / 1 / uncertain` schema or log-probability confidence scores to weight the downstream loss function.
- **Single-model extraction bias:** Relying solely on 4-bit `Llama-3-8B-Instruct` introduces single-model hallucinations. Running a second lightweight model (e.g., `Qwen2.5-7B-Instruct`) and flagging disagreements for review would further reduce label noise.
