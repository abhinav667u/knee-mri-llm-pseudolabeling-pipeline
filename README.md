# RSNA Knee MRI — Multimodal Weak-Supervision & 2.5D Data Engineering Pipeline

An end-to-end medical data engineering pipeline built for the RSNA Knee Abnormality Detection dataset. It solves two core real-world bottlenecks: extracting structured binary labels from thousands of unlabeled multilingual radiology reports, and standardizing 24,000+ raw 3D DICOM series into anatomically localized, training-ready 2.5D tensors under strict compute and disk constraints.

## Pipeline Architecture

```mermaid
flowchart LR
    A[4,349 Unlabeled Reports<br/>English & Spanish] --> B[4-bit Llama-3-8B-Instruct<br/>CoT + Strict JSON]
    B --> C[Gold-Set Validation<br/>n=58, Auto-Drop <70%]
    C --> D[Validated Weak Labels]
    E[24,371 Raw DICOM Series] --> F[Best-Series Selection<br/>13,221 Optimal Series]
    F --> G[3D Spatial Sort &<br/>Laterality Alignment]
    G --> H[150mm Physical FOV Crop<br/>+ YOLOv8n Localizer]
    H --> I[2.5D Float16 Tensors<br/>15x3x256x256]
```

## Phase 1: Multilingual LLM Weak Supervision (`src/phase1_nlp_pseudolabeling.py`)
Only 58 of 4,407 training studies had ground-truth labels; the remaining 4,349 consisted of unstructured English and Spanish radiology reports.

- **Model & Quantization:** Deployed `Meta-Llama-3-8B-Instruct` in 4-bit NF4 quantization (`BitsAndBytes`, FP16 compute) to fit within 16 GB T4 GPU limits.
- **Structured Extraction:** Engineered a Chain-of-Thought (`<thinking>` + strict JSON) prompt handling multilingual translation, negation rules, and absence-from-silence across 12 radiological targets.
- **Reliability & OOM Handling:** Implemented chunked batch processing with automatic CUDA OOM fallback (batch size 2 -> 1) and strict JSON schema validation (**0/58 parse failures** and **0/58 misspelled keys** on the gold set).
- **Automated Quality Gating:** Validated extraction against all 58 gold-labeled studies and automatically nulled out pseudo-labels for targets below a 70% accuracy threshold (`PF OA`, `Synovitis`) to prevent label noise.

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

### A. Custom YOLOv8n Knee-Joint Localizer (`src/phase2_yolo_localizer.py`)
- Extracted 200 middle MRI slices with laterality alignment and manually annotated knee-joint bounding boxes in MakeSense (`data/yolo_labels/`, 96 labeled instances).
- Fine-tuned `YOLOv8n` for 40 epochs (`imgsz=512`), achieving **0.960 mAP50** (Precision: `0.947`, Recall: `0.937`) at 1.3 ms/image inference (`weights/yolo_knee_best.pt`).

### B. Parallelized 2.5D DICOM Pipeline (`src/phase2_dicom_preprocessing.py`)
- **Best-Series Selection:** Filtered 24,371 raw series down to **13,221 optimal series** (1 per Sagittal, Coronal, and Axial plane across 4,407 studies).
- **3D Spatial Sorting:** Sorted DICOM slices using the dot product of `ImagePositionPatient` and the `ImageOrientationPatient` cross-product normal vector, with fallbacks to `SliceLocation` and `InstanceNumber`.
- **Anatomical Standardization:** Applied left-to-right laterality flipping, series-level median knee-center localization, and `PixelSpacing`-calibrated 150 mm physical FOV cropping (`1.15x` context).
- **2.5D Tensor Generation:** Sampled 15 overlapping 3-slice windows (`10%-90%` depth) into `(15, 3, 256, 256)` tensors with 1st-99th percentile intensity clipping and `float16` compression.
- **Scale & Zero Data Loss:** Processed all **13,221 series with 0 failures** using `ProcessPoolExecutor` and on-the-fly ZIP streaming to stay within disk quotas.

## Quickstart

```bash
pip install -r requirements.txt

# Phase 1: Run chunked NLP weak-supervision
export HF_TOKEN="your_huggingface_token"
python src/phase1_nlp_pseudolabeling.py --data-dir /path/to/rsna --start 0 --end 1100 --output part1.csv

# Phase 2A: Train YOLOv8n knee-joint localizer
python src/phase2_yolo_localizer.py --data-dir /path/to/rsna --labels-dir data/yolo_labels

# Phase 2B: Run parallelized 2.5D DICOM preprocessing
python src/phase2_dicom_preprocessing.py --data-dir /path/to/rsna --labels-glob "data/labels/*.csv" --part 1

# Run unit tests
pytest tests/
```
