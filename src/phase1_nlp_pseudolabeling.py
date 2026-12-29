"""Phase 1: Multilingual LLM weak supervision for RSNA Knee MRI reports.

Runs 4-bit NF4 quantized Llama-3-8B-Instruct (or any Hugging Face causal LM)
with Chain-of-Thought (<thinking>) plus strict JSON extraction across English
and Spanish radiology reports, validates against the gold-labeled subset, and
nulls out targets below the configured accuracy threshold.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from collections import Counter
from typing import Any

import pandas as pd
import torch
from huggingface_hub import login
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import logging as hf_logging

hf_logging.set_verbosity_error()
logger = logging.getLogger(__name__)

TARGETS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"


# PROMPT & RESPONSE PARSING


def _is_binary_int(value: Any) -> bool:
    """Return True only for exact integer 0 or 1 (rejecting bools, floats, strings)."""
    return isinstance(value, int) and not isinstance(value, bool) and value in (0, 1)


def build_prompt(report_text: str) -> str:
    """Build the multilingual Chain-of-Thought extraction prompt for one MRI report."""
    target_list = ", ".join(f"{idx}. {name}" for idx, name in enumerate(TARGETS, start=1))
    return f"""You are an expert musculoskeletal radiologist performing a STRICT information-extraction task from a knee MRI report.

Extract the status of exactly these {len(TARGETS)} targets:
{target_list}

CORE EXTRACTION RULES:
1. MULTILINGUAL: Translate non-English reports internally before extracting.
2. ABSENCE FROM SILENCE: If a condition is not mentioned, output 0.
3. NEGATION: Output 0 for "intact", "normal", "preserved", "unremarkable", "not torn", or "no [condition]".
4. MENISCUS & OA: Evaluate Medial and Lateral separately.
5. SYNOVITIS vs EFFUSION: Do not infer synovitis from effusion alone.
6. EXACT KEYS: Use the exact {len(TARGETS)} keys character-for-character and output integer 0 or 1 values only.

OUTPUT FORMAT:
Step 1: Write a 2-3 sentence analysis inside <thinking> ... </thinking> tags.
Step 2: Return ONLY a raw JSON dictionary starting with {{ and ending with }}.

REPORT TO ANALYZE:
{report_text}
"""


def parse_response(response: str) -> tuple[dict[str, Any], bool, str]:
    """Parse and strictly validate a model response into the 12 binary targets.

    Returns:
        (result, is_clean, status) where:
        - result maps every target in TARGETS to 0, 1, or pd.NA.
        - is_clean is True only when all 12 expected keys are present with exact
          integer 0/1 values and no unexpected keys exist.
        - status is "ok" or a semicolon-delimited description of validation issues.
    """
    empty = {col: pd.NA for col in TARGETS}
    if not isinstance(response, str) or not response.strip():
        return empty, False, "no_brackets"

    # Ignore braces inside <thinking>...</thinking> reasoning text when closing tag is present.
    closing_tag = "</thinking>"
    tag_pos = response.lower().rfind(closing_tag)
    candidate = response[tag_pos + len(closing_tag) :] if tag_pos != -1 else response

    start_idx = candidate.find("{")
    if start_idx == -1:
        return empty, False, "no_brackets"

    try:
        parsed, _ = json.JSONDecoder().raw_decode(candidate, start_idx)
    except json.JSONDecodeError:
        return empty, False, "json_decode_error"

    if not isinstance(parsed, dict):
        return empty, False, "not_a_dict"

    unexpected = [k for k in parsed.keys() if k not in TARGETS]
    missing = [col for col in TARGETS if col not in parsed]
    invalid = [col for col in TARGETS if col in parsed and not _is_binary_int(parsed[col])]

    result = {
        col: int(parsed[col]) if (col in parsed and _is_binary_int(parsed[col])) else pd.NA
        for col in TARGETS
    }

    issues = []
    if unexpected:
        issues.append(f"unexpected_keys:{unexpected}")
    if missing:
        issues.append(f"missing_keys:{missing}")
    if invalid:
        issues.append(f"invalid_values:{invalid}")

    status = ";".join(issues) if issues else "ok"
    return result, len(issues) == 0, status


# QUALITY GATING & METRICS


def compute_gold_metrics(
    labeled_df: pd.DataFrame,
    gold_preds_df: pd.DataFrame,
    acc_threshold: float = 0.70,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Evaluate extracted pseudo-labels against the gold-labeled subset.

    Computes accuracy, precision, recall, F1, Cohen's kappa, and parse coverage
    per target. Targets with zero valid parses explicitly fail the gate rather
    than slipping past a NaN comparison.
    """
    metrics: dict[str, dict[str, Any]] = {}
    low_acc_targets: list[str] = []
    n_total = len(labeled_df)

    for col in TARGETS:
        gold_non_null = labeled_df[col].notna()
        mask = gold_preds_df[col].notna() & gold_non_null
        n_parsed = int(mask.sum())
        parse_rate = float(n_parsed / n_total) if n_total > 0 else 0.0
        support_pos = int((labeled_df.loc[gold_non_null, col].astype(int) == 1).sum())

        if n_parsed == 0:
            acc = prec = rec = f1 = 0.0
            kappa: float | None = None
            passed = False
        else:
            y_true = labeled_df.loc[mask, col].astype(int).to_numpy()
            y_pred = gold_preds_df.loc[mask, col].astype(int).to_numpy()
            acc = float((y_true == y_pred).mean())
            prec = float(precision_score(y_true, y_pred, zero_division=0))
            rec = float(recall_score(y_true, y_pred, zero_division=0))
            f1 = float(f1_score(y_true, y_pred, zero_division=0))
            if len(set(y_true.tolist()) | set(y_pred.tolist())) < 2:
                kappa = None
            else:
                kappa = float(cohen_kappa_score(y_true, y_pred))
            passed = bool(acc >= acc_threshold)

        metrics[col] = {
            "n_total": n_total,
            "n_parsed": n_parsed,
            "parse_rate": parse_rate,
            "support_pos": support_pos,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "cohen_kappa": kappa,
            "passed": passed,
        }
        if not passed:
            low_acc_targets.append(col)

    return metrics, low_acc_targets


# MODEL LOADING & SAFE BATCHED GENERATION


def _get_terminator_ids(tokenizer: Any) -> list[int]:
    """Collect valid stop token IDs without accidentally adding unk_token_id."""
    terminators: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(eos_id, int) and eos_id >= 0:
        terminators.append(eos_id)

    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id and eot_id not in terminators:
        terminators.append(eot_id)
    return terminators


def load_quantized_model(model_id: str = MODEL_ID):
    """Load a 4-bit NF4 quantized causal LM onto GPU 0."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit NF4 bitsandbytes inference.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    return tokenizer, model


def build_batch_prompts(tokenizer: Any, report_texts: list[str]) -> list[str]:
    """Format raw report strings using the model's chat template."""
    prompts = []
    for text in report_texts:
        messages = [
            {"role": "system", "content": "You are a precise medical data extraction AI."},
            {"role": "user", "content": build_prompt(text)},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return prompts


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or ("memory" in msg or "cuda" in msg)


def generate_safe_batch(
    model: Any,
    tokenizer: Any,
    valid_reports: list[str],
    terminators: list[int],
    max_new_tokens: int = 500,
) -> list[str]:
    """Generate deterministically for a batch, falling back to batch_size=1 on CUDA OOM."""
    try:
        prompts = build_batch_prompts(tokenizer, valid_reports)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                eos_token_id=terminators,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        del inputs, outputs
        torch.cuda.empty_cache()
        return decoded
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if not _is_cuda_oom(exc):
            raise
        logger.warning("CUDA OOM on batch of %d reports; retrying with batch_size=1.", len(valid_reports))
        torch.cuda.empty_cache()
        gc.collect()

        fallback: list[str] = []
        for report in valid_reports:
            try:
                single_prompt = build_batch_prompts(tokenizer, [report])
                single_input = tokenizer(single_prompt, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    single_out = model.generate(
                        **single_input,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=terminators,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                fallback.extend(
                    tokenizer.batch_decode(
                        single_out[:, single_input["input_ids"].shape[-1] :],
                        skip_special_tokens=True,
                    )
                )
                del single_input, single_out
            except (torch.cuda.OutOfMemoryError, RuntimeError) as single_exc:
                if not _is_cuda_oom(single_exc):
                    raise
                logger.error("Single-report CUDA OOM; recording empty response so batch continues.")
                fallback.append("")
            finally:
                torch.cuda.empty_cache()
                gc.collect()
        return fallback


def run_batched_extraction(
    df: pd.DataFrame,
    model: Any,
    tokenizer: Any,
    batch_size: int = 2,
    desc: str = "Extracting",
    max_new_tokens: int = 500,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run batched extraction across df['Report'] and return parsed rows with statuses."""
    all_preds: list[dict[str, Any]] = []
    all_statuses: list[str] = []
    reports = df["Report"].tolist()
    terminators = _get_terminator_ids(tokenizer)

    for i in tqdm(range(0, len(reports), batch_size), desc=desc):
        batch = reports[i : i + batch_size]
        valid_idx = [j for j, r in enumerate(batch) if pd.notna(r)]
        batch_results = [{col: pd.NA for col in TARGETS} for _ in batch]
        batch_status = ["missing_report" for _ in batch]

        if valid_idx:
            decoded = generate_safe_batch(
                model,
                tokenizer,
                [str(batch[j]) for j in valid_idx],
                terminators,
                max_new_tokens=max_new_tokens,
            )
            for j, resp in zip(valid_idx, decoded, strict=True):
                parsed, _, status = parse_response(resp)
                batch_results[j] = parsed
                batch_status[j] = status

        all_preds.extend(batch_results)
        all_statuses.extend(batch_status)
    return all_preds, all_statuses


def _summarize_statuses(statuses: list[str]) -> dict[str, int]:
    counts = Counter(statuses)
    return dict(counts.most_common())


# MAIN ENTRYPOINT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1: 4-bit Llama-3-8B Weak Supervision")
    parser.add_argument("--data-dir", required=True, help="Path to RSNA competition dataset")
    parser.add_argument("--model-id", default=MODEL_ID, help="Hugging Face causal LM identifier")
    parser.add_argument("--start", type=int, default=0, help="Start index for unlabeled slice")
    parser.add_argument("--end", type=int, default=None, help="End index for unlabeled slice")
    parser.add_argument("--batch-size", type=int, default=2, help="Inference batch size")
    parser.add_argument("--max-new-tokens", type=int, default=500, help="Max tokens generated per report")
    parser.add_argument("--acc-threshold", type=float, default=0.70, help="Gold accuracy gate threshold")
    parser.add_argument("--output", default="train_pseudo_labeled.csv", help="Output CSV path")
    parser.add_argument(
        "--metrics-output",
        default=None,
        help="Optional JSON path for gold metrics and parse summary (defaults to <output>.metrics.json)",
    )
    parser.add_argument(
        "--skip-gold-in-output",
        action="store_true",
        help="Write only extracted chunk rows to --output (avoids duplicating gold rows across chunks)",
    )
    args = parser.parse_args(argv)

    if args.start < 0:
        parser.error("--start must be >= 0")
    if args.end is not None and args.end <= args.start:
        parser.error("--end must be greater than --start")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if not (0.0 <= args.acc_threshold <= 1.0):
        parser.error("--acc-threshold must be between 0.0 and 1.0")
    return args


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    train_path = os.path.join(args.data_dir, "train.csv")
    train_df = pd.read_csv(train_path)
    required_cols = {"StudyInstanceUID", "Report", *TARGETS}
    missing_cols = sorted(required_cols - set(train_df.columns))
    if missing_cols:
        raise ValueError(f"train.csv is missing required columns: {missing_cols}")

    train_df["is_gold"] = train_df[TARGETS].notna().all(axis=1)
    labeled_df = train_df[train_df["is_gold"]].copy()
    unlabeled_df = train_df[~train_df["is_gold"]].copy()
    logger.info("Loaded %d studies (%d gold, %d unlabeled).", len(train_df), len(labeled_df), len(unlabeled_df))

    tokenizer, model = load_quantized_model(args.model_id)

    # Validate extraction on gold studies before gating pseudo-labels
    gold_preds, gold_statuses = run_batched_extraction(
        labeled_df,
        model,
        tokenizer,
        batch_size=args.batch_size,
        desc="Gold Validation",
        max_new_tokens=args.max_new_tokens,
    )
    gold_preds_df = pd.DataFrame(gold_preds, index=labeled_df.index)
    gold_metrics, low_acc_targets = compute_gold_metrics(labeled_df, gold_preds_df, args.acc_threshold)

    for col in TARGETS:
        m = gold_metrics[col]
        kappa_str = f"{m['cohen_kappa']:.3f}" if m["cohen_kappa"] is not None else "n/a"
        logger.info(
            "%-18s acc=%.2f%% f1=%.3f kappa=%s parsed=%d/%d (%s)",
            col,
            m["accuracy"] * 100.0,
            m["f1"],
            kappa_str,
            m["n_parsed"],
            m["n_total"],
            "KEEP" if m["passed"] else "DROP",
        )
    if low_acc_targets:
        logger.warning("Dropping targets below %.0f%% gold accuracy: %s", args.acc_threshold * 100, low_acc_targets)

    # Extract requested unlabeled chunk
    chunk_df = unlabeled_df.iloc[args.start : args.end].copy()
    preds, chunk_statuses = run_batched_extraction(
        chunk_df,
        model,
        tokenizer,
        batch_size=args.batch_size,
        desc="Unlabeled Extraction",
        max_new_tokens=args.max_new_tokens,
    )
    extracted_df = pd.DataFrame(preds, index=chunk_df.index)
    for col in low_acc_targets:
        extracted_df[col] = pd.NA

    chunk_df[TARGETS] = extracted_df[TARGETS]
    chunk_df["parse_status"] = chunk_statuses

    if args.skip_gold_in_output:
        final_df = chunk_df.sort_index()
    else:
        labeled_out = labeled_df.copy()
        labeled_out["parse_status"] = "gold"
        final_df = pd.concat([labeled_out, chunk_df]).sort_index()

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    final_df.to_csv(args.output, index=False)

    gold_status_counts = _summarize_statuses(gold_statuses)
    chunk_status_counts = _summarize_statuses(chunk_statuses)
    clean_chunk = chunk_status_counts.get("ok", 0)
    logger.info(
        "Saved %d rows to %s (chunk clean parses: %d/%d).",
        len(final_df),
        args.output,
        clean_chunk,
        len(chunk_df),
    )

    metrics_path = args.metrics_output or f"{os.path.splitext(args.output)[0]}.metrics.json"
    metrics_dir = os.path.dirname(metrics_path)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)
    summary = {
        "model_id": args.model_id,
        "acc_threshold": args.acc_threshold,
        "slice": {"start": args.start, "end": args.end, "count": len(chunk_df)},
        "dropped_targets": low_acc_targets,
        "gold_parse_statuses": gold_status_counts,
        "chunk_parse_statuses": chunk_status_counts,
        "gold_metrics": gold_metrics,
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Saved metrics summary to %s", metrics_path)


if __name__ == "__main__":
    main()
