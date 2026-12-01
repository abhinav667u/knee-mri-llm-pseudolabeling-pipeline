import argparse
import gc
import json
import os
import pandas as pd
import torch
from huggingface_hub import login
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, logging

logging.set_verbosity_error()

TARGETS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA",
    "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's",
    "Contusion", "Fracture",
]
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"


# ============================================================
# PROMPT & RESPONSE PARSING
# ============================================================

def build_prompt(report_text: str) -> str:
    return f"""You are an expert musculoskeletal radiologist performing a STRICT information-extraction task from a knee MRI report.

Extract the status of exactly these 12 targets:
1. ACL, 2. MCL, 3. Medial Meniscus, 4. Lateral Meniscus, 5. Medial OA, 6. Lateral OA, 7. PF OA, 8. Effusion, 9. Synovitis, 10. Baker's, 11. Contusion, 12. Fracture

CORE EXTRACTION RULES:
1. MULTILINGUAL: Translate non-English reports internally before extracting.
2. ABSENCE FROM SILENCE: If a condition is not mentioned, output 0.
3. NEGATION: Output 0 for "intact", "normal", "preserved", "unremarkable", "not torn", or "no [condition]".
4. MENISCUS & OA: Evaluate Medial and Lateral separately.
5. SYNOVITIS vs EFFUSION: Do not infer synovitis from effusion alone.
6. EXACT KEYS: Use the exact 12 keys character-for-character.

OUTPUT FORMAT:
Step 1: Write a 2-3 sentence analysis inside <thinking> ... </thinking> tags.
Step 2: Return ONLY a raw JSON dictionary starting with {{ and ending with }}.

REPORT TO ANALYZE:
{report_text}
"""


def parse_response(response: str):
    try:
        start_idx = response.find("{")
        end_idx = response.rfind("}")
        if start_idx == -1 or end_idx == -1:
            return {col: pd.NA for col in TARGETS}, False, "no_brackets"

        parsed = json.loads(response[start_idx:end_idx + 1])
        unexpected = [k for k in parsed.keys() if k not in TARGETS]
        result = {col: parsed.get(col, pd.NA) for col in TARGETS}
        status = f"unexpected_keys:{unexpected}" if unexpected else "ok"
        return result, len(unexpected) == 0, status
    except json.JSONDecodeError:
        return {col: pd.NA for col in TARGETS}, False, "json_decode_error"


# ============================================================
# MODEL LOADING & SAFE BATCHED GENERATION
# ============================================================

def load_quantized_model(model_id: str = MODEL_ID):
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
        model_id, quantization_config=bnb_config, device_map={"": 0}
    )
    return tokenizer, model


def build_batch_prompts(tokenizer, report_texts):
    prompts = []
    for text in report_texts:
        messages = [
            {"role": "system", "content": "You are a precise medical data extraction AI."},
            {"role": "user", "content": build_prompt(text)},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return prompts


def generate_safe_batch(model, tokenizer, valid_reports, terminators):
    try:
        prompts = build_batch_prompts(tokenizer, valid_reports)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=500, eos_token_id=terminators,
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        del inputs, outputs
        torch.cuda.empty_cache()
        return decoded
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "memory" not in str(exc).lower() and "cuda" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        gc.collect()
        fallback = []
        for report in valid_reports:
            single_input = tokenizer(build_batch_prompts(tokenizer, [report]), return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                single_out = model.generate(
                    **single_input, max_new_tokens=500, eos_token_id=terminators,
                    do_sample=False, pad_token_id=tokenizer.pad_token_id,
                )
            fallback.extend(tokenizer.batch_decode(single_out[:, single_input["input_ids"].shape[-1]:], skip_special_tokens=True))
            del single_input, single_out
            torch.cuda.empty_cache()
            gc.collect()
        return fallback


def run_batched_extraction(df, model, tokenizer, batch_size=2, desc="Extracting"):
    all_preds, all_statuses = [], []
    reports = df["Report"].tolist()
    terminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]

    for i in tqdm(range(0, len(reports), batch_size), desc=desc):
        batch = reports[i:i + batch_size]
        valid_idx = [j for j, r in enumerate(batch) if pd.notna(r)]
        batch_results = [{col: pd.NA for col in TARGETS} for _ in batch]
        batch_status = ["missing_report" for _ in batch]

        if valid_idx:
            decoded = generate_safe_batch(model, tokenizer, [batch[j] for j in valid_idx], terminators)
            for j, resp in zip(valid_idx, decoded):
                parsed, _, status = parse_response(resp)
                batch_results[j] = parsed
                batch_status[j] = status

        all_preds.extend(batch_results)
        all_statuses.extend(batch_status)
    return all_preds, all_statuses


# ============================================================
# MAIN ENTRYPOINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Phase 1: 4-bit Llama-3-8B Weak Supervision")
    parser.add_argument("--data-dir", required=True, help="Path to RSNA competition dataset")
    parser.add_argument("--start", type=int, default=0, help="Start index for unlabeled slice")
    parser.add_argument("--end", type=int, default=None, help="End index for unlabeled slice")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--acc-threshold", type=float, default=0.70)
    parser.add_argument("--output", default="train_pseudo_labeled.csv")
    args = parser.parse_args()

    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    train_df["is_gold"] = train_df[TARGETS].notna().all(axis=1)
    labeled_df = train_df[train_df["is_gold"]].copy()
    unlabeled_df = train_df[~train_df["is_gold"]].copy()

    tokenizer, model = load_quantized_model()

    # Validate on gold studies
    gold_preds, _ = run_batched_extraction(labeled_df, model, tokenizer, args.batch_size, "Gold Validation")
    gold_preds_df = pd.DataFrame(gold_preds, index=labeled_df.index)

    low_acc_targets = []
    for col in TARGETS:
        mask = gold_preds_df[col].notna() & labeled_df[col].notna()
        acc = (gold_preds_df.loc[mask, col].astype(float) == labeled_df.loc[mask, col].astype(float)).mean()
        print(f"{col:<20}: {acc:.2%}")
        if acc < args.acc_threshold:
            low_acc_targets.append(col)

    # Extract unlabeled chunk
    chunk_df = unlabeled_df.iloc[args.start:args.end].copy()
    preds, _ = run_batched_extraction(chunk_df, model, tokenizer, args.batch_size, "Unlabeled Extraction")
    extracted_df = pd.DataFrame(preds, index=chunk_df.index)
    for col in low_acc_targets:
        extracted_df[col] = pd.NA

    chunk_df[TARGETS] = extracted_df[TARGETS]
    final_df = pd.concat([labeled_df, chunk_df]).sort_index()
    final_df.to_csv(args.output, index=False)
    print(f"Saved {len(final_df)} rows to {args.output}")


if __name__ == "__main__":
    main()
