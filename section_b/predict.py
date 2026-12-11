"""Inference CLI for Section B: python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = (
    "You are an expert Indian GST invoice header parser. "
    "Extract exactly these 6 JSON keys from the noisy Hindi/English invoice header text: "
    "doc_type (tax_invoice|proforma_invoice|credit_note|debit_note|delivery_challan|bill_of_supply), "
    "payment_mode (neft|rtgs|upi|cheque|cash|credit|null), "
    "vendor_name (string|null), gstin (string|null), invoice_date (YYYY-MM-DD|null), total_inr (number|null). "
    "Use null if a field is missing or illegible. Return ONLY valid JSON."
)

ALLOWED_DOC_TYPES = {
    "tax_invoice",
    "proforma_invoice",
    "credit_note",
    "debit_note",
    "delivery_challan",
    "bill_of_supply",
}
ALLOWED_PAYMENT_MODES = {"neft", "rtgs", "upi", "cheque", "cash", "credit"}
TARGET_FIELDS = ("doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr")


def format_prompt(tokenizer: Any, invoice_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": invoice_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def parse_model_json(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed output is not a JSON object")

    out: dict[str, Any] = {}
    for k in TARGET_FIELDS:
        val = parsed.get(k, None)
        if isinstance(val, str) and val.strip().lower() in {"", "null", "none", "n/a"}:
            val = None
        if k == "doc_type" and isinstance(val, str):
            norm = val.strip().lower().replace(" ", "_")
            val = norm if norm in ALLOWED_DOC_TYPES else val
        elif k == "payment_mode" and isinstance(val, str):
            norm = val.strip().lower()
            val = norm if norm in ALLOWED_PAYMENT_MODES else val
        elif k == "total_inr" and val is not None:
            if isinstance(val, str):
                m = re.search(r"\d[\d,]*(?:\.\d+)?", val)
                num_str = m.group(0).replace(",", "") if m else ""
                val = round(float(num_str), 2) if num_str else None
            elif isinstance(val, (int, float)):
                val = round(float(val), 2)
        elif k == "gstin" and isinstance(val, str):
            val = val.strip().upper()
        out[k] = val
    return out


def load_model_and_tokenizer(model_dir: str, use_4bit: bool = False):
    is_adapter = False
    base_name = model_dir
    local_cfg = Path(model_dir) / "adapter_config.json"
    if local_cfg.exists():
        is_adapter = True
        base_name = json.loads(local_cfg.read_text(encoding="utf-8"))["base_model_name_or_path"]
    else:
        try:
            peft_cfg = PeftConfig.from_pretrained(model_dir)
            is_adapter = True
            base_name = peft_cfg.base_model_name_or_path
        except Exception:
            is_adapter = False

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    tok = AutoTokenizer.from_pretrained(model_dir if not is_adapter else base_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if has_cuda:
        model_kwargs["device_map"] = "auto"
    if use_4bit and has_cuda:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(base_name, **model_kwargs)
    if is_adapter:
        model = PeftModel.from_pretrained(model, model_dir)
    model.eval()
    return model, tok


def run_predict(
    model_dir: str,
    input_path: Path,
    output_path: Path,
    max_new_tokens: int = 192,
    use_4bit: bool = False,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in input_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, tok = load_model_and_tokenizer(model_dir, use_4bit=use_4bit)
    tok.padding_side = "left"
    device = next(model.parameters()).device

    preds: list[dict[str, Any]] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(rows), bs):
        batch = rows[start : start + bs]
        prompts = [format_prompt(tok, r["input"]) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for idx, row in enumerate(batch):
            new_tokens = gen[idx][prompt_len:]
            raw = tok.decode(new_tokens, skip_special_tokens=True)
            try:
                parsed = parse_model_json(raw)
            except Exception:
                parsed = {"_raw_error": raw[:300]}
            preds.append({"id": row["id"], "output": parsed})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict GST invoice JSON using base or LoRA-tuned SLM.")
    parser.add_argument("--model-dir", required=True, help="Local folder or Hugging Face repo ID.")
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL path.")
    parser.add_argument("--output", required=True, type=Path, help="Output predictions JSONL path.")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    preds = run_predict(args.model_dir, args.input, args.output, args.max_new_tokens, args.use_4bit, args.batch_size)
    print(f"Wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
