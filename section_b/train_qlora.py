"""QLoRA / fp16 LoRA fine-tuning script for Section B (T4 16GB and 4GB CUDA compatible)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

SECTION_B_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SECTION_B_DIR))
load_dotenv(SECTION_B_DIR.parent / ".env", override=False)
load_dotenv(SECTION_B_DIR / ".env", override=False)

import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from predict import SYSTEM_PROMPT


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_tokenized_dataset(rows: list[dict], tokenizer, max_length: int = 512) -> Dataset:
    def encode(row: dict) -> dict:
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["input"]},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
        target_text = json.dumps(row["output"], ensure_ascii=False) + tokenizer.eos_token

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + target_ids)[:max_length]
        labels = ([-100] * len(prompt_ids) + target_ids)[:max_length]
        attention_mask = [1] * len(input_ids)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    encoded = [encode(r) for r in rows]
    return Dataset.from_list(encoded)


def save_loss_curve(log_history: list[dict], out_path: Path) -> None:
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []
    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    plt.figure(figsize=(8, 4.5), dpi=150)
    if train_steps:
        plt.plot(train_steps, train_losses, label="Train Loss", linewidth=1.8)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, "o--", label="Validation Loss", linewidth=1.8)
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Section B: QLoRA Fine-Tuning Loss Curve (fp16)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SLM with QLoRA (fp16) for GST invoice extraction.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-file", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lora_adapter"))
    parser.add_argument("--loss-curve", type=Path, default=Path("loss_curve.png"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=640)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--hf-repo", default="")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = (not args.no_4bit) and torch.cuda.is_available()
    model_kwargs = {"dtype": torch.float16, "device_map": "auto"}
    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = build_tokenized_dataset(load_jsonl(args.train_file), tokenizer, args.max_length)
    val_ds = build_tokenized_dataset(load_jsonl(args.val_file), tokenizer, args.max_length)

    train_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(2, args.batch_size),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=(not use_4bit) and torch.cuda.is_available(),
        bf16=False,  # T4 requires fp16, not bf16 (4-bit compute uses fp16 directly)
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=30,
        save_strategy="no",
        report_to="none",
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt")
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    save_loss_curve(trainer.state.log_history, args.loss_curve)
    (args.output_dir / "train_log.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
    )
    print(f"Saved LoRA adapter to {args.output_dir} and loss curve to {args.loss_curve}")

    repo_id = args.hf_repo or os.environ.get("HF_REPO_ID", "")
    if (args.push_to_hub or args.hf_repo) and repo_id:
        token = os.environ.get("HF_TOKEN")
        model.push_to_hub(repo_id, token=token)
        tokenizer.push_to_hub(repo_id, token=token)
        print(f"Pushed adapter and tokenizer to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
