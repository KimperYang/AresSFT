#!/usr/bin/env python3
"""
SFT training for router with chain-of-thought thinking supervision.

This script mirrors train_router_sft.py but trains on:
- thinking content (wrapped in Qwen <think> tags)
- final label prediction (low/medium/high)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

from datasets import DatasetDict, load_dataset
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


# --------- Configuration (adjust if needed) ---------
MODEL_NAME = "Qwen/Qwen3-1.7B"
TRAIN_PATH = Path("processed/router_train_cot_4k.jsonl")
EVAL_PATH = Path("processed/router_eval_cot.jsonl")
OUTPUT_DIR = Path("/mnt/tmp/training_res/router_thinking_sft_qwen3_1p7b_3epoch")
RUN_NAME = "router_thinking_sft_qwen3_1p7_3epoch"
MAX_SEQ_LENGTH = 16384
PER_DEVICE_BSZ = 4
GRAD_ACCUM = 2  # adjust according to GPU memory
MAP_NUM_PROC = 32  # parallel tokenization workers (set None to disable)
LEARNING_RATE = 5e-6
NUM_EPOCHS = 3
WARMUP_RATIO = 0.1
LOGGING_STEPS = 10
SAVE_STEPS = 500
EVAL_STEPS = 500
SEED = 42
# ----------------------------------------------------


def _strip_think_tags(text: str) -> str:
    stripped = (text or "").strip()
    if "<think>" in stripped or "</think>" in stripped:
        stripped = stripped.replace("<think>", "").replace("</think>", "").strip()
    return stripped


def build_response_text(thinking: str, label: str, eos_token: str) -> str:
    thinking_clean = _strip_think_tags(thinking)
    label_clean = (label or "").strip()
    response = f"<think>\n{thinking_clean}\n</think>\n\n{label_clean}"
    if not response.endswith(eos_token):
        response = response + eos_token
    return response


def build_datasets(tokenizer) -> DatasetDict:
    data_files: Dict[str, str] = {"train": str(TRAIN_PATH)}
    if EVAL_PATH.exists():
        data_files["validation"] = str(EVAL_PATH)

    raw = load_dataset("json", data_files=data_files)

    def _tokenize(example):
        messages = example["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            raise ValueError("Each example must end with an assistant reasoning label.")

        thinking = example.get("thinking")
        if thinking is None:
            raise ValueError("Each example must include 'thinking' content.")

        context_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        label_text = messages[-1]["content"]
        response_text = build_response_text(thinking, label_text, tokenizer.eos_token)

        context_ids = tokenizer(context_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]

        input_ids = context_ids + response_ids
        labels = [-100] * len(context_ids) + response_ids
        attention_mask = [1] * len(input_ids)

        if len(input_ids) > MAX_SEQ_LENGTH:
            input_ids = input_ids[:MAX_SEQ_LENGTH] 
            labels = labels[:MAX_SEQ_LENGTH]
            attention_mask = attention_mask[:MAX_SEQ_LENGTH]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return raw.map(
        _tokenize,
        remove_columns=raw["train"].column_names,
        num_proc=MAP_NUM_PROC,
        desc="Tokenizing router thinking dataset",
    )


class RouterThinkingDataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch):
        max_length = max(len(ex["input_ids"]) for ex in batch)
        if self.pad_to_multiple_of:
            remainder = max_length % self.pad_to_multiple_of
            if remainder:
                max_length += self.pad_to_multiple_of - remainder

        input_ids, labels, attention_masks = [], [], []
        for example in batch:
            ids = example["input_ids"]
            lbls = example["labels"]
            pad_len = max_length - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_len)
            attention_masks.append([1] * len(ids) + [0] * pad_len)
            labels.append(lbls + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError("Processed thinking dataset not found. Run generate_router_cot.py first.")
    if not EVAL_PATH.exists():
        print(f"Warning: {EVAL_PATH} not found; training without evaluation.")

    os.environ.setdefault("WANDB_PROJECT", "router-thinking-sft")
    os.environ.setdefault("WANDB_WATCH", "false")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("Setting pad_token to eos_token.")
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype="auto"
    )

    datasets_tokenized = build_datasets(tokenizer)
    data_collator = RouterThinkingDataCollator(tokenizer=tokenizer)

    do_eval = "validation" in datasets_tokenized
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        report_to="wandb",
        run_name=RUN_NAME,
        per_device_train_batch_size=PER_DEVICE_BSZ,
        per_device_eval_batch_size=PER_DEVICE_BSZ,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        logging_steps=LOGGING_STEPS,
        save_strategy="epoch",
        eval_strategy="epoch" if do_eval else "no",
        save_total_limit=2,
        do_eval=do_eval,
        bf16=True,
        gradient_checkpointing=True,
        weight_decay=0.01,
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets_tokenized["train"],
        eval_dataset=datasets_tokenized.get("validation"),
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()


if __name__ == "__main__":
    main()
