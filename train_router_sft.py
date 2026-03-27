#!/usr/bin/env python3
"""
Router SFT training script inspired by the style/parameters used in
KVMemory/sum_attn_trainer5.py.

This script:
  * loads the processed router dataset (JSONL from prepare_sft_dataset.py)
  * tokenizes using Qwen's chat template
  * launches HuggingFace Trainer (Accelerate-compatible) with sensible defaults
    for 4×A100 training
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
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_PATH = Path("processed/router_train_4k.jsonl")
EVAL_PATH = Path("processed/router_eval.jsonl")
OUTPUT_DIR = Path("/mnt/tmp/training_res/router_sft_qwen2p5_1p5b_5k_5epoch")
RUN_NAME = "router_sft_qwen2p5_1p5_5k_5epoch"
MAX_SEQ_LENGTH = 16384
PER_DEVICE_BSZ = 4
GRAD_ACCUM = 2  # adjust according to GPU memory
MAP_NUM_PROC = 32  # parallel tokenization workers (set None to disable)
LEARNING_RATE = 5e-6
NUM_EPOCHS = 5
WARMUP_RATIO = 0.1
LOGGING_STEPS = 10
SAVE_STEPS = 500
EVAL_STEPS = 500
SEED = 42
# ----------------------------------------------------


def build_datasets(tokenizer) -> DatasetDict:
    data_files: Dict[str, str] = {
        "train": str(TRAIN_PATH),
        "validation": str(EVAL_PATH),
    }
    raw = load_dataset("json", data_files=data_files)

    def _tokenize(example):
        messages = example["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            raise ValueError("Each example must end with an assistant reasoning label.")

        context_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        response_text = messages[-1]["content"]
        if not response_text.endswith(tokenizer.eos_token):
            response_text = response_text + tokenizer.eos_token
        full_text = context_text + response_text

        tokenized = tokenizer(
            full_text,
            max_length=MAX_SEQ_LENGTH,
            truncation=True,
            padding=False,
        )
        context_ids = tokenizer(
            context_text,
            max_length=MAX_SEQ_LENGTH,
            truncation=True,
            padding=False,
        )["input_ids"]

        labels = [-100] * len(tokenized["input_ids"])
        start_idx = min(len(context_ids), len(labels))
        for idx in range(start_idx, len(labels)):
            labels[idx] = tokenized["input_ids"][idx]
        tokenized["labels"] = labels
        return tokenized

    return raw.map(
        _tokenize,
        remove_columns=raw["train"].column_names,
        num_proc=MAP_NUM_PROC,
        desc="Tokenizing router dataset",
    )


class RouterDataCollator:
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
    if not TRAIN_PATH.exists() or not EVAL_PATH.exists():
        raise FileNotFoundError("Processed router dataset not found. Run prepare_sft_dataset.py first.")

    os.environ.setdefault("WANDB_PROJECT", "router-sft")
    os.environ.setdefault("WANDB_WATCH", "false")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    datasets_tokenized = build_datasets(tokenizer)
    data_collator = RouterDataCollator(tokenizer=tokenizer)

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
        # save_steps=SAVE_STEPS,
        save_strategy="epoch",
        eval_strategy="epoch",
        # eval_steps=EVAL_STEPS,
        save_total_limit=2,
        do_eval=True,
        bf16=True,
        gradient_checkpointing=True,
        weight_decay=0.01,
        remove_unused_columns=False,
        seed=SEED
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets_tokenized["train"],
        eval_dataset=datasets_tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    # trainer.save_model()
    # metrics = trainer.evaluate()
    # trainer.log_metrics("eval", metrics)
    # trainer.save_metrics("eval", metrics)
    # trainer.save_state()


if __name__ == "__main__":
    main()
