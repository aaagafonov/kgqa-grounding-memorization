#!/usr/bin/env python3
"""Train a retrieval-conditioned LoRA adapter on questions and KG triples.

Only assistant-target tokens contribute to the causal language modeling loss.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from data import QAItem, load_unified
from inference import _format_chat
from prompts import FORMAT_HINTS, METHOD_B0, METHOD_N1, build_messages
from inference import load_kg, build_retriever
from retriever import format_triples_as_text


@dataclass
class TrainConfig:
    train_items: str
    val_items: str
    format_hint: str
    model: str
    output_dir: str
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: List[str]
    lr: float
    epochs: float
    batch_size: int
    grad_accum: int
    max_length: int
    warmup_ratio: float
    eval_steps: int
    save_steps: int
    logging_steps: int
    early_stopping_patience: int
    seed: int
    answer_mode: str
    gradient_checkpointing: bool
    max_train_items: int | None
    max_val_items: int | None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-items", required=True,
                   help="Training QA JSON (synthetic raw or unified JSON).")
    p.add_argument("--val-items", required=True,
                   help="Validation QA JSON (synthetic raw or unified JSON).")
    p.add_argument("--format-hint", required=True,
                   choices=["synthetic", "metaqa", "mortar", "none"])
    p.add_argument("--train-with-context", action="store_true")
    p.add_argument("--kg", default=None)
    p.add_argument("--kg-sep", choices=["tab", "pipe"], default="tab")
    p.add_argument("--linker", choices=["exact", "phrase"], default="exact")
    p.add_argument("--hops", type=int, default=3)
    p.add_argument("--max-triples", type=int, default=30)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--output-dir", required=True)

    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj",
                   help="Comma-separated LoRA target module names.")

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=4,
                   help="Per-device training batch size.")
    p.add_argument("--grad-accum", type=int, default=4,
                   help="Gradient accumulation steps (effective batch = batch-size * grad-accum).")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--early-stopping-patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--answer-mode", choices=["first", "all"], default="first",
        help=("For multi-answer MetaQA questions: train on the first gold entity "
              "(default, one target entity per QA pair) or emit one Answer: line per gold entity."),
    )
    p.add_argument("--max-train-items", type=int, default=None,
                   help="Optional deterministic prefix limit for smoke tests.")
    p.add_argument("--max-val-items", type=int, default=None,
                   help="Optional deterministic validation prefix limit for smoke tests.")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Path to a Trainer checkpoint, or 'latest' to use the newest checkpoint.",
    )
    return p.parse_args()


def set_seed_everywhere(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def answer_target(item: QAItem, mode: str) -> str:
    if not item.answers:
        raise ValueError(f"Item has no gold answers: {item.question!r}")
    if mode == "first":
        return f"Answer: {item.answers[0]}"
    return "\n".join(f"Answer: {a}" for a in item.answers)


class PeftQADataset(Dataset):
    """Tokenized SFT dataset with prompt labels masked to -100."""

    def __init__(
        self,
        items: Sequence[QAItem],
        tokenizer,
        format_hint: str,
        max_length: int,
        answer_mode: str,
        retriever=None,
    ) -> None:
        self.rows: List[Dict[str, List[int]]] = []
        hint = FORMAT_HINTS[format_hint]
        eos_id = tokenizer.eos_token_id

        n_truncated = 0
        for item in items:
            context = None
            if retriever is not None:
                context = format_triples_as_text(retriever.retrieve(item.question)["triples"])
            system, user = build_messages(
                METHOD_N1 if retriever is not None else METHOD_B0,
                item.question,
                context=context,
                examples=None,
                format_hint=hint,
            )
            prompt = _format_chat(tokenizer, system, user)
            target = answer_target(item, answer_mode)

            # Tokenize prompt exactly as the inference module does. Tokenize the target
            # separately so the prompt/target boundary is explicit and masking
            # cannot accidentally include user/system tokens in the loss.
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            target_ids = tokenizer(
                target,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            if eos_id is not None:
                target_ids = target_ids + [eos_id]

            # Preserve the whole answer whenever possible. If an example is too
            # long, truncate the left side of the prompt rather than the target.
            if len(target_ids) >= max_length:
                target_ids = target_ids[: max_length - 1]
                if eos_id is not None:
                    target_ids[-1] = eos_id
                prompt_ids = []
                n_truncated += 1
            elif len(prompt_ids) + len(target_ids) > max_length:
                keep_prompt = max_length - len(target_ids)
                prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []
                n_truncated += 1

            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + list(target_ids)
            attention_mask = [1] * len(input_ids)
            self.rows.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })

        if n_truncated:
            print(f"  [warn] truncated {n_truncated}/{len(items)} examples to max_length={max_length}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.rows[idx]


def make_training_args(args: argparse.Namespace, train_example_count: int) -> TrainingArguments:
    """Construct TrainingArguments across recent transformers API variants."""
    kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_strategy="steps",
        logging_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        bf16=True,
        fp16=False,
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    sig = inspect.signature(TrainingArguments.__init__)

    # transformers 4.x exposes warmup_ratio; transformers 5.x (e.g. 5.19)
    # exposes warmup_steps instead. Preserve the requested 3% warmup in both
    # APIs rather than silently dropping warmup.
    if "warmup_ratio" in sig.parameters:
        kwargs["warmup_ratio"] = args.warmup_ratio
    elif "warmup_steps" in sig.parameters:
        import math
        updates_per_epoch = math.ceil(
            train_example_count / max(1, args.batch_size * args.grad_accum)
        )
        total_update_steps = max(1, math.ceil(updates_per_epoch * args.epochs))
        kwargs["warmup_steps"] = max(1, round(total_update_steps * args.warmup_ratio))

    if "eval_strategy" in sig.parameters:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"
    return TrainingArguments(**kwargs)


def make_trainer(**kwargs) -> Trainer:
    """Handle tokenizer -> processing_class rename in newer transformers."""
    sig = inspect.signature(Trainer.__init__)
    tokenizer = kwargs.pop("tokenizer")
    if "processing_class" in sig.parameters:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    return Trainer(**kwargs)


def main() -> None:
    args = parse_args()
    set_seed_everywhere(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("Training expects a CUDA GPU; no CUDA device was detected.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe uses bf16, but the current CUDA device reports no bf16 support.")

    try:
        import peft
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as e:
        raise RuntimeError("PEFT is required. Install it with `pip install peft`.") from e

    os.makedirs(args.output_dir, exist_ok=True)
    target_modules = [x.strip() for x in args.target_modules.split(",") if x.strip()]

    config = TrainConfig(
        train_items=args.train_items,
        val_items=args.val_items,
        format_hint=args.format_hint,
        model=args.model,
        output_dir=args.output_dir,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        warmup_ratio=args.warmup_ratio,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        early_stopping_patience=args.early_stopping_patience,
        seed=args.seed,
        answer_mode=args.answer_mode,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        max_train_items=args.max_train_items,
        max_val_items=args.max_val_items,
    )

    print(f"Loading train items from {args.train_items}")
    train_items = load_unified(args.train_items)
    if args.max_train_items is not None:
        train_items = train_items[:args.max_train_items]
    print(f"  {len(train_items)} items")
    print(f"Loading validation items from {args.val_items}")
    val_items = load_unified(args.val_items)
    if args.max_val_items is not None:
        val_items = val_items[:args.max_val_items]
    print(f"  {len(val_items)} items")

    print(f"Loading tokenizer {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    retriever = None
    if args.train_with_context:
        if not args.kg:
            raise ValueError("--train-with-context requires --kg")
        triples = load_kg(args.kg, "\t" if args.kg_sep == "tab" else "|")
        if not triples:
            raise ValueError("No KG triples loaded")
        retriever = build_retriever(triples, args.linker, args.hops, args.max_triples)
        print(f"Context training: {len(triples)} triples; hops={args.hops}, max_triples={args.max_triples}")
    print("Building tokenized datasets")
    train_ds = PeftQADataset(
        train_items, tokenizer, args.format_hint, args.max_length, args.answer_mode, retriever,
    )
    val_ds = PeftQADataset(
        val_items, tokenizer, args.format_hint, args.max_length, args.answer_mode, retriever,
    )

    print(f"Loading base model {args.model} in bfloat16")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )
    training_args = make_training_args(args, len(train_ds))

    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience,
        ))

    trainer = make_trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )

    metadata = asdict(config)
    metadata.update({
        "train_with_context": args.train_with_context,
        "kg": args.kg,
        "kg_sep": args.kg_sep,
        "linker": args.linker,
        "hops": args.hops,
        "max_triples": args.max_triples,
    })
    metadata.update({
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "peft_version": peft.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "effective_batch_size": args.batch_size * args.grad_accum,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
    })
    with open(os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Starting training")
    t0 = time.time()
    
    from transformers.trainer_utils import get_last_checkpoint

    resume = args.resume_from_checkpoint
    
    if resume == "latest":
        resume = get_last_checkpoint(args.output_dir)
        if resume is None:
            raise FileNotFoundError(
                f"No checkpoint found in {args.output_dir}"
            )
    
    print(f"Resuming from: {resume}" if resume else "Starting from scratch")
    
    result = trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t0

    # PeftModel.save_pretrained stores adapter weights/config, not a full copy
    # of the base model. Save tokenizer alongside it for reproducibility.
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_state()

    metrics = dict(result.metrics)
    metrics["wall_time_s"] = train_seconds
    metrics["wall_time_gpu_h"] = train_seconds / 3600.0
    metrics["best_metric"] = trainer.state.best_metric
    metrics["best_model_checkpoint"] = trainer.state.best_model_checkpoint
    if torch.cuda.is_available():
        metrics["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
        metrics["max_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()

    with open(os.path.join(args.output_dir, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Training finished in {train_seconds/3600.0:.2f} GPU-h (wall-clock on one GPU)")
    print(f"Adapter saved to {args.output_dir}")
    print(f"Best eval loss: {trainer.state.best_metric}")


if __name__ == "__main__":
    main()
