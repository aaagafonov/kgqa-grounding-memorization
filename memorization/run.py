"""Train and evaluate one-hop QA LoRA on Synthetic-Rand or Kinships."""
from __future__ import annotations

import argparse
from pathlib import Path

from runner import require_files, run_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["synthetic", "kinships"])
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--train-items", type=Path, default=None)
    p.add_argument("--val-items", type=Path, default=None)
    p.add_argument("--test-items", type=Path, default=None)
    p.add_argument("--kg", type=Path, default=None)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--gpu", default=None)
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--eval-strategy", choices=["steps", "epoch"], default=None)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--early-stopping-patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--inference-batch-size", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-inference", action="store_true", help="Evaluate existing prediction files; implies --skip-train.")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    synthetic = a.dataset == "synthetic"
    name = "synthetic-rand" if synthetic else "kinships"
    data = a.data_dir or Path("data/synthetic-rand" if synthetic else "data/kinship")
    train = a.train_items or data / "memorization-all/train.json"
    val = a.val_items or data / "memorization-all/val.json"
    test = a.test_items or data / ("test.json" if synthetic else "kinship-eval/test.json")
    kg = a.kg or data / "kg.tsv"
    out = a.output_dir or Path("artifacts/memorization") / name
    adapter = a.adapter or Path("adapters/memorization") / name
    hint = "synthetic" if synthetic else "none"
    epochs = a.epochs if a.epochs is not None else (5 if synthetic else 20)
    strategy = a.eval_strategy or ("steps" if synthetic else "epoch")
    skip_train = a.skip_train or a.skip_inference

    def launch(module, args, file):
        run_module(module, args, out / file, dry_run=a.dry_run, gpu=a.gpu)

    if not a.dry_run:
        require_files([train, test, kg] + ([] if skip_train else [val]))

    if not skip_train:
        launch("memorization.train", [
            "--train-items", train, "--val-items", val, "--model", a.model,
            "--output-dir", adapter, "--format-hint", hint, "--answer-mode", "all",
            "--epochs", epochs, "--eval-strategy", strategy, "--eval-steps", a.eval_steps,
            "--save-steps", a.save_steps, "--early-stopping-patience", a.early_stopping_patience,
            "--batch-size", a.batch_size, "--grad-accum", a.grad_accum,
            "--lr", a.lr, "--seed", a.seed, "--lora-rank", a.lora_rank,
            "--lora-alpha", a.lora_alpha, "--lora-dropout", a.lora_dropout,
            "--max-length", a.max_length,
        ], "train.log")

    if not a.dry_run and not a.skip_inference:
        require_files([adapter / "adapter_config.json"])
    for split, items in (("train", train), ("test", test)):
        pred = out / f"{split}_predictions.json"
        if not a.skip_inference:
            launch("inference", [
                "--items", items, "--out", pred, "--model", a.model,
                "--adapter", adapter, "--method", "B0_zero_shot",
                "--format-hint", hint, "--backend", a.backend,
                "--device", "cuda", "--dtype", "bfloat16",
                "--max-new-tokens", a.max_new_tokens, "--batch-size", a.inference_batch_size,
                "--max-lora-rank", a.lora_rank, "--max-model-len", a.max_model_len,
                "--gpu-memory-utilization", a.gpu_memory_utilization,
            ], f"{split}_inference.log")
        if not a.dry_run:
            require_files([pred])
        launch("memorization.evaluate", [
            "--items", items, "--predictions", pred, "--kg", kg, "--gold-source", "kg",
            "--summary-out", out / f"{split}_summary.json", "--out", out / f"{split}_report.json",
        ], f"{split}_evaluation.log")


if __name__ == "__main__":
    main()
