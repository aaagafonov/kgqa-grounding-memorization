"""Run the five grounding/control configurations on Synthetic-Rand or MetaQA."""
from __future__ import annotations

import argparse
from pathlib import Path

from runner import require_files, run_module

CONFIGS = (
    "zero_shot",
    "frozen_retrieval",
    "qa_adapted",
    "qa_adapted_retrieval",
    "retrieval_conditioned",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["synthetic", "metaqa"])
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--kg", type=Path, default=None)
    p.add_argument("--question-hops", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2],
                   help="MetaQA subsets to evaluate; ignored for Synthetic-Rand.")
    p.add_argument("--configurations", nargs="+", choices=CONFIGS, default=None)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/grounding"))
    p.add_argument("--adapters-dir", type=Path, default=Path("adapters/grounding"))
    p.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES override; otherwise inherit environment.")
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--early-stopping-patience", type=int, default=3)
    p.add_argument("--qa-max-length", type=int, default=1024)
    p.add_argument("--retrieval-max-length", type=int, default=2048)
    p.add_argument("--train-retrieval-hops", type=int, default=3)
    p.add_argument("--inference-retrieval-hops", type=int, default=2)
    p.add_argument("--max-triples", type=int, default=30)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--inference-batch-size", type=int, default=128)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print all commands without file/model access.")
    return p.parse_args()


def run_subset(a, hop=None):
    synthetic = a.dataset == "synthetic"
    data = a.data_dir or Path("data/synthetic-rand" if synthetic else "data/unified")
    if synthetic:
        name = "synthetic-rand"
        train, val, test = (data / f"{s}.json" for s in ("train", "val", "test"))
        kg = a.kg or data / "kg.tsv"
    else:
        name = f"metaqa-{hop}h"
        train, val, test = (data / f"{name}-{s}.json" for s in ("train", "dev", "test"))
        kg = a.kg or data / "metaqa-kb.tsv"
    out = a.output_dir / name
    adapters = a.adapters_dir / name
    qa_adapter = adapters / "qa_only"
    retrieval_adapter = adapters / "retrieval_conditioned"
    selected = list(dict.fromkeys(a.configurations or CONFIGS))
    # MetaQA 2-hop zero-shot was not reported in the paper. It can be requested explicitly.
    if not synthetic and hop == 2 and a.configurations is None:
        selected.remove("zero_shot")
    needs_qa = any(c in selected for c in ("qa_adapted", "qa_adapted_retrieval"))
    needs_retrieval = "retrieval_conditioned" in selected
    linker = "exact" if synthetic else "phrase"
    max_tokens = a.max_new_tokens or (64 if synthetic else 128)

    def launch(module, args, file):
        run_module(module, args, out / file, dry_run=a.dry_run, gpu=a.gpu)

    if not a.dry_run:
        required = [test, kg]
        if (needs_qa or needs_retrieval) and not a.skip_train:
            required += [train, val]
        require_files(required)

    train_args = [
        "--train-items", train, "--val-items", val, "--format-hint", a.dataset,
        "--model", a.model, "--epochs", a.epochs, "--lr", a.lr,
        "--batch-size", a.batch_size, "--grad-accum", a.grad_accum,
        "--lora-rank", a.lora_rank, "--lora-alpha", a.lora_alpha,
        "--lora-dropout", a.lora_dropout, "--seed", a.seed,
        "--eval-steps", a.eval_steps, "--save-steps", a.save_steps,
        "--early-stopping-patience", a.early_stopping_patience,
        "--answer-mode", "first",
    ]
    if needs_qa and not a.skip_train:
        launch("grounding.train_qa",
               [*train_args, "--output-dir", qa_adapter, "--max-length", a.qa_max_length],
               "train_qa_only.log")
    if needs_retrieval and not a.skip_train:
        launch("grounding.train_retrieval",
               [*train_args, "--output-dir", retrieval_adapter, "--max-length", a.retrieval_max_length,
                "--train-with-context", "--kg", kg, "--kg-sep", "tab", "--linker", linker,
                "--hops", a.train_retrieval_hops, "--max-triples", a.max_triples],
               "train_retrieval_conditioned.log")
    if not a.dry_run:
        require_files([adapter / "adapter_config.json"
                       for adapter, needed in ((qa_adapter, needs_qa), (retrieval_adapter, needs_retrieval))
                       if needed])
    for config in selected:
        uses_retrieval = config in ("frozen_retrieval", "qa_adapted_retrieval", "retrieval_conditioned")
        adapter = (qa_adapter if config in ("qa_adapted", "qa_adapted_retrieval")
                   else retrieval_adapter if config == "retrieval_conditioned" else None)
        predictions = out / f"predictions_{config}.json"
        report = out / f"report_{config}.json"
        args = [
            "--items", test, "--out", predictions, "--model", a.model,
            "--format-hint", a.dataset, "--backend", a.backend,
            "--device", "cuda", "--dtype", "bfloat16",
            "--method", "N1_rag_triples" if uses_retrieval else "B0_zero_shot",
            "--max-new-tokens", max_tokens, "--max-lora-rank", a.lora_rank,
            "--batch-size", a.inference_batch_size, "--max-model-len", a.max_model_len,
            "--gpu-memory-utilization", a.gpu_memory_utilization,
        ]
        if adapter:
            args += ["--adapter", adapter]
        if uses_retrieval:
            args += ["--kg", kg, "--kg-sep", "tab", "--linker", linker,
                     "--hops", a.inference_retrieval_hops, "--max-triples", a.max_triples]
        launch("inference", args, f"inference_{config}.log")
        launch("grounding.evaluate",
               ["--items", test, "--predictions", predictions, "--kg", kg, "--out", report],
               f"evaluate_{config}.log")


def main():
    a = parse_args()
    if a.dataset == "synthetic":
        run_subset(a)
    else:
        for hop in a.question_hops:
            run_subset(a, hop)


if __name__ == "__main__":
    main()
