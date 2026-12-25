#!/usr/bin/env python3
"""KGQA inference using Transformers or batched vLLM, optionally with LoRA."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from prompts import (
    ALL_METHODS, METHOD_B0, METHOD_B1, METHOD_N1, METHOD_N2,
    FORMAT_HINTS, build_messages,
)
from retriever import (
    ExactTokenLinker, KGRetriever, PhraseMatchLinker,
    format_subgraph_as_bullets, format_triples_as_text,
)

_ANSWER_MARKER = re.compile(r"[Aa]nswer\s*[:：]\s*")
_PREFIX_PATTERNS = [
    re.compile(r"^\s*X\s*[:=]\s*", re.IGNORECASE),
    re.compile(r"^\s*X\s+is\s+", re.IGNORECASE),
    re.compile(r"^\s*[Tt]he\s+answer\s+is\s+", re.IGNORECASE),
    re.compile(r"^\s*[Aa]nswer\s*[:=]\s*", re.IGNORECASE),
    re.compile(r"^\s*[Ii]t\s+is\s+", re.IGNORECASE),
]


def load_items(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = []
    for it in raw:
        if "answers" in it:
            answers = [a for a in it["answers"] if a]
        elif "answer" in it:
            a = it["answer"]
            answers = [a] if a else []
        else:
            answers = []
        items.append({"question": it["question"], "answers": answers})
    return items


def load_kg(path: str, sep: str) -> List[Tuple[str, str, str]]:
    triples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split(sep)
            if len(parts) == 3:
                triples.append((parts[0], parts[1], parts[2]))
    return triples


def build_retriever(triples, linker_type: str, hops: int, max_triples: int) -> KGRetriever:
    entities = {s for s, _, _ in triples} | {o for _, _, o in triples}
    if linker_type == "exact":
        linker = ExactTokenLinker(entities)
    elif linker_type == "phrase":
        linker = PhraseMatchLinker(entities)
    else:
        raise ValueError(f"Unknown linker type: {linker_type}")
    return KGRetriever(triples, linker, max_hops=hops, max_triples=max_triples)


def pick_examples(train_items: Sequence[Dict], n: int) -> List[Tuple[str, str]]:
    examples = []
    for it in train_items:
        if not it["answers"]:
            continue
        examples.append((it["question"], it["answers"][0]))
        if len(examples) >= n:
            break
    return examples


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            print("  [warn] CUDA requested but not available; using CPU.")
            return "cpu"
        if ":" in requested:
            idx = int(requested.split(":")[1])
            if idx >= torch.cuda.device_count():
                print(f"  [warn] cuda:{idx} unavailable; using cuda:0")
                return "cuda:0"
    return requested


def _resolve_dtype(requested: str, device: str) -> torch.dtype:
    if requested == "auto":
        if device == "cpu":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bfloat16": torch.bfloat16, "float16": torch.float16,
            "float32": torch.float32}[requested]


def _can_use_accelerate() -> bool:
    try:
        import accelerate  # noqa: F401
        return True
    except ImportError:
        return False


def load_model(model_name: str, device: str = "auto", dtype: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = _resolve_device(device)
    resolved_dtype = _resolve_dtype(dtype, resolved_device)
    print(f"  device: {resolved_device}; dtype: {resolved_dtype}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    use_device_map = (_can_use_accelerate() and resolved_device.startswith("cuda")
                      and device in ("auto", "cuda"))
    kwargs = {"torch_dtype": resolved_dtype, "trust_remote_code": True}
    if use_device_map:
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not use_device_map:
        model.to(resolved_device)
    model.eval()
    return model, tokenizer


def load_vllm_model(model_name: str, args):
    try:
        from vllm import LLM
    except ImportError as exc:
        raise RuntimeError("vLLM is not installed. Install a compatible vllm package.") from exc
    kwargs = dict(
        model=model_name,
        tokenizer=model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype if args.dtype != "auto" else "auto",
        trust_remote_code=True,
        enable_lora=bool(args.adapter),
        max_model_len=args.max_model_len,
    )
    if args.adapter:
        kwargs["max_lora_rank"] = args.max_lora_rank
    llm = LLM(**kwargs)
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def _format_chat(tokenizer, system: str, user: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    return f"{system}\n\n{user}"


def generate_one(model, tokenizer, system: str, user: str,
                 max_new_tokens: int = 64) -> str:
    text = _format_chat(tokenizer, system, user)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    inputs = inputs.to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def _clean_candidate(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0]:
        s = s[1:-1].strip()
    s = s.rstrip(".").strip()
    for pat in _PREFIX_PATTERNS:
        s = pat.sub("", s).strip()
    return s.strip()


def extract_answer(raw: str) -> str:
    if not raw:
        return ""
    text = raw.replace("\\n", "\n")
    chunks = _ANSWER_MARKER.split(text)
    answer_chunks = chunks[1:]
    if not answer_chunks:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return _clean_candidate(lines[-1]) if lines else ""
    parts = []
    for chunk in answer_chunks:
        first = next((line.strip() for line in chunk.splitlines() if line.strip()), "")
        if first:
            cleaned = _clean_candidate(first)
            if cleaned:
                parts.append(cleaned)
    return "\n".join(parts)


def make_prompt_record(it: Dict, method: str, tokenizer, retriever,
                       examples, format_hint, save_prompts: bool):
    q = it["question"]
    seeds = []
    triples = []
    context = None
    if method in (METHOD_N1, METHOD_N2):
        r = retriever.retrieve(q)
        seeds = r["seeds"]
        triples = r["triples"]
        context = (format_triples_as_text(triples) if method == METHOD_N1
                   else format_subgraph_as_bullets(triples))
    system, user = build_messages(
        method, q, context=context, examples=examples, format_hint=format_hint,
    )
    prompt = _format_chat(tokenizer, system, user)
    record = {
        "question": q,
        "seeds": seeds,
        "n_triples_retrieved": len(triples),
        "retrieval_empty": not triples,
        "context": context if context is not None else "",
    }
    if save_prompts:
        record["prompt"] = f"SYSTEM:\n{system}\n\nUSER:\n{user}"
    return prompt, system, user, record


def run_inference(items: Sequence[Dict], model, tokenizer, method: str,
                  retriever=None, examples=None, max_new_tokens: int = 64,
                  log_every: int = 50, save_prompts: bool = False,
                  format_hint=None, backend: str = "transformers",
                  adapter: Optional[str] = None, batch_size: int = 128) -> List[Dict]:
    if method in (METHOD_N1, METHOD_N2) and retriever is None:
        raise ValueError(f"{method} requires a retriever")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    t_start = time.time()
    preds = []
    sampling = None
    lora_request = None
    if backend == "vllm":
        from vllm import SamplingParams
        sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        if adapter:
            from vllm.lora.request import LoRARequest
            lora_request = LoRARequest("kg_adapter", 1, os.path.abspath(adapter))

    chunk_size = batch_size if backend == "vllm" else 1
    for start in range(0, len(items), chunk_size):
        chunk = items[start:start + chunk_size]
        prepared = [make_prompt_record(it, method, tokenizer, retriever,
                                       examples, format_hint, save_prompts)
                    for it in chunk]
        t0 = time.time()
        if backend == "vllm":
            prompts = [p[0] for p in prepared]
            kwargs = {}
            if lora_request is not None:
                kwargs["lora_request"] = lora_request
            outputs = model.generate(prompts, sampling_params=sampling, **kwargs)
            raw_texts = [out.outputs[0].text for out in outputs]
        else:
            raw_texts = [generate_one(model, tokenizer, system, user, max_new_tokens)
                         for _, system, user, _ in prepared]
        dt = time.time() - t0
        if len(raw_texts) != len(prepared):
            raise RuntimeError("Backend returned an unexpected number of predictions")
        for (_, _, _, record), raw in zip(prepared, raw_texts):
            record.update({
                "prediction": extract_answer(raw),
                "raw": raw,
                "latency_s": dt if backend == "transformers" else None,
                "method": method,
            })
            preds.append(record)
        if log_every > 0 and (len(preds) // log_every > start // log_every):
            elapsed = time.time() - t_start
            print(f"  {len(preds)}/{len(items)} done ({elapsed:.1f}s, "
                  f"{len(preds)/elapsed:.2f} q/s)")
    total = time.time() - t_start
    print(f"Inference finished: {len(items)} items in {total:.1f}s "
          f"({len(items)/total:.2f} q/s)" if total > 0 else "No items to infer")
    if backend == "vllm":
        print("  [note] latency_s=null for vLLM batches; use overall throughput for timing")
    return preds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", required=True, choices=ALL_METHODS)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-prompts", action="store_true")
    p.add_argument("--format-hint", default="none", choices=["synthetic", "metaqa", "mortar", "none"])
    p.add_argument("--kg", default=None)
    p.add_argument("--kg-sep", default="tab", choices=["tab", "pipe"])
    p.add_argument("--linker", default="exact", choices=["exact", "phrase"])
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--max-triples", type=int, default=30)
    p.add_argument("--train-items", default=None)
    p.add_argument("--n-examples", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128,
                   help="Number of prompts per vLLM generate call")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-lora-rank", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading items from {args.items}")
    items = load_items(args.items)
    print(f"  {len(items)} items")
    format_hint = FORMAT_HINTS[args.format_hint]
    examples = None
    if args.method == METHOD_B1:
        if not args.train_items:
            print("Error: --method B1 requires --train-items", file=sys.stderr)
            sys.exit(2)
        examples = pick_examples(load_items(args.train_items), args.n_examples)
        if not examples:
            print("Error: no nonempty examples", file=sys.stderr)
            sys.exit(2)
        print(f"  Using {len(examples)} in-context examples")
    retriever = None
    if args.method in (METHOD_N1, METHOD_N2):
        if not args.kg:
            print(f"Error: --method {args.method} requires --kg", file=sys.stderr)
            sys.exit(2)
        sep = "\t" if args.kg_sep == "tab" else "|"
        triples = load_kg(args.kg, sep)
        print(f"  Loaded {len(triples)} KG triples")
        retriever = build_retriever(triples, args.linker, args.hops, args.max_triples)
        print(f"  retriever: linker={args.linker}, hops={args.hops}, max_triples={args.max_triples}")

    print(f"Loading model {args.model} with {args.backend}")
    if args.backend == "vllm":
        model, tokenizer = load_vllm_model(args.model, args)
    else:
        model, tokenizer = load_model(args.model, args.device, args.dtype)
        if args.adapter:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("--adapter requires peft") from exc
            model = PeftModel.from_pretrained(model, args.adapter)
            model.eval()

    start = time.time()
    preds = run_inference(
        items=items, model=model, tokenizer=tokenizer, method=args.method,
        retriever=retriever, examples=examples, max_new_tokens=args.max_new_tokens,
        log_every=args.log_every, save_prompts=args.save_prompts,
        format_hint=format_hint, backend=args.backend, adapter=args.adapter,
        batch_size=args.batch_size,
    )
    elapsed = time.time() - start
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(preds)} predictions to {args.out}")
    meta = {
        "items": args.items, "method": args.method, "model": args.model,
        "adapter": args.adapter, "backend": args.backend, "device": args.device,
        "dtype": args.dtype, "max_new_tokens": args.max_new_tokens,
        "kg": args.kg, "kg_sep": args.kg_sep, "linker": args.linker,
        "hops": args.hops, "max_triples": args.max_triples,
        "train_items": args.train_items, "n_examples": args.n_examples,
        "n_items": len(items), "format_hint": args.format_hint,
        "batch_size": args.batch_size, "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len, "max_lora_rank": args.max_lora_rank,
        "inference_wall_time_s": elapsed,
        "throughput_q_per_s": len(items) / elapsed if elapsed else None,
        "vllm_latency_note": "latency_s is null for batched vLLM inference" if args.backend == "vllm" else None,
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Wrote run metadata to {args.out}.meta.json")


if __name__ == "__main__":
    main()
