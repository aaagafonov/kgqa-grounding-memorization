#!/usr/bin/env python3
"""
Unified data layer for KG-grounded QA experiments.

Supports:
  - Synthetic-Rand (our generator)
  - MetaQA (1-hop / 2-hop / 3-hop, vanilla variant by default)

Both are converted to a common QAItem representation so that the
evaluation code does not care about the source.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Unified QA representation
# ---------------------------------------------------------------------------

@dataclass
class QAItem:
    question: str
    answers: List[str]
    hop: int
    direction: str          # "forward" | "inverse" | "unknown"
    source: str             # e.g. "synthetic-rand", "metaqa-1h"

    # Optional fields, mostly for synthetic / chain-aware evaluation.
    relation_chain: Optional[List[str]] = None
    chain_nodes: Optional[List[str]] = None
    start: Optional[str] = None             # forward only
    terminal: Optional[str] = None          # inverse only
    answer_is_unique: bool = True

    def to_json(self) -> dict:
        d = asdict(self)
        # Drop None-valued optional fields to keep files small.
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_synthetic(cls, d: dict, source: str = "synthetic-rand") -> "QAItem":
        return cls(
            question=d["question"],
            answers=[d["answer"]],
            hop=int(d["hop"]),
            direction=d["direction"],
            source=source,
            relation_chain=d.get("relation_chain"),
            chain_nodes=d.get("chain_nodes"),
            start=d.get("start"),
            terminal=d.get("terminal"),
            answer_is_unique=bool(d.get("answer_is_unique", True)),
        )

    @classmethod
    def from_metaqa(cls, question: str, answers: List[str],
                    hop: int, source: str) -> "QAItem":
        return cls(
            question=question,
            answers=answers,
            hop=hop,
            direction="forward",   # MetaQA questions are forward by construction
            source=source,
            answer_is_unique=(len(answers) == 1),
        )


# ---------------------------------------------------------------------------
# Synthetic-Rand
# ---------------------------------------------------------------------------

def load_synthetic(out_dir: str, split: str) -> List[QAItem]:
    """split in {train, val, test, unseen}."""
    path = os.path.join(out_dir, f"{split}.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [QAItem.from_synthetic(d) for d in raw]


def load_synthetic_kg(out_dir: str) -> List[Tuple[str, str, str]]:
    path = os.path.join(out_dir, "kg.tsv")
    triples: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            s, r, o = line.split("\t")
            triples.append((s, r, o))
    return triples


# ---------------------------------------------------------------------------
# MetaQA
# ---------------------------------------------------------------------------
#
# Standard MetaQA distribution layout (one of the common ones):
#
#   MetaQA/
#     kb.txt                       (shared KB)
#     1-hop/
#       vanilla/
#         train.txt  dev.txt  test.txt
#     2-hop/
#       vanilla/
#         train.txt  dev.txt  test.txt
#     3-hop/
#       vanilla/
#         train.txt  dev.txt  test.txt
#
# Some mirrors duplicate kb.txt under each hop directory. The loader below
# checks the top-level path first and falls back to the per-hop path.
#
# File formats:
#   kb.txt:    subject|relation|object       (one triple per line)
#   QA files:  question<TAB>answer1|answer2  (one QA per line)

METAQA_VARIANTS = ("vanilla", "ntm", "gen", "mem", "sp")


def _metaqa_kb_path(root: str, hop: int) -> str:
    top = os.path.join(root, "kb.txt")
    if os.path.exists(top):
        return top
    per_hop = os.path.join(root, f"{hop}-hop", "kb.txt")
    if os.path.exists(per_hop):
        return per_hop
    raise FileNotFoundError(
        f"MetaQA KB not found at {top} or {per_hop}"
    )


def load_metaqa_kb(root: str, hop: int = 1) -> List[Tuple[str, str, str]]:
    path = _metaqa_kb_path(root, hop)
    triples: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 3:
                continue
            triples.append(tuple(parts))  # type: ignore[arg-type]
    return triples


def load_metaqa_split(
    root: str,
    hop: int,
    split: str,
    variant: str = "vanilla",
) -> List[QAItem]:
    """split in {train, dev, test}."""
    if variant not in METAQA_VARIANTS:
        raise ValueError(f"Unknown MetaQA variant: {variant}")
    path = os.path.join(root, f"{hop}-hop", variant, f"qa_{split}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    source = f"metaqa-{hop}h"
    items: List[QAItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            q, ans = parts
            answers = [a for a in ans.split("|") if a]
            if not answers:
                continue
            items.append(QAItem.from_metaqa(q, answers, hop, source))
    return items


# ---------------------------------------------------------------------------
# Save / load in the unified format
# ---------------------------------------------------------------------------

def save_unified(items: Iterable[QAItem], path: str) -> None:
    data = [it.to_json() for it in items]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_unified(path: str) -> List[QAItem]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: List[QAItem] = []
    for d in raw:
        answers = d.get("answers") or [d.get("answer")]
        answers = [a for a in answers if a]
        out.append(QAItem(
            question=d["question"],
            answers=answers,
            hop=int(d["hop"]),
            direction=d.get("direction", "unknown"),
            source=d.get("source", "unknown"),
            relation_chain=d.get("relation_chain"),
            chain_nodes=d.get("chain_nodes"),
            start=d.get("start"),
            terminal=d.get("terminal"),
            answer_is_unique=bool(d.get("answer_is_unique", True)),
        ))
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_synthetic(out_dir: str) -> None:
    """Check that every synthetic QA is grounded in the KG."""
    kg = load_synthetic_kg(out_dir)
    fwd: Dict[Tuple[str, str], set] = defaultdict(set)
    for s, r, o in kg:
        fwd[(s, r)].add(o)

    for split in ("train", "val", "test", "unseen"):
        items = load_synthetic(out_dir, split)
        for it in items:
            if it.direction == "forward":
                # chain_nodes: s, ..., terminal
                nodes = it.chain_nodes
                rels = it.relation_chain
                assert nodes and rels, it.question
                assert len(nodes) == len(rels) + 1, it.question
                for i, r in enumerate(rels):
                    assert nodes[i + 1] in fwd[(nodes[i], r)], it.question
                assert it.answers[0] == nodes[-1], it.question
            else:
                # inverse: answer is start, terminal is the last node
                nodes = it.chain_nodes
                rels = it.relation_chain
                assert nodes and rels, it.question
                assert nodes[0] == it.answers[0], it.question
                assert nodes[-1] == it.terminal, it.question
                for i, r in enumerate(rels):
                    assert nodes[i + 1] in fwd[(nodes[i], r)], it.question
        print(f"  synthetic/{split}: {len(items)} items OK")


def validate_metaqa(root: str, hop: int, variant: str = "vanilla") -> None:
    kb = load_metaqa_kb(root, hop)
    fwd: Dict[Tuple[str, str], set] = defaultdict(set)
    for s, r, o in kb:
        fwd[(s, r)].add(o)

    for split in ("train", "dev", "test"):
        try:
            items = load_metaqa_split(root, hop, split, variant)
        except FileNotFoundError:
            continue
        # Basic sanity: number of items, non-empty answers.
        n_empty = sum(1 for it in items if not it.answers)
        print(f"  metaqa-{hop}h/{variant}/{split}: "
              f"{len(items)} items, {n_empty} empty answers")
        # We cannot check against the KB directly, since MetaQA questions
        # are natural language and entity linking is non-trivial. Full
        # grounding check belongs in the evaluation pipeline.


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--synthetic-dir", default="data/synthetic-rand")
    p.add_argument("--metaqa-root", default=None,
                   help="Path to the MetaQA root directory "
                        "(the one containing 1-hop/, 2-hop/, 3-hop/ and kb.txt)")
    p.add_argument("--metaqa-variant", default="vanilla",
                   choices=METAQA_VARIANTS)
    args = p.parse_args()

    print("Validating Synthetic-Rand...")
    if os.path.isdir(args.synthetic_dir):
        validate_synthetic(args.synthetic_dir)
    else:
        print(f"  skipped: {args.synthetic_dir} not found")

    if args.metaqa_root:
        print("Validating MetaQA...")
        for hop in (1, 2, 3):
            try:
                validate_metaqa(args.metaqa_root, hop, args.metaqa_variant)
            except FileNotFoundError as e:
                print(f"  metaqa-{hop}h: not found ({e})")
    else:
        print("MetaQA not validated (pass --metaqa-root to enable).")
