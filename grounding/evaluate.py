#!/usr/bin/env python3
"""
Evaluation for KG-grounded QA.

Inputs:
  - QAItems (gold): list of dicts with keys question, answers, hop,
    direction, source; optional relation_chain / terminal for inverse.
  - predictions: aligned list of dicts with keys question, prediction.

Metrics:
  - accuracy  : exact match; for inverse with chain, validity check.
  - faithfulness : fraction of predictions grounded in the KG.
  - breakdowns by hop, direction, source.

Also provides `check_prediction` used both in batch and interactively.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")

def normalize(s: str) -> str:
    if s is None:
        return ""
    s = s.lower().strip()
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s)
    return s.strip()


# ---------------------------------------------------------------------------
# KG index for chain-checking
# ---------------------------------------------------------------------------

class KGIndex:
    """Forward index (s, r) -> set of objects, used for chain validation."""

    def __init__(self, triples: Iterable[Tuple[str, str, str]]):
        self.fwd: Dict[Tuple[str, str], set] = defaultdict(set)
        self.entities: set = set()
        for s, r, o in triples:
            self.fwd[(s, r)].add(o)
            self.entities.add(s)
            self.entities.add(o)

    def is_valid_inverse(
        self,
        pred: str,
        relation_chain: List[str],
        terminal: str,
    ) -> bool:
        """
        True if there exists a chain pred -R1-> ? -R2-> ... -Rh-> terminal.
        """
        if not pred or not relation_chain:
            return False
        frontier = {pred}
        for r in relation_chain[:-1]:
            nxt = set()
            for node in frontier:
                nxt |= self.fwd.get((node, r), set())
            frontier = nxt
            if not frontier:
                return False
        last_r = relation_chain[-1]
        return any(
            terminal in self.fwd.get((node, last_r), set())
            for node in frontier
        )


# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------

# Minimum length, in characters, for a string to participate in
# substring matching. Below this threshold, coincidental matches
# become likely (e.g. short identifiers, common abbreviations).
_SUBSTRING_MIN_LEN = 4

def _substring_match(pred_n: str, gold: Set[str]) -> bool:
    """
    True if any gold entity appears as a whole-word substring of the
    prediction. Both the prediction and the gold entity must be at
    least _SUBSTRING_MIN_LEN characters long, and the match must fall
    on word boundaries to avoid 'attack' matching 'attackers'.
    """
    if len(pred_n) < _SUBSTRING_MIN_LEN:
        return False
    for g in gold:
        if len(g) < _SUBSTRING_MIN_LEN:
            continue
        pattern = r"\b" + re.escape(g) + r"\b"
        if re.search(pattern, pred_n):
            return True
    return False


def _strict_match(pred_raw: str, gold_norm: set) -> bool:
    """
    Strict EM: True if any candidate in the raw prediction exactly
    matches any gold entity after normalization.

    Splitting is done at the raw level (before normalization) because
    normalization strips punctuation; a comma-separated list of
    answers would otherwise become one unbreakable string.

    Two-pass logic:
      1. Split the raw prediction on newlines. Each newline piece
         normalizes independently and may match a gold entity.
      2. For a newline piece that does not match as a whole, split it
         further on commas and semicolons. This preserves entities
         like "Me, Myself & Irene" (checked whole first) while still
         letting "Ice Princess, The Scribbler" match.
    """
    for piece in pred_raw.split("\n"):
        piece = piece.strip()
        if not piece:
            continue
        if normalize(piece) in gold_norm:
            return True
        if "," in piece or ";" in piece:
            for sub in re.split(r"[,;]", piece):
                sub = sub.strip()
                if sub and normalize(sub) in gold_norm:
                    return True
    return False


def check_prediction(
    pred: str,
    item: dict,
    kg: Optional[KGIndex] = None,
) -> bool:
    """
    A prediction is correct if:

      - forward, symbolic answers: normalised exact match against gold;
      - forward, natural-language answers: normalised exact match, or
        a whole-word substring match when the gold entity is long
        enough to make accidental matches unlikely (this handles cases
        where the model embeds the answer in a sentence, as on MetaQA);
      - inverse with chain, terminal, and KG index: chain-validity check;
      - inverse without chain info: fallback to gold answer set, with
        the same substring-matching rule as forward.

    `pred` is the raw model output (or the extracted answer, which may
    contain several newline-separated candidates); strict matching
    splits it at the raw level to preserve comma-containing entities.
    """
    if not pred:
        return False

    pred_n = normalize(pred)
    direction = item.get("direction", "forward")
    gold = {normalize(a) for a in item["answers"]}

    if direction == "forward" or not item.get("relation_chain"):
        if _strict_match(pred, gold):
            return True
        return _substring_match(pred_n, gold)

    # inverse path
    chain = item.get("relation_chain")
    terminal = item.get("terminal")
    if kg is not None and chain and terminal:
        # The chain validator operates on a single candidate entity.
        # Try each newline-separated candidate: if any of them is a
        # valid start of the requested chain, the answer is correct.
        for cand in pred.split("\n"):
            cand = cand.strip()
            if cand and kg.is_valid_inverse(cand, chain, terminal):
                return True
        return False

    if _strict_match(pred, gold):
        return True
    return _substring_match(pred_n, gold)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def evaluate(
    items: List[dict],
    predictions: List[dict],
    kg: Optional[KGIndex] = None,
) -> Dict:
    if len(items) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(items)} items vs "
            f"{len(predictions)} predictions"
        )

    rows: List[dict] = []
    for item, pred in zip(items, predictions):
        if pred.get("question") != item["question"]:
            raise ValueError(
                "Predictions are not aligned with items; "
                "check question order."
            )
        correct = check_prediction(pred.get("prediction", ""), item, kg)
        rows.append({
            "question": item["question"],
            "gold": item["answers"],
            "pred": pred.get("prediction", ""),
            "correct": correct,
            "hop": item.get("hop"),
            "direction": item.get("direction", "forward"),
            "source": item.get("source"),
            "answer_is_unique": item.get("answer_is_unique", True),
        })

    summary = {
        "n": len(rows),
        "accuracy": _mean(r["correct"] for r in rows),
        "by_hop": _group_mean(rows, "hop"),
        "by_direction": _group_mean(rows, "direction"),
        "by_source": _group_mean(rows, "source"),
    }

    def _strict_match_record(r: dict) -> bool:
        return _strict_match(r["pred"], {normalize(g) for g in r["gold"]})

    summary["accuracy_strict_em"] = _mean(_strict_match_record(r) for r in rows)

    # Accuracy on unique-only inverse questions.
    # For these, chain-validity and strict EM coincide by construction,
    # because the last edge of the chain has exactly one predecessor.
    inv_unique = [r for r in rows
                  if r["direction"] == "inverse" and r["answer_is_unique"]]
    if inv_unique:
        summary["accuracy_inverse_unique"] = _mean(r["correct"] for r in inv_unique)

    # Strict EM on the full inverse subset (including non-unique),
    # reported alongside chain-valid accuracy to quantify the
    # "ambiguity bonus" from accepting alternative valid starts.
    inv_all = [r for r in rows if r["direction"] == "inverse"]
    if inv_all:
        summary["accuracy_inverse_strict_em"] = _mean(
            _strict_match_record(r) for r in inv_all
        )

    return {"summary": summary, "rows": rows}


def _build_entity_index(kg_norm: set) -> Dict[str, List[str]]:
    """
    Group KG entities by their first token. Used by _is_grounded to
    avoid scanning the full entity set for every prediction.
    """
    index: Dict[str, List[str]] = defaultdict(list)
    for e in kg_norm:
        if len(e) < _SUBSTRING_MIN_LEN:
            continue
        first = e.split()[0] if e.split() else ""
        if first:
            index[first].append(e)
    return index


def compute_faithfulness(
    rows: List[dict],
    kg_entities: set,
    log_every: int = 1000,
) -> Dict:
    """
    A prediction is 'grounded' if it exactly matches a KG entity, or if
    it contains a KG entity as a whole-word substring. The latter case
    matters for natural-language answers (MetaQA), where the model
    embeds the entity in a sentence.

    We report:
      - grounded_rate:            fraction of grounded predictions;
      - hallucination_rate_on_incorrect: fraction of incorrect
        predictions that are not grounded at all.
    """
    kg_norm = {normalize(e) for e in kg_entities}
    entity_index = _build_entity_index(kg_norm)

    def _is_grounded(pred: str) -> bool:
        # A prediction may contain several newline-separated
        # candidates; the answer is grounded if at least one of them
        # matches a KG entity.
        for line in pred.split("\n"):
            line = line.strip()
            if not line:
                continue
            pred_n = normalize(line)
            if not pred_n:
                continue
            if pred_n in kg_norm:
                return True
            if len(pred_n) < _SUBSTRING_MIN_LEN:
                continue
            padded = " " + pred_n + " "
            candidates: set = set()
            for w in pred_n.split():
                candidates.update(entity_index.get(w, ()))
            for g in candidates:
                if f" {g} " in padded:
                    return True
        return False

    grounded: List[bool] = []
    for i, r in enumerate(rows):
        grounded.append(_is_grounded(r["pred"]))
        if log_every and (i + 1) % log_every == 0:
            print(f"  faithfulness: {i+1}/{len(rows)}", flush=True)

    incorrect = [r for r in rows if not r["correct"]]
    hallucinated = [_is_grounded(r["pred"]) is False for r in incorrect]

    return {
        "grounded_rate": _mean(grounded),
        "hallucination_rate_on_incorrect": (
            _mean(hallucinated) if incorrect else 0.0
        ),
        "n_incorrect": len(incorrect),
    }

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _group_mean(rows: List[dict], key: str) -> Dict:
    buckets: Dict = defaultdict(list)
    for r in rows:
        buckets[r.get(key)].append(r["correct"])
    return {k: _mean(v) for k, v in buckets.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_item(raw: dict) -> dict:
    """
    Accept either the synthetic format
        {"question", "answer", "hop", "direction", ...}
    or the unified format
        {"question", "answers": [...], "hop", "direction", ...}
    and return a dict guaranteed to have `answers: List[str]`.
    """
    if "answers" in raw:
        answers = [a for a in raw["answers"] if a]
    elif "answer" in raw:
        a = raw["answer"]
        if a is None or a == "":
            answers = []
        else:
            answers = [a]
    else:
        answers = []

    out = dict(raw)
    out["answers"] = answers
    # default direction for sources that don't have it
    out.setdefault("direction", "forward")
    return out

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--items", required=True,
                   help="Path to the gold QA JSON file "
                        "(synthetic or unified format).")
    p.add_argument("--predictions", required=True)
    p.add_argument("--kg", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    items_raw = _load_json(args.items)
    items = [normalize_item(it) for it in items_raw]
    preds = _load_json(args.predictions)

    kg = None
    kg_entities = set()
    if args.kg:
        triples = []
        with open(args.kg, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                s, r, o = line.split("\t")
                triples.append((s, r, o))
                kg_entities.add(s)
                kg_entities.add(o)
        kg = KGIndex(triples)

    report = evaluate(items, preds, kg=kg)
    report["faithfulness"] = compute_faithfulness(report["rows"], kg_entities)

    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print()
    print(json.dumps(report["faithfulness"], indent=2, ensure_ascii=False))
    print()
    if "accuracy_inverse_strict_em" in report["summary"] and \
       "accuracy_inverse_unique" in report["summary"]:
        print(f"\ninverse: strict EM = {report['summary']['accuracy_inverse_strict_em']:.4f}, "
              f"chain-valid (all) = {report['summary']['by_direction'].get('inverse', 0):.4f}, "
              f"unique-subset = {report['summary']['accuracy_inverse_unique']:.4f}")    

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report["rows"], f, indent=2, ensure_ascii=False)
        print(f"\nPer-item report written to {args.out}")


if __name__ == "__main__":
    main()
