#!/usr/bin/env python3
"""Evaluate parametric KG memorization on Synthetic-Rand and Kinships.

Primary metrics compare the SET of generated entity names against the complete
KG-reachable answer set. All numbers are fractions in [0,1].

Input predictions: aligned JSON list of {"question": ..., "prediction": ...}.
Output: summary JSON and optional per-example rows JSON.

Extraction deliberately avoids substring credit. Exact entity matching protects
short symbolic IDs and names containing commas. Unrecognized generated candidates
count as false positives. This evaluator is intended for entity-list responses,
not free-form natural-language prose.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

WS = re.compile(r"\s+")
ANSWER_PREFIX = re.compile(r"^\s*(?:[-*]\s*)?(?:answer\s*:\s*)", re.I)
ENUM_PREFIX = re.compile(r"^\s*(?:\d+[.)]\s+)")

def norm(s):
    return WS.sub(" ", str(s).strip()).casefold()

class KG:
    def __init__(self, triples):
        self.fwd, self.rev = defaultdict(set), defaultdict(set)
        self.entities = set()
        for s, r, o in triples:
            self.fwd[(s, r)].add(o)
            self.rev[(r, o)].add(s)
            self.entities.update((s, o))
        self.norm_entities = {norm(e) for e in self.entities}

    def answers(self, item) -> Optional[set]:
        chain = item.get("relation_chain") or item.get("relations")
        direction = item.get("direction", "forward")
        if not isinstance(chain, list) or not chain:
            return None
        if direction == "forward":
            start = item.get("start")
            if not isinstance(start, str):
                return None
            frontier = {start}
            for r in chain:
                frontier = {y for x in frontier for y in self.fwd.get((x, r), ())}
            return {norm(x) for x in frontier}
        if direction == "inverse":
            terminal = item.get("terminal")
            if not isinstance(terminal, str):
                return None
            frontier = {terminal}
            for r in reversed(chain):
                frontier = {x for y in frontier for x in self.rev.get((r, y), ())}
            return {norm(x) for x in frontier}
        return None

def load_kg(path):
    triples = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"{path}:{i}: expected three tab-separated fields")
        triples.append(tuple(fields))
    if not triples:
        raise ValueError("KG is empty")
    return KG(triples)

def extract_candidates(raw, entity_names):
    """Parse line-separated Answer: entries, optionally semicolon/comma lists.

    Whole-line matching happens BEFORE splitting on punctuation, preserving
    entity names containing commas. Splitting on commas is enabled only when
    the whole line is not an entity. This is an inherent ambiguity for unknown
    names with commas; use one entity per line for fully unambiguous evaluation.
    """
    if raw is None:
        return set()
    if isinstance(raw, list):
        lines = [str(x) for x in raw]
    else:
        lines = str(raw).splitlines()
    candidates = set()
    for line in lines:
        line = ANSWER_PREFIX.sub("", ENUM_PREFIX.sub("", line.strip())).strip()
        if not line:
            continue
        whole = norm(line)
        if whole in entity_names or ("," not in line and ";" not in line):
            candidates.add(whole)
            continue
        for part in re.split(r"[;,]", line):
            part = ANSWER_PREFIX.sub("", part.strip()).strip()
            if part:
                candidates.add(norm(part))
    return candidates

def metric(pred, gold):
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "set_em": float(pred == gold),
        "set_precision": precision,
        "set_recall": recall,
        "set_f1": f1,
        "any_answer_accuracy": float(bool(pred & gold)),
        "n_predicted": len(pred),
        "n_gold": len(gold),
        "n_correct": tp,
    }

def aggregate(rows):
    if not rows:
        return {"n": 0}
    keys = ("set_em", "set_precision", "set_recall", "set_f1", "any_answer_accuracy", "kg_entity_rate", "all_predicted_in_kg")
    return {"n": len(rows), **{k: sum(r[k] for r in rows) / len(rows) for k in keys}}

def breakdown(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[str(r.get(key, "unknown"))].append(r)
    return {k: aggregate(v) for k, v in sorted(groups.items())}

def evaluate(items, predictions, kg, gold_source="kg"):
    if len(items) != len(predictions):
        raise ValueError(f"Length mismatch: {len(items)} items vs {len(predictions)} predictions")
    rows = []
    missing_metadata = 0
    mismatched_gold = 0
    for i, (item, prediction) in enumerate(zip(items, predictions)):
        if item.get("question") != prediction.get("question"):
            raise ValueError(f"Question mismatch at index {i}: {item.get('question')!r} != {prediction.get('question')!r}")
        raw_gold = item.get("answers")
        if raw_gold is None:
            raw_gold = [item["answer"]] if item.get("answer") else []
        dataset_gold = {norm(x) for x in raw_gold if x}
        graph_gold = kg.answers(item)
        if graph_gold is None:
            missing_metadata += 1
        elif dataset_gold != graph_gold:
            mismatched_gold += 1
        if gold_source == "kg":
            if graph_gold is None:
                raise ValueError(f"No KG path metadata for question {i}: {item['question']!r}")
            gold = graph_gold
        else:
            gold = dataset_gold
        pred = extract_candidates(prediction.get("prediction", ""), kg.norm_entities)
        scores = metric(pred, gold)
        known = pred & kg.norm_entities
        rows.append({
            "question": item["question"],
            "hop": item.get("hop"),
            "direction": item.get("direction", "forward"),
            "gold": sorted(gold),
            "dataset_gold": sorted(dataset_gold),
            "graph_gold": sorted(graph_gold) if graph_gold is not None else None,
            "predicted": sorted(pred),
            "prediction_raw": prediction.get("prediction", ""),
            "false_positives": sorted(pred - gold),
            "false_negatives": sorted(gold - pred),
            "kg_entity_rate": len(known) / len(pred) if pred else 0.0,
            "all_predicted_in_kg": float(bool(pred) and pred <= kg.norm_entities),
            **scores,
        })
    summary = {
        "gold_source": gold_source,
        "overall": aggregate(rows),
        "by_hop": breakdown(rows, "hop"),
        "by_direction": breakdown(rows, "direction"),
        "by_hop_and_direction": {
            hop: breakdown([r for r in rows if str(r.get("hop")) == hop], "direction")
            for hop in sorted({str(r.get("hop")) for r in rows})
        },
        "metadata_missing": missing_metadata,
        "dataset_gold_differs_from_kg": mismatched_gold,
        "notes": [
            "All metrics are fractions in [0,1].",
            "set_em requires the complete answer set, not merely one valid entity.",
            "any_answer_accuracy is the legacy-style any-valid-answer metric, not set EM.",
            "KG entity rate measures valid entity names, NOT evidence grounding.",
            "Set scores are macro-averaged across questions.",
            "Empty predictions receive zero scores for nonempty gold sets.",
        ],
    }
    return {"summary": summary, "rows": rows}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--kg", required=True)
    ap.add_argument("--gold-source", choices=("kg", "dataset"), default="kg")
    ap.add_argument("--out", help="Per-example JSON output (compatible with old --out purpose)")
    ap.add_argument("--summary-out", help="Summary JSON output")
    args = ap.parse_args()
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    report = evaluate(items, preds, load_kg(args.kg), args.gold_source)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report["rows"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
