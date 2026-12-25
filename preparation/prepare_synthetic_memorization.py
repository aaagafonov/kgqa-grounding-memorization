#!/usr/bin/env python3
"""Prepare memorization: train on 1-hop KG facts as QA, test on original 1/2/3-hop QA.

No multi-hop QA is ever generated for training. Forward/inverse 1-hop QA
are generated with the EXACT templates from preparation.generate_synthetic.

Ambiguity policy:
  all    -> one question with all graph-valid answers (use --answer-mode all)
  unique -> only questions with exactly one graph-valid answer (clean baseline)

Validation overlaps training intentionally; this is a memorization diagnostic.
"""
from __future__ import annotations
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_kg(path):
    triples = set()
    with path.open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f'{path}:{n}: expected 3 columns, got {len(parts)}')
            triples.add(tuple(parts))
    if not triples:
        raise ValueError('Empty KG')
    return sorted(triples)


def load_items(path):
    if not path.is_file():
        return None
    items = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(items, list):
        raise ValueError(f'{path}: expected JSON list')
    return items


def build_qa(triples, directions):
    qa = {}
    for s, r, o in triples:
        for direction in (('forward', 'inverse') if directions == 'both' else (directions,)):
            if direction == 'forward':
                q, answer, extra = f'What is {r} of {s}?', o, {'start': s}
            else:
                q, answer, extra = f'Which entity has {r} equal to {o}?', s, {'terminal': o}
            if q not in qa:
                qa[q] = {'question': q, 'answers': set(), 'hop': 1,
                         'direction': direction, 'relation_chain': [r],
                         'source': 'synthetic-memorization-all-kg', **extra}
            qa[q]['answers'].add(answer)
    return qa


def index_graph(triples):
    fwd, rev = defaultdict(set), defaultdict(set)
    for s, r, o in triples:
        fwd[(s, r)].add(o)
        rev[(r, o)].add(s)
    return fwd, rev


def graph_answers(item, fwd, rev):
    """Full set of graph-valid answers for exact Synthetic-Rand question semantics."""
    rels = item.get('relation_chain')
    direction = item.get('direction')
    if not isinstance(rels, list) or not rels:
        return None
    if direction == 'forward':
        start = item.get('start')
        if start is None:
            return None
        current = {start}
        for r in rels:
            current = {nxt for x in current for nxt in fwd.get((x, r), ())}
        return current
    if direction == 'inverse':
        terminal = item.get('terminal')
        if terminal is None:
            return None
        current = {terminal}
        for r in reversed(rels):
            current = {prev for x in current for prev in rev.get((r, x), ())}
        return current
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kg', default='data/synthetic-rand/kg.tsv')
    p.add_argument('--test-items', default='data/synthetic-rand/test.json')
    p.add_argument('--out-dir', default=None, help='Defaults to data/synthetic-rand/memorization-<ambiguity>.')
    p.add_argument('--directions', choices=['both', 'forward', 'inverse'], default='both')
    p.add_argument('--ambiguity', choices=['all', 'unique'], default='all')
    p.add_argument('--val-fraction', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not 0 < args.val_fraction <= 1:
        p.error('--val-fraction must be in (0,1]')

    triples = load_kg(Path(args.kg))
    raw = build_qa(triples, args.directions)
    rows = []
    for q in sorted(raw):
        row = raw[q]
        if args.ambiguity == 'unique' and len(row['answers']) != 1:
            continue
        row['answers'] = sorted(row['answers'])
        row['answer_is_unique'] = len(row['answers']) == 1
        rows.append(row)
    if not rows:
        raise ValueError('No QA rows after ambiguity filtering')
    random.Random(args.seed).shuffle(rows)
    val = rows[:max(1, round(len(rows) * args.val_fraction))]

    triple_set = set(triples)
    fwd, rev = index_graph(triples)
    train_questions = {row['question']: set(row['answers']) for row in rows}
    test = load_items(Path(args.test_items))
    coverage = None
    if test is not None:
        coverage = defaultdict(Counter)
        for item in test:
            h = str(item.get('hop', '?'))
            c = coverage[h]
            c['total'] += 1
            q = item.get('question', '')
            if q in train_questions:
                c['exact_question_seen'] += 1
                if item.get('answer') in train_questions[q]:
                    c['exact_pair_seen'] += 1
            possible = graph_answers(item, fwd, rev)
            if possible is not None:
                c['graph_query_resolvable'] += 1
                if item.get('answer') in possible:
                    c['gold_reachable_in_kg'] += 1
                if len(possible) == 1:
                    c['graph_answer_unique'] += 1
                elif len(possible) > 1:
                    c['graph_answer_ambiguous'] += 1
            # All edges on the original sampled chain are known from KG;
            # this does NOT imply those edges appeared in filtered training QA.
            nodes, rels = item.get('chain_nodes'), item.get('relation_chain')
            if isinstance(nodes, list) and isinstance(rels, list) and len(nodes) == len(rels) + 1:
                if all((nodes[i], r, nodes[i + 1]) in triple_set for i, r in enumerate(rels)):
                    c['sampled_path_in_kg'] += 1
        coverage = {h: dict(c) for h, c in sorted(coverage.items())}

    stats = {
        'experiment': 'memorization: only 1-hop KG-derived QA in training; evaluate original 1/2/3-hop questions',
        'kg': args.kg, 'unique_triples': len(triples),
        'directions': args.directions, 'ambiguity': args.ambiguity,
        'distinct_1hop_questions': len(raw),
        'ambiguous_1hop_questions': sum(len(v['answers']) > 1 for v in raw.values()),
        'train_examples': len(rows), 'val_examples': len(val),
        'train_hops': [1], 'validation_overlaps_training': True,
        'test_items': args.test_items if test is not None else None,
        'test_coverage_by_hop': coverage,
        'notes': [
            'Training contains no 2-hop or 3-hop QA.',
            'The exact inverse 1-hop template from preparation.generate_synthetic is used.',
            'unique excludes ambiguous 1-hop questions and therefore does NOT expose all graph facts.',
            'all retains all graph facts but memorization.train --answer-mode all trains on a multi-answer output format.',
            'The original test may have multiple graph-valid answers even when answer_is_unique is true.',
            'sampled_path_in_kg does not imply every edge was included in the filtered training examples.',
        ],
    }
    out = Path(args.out_dir) if args.out_dir else Path(args.kg).parent / f'memorization-{args.ambiguity}'
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [('train.json', rows), ('val.json', val), ('stats.json', stats)]:
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f'Wrote {out / "train.json"}, {out / "val.json"}, {out / "stats.json"}')


if __name__ == '__main__':
    main()
