#!/usr/bin/env python3
"""Prepare reproducible Kinships KGQA datasets from tab-separated triples.

Outputs 1-hop memorization all/unique train+val and fixed 1/2/3-hop evaluation.
All answers are graph-reachable, not just a sampled path endpoint.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kg', default='data/kinship/kg.tsv')
    ap.add_argument('--out-dir', default='data/kinship')
    ap.add_argument('--from-pykeen', action='store_true',
                    help='Download/load Kinships using PyKEEN and export all three KG splits to --kg.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--eval-per-hop', type=int, default=500)
    ap.add_argument('--max-attempts', type=int, default=200000)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    if args.from_pykeen:
        from pykeen.datasets import Kinships
        dataset = Kinships()
        # The paper uses the full fixed KG, not only the KGE training split.
        all_triples = {
            tuple(map(str, triple))
            for factory in (dataset.training, dataset.validation, dataset.testing)
            for triple in factory.triples
        }
        kg_path = Path(args.kg)
        kg_path.parent.mkdir(parents=True, exist_ok=True)
        if kg_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing KG: {kg_path}. Omit --from-pykeen to reuse it.")
        kg_path.write_text(''.join('\t'.join(t) + '\n' for t in sorted(all_triples)), encoding='utf-8')
    triples = set()
    with open(args.kg) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3:
                raise ValueError(f'{args.kg}:{lineno}: expected 3 TSV fields, got {len(fields)}')
            triples.add(tuple(fields))
    triples = sorted(triples)
    forward = defaultdict(set)
    reverse = defaultdict(set)
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for s, r, o in triples:
        forward[(s, r)].add(o)
        reverse[(o, r)].add(s)
        outgoing[s].append((r, o))
        incoming[o].append((r, s))

    onehop = []
    for (s, r), answers in sorted(forward.items()):
        onehop.append(dict(question=f'What is {r} of {s}?', answers=sorted(answers), answer=sorted(answers)[0], hop=1, direction='forward', start=s, relations=[r], answer_is_unique=len(answers)==1))
    for (o, r), answers in sorted(reverse.items()):
        onehop.append(dict(question=f'Which entity has {r} equal to {o}?', answers=sorted(answers), answer=sorted(answers)[0], hop=1, direction='inverse', terminal=o, relations=[r], answer_is_unique=len(answers)==1))
    rng.shuffle(onehop)
    unique = [x for x in onehop if x['answer_is_unique']]

    def split_seen(items):
        # Intentional overlap: validation measures memorization, not generalization.
        n = max(1, round(len(items) * 0.05))
        return items, items[:n]

    for name, rows in [('memorization-all', onehop), ('memorization-unique', unique)]:
        train, val = split_seen(rows)
        dump(out / name / 'train.json', train)
        dump(out / name / 'val.json', val)

    # Evaluation questions sampled by relation paths, deduplicated by question.
    # Graph answer sets are recomputed from the complete KG.
    def reachable(nodes, relations, direction):
        cur = set(nodes)
        for r in (relations if direction == 'forward' else reversed(relations)):
            nxt = set()
            lookup = forward if direction == 'forward' else reverse
            for e in cur:
                nxt.update(lookup.get((e, r), ()))
            cur = nxt
            if not cur:
                break
        return sorted(cur)

    eval_rows = []
    by_hop = {}
    for hop in (1, 2, 3):
        found = {}
        attempts = 0
        while len(found) < args.eval_per_hop and attempts < args.max_attempts:
            attempts += 1
            direction = 'forward' if attempts % 2 else 'inverse'
            if direction == 'forward':
                start = rng.choice(triples)[0]
                current = start
                rels = []
                path = []
                for _ in range(hop):
                    if not outgoing[current]:
                        break
                    r, dest = rng.choice(outgoing[current])
                    rels.append(r)
                    path.append([current, r, dest])
                    current = dest
                if len(rels) != hop:
                    continue
                if hop == 1:
                    question = f'What is {rels[0]} of {start}?'
                else:
                    question = f'What is {" of ".join(reversed(rels))} of {start}?'
                answers = reachable([start], rels, direction)
                row = dict(question=question, answers=answers, answer=answers[0], hop=hop, direction=direction, start=start, relations=rels, example_path=path, answer_is_unique=len(answers)==1)
            else:
                terminal = rng.choice(triples)[2]
                current = terminal
                backwards = []
                for _ in range(hop):
                    if not incoming[current]:
                        break
                    r, src = rng.choice(incoming[current])
                    backwards.append([src, r, current])
                    current = src
                if len(backwards) != hop:
                    continue
                path = list(reversed(backwards))
                rels = [p[1] for p in path]
                if hop == 1:
                    question = f'Which entity has {rels[0]} equal to {terminal}?'
                else:
                    symbols = ['X', 'Y', 'Z'][:hop]
                    chain = ' '.join(f'-{r}-> {symbols[i+1] if i+1 < hop else terminal}' for i, r in enumerate(rels))
                    question = f'If X {chain}, what is X?'
                answers = reachable([terminal], rels, direction)
                row = dict(question=question, answers=answers, answer=answers[0], hop=hop, direction=direction, terminal=terminal, relations=rels, example_path=path, answer_is_unique=len(answers)==1)
            if answers and question not in found:
                found[question] = row
        by_hop[hop] = len(found)
        eval_rows.extend(found.values())
    rng.shuffle(eval_rows)
    dump(out / 'kinship-eval' / 'test.json', eval_rows)
    report = dict(triples=len(triples), entities=len(set([s for s,_,_ in triples]+[o for _,_,o in triples])), relations=len(set(r for _,r,_ in triples)), onehop_all=len(onehop), onehop_unique=len(unique), onehop_ambiguous=len(onehop)-len(unique), eval_by_hop=by_hop, eval_total=len(eval_rows), seed=args.seed, eval_note='1-hop questions overlap memorization training intentionally; multi-hop question forms do not. All answers computed from full KG. Evaluation is not a disjoint split.')
    dump(out / 'kinship-preparation-report.json', report)
    print(json.dumps(report, indent=2))
    if any(n < args.eval_per_hop for n in by_hop.values()):
        print('WARNING: fewer distinct questions than requested for at least one hop.')

if __name__ == '__main__':
    main()
