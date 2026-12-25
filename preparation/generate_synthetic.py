#!/usr/bin/env python3
"""
Synthetic-Rand: a synthetic knowledge graph with entity and relation
identifiers deliberately unseen during LLM pretraining, together with
QA pairs at 1, 2, and 3 hops.

Intended as a control for pretraining memorisation in KG-grounded
LLM adaptation experiments: the randomly assigned identifiers reduce the usefulness of pretrained
lexical associations.

Outputs (in --out-dir):
    kg.tsv          tab-separated triples (subject, relation, object)
    entities.json   list of entity identifiers
    relations.json  list of relation identifiers
    train.json      list of QA pairs
    val.json        list of QA pairs
    test.json       list of QA pairs
    unseen.json     QA pairs whose entities are held out from train
    stats.json      summary statistics

Usage:
    python -m preparation.generate_synthetic --out-dir data/synthetic-rand
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    # graph
    "n_entities": 5000,
    "n_relations": 10,
    "target_triples": 40000,
    "degree_alpha": 2.1,           # power-law exponent
    "max_out_neighbors": 5,        # spec: 1-5 out-neighbours per entity
    "max_relations_per_pair": 3,   # multiplicities on (s, o) pairs
    "max_diameter": 4,             # repair if undirected diameter exceeds this
    "n_unseen_holdout": 500,       # entities reserved for the unseen split

    # QA splits
    "n_train": 20000,
    "n_val": 2000,
    "n_test": 2000,
    "n_unseen": 500,
    "hop_distribution": {1: 0.40, 2: 0.35, 3: 0.25},
    "forward_ratio": 0.60,
    "seed": 42,
}


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------

def gen_entities(n: int, rng: random.Random) -> List[str]:
    """n unique identifiers of the form e_<5 hex chars>."""
    seen, out = set(), []
    while len(out) < n:
        name = f"e_{rng.randrange(16**5):05x}"
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def gen_relations(n: int) -> List[str]:
    """Relations r_00, r_01, ..., r_<n-1>."""
    return [f"r_{i:02x}" for i in range(n)]


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _sample_out_degree(alpha: float, max_d: int, rng: random.Random) -> int:
    """Power-law sample in [1, max_d] via rejection from a Pareto."""
    for _ in range(100):
        x = int(rng.paretovariate(alpha))
        if 1 <= x <= max_d:
            return x
    return rng.randint(1, max_d)


def _add_undirected_shortcuts(
    triples: List[Tuple[str, str, str]],
    entities: List[str],
    relations: List[str],
    n_shortcuts: int,
    rng: random.Random,
    out_neighbors: Optional[Dict[str, set]] = None,
    max_out: Optional[int] = None,
) -> None:
    """
    Add random edges to reduce diameter. Mutates `triples` in place.
    If `out_neighbors` and `max_out` are provided, respects the
    per-node out-degree limit while adding shortcuts.
    """
    for _ in range(n_shortcuts):
        a, b = rng.sample(entities, 2)
        rel = rng.choice(relations)
        if out_neighbors is not None and max_out is not None:
            if len(out_neighbors[a]) >= max_out:
                continue
            if b in out_neighbors[a]:
                continue
            out_neighbors[a].add(b)
        triples.append((a, rel, b))

def _undirected_diameter_estimate(
    triples: List[Tuple[str, str, str]],
    entities: List[str],
    rng: random.Random,
    sample_size: int = 25,
) -> int:
    """Estimate undirected diameter by BFS from a random sample of nodes."""
    adj: Dict[str, set] = defaultdict(set)
    for s, _, o in triples:
        adj[s].add(o)
        adj[o].add(s)

    def bfs_max_dist(src: str) -> int:
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return max(dist.values())

    sample = rng.sample(entities, k=min(sample_size, len(entities)))
    return max(bfs_max_dist(s) for s in sample)


def build_graph(
    entities: List[str],
    relations: List[str],
    cfg: dict,
    rng: random.Random,
) -> List[Tuple[str, str, str]]:
    """
    Build a directed, weakly connected graph with a power-law out-degree,
    then repair the diameter if needed.

    The triple count is controlled via (s, o) pairs: each pair contributes
    1..max_relations_per_pair triples, averaging ~2.
    """
    n = len(entities)
    out_neighbors: Dict[str, set] = {e: set() for e in entities}
    max_out = cfg["max_out_neighbors"]

    # ------------------------------------------------------------------
    # Step 1: connected backbone. Each non-first entity is linked to a
    # random earlier entity, biased toward the first few (which become
    # hubs). The per-node out-degree limit is respected here.
    # ------------------------------------------------------------------
    order = entities[:]
    rng.shuffle(order)
    hub_pool = order[: min(50, n)]

    for i in range(1, n):
        child = order[i]
        placed = False
        for _ in range(30):
            # pick a candidate parent: either a hub or an earlier node
            if rng.random() < 0.5:
                parent = rng.choice(hub_pool)
            else:
                parent = order[rng.randrange(i)]
            if parent == child:
                continue

            # choose direction with room
            if rng.random() < 0.5:
                if len(out_neighbors[parent]) < max_out:
                    out_neighbors[parent].add(child)
                    placed = True
                    break
            else:
                if len(out_neighbors[child]) < max_out:
                    out_neighbors[child].add(parent)
                    placed = True
                    break

        if not placed:
            # fall back: attach the child in whichever direction has room,
            # otherwise skip (rare; entity becomes isolated in the backbone
            # but may still get edges in Step 2).
            parent = rng.choice(order[:i])
            if len(out_neighbors[parent]) < max_out:
                out_neighbors[parent].add(child)
            elif len(out_neighbors[child]) < max_out:
                out_neighbors[child].add(parent)

    # ------------------------------------------------------------------
    # Step 2: add extra (s, o) pairs until we reach the target pair count.
    # ------------------------------------------------------------------
    target_pairs = cfg["target_triples"] // 2
    n_pairs = sum(len(v) for v in out_neighbors.values())
    attempts = 0
    max_attempts = target_pairs * 20
    while n_pairs < target_pairs and attempts < max_attempts:
        attempts += 1
        s = None
        for _ in range(50):
            cand_s = rng.choice(entities)
            if len(out_neighbors[cand_s]) < max_out:
                s = cand_s
                break
        if s is None:
            break  # no room anywhere
        o = rng.choice(entities)
        if o == s or o in out_neighbors[s]:
            continue
        out_neighbors[s].add(o)
        n_pairs += 1

    # ------------------------------------------------------------------
    # Step 3: assign 1..max_relations_per_pair relations to each pair.
    # ------------------------------------------------------------------
    triples: List[Tuple[str, str, str]] = []
    for s, nbrs in out_neighbors.items():
        for o in nbrs:
            k = rng.randint(1, cfg["max_relations_per_pair"])
            for r in rng.sample(relations, k=min(k, len(relations))):
                triples.append((s, r, o))

    # ------------------------------------------------------------------
    # Step 4: repair diameter if necessary, respecting the out-degree cap.
    # ------------------------------------------------------------------
    diam = _undirected_diameter_estimate(triples, entities, rng)
    if diam > cfg["max_diameter"]:
        _add_undirected_shortcuts(
            triples, entities, relations,
            n_shortcuts=200, rng=rng,
            out_neighbors=out_neighbors, max_out=max_out,
        )
        diam = _undirected_diameter_estimate(triples, entities, rng)
        print(f"  [warn] diameter after repair: {diam} "
              f"(target ≤ {cfg['max_diameter']})")

    return triples


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def build_index(triples: List[Tuple[str, str, str]]):
    """Forward (s, r) -> [o, ...] and reverse (r, o) -> [s, ...] indexes."""
    fwd: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    rev: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for s, r, o in triples:
        fwd[(s, r)].append(o)
        rev[(r, o)].append(s)
    return fwd, rev


# ---------------------------------------------------------------------------
# QA generation
# ---------------------------------------------------------------------------

def _forward_chain(
    fwd: Dict,
    entities: List[str],
    relations: List[str],
    rng: random.Random,
    hop: int,
) -> Optional[Dict]:
    """
    Pick a random chain s -R1-> E1 -R2-> ... -Rh-> Eh with unique targets
    at every step. Returns a dict describing the QA pair, or None.
    """
    for _ in range(60):
        s = rng.choice(entities)
        cur = s
        rels: List[str] = []
        chain_nodes: List[str] = [s]
        ok = True
        for _ in range(hop):
            cand = [r for r in relations if len(set(fwd.get((cur, r), []))) == 1]
            if not cand:
                ok = False
                break
            r = rng.choice(cand)
            rels.append(r)
            cur = fwd[(cur, r)][0]
            chain_nodes.append(cur)
        if not ok:
            continue
        if hop == 1:
            q = f"What is {rels[0]} of {s}?"
        elif hop == 2:
            q = f"What is {rels[1]} of {rels[0]} of {s}?"
        else:
            q = f"What is {rels[2]} of {rels[1]} of {rels[0]} of {s}?"
        return {
            "question": q,
            "answer": cur,
            "start": s,
            "chain_nodes": chain_nodes,
            "relation_chain": rels,
            "hop": hop,
            "direction": "forward",
            "answer_is_unique": True,
        }
    return None

def _inverse_chain(
    fwd: Dict,
    rev: Dict,
    entities: List[str],
    relations: List[str],
    rng: random.Random,
    hop: int,
) -> Optional[Dict]:
    """
    Sample a forward chain s0 -R1-> s1 -R2-> ... -Rh-> sh, then ask for s0
    given sh and R1..Rh. Returns a dict describing the QA pair, or None.

    The `answer_is_unique` flag reports whether s0 is the only entity that
    could have produced sh under Rh. Uniqueness is checked on the last edge
    only, because requiring global uniqueness is almost never satisfiable
    on a dense graph.
    """
    for _ in range(60):
        s = rng.choice(entities)
        cur = s
        rels: List[str] = []
        chain_nodes: List[str] = [s]
        ok = True
        for _ in range(hop):
            cand = [r for r in relations if fwd.get((cur, r))]
            if not cand:
                ok = False
                break
            r = rng.choice(cand)
            rels.append(r)
            cur = rng.choice(fwd[(cur, r)])
            chain_nodes.append(cur)
        if not ok:
            continue

        last_r, last_o = rels[-1], cur
        predecessors = rev.get((last_r, last_o), [])
        unique = (len(set(predecessors)) == 1)

        if hop == 1:
            q = f"Which entity has {rels[0]} equal to {cur}?"
        elif hop == 2:
            q = f"If X -{rels[0]}-> Y -{rels[1]}-> {cur}, what is X?"
        else:
            q = f"If X -{rels[0]}-> Y -{rels[1]}-> Z -{rels[2]}-> {cur}, what is X?"
        return {
            "question": q,
            "answer": s,
            "terminal": cur,
            "chain_nodes": chain_nodes,
            "relation_chain": rels,
            "hop": hop,
            "direction": "inverse",
            "answer_is_unique": unique,
        }
    return None

def _generate_split(
    fwd: Dict,
    rev: Dict,
    entities: List[str],
    relations: List[str],
    n_total: int,
    hop_distribution: Dict[int, float],
    forward_ratio: float,
    rng: random.Random,
) -> List[Dict]:
    """
    Generate n_total QA pairs with the requested hop distribution.
    Duplicates are suppressed. Both directions are supported.
    """
    per_hop = {h: int(round(n_total * p)) for h, p in hop_distribution.items()}
    diff = n_total - sum(per_hop.values())
    if diff != 0:
        for h in sorted(per_hop.keys(), reverse=True):
            per_hop[h] += 1 if diff > 0 else -1
            diff += -1 if diff > 0 else 1
            if diff == 0:
                break

    seen = set()
    out: List[Dict] = []
    for hop, target in per_hop.items():
        got, attempts = 0, 0
        max_attempts = max(target * 300, 10_000)
        while got < target and attempts < max_attempts:
            attempts += 1
            forward = rng.random() < forward_ratio
            if forward:
                item = _forward_chain(fwd, entities, relations, rng, hop)
            else:
                item = _inverse_chain(fwd, rev, entities, relations, rng, hop)
            if item is None:
                continue
            key = (item["question"], item["answer"])
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
            got += 1
        if got < target:
            print(f"  [warn] hop={hop}: generated {got}/{target}")

    rng.shuffle(out)
    return out

# ---------------------------------------------------------------------------
# Unseen-entity split
# ---------------------------------------------------------------------------

def _entities_in_question(q: str) -> List[str]:
    """Extract entity-like tokens from a synthetic question string."""
    return [tok for tok in q.replace(",", " ").replace("?", " ").split()
            if tok.startswith("e_")]


def generate_unseen_split(
    fwd: Dict,
    rev: Dict,
    held_out: List[str],
    relations: List[str],
    n_target: int,
    rng: random.Random,
) -> List[Dict]:
    """
    Generate QA pairs whose entities are all drawn from the held-out set,
    so that the model has never seen them in any training QA pair.
    """
    if not held_out:
        return []

    held = set(held_out)
    fwd_h: Dict = defaultdict(list)
    rev_h: Dict = defaultdict(list)
    for (s, r), objs in fwd.items():
        if s not in held:
            continue
        for o in objs:
            if o in held:
                fwd_h[(s, r)].append(o)
    for (r, o), subs in rev.items():
        if o not in held:
            continue
        for s in subs:
            if s in held:
                rev_h[(r, o)].append(s)

    if not fwd_h:
        print("  [warn] held-out subgraph has no internal edges; "
              "unseen split will be empty")
        return []

    qa: List[Dict] = []
    seen = set()
    attempts, max_attempts = 0, n_target * 300
    while len(qa) < n_target and attempts < max_attempts:
        attempts += 1
        hop = rng.choice([1, 2, 3])
        forward = rng.random() < 0.6
        if forward:
            item = _forward_chain(fwd_h, held_out, relations, rng, hop)
        else:
            item = _inverse_chain(fwd_h, rev_h, held_out, relations, rng, hop)
        if item is None:
            continue
        key = (item["question"], item["answer"])
        if key in seen:
            continue
        seen.add(key)
        qa.append(item)

    if len(qa) < n_target:
        print(f"  [warn] unseen split: generated {len(qa)}/{n_target}")
    return qa

# ---------------------------------------------------------------------------
# I/O and statistics
# ---------------------------------------------------------------------------

def _save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _save_triples(triples, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for s, r, o in triples:
            f.write(f"{s}\t{r}\t{o}\n")


def compute_stats(triples, entities, relations, splits) -> dict:
    out_deg = defaultdict(int)
    for s, _, _ in triples:
        out_deg[s] += 1
    vals = list(out_deg.values()) or [0]
    stats = {
        "n_entities": len(entities),
        "n_relations": len(relations),
        "n_triples": len(triples),
        "out_degree_mean": float(np.mean(vals)),
        "out_degree_median": float(np.median(vals)),
        "out_degree_min": int(np.min(vals)),
        "out_degree_max": int(np.max(vals)),
    }

    for name, qa in splits.items():
        stats[f"n_{name}"] = len(qa)

        hop_counts = defaultdict(int)
        dir_counts = defaultdict(int)
        uniq_counts = defaultdict(int)

        for item in qa:
            hop_counts[item["hop"]] += 1
            dir_counts[item["direction"]] += 1
            uniq_counts[item.get("answer_is_unique", True)] += 1

        stats[f"{name}_hop_distribution"] = dict(hop_counts)
        stats[f"{name}_direction_distribution"] = dict(dir_counts)
        stats[f"{name}_answer_is_unique_distribution"] = dict(uniq_counts)

        # Additional breakdown: uniqueness only among inverse questions.
        inv = [it for it in qa if it["direction"] == "inverse"]
        if inv:
            inv_uniq = defaultdict(int)
            for it in inv:
                inv_uniq[it.get("answer_is_unique", True)] += 1
            stats[f"{name}_inverse_answer_is_unique_distribution"] = dict(inv_uniq)

    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/synthetic-rand")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-entities", type=int, default=None)
    parser.add_argument("--target-triples", type=int, default=None)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--n-unseen", type=int, default=None)
    args = parser.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    for k_cli, k_cfg in [
        ("n_entities", "n_entities"),
        ("target_triples", "target_triples"),
        ("n_train", "n_train"),
        ("n_val", "n_val"),
        ("n_test", "n_test"),
        ("n_unseen", "n_unseen"),
    ]:
        v = getattr(args, k_cli)
        if v is not None:
            cfg[k_cfg] = v
    cfg["seed"] = args.seed

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(cfg["seed"])

    print("Generating identifiers...")
    entities = gen_entities(cfg["n_entities"], rng)
    relations = gen_relations(cfg["n_relations"])
    print(f"  {len(entities)} entities, {len(relations)} relations")

    print("Building graph...")
    triples = build_graph(entities, relations, cfg, rng)
    print(f"  {len(triples)} triples")

    print("Reserving held-out entities for the unseen split...")
    holdout = rng.sample(entities, k=cfg["n_unseen_holdout"])
    holdout_set = set(holdout)
    train_pool = [e for e in entities if e not in holdout_set]
    print(f"  {len(train_pool)} entities in the train pool, "
          f"{len(holdout)} held out")

    fwd_all, rev_all = build_index(triples)

    # Restrict indexes for the main splits to the train pool so that
    # held-out entities never appear in train/val/test QA.
    def restrict(index, allowed):
        out = defaultdict(list)
        for k, v in index.items():
            if isinstance(k, tuple) and k[0] in allowed:
                keep = [x for x in v if x in allowed]
                if keep:
                    out[k] = keep
        return out

    fwd_train = restrict(fwd_all, set(train_pool))
    # Reverse keys are (relation, object), not (subject, relation).
    # This affects the inverse uniqueness flag, not path sampling.
    rev_train = defaultdict(list)
    allowed = set(train_pool)
    for (r, o), subjects in rev_all.items():
        if o in allowed:
            kept = [subject for subject in subjects if subject in allowed]
            if kept:
                rev_train[(r, o)] = kept

    print("Generating train/val/test QA...")
    train_qa = _generate_split(
        fwd_train, rev_train, train_pool, relations,
        n_total=cfg["n_train"],
        hop_distribution=cfg["hop_distribution"],
        forward_ratio=cfg["forward_ratio"],
        rng=rng,
    )
    val_qa = _generate_split(
        fwd_train, rev_train, train_pool, relations,
        n_total=cfg["n_val"],
        hop_distribution=cfg["hop_distribution"],
        forward_ratio=cfg["forward_ratio"],
        rng=rng,
    )
    test_qa = _generate_split(
        fwd_train, rev_train, train_pool, relations,
        n_total=cfg["n_test"],
        hop_distribution=cfg["hop_distribution"],
        forward_ratio=cfg["forward_ratio"],
        rng=rng,
    )

    print("Generating unseen split...")
    unseen_qa = generate_unseen_split(
        fwd_all, rev_all, holdout, relations,
        n_target=cfg["n_unseen"],
        rng=rng,
    )

    print("Saving...")
    _save_triples(triples, os.path.join(args.out_dir, "kg.tsv"))
    _save_json(entities, os.path.join(args.out_dir, "entities.json"))
    _save_json(relations, os.path.join(args.out_dir, "relations.json"))
    _save_json(holdout, os.path.join(args.out_dir, "unseen_holdout.json"))
    _save_json(train_qa, os.path.join(args.out_dir, "train.json"))
    _save_json(val_qa, os.path.join(args.out_dir, "val.json"))
    _save_json(test_qa, os.path.join(args.out_dir, "test.json"))
    _save_json(unseen_qa, os.path.join(args.out_dir, "unseen.json"))

    stats = compute_stats(
        triples, entities, relations,
        {"train": train_qa, "val": val_qa,
         "test": test_qa, "unseen": unseen_qa},
    )
    _save_json(stats, os.path.join(args.out_dir, "stats.json"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
