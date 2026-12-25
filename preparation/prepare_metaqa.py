#!/usr/bin/env python3
"""
Convert MetaQA to the unified JSON format used by inference.py and
evaluate.py.

Reads:
    <root>/kb.txt
    <root>/<hop>-hop/vanilla/qa_{train,dev,test}.txt

Writes:
    data/unified/metaqa-<hop>h-<split>.json
"""

import argparse
import json
import os
from typing import List, Tuple

from data import QAItem, load_metaqa_kb, load_metaqa_split, save_unified


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metaqa-root", default="data/MetaQA")
    p.add_argument("--out-dir", default="data/unified")
    p.add_argument("--variant", default="vanilla")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Export the shared knowledge graph as TSV for retrieval and evaluation.
    kb = load_metaqa_kb(args.metaqa_root)
    kb_path = os.path.join(args.out_dir, "metaqa-kb.tsv")
    with open(kb_path, "w", encoding="utf-8") as f:
        for s, r, o in kb:
            f.write(f"{s}\t{r}\t{o}\n")
    print(f"KB written to {kb_path}: {len(kb)} triples")

    for hop in (1, 2, 3):
        for split in ("train", "dev", "test"):
            try:
                items = load_metaqa_split(
                    args.metaqa_root, hop, split, variant=args.variant,
                )
            except FileNotFoundError:
                print(f"  [skip] {hop}-hop/{split}: not found")
                continue
            out_path = os.path.join(
                args.out_dir, f"metaqa-{hop}h-{split}.json",
            )
            save_unified(items, out_path)
            print(f"  {out_path}: {len(items)} items")


if __name__ == "__main__":
    main()
