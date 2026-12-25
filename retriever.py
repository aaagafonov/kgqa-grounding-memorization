#!/usr/bin/env python3
"""
KG retriever with entity linking.

Two retrieval strategies:
  - Typed chain walk (default for symbolic questions). If the question
    contains relation identifiers like r_01, follow them directly from the
    seed entity, either forward (start -> ...) or backward (... -> terminal).
  - Untyped bidirectional BFS (fallback). Used when the question has no
    symbolic relations, e.g. MetaQA-style natural-language questions.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple


Triple = Tuple[str, str, str]


_STOPWORDS = {
    "film", "films", "movie", "movies", "actor", "actors",
    "actress", "director", "directors", "show", "shows",
    "star", "stars", "appear", "appears", "act", "acts",
    "which", "what", "who", "whose",
}

_BRACKET = re.compile(r"\[([^\]]+)\]")

# ---------------------------------------------------------------------------
# Entity linkers (unchanged)
# ---------------------------------------------------------------------------

class EntityLinker:
    def link(self, question: str) -> List[str]:
        raise NotImplementedError


class ExactTokenLinker(EntityLinker):
    """Match entity identifiers that appear as whole tokens."""

    def __init__(self, entities: Iterable[str]):
        self.entities = set(entities)

    def link(self, question: str) -> List[str]:
        tokens = re.findall(
            r"\b(?:e_[0-9a-f]+|person[0-9]+|"
            r"(?:bldg[0-9]+|smc)::[\w.~-]+)\b",
            question
        )
        return [t for t in tokens if t in self.entities]


class PhraseMatchLinker(EntityLinker):
    """
    Longest-substring matching against KB entity names, case-insensitive.
    Suitable for MetaQA, where entity mentions are natural-language phrases.
    """

    def __init__(self, entities: Iterable[str], min_len: int = 3):
        self.entities = sorted(set(entities), key=len, reverse=True)
        self.min_len = min_len

    def link(self, question: str) -> List[str]:
        # Explicit bracketed entities take priority
        bracketed = _BRACKET.findall(question)
        found = []
        for name in bracketed:
            # Find matching KG entity
            name_norm = name.lower()
            for ent in self.entities:
                if ent.lower() == name_norm:
                    found.append(ent)
                    break
        if found:
            return found

        # Fall back to substring matching as before    
        q = question.lower()
        found: List[str] = []
        for ent in self.entities:
            if len(ent) < self.min_len:
                continue
            if ent.lower() in _STOPWORDS:
                continue
            if ent.lower() in q:
                if any(ent.lower() in other.lower() for other in found):
                    continue
                found.append(ent)
        return found


# ---------------------------------------------------------------------------
# Relation extraction
# ---------------------------------------------------------------------------

_REL_PATTERN = re.compile(
    r"\b(?:r_[0-9a-zA-Z]+|term[0-9]+|"
    r"feeds|isFedBy|hasPart|isPartOf|"
    r"hasPoint|isPointOf)\b"
)


def extract_relation_chain(question: str) -> List[str]:
    """
    Extract relation identifiers of the form r_XX from the question,
    preserving order of appearance. For synthetic questions this yields
    the relation chain; for natural-language questions the list is empty.
    """
    return _REL_PATTERN.findall(question)


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class KGRetriever:
    """
    Extract a k-hop subgraph around entities mentioned in the question.

    Primary strategy: typed chain walk, when the question contains
    relation identifiers. Fallback: bidirectional BFS.
    """

    def __init__(
        self,
        triples: Iterable[Triple],
        linker: EntityLinker,
        max_hops: int = 2,
        max_triples: int = 50,
        bidirectional: bool = True,
    ):
        self.triples: List[Triple] = list(triples)
        self.linker = linker
        self.max_hops = max_hops
        self.max_triples = max_triples
        self.bidirectional = bidirectional

        # Untyped BFS indexes: node -> [(rel, other_node)]
        self.fwd: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.rev: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        # Typed walk indexes
        self.fwd_sr: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        self.rev_ro: Dict[Tuple[str, str], List[str]] = defaultdict(list)

        self.all_entities: set = set()
        for s, r, o in self.triples:
            self.fwd[s].append((r, o))
            self.rev[o].append((r, s))
            self.fwd_sr[(s, r)].append(o)
            self.rev_ro[(r, o)].append(s)
            self.all_entities.add(s)
            self.all_entities.add(o)

    # -- public API --------------------------------------------------------

    def link(self, question: str) -> List[str]:
        return self.linker.link(question)

    def retrieve(self, question: str, hops: Optional[int] = None) -> Dict:
        """
        Returns:
            {
                "seeds":   [entity, ...],
                "triples": [(s, r, o), ...],
            }
        """
        seeds = self.link(question)
        if not seeds:
            return {"seeds": [], "triples": []}

        chain = extract_relation_chain(question)
        triples: List[Triple] = []

        if chain:
            for seed in seeds:
                # All four interpretations are cheap and each chain is
                # short; the union always contains the correct chain.
                triples.extend(self._typed_forward(seed, chain))
                triples.extend(self._typed_forward(
                    seed, list(reversed(chain))))
                triples.extend(self._typed_backward(seed, chain))
                triples.extend(self._typed_backward(
                    seed, list(reversed(chain))))
            triples = _dedupe(triples)

        if not triples:
            triples = self._bfs_subgraph(
                seeds, hops or self.max_hops
            )
        
        if any(
            seed.startswith(("bldg", "smc::"))
            for seed in seeds
        ):
            triples = self._add_type_triples(
                triples, question
            )
        
        return {
            "seeds": seeds,
            "triples": triples[:self.max_triples]
        }

    # -- typed chain walks -------------------------------------------------

    def _add_type_triples(
        self,
        triples: List[Triple],
        question: str
    ) -> List[Triple]:
    
        required_classes = {
            f"brick::{cls}"
            for cls in re.findall(
                r"\bentities of type (\w+)",
                question
            )
        }
    
        entities = dict.fromkeys(
            e for s, r, o in triples
            for e in (s, o)
        )
    
        type_triples = []
    
        for entity in entities:
            for cls in self.fwd_sr.get((entity, "type"), []):
                if cls in required_classes:
                    type_triples.append(
                        (entity, "type", cls)
                    )
    
        return _dedupe(triples + type_triples)
    
    def _typed_forward(self, start: str, chain: List[str]) -> List[Triple]:
        """
        Follow the chain forward: start -chain[0]-> ? -chain[1]-> ? ...
        Returns triples only on paths that complete the full chain.
        """
        if not chain:
            return []
        frontier: List[Tuple[str, List[Triple]]] = [(start, [])]
        for r in chain:
            nxt: List[Tuple[str, List[Triple]]] = []
            for node, path in frontier:
                for o in self.fwd_sr.get((node, r), []):
                    nxt.append((o, path + [(node, r, o)]))
            frontier = nxt
            if not frontier:
                return []
        out: List[Triple] = []
        for _, path in frontier:
            out.extend(path)
        return _dedupe(out)

    def _typed_backward(self, terminal: str, chain: List[str]) -> List[Triple]:
        """
        Follow the chain backward: ? -chain[-1]-> terminal,
        then ? -chain[-2]-> previous, etc.
        Returns triples only on paths that complete the full chain.
        """
        if not chain:
            return []
        rels = list(reversed(chain))
        frontier: List[Tuple[str, List[Triple]]] = [(terminal, [])]
        for r in rels:
            nxt: List[Tuple[str, List[Triple]]] = []
            for node, path in frontier:
                for s in self.rev_ro.get((r, node), []):
                    nxt.append((s, path + [(s, r, node)]))
            frontier = nxt
            if not frontier:
                return []
        out: List[Triple] = []
        for _, path in frontier:
            out.extend(path)
        return _dedupe(out)

    # -- untyped BFS (fallback) -------------------------------------------

    def _bfs_subgraph(self, seeds: List[str], hops: int) -> List[Triple]:
        visited = set(seeds)
        frontier = list(seeds)
        collected: List[Triple] = []
        seen: set = set()

        for _ in range(hops):
            new_frontier: List[str] = []
            for node in frontier:
                for r, o in self.fwd.get(node, []):
                    t = (node, r, o)
                    if t not in seen:
                        seen.add(t)
                        collected.append(t)
                    if o not in visited:
                        visited.add(o)
                        new_frontier.append(o)
                    if len(collected) >= self.max_triples:
                        return collected
                if self.bidirectional:
                    for r, s in self.rev.get(node, []):
                        t = (s, r, node)
                        if t not in seen:
                            seen.add(t)
                            collected.append(t)
                        if s not in visited:
                            visited.add(s)
                            new_frontier.append(s)
                        if len(collected) >= self.max_triples:
                            return collected
            frontier = new_frontier
            if not frontier:
                break
        return collected


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dedupe(triples: List[Triple]) -> List[Triple]:
    seen: set = set()
    out: List[Triple] = []
    for t in triples:
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# Formatting for prompts (unchanged)
# ---------------------------------------------------------------------------

def format_triples_as_text(triples: List[Triple]) -> str:
    return "\n".join(f"{s} -- {r} -- {o}" for s, r, o in triples)


def format_subgraph_as_bullets(
    triples: List[Triple],
    as_lists: bool = True,
) -> str:
    by_subject: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for s, r, o in triples:
        by_subject[s][r].append(o)

    lines: List[str] = []
    for s, rels in by_subject.items():
        if as_lists:
            parts = []
            for r, objs in rels.items():
                if len(objs) == 1:
                    parts.append(f"{r} -> {objs[0]}")
                else:
                    parts.append(f"{r} -> [{', '.join(objs)}]")
            lines.append(f"{s}: " + "; ".join(parts))
        else:
            for r, objs in rels.items():
                for o in objs:
                    lines.append(f"{s}: {r} -> {o}")
    return "\n".join(lines)
