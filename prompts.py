#!/usr/bin/env python3
"""
Prompt templates for KG-grounded QA experiments.

Design principles:
  - Context-free and retrieval-based methods use distinct system instructions.
  - Shared answer format across methods.
  - The final line always follows "Answer: <...>" so extraction is uniform.
  - No dependency on retriever or dataset modules; callers pass ready strings.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Method identifiers
# ---------------------------------------------------------------------------

METHOD_B0 = "B0_zero_shot"
METHOD_B1 = "B1_few_shot_icl"
METHOD_N1 = "N1_rag_triples"
METHOD_N2 = "N2_rag_verbalized"
# H1 (hybrid) reuses N1 or N2 prompt at inference, so no separate method
# identifier is needed here.

ALL_METHODS = (METHOD_B0, METHOD_B1, METHOD_N1, METHOD_N2)


# ---------------------------------------------------------------------------
# Shared blocks
# ---------------------------------------------------------------------------

# Context-aware instruction, used by RAG methods (N1, N2) and by the
# hybrid (H1, which reuses N1/N2 prompts).
#
# DO NOT CHANGE THIS STRING. Existing N1/N2 predictions and reports were
# produced with it, and any modification invalidates those runs.
SYSTEM_INSTRUCTION_RAG = (
    "You are a question-answering assistant over a knowledge graph.\n"
    "Facts are given as triples of the form `subject -- relation -- object`.\n"
    "\n"
    "Find the triple (or chain of triples) in the context that answers the "
    "question, and return the entity from that triple (or chain) that the "
    "question asks for. The answer must be a single entity that appears in "
    "the context. Do not explain your reasoning. If no triple in the context "
    "answers the question, reply with \"I don't know\"."
)

# Context-free instruction, used by the baselines (B0, B1) and by P1
# training and inference (P1 is run as B0 with a LoRA adapter).
#
# The RAG instruction above presupposes a retrieved context and contains
# an explicit abstention clause. Applied without a context it causes the
# model to abstain on almost every question: in our runs this produced
# 80.7% abstention and 0.017 accuracy on MetaQA 1-hop. This instruction
# forces a best-effort answer instead, which is what a baseline should
# measure.
SYSTEM_INSTRUCTION_FREE = (
    "You are a question-answering assistant. Answer the question from your "
    "knowledge. The answer must be a short entity name. Do not explain your "
    "reasoning."
)

# Backwards-compatible alias. Any code that imports SYSTEM_INSTRUCTION
# directly gets the RAG variant; build_messages below selects the correct
# variant automatically based on the method argument.
SYSTEM_INSTRUCTION = SYSTEM_INSTRUCTION_RAG

ANSWER_INSTRUCTION = (
    "Provide your answer in the format:\n"
    "Answer: <your answer>\n"
    "If the question has several valid answers, put each on its own "
    "line, each starting with \"Answer:\". Do not use commas to "
    "separate answers."
)

# --- RAG format hints (unchanged, frozen with N1/N2 runs) -----------------

FORMAT_HINT_SYNTHETIC = (
    "In this knowledge graph, entities are identifiers of the form "
    "`e_xxxxx` (e.g., `e_7b19c`) and relations are identifiers of the form "
    "`r_xx` (e.g., `r_03`). Questions are phrased symbolically:\n"
    "- \"What is <relation> of <entity>?\" asks for the object of the "
    "matching triple.\n"
    "- \"Which entity has <relation> equal to <entity>?\" asks for its "
    "subject.\n"
    "- \"If X -<r1>-> Y -<r2>-> ... <terminal>, what is X?\" asks for the "
    "start of the matching chain."
)

FORMAT_HINT_METAQA = (
    "In this knowledge graph, entities are natural-language names (e.g., "
    "\"Michelle Trachtenberg\") and relations are natural-language phrases. "
    "Questions are asked in natural language. Every fact you need is "
    "encoded as a triple `subject -- relation -- object`: to answer "
    "\"what films did X appear in?\", find triples whose object is X and "
    "whose relation is `starred_actors`, and return their subjects. "
    "Do not reply with \"I don't know\" if at least one matching triple "
    "is present in the context."
)

# --- Context-free format hints (new, for B0/B1/P1) -------------------------

FORMAT_HINT_SYNTHETIC_FREE = (
    "In this knowledge graph, entities are identifiers of the form "
    "`e_xxxxx` (e.g., `e_7b19c`) and relations are identifiers of the form "
    "`r_xx` (e.g., `r_03`). Questions are phrased symbolically:\n"
    "- \"What is <relation> of <entity>?\" asks for the object of the "
    "matching triple.\n"
    "- \"Which entity has <relation> equal to <entity>?\" asks for its "
    "subject.\n"
    "- \"If X -<r1>-> Y -<r2>-> ... <terminal>, what is X?\" asks for the "
    "start of the matching chain."
)

FORMAT_HINT_METAQA_FREE = (
    "In this domain, entities are natural-language names (e.g., "
    "\"Michelle Trachtenberg\") and relations are natural-language phrases "
    "(e.g., `starred_actors`, `directed_by`). Answer with the entity name "
    "that the question asks for."
)

FORMAT_HINT_MORTAR = (
    "In this knowledge graph, entities are building-specific "
    "identifiers (e.g., `bldg1::AHU01`), and ontology classes "
    "have identifiers such as `brick::VAV`.\n"
    "Relations include `feeds`, `isFedBy`, `hasPart`, "
    "`isPartOf`, `hasPoint`, `isPointOf`, and `type`.\n"
    "Follow the relations in the order specified in the question. "
    "At each step, check that the reached entity belongs to "
    "the required class using the `type` triples.\n"
    "Return the final entity identifiers exactly as they appear "
    "in the context, including the building prefix."
)

FORMAT_HINT_MORTAR_FREE = (
    "In this domain, entities are building-specific identifiers "
    "(e.g., `bldg1::AHU01`), and ontology classes have identifiers "
    "such as `brick::VAV`.\n"
    "Questions specify a starting entity, a sequence of relations, "
    "and class constraints for the reached entities.\n"
    "Return the requested final entity identifiers, including "
    "the building prefix."
)

# Passed through --format-hint to inference.py; unchanged externally.
FORMAT_HINTS = {
    "synthetic": FORMAT_HINT_SYNTHETIC,
    "metaqa": FORMAT_HINT_METAQA,
    "mortar": FORMAT_HINT_MORTAR,
    "none": None,
}

# Internal mapping: when a context-free method is selected, swap the RAG
# hint for its context-free variant. This lets inference.py and
# train_peft.py continue to pass the dataset key ("synthetic" / "metaqa")
# without modification.
_FREE_HINT_FOR = {
    FORMAT_HINT_SYNTHETIC: FORMAT_HINT_SYNTHETIC_FREE,
    FORMAT_HINT_METAQA: FORMAT_HINT_METAQA_FREE,
    FORMAT_HINT_MORTAR: FORMAT_HINT_MORTAR_FREE,
}

# Methods that operate without a retrieved context.
# P1 is run as METHOD_B0 with a LoRA adapter, so it inherits this.
_CONTEXT_FREE_METHODS = (METHOD_B0, METHOD_B1)

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_ZERO_SHOT_TEMPLATE = (
    "{system}\n\n"
    "Question: {question}\n\n"
    "{answer_instruction}"
)

_FEW_SHOT_TEMPLATE = (
    "{system}\n\n"
    "Examples:\n"
    "{examples}\n\n"
    "Question: {question}\n\n"
    "{answer_instruction}"
)

_RAG_TEMPLATE = (
    "{system}\n\n"
    "Context:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "{answer_instruction}"
)

_FEW_SHOT_RAG_TEMPLATE = (
    "{system}\n\n"
    "Context:\n"
    "{context}\n\n"
    "Examples:\n"
    "{examples}\n\n"
    "Question: {question}\n\n"
    "{answer_instruction}"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_example(question: str, answer: str) -> str:
    """Format one in-context example."""
    return f"Question: {question}\nAnswer: {answer}"


def format_examples(
    examples: Sequence[Tuple[str, str]],
) -> str:
    """Format a list of (question, answer) pairs, one per block."""
    return "\n\n".join(format_example(q, a) for q, a in examples)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_messages(
    method: str,
    question: str,
    context: Optional[str] = None,
    examples: Optional[Sequence[Tuple[str, str]]] = None,
    format_hint: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Returns (system_message, user_message).

    Both the system instruction and the format hint are selected based
    on `method`:

      - B0 / B1 / P1 (run as B0 with an adapter) use the context-free
        variants, because they operate without a retrieved context.
      - N1 / N2 / H1 (run as N1 or N2 with an adapter) use the
        context-aware variants, matching the existing N1/N2 runs.

    Callers pass the dataset key's value (e.g. FORMAT_HINTS["metaqa"]);
    build_messages swaps in the context-free variant automatically when
    the method requires it.
    """
    if method in _CONTEXT_FREE_METHODS:
        system = SYSTEM_INSTRUCTION_FREE
        if format_hint in _FREE_HINT_FOR:
            format_hint = _FREE_HINT_FOR[format_hint]
    else:
        system = SYSTEM_INSTRUCTION_RAG

    parts: List[str] = []
    if format_hint:
        parts.append(format_hint)
        parts.append("")
    if context:
        parts.append("Context:")
        parts.append(context)
        parts.append("")
    if examples:
        parts.append("Examples:")
        parts.append(format_examples(examples))
        parts.append("")
    parts.append(f"Question: {question}")
    parts.append("")
    parts.append(ANSWER_INSTRUCTION)

    user = "\n".join(parts)
    return system, user


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    q = "What is r_03 of e_a3f2k?"
    system, user = build_messages(
        METHOD_N1, q,
        context="e_a3f2k -- r_03 -- e_7b19c",
        format_hint=FORMAT_HINTS["synthetic"],
    )
    print("SYSTEM:\n", system)
    print("\nUSER:\n", user)
