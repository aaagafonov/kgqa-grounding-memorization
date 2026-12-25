# KGQA Grounding and Memorization

Companion code for the paper **Grounding and Memorization: Parameter-Efficient Fine-Tuning for Knowledge Graph Question Answering** (ICAART 2027).

We investigate retrieval-based grounding and retrieval-free parametric memorization in knowledge graph question answering (KGQA) using Qwen2.5-3B-Instruct and Low-Rank Adaptation (LoRA). The grounding experiments use Synthetic-Rand and MetaQA, while the memorization experiments use Synthetic-Rand and Kinships.

## Experimental configurations

| Configuration | LoRA training | KG context at inference |
|---|---|---|
| Zero-shot LLM | None | No |
| Frozen LLM + retrieval | None | Yes |
| QA-adapted LLM | Task-specific QA only | No |
| QA-adapted LLM + retrieval | Task-specific QA only | Yes |
| Retrieval-conditioned LoRA | Task-specific QA + retrieved KG triples | Yes |
| One-hop QA LoRA | One-hop QA with complete answer sets | No |

The first five configurations address retrieval-based grounding and its control settings. The last is used to investigate parametric memorization and compositional generalization without retrieval.

## Installation

Install the dependencies in a Python environment with CUDA support. All experiments use bfloat16 precision.

```bash
pip install -r requirements.txt
```

For batched inference with vLLM (the default backend in the experiment runners), install `requirements-vllm.txt`. Alternatively, select `--backend transformers`.

## 1. Dataset preparation

Knowledge graphs are stored as headerless TSV files with one `subject<TAB>relation<TAB>object` triple per line. QA datasets are stored as JSON lists containing questions, answers, hop counts, and, where applicable, graph-path metadata.

### Synthetic-Rand

```bash
python -m preparation.generate_synthetic \
    --out-dir data/synthetic-rand --seed 42

python -m data --synthetic-dir data/synthetic-rand
```

The generated graph contains 5,000 symbolic entities and 10 relation types. The main test set contains 800 one-hop, 700 two-hop, and 500 three-hop questions.

For the memorization experiments, generate one-hop QA pairs in both directions with complete graph-valid answer sets:

```bash
python -m preparation.prepare_synthetic_memorization \
    --kg data/synthetic-rand/kg.tsv \
    --test-items data/synthetic-rand/test.json \
    --out-dir data/synthetic-rand/memorization-all \
    --ambiguity all --directions both --seed 42
```

The original evaluation questions are retained. The validation subset intentionally overlaps with the one-hop training set.

### MetaQA

Download [MetaQA](https://github.com/yuyuz/MetaQA) and place it in `data/MetaQA/`, including `kb.txt` and the QA files (`qa_train.txt`, `qa_dev.txt`, and `qa_test.txt`) under `1-hop/vanilla/` and `2-hop/vanilla/`.

```bash
python -m preparation.prepare_metaqa \
    --metaqa-root data/MetaQA --out-dir data/unified --variant vanilla
```

### Kinships

Place the complete Kinships graph (all original KG dataset splits combined) in `data/kinship/kg.tsv`.

```bash
python -m preparation.prepare_kinships \
    --kg data/kinship/kg.tsv --out-dir data/kinship --seed 42
```

Alternatively, install `requirements-data.txt` and add `--from-pykeen` to obtain the graph through PyKEEN.

The script generates one-hop training questions and 500 evaluation questions per hop (one, two, and three hops). One-hop evaluation questions overlap with training by design; multi-hop questions assess generalization to unseen compositions within the same graph.

## 2. Grounding and control experiments

The runner trains QA-only and retrieval-conditioned adapters separately and evaluates the five grounding and control configurations.

```bash
python -m grounding.run --dataset synthetic --gpu 0

python -m grounding.run --dataset metaqa --question-hops 1 2 --gpu 0
```

Separate adapters are trained for each MetaQA hop subset. The zero-shot MetaQA 2-hop configuration is omitted by default, as in the paper.

To run only retrieval-conditioned LoRA:

```bash
python -m grounding.run --dataset synthetic --gpu 0 \
    --configurations retrieval_conditioned
```

The QA-only adapter is evaluated both with and without retrieval. Graph context is obtained through relation-chain traversal or bidirectional breadth-first search (BFS), with a maximum of 30 triples per question. The default BFS depth is three during training and two during inference.

## 3. Parametric memorization

```bash
python -m memorization.run --dataset synthetic --gpu 0 \
    --epochs 5 --eval-strategy steps

python -m memorization.run --dataset kinships --gpu 0 \
    --epochs 20 --eval-strategy epoch
```

Both configurations use exclusively one-hop training questions with complete answer sets (`--answer-mode all`). No graph context is supplied during training or inference. Results are reported separately for training questions and evaluation questions, with a breakdown by hop.

### Model and training settings

The default configuration uses Qwen2.5-3B-Instruct with non-quantized LoRA applied to the attention projections (`q_proj`, `k_proj`, `v_proj`, and `o_proj`), rank 16, alpha 32, and dropout 0.05. Training uses AdamW, a learning rate of 1e-4, cosine decay, bfloat16 precision, gradient checkpointing, and completion-only loss. The effective batch size is 16.

The grounding runner uses up to two epochs, with evaluation and checkpointing every 100 optimizer steps and early stopping after three evaluations without improvement. Training parameters can be overridden through the command line.

## 4. Evaluation

The two experimental protocols use distinct evaluators:

- **Grounding:** Acc. measures answer correctness using dataset annotations or inverse-path validation. Ground. measures the fraction of predictions containing at least one KG entity.
- **Memorization:** AnyAcc measures whether at least one correct entity is returned. SetF1 and SetEM compare predicted entity sets with complete KG-derived answer sets. KGEnt is the mean per-question fraction of predicted entities belonging to the KG.

To evaluate precomputed predictions directly:

```bash
python -m grounding.evaluate \
    --items data/synthetic-rand/test.json \
    --predictions artifacts/grounding/synthetic-rand/predictions_frozen_retrieval.json \
    --kg data/synthetic-rand/kg.tsv \
    --out artifacts/grounding/synthetic-rand/report_frozen_retrieval.json

python -m memorization.evaluate \
    --items data/synthetic-rand/test.json \
    --predictions artifacts/memorization/synthetic-rand/test_predictions.json \
    --kg data/synthetic-rand/kg.tsv \
    --out artifacts/memorization/synthetic-rand/test_report.json \
    --summary-out artifacts/memorization/synthetic-rand/test_summary.json
```

Experiment outputs and logs are stored in `artifacts/`, and trained adapters in `adapters/`.
