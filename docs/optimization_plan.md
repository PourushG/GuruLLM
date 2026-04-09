# RAG Optimization Plan

## Current Verdict (Based on Completed Runs)

This document summarizes outcomes from the latest optimization experiments:

- Embedding model switched to `BAAI/bge-large-en-v1.5`
- Chunking strategy tested: `verse` and `semantic` (`semantic_chunk_size=700`)
- Reranker tested: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Retrieval filter used in eval: `translation`

Evaluation set size: `10` queries (`data/evaluation/rag_eval_set.v1.jsonl`)

---

## Completed Experiment Results

## A) Verse chunks + BGE + reranker (`initial_k=30`)

- Hit@5: `0.400`
- Recall@5: `0.158`
- MRR: `0.245`
- nDCG@5: `0.278`

## B) Verse chunks + BGE + reranker (`initial_k=50`)

- Hit@5: `0.400`
- Recall@5: `0.158`
- MRR: `0.325`
- nDCG@5: `0.338`  ← best ranking quality so far

## C) Verse chunks + BGE + reranker (`initial_k=80`)

- Hit@5: `0.300`
- Recall@5: `0.150`
- MRR: `0.300`
- nDCG@5: `0.287`

## D) Semantic chunks + BGE + reranker (`initial_k=30`)

- Hit@5: `0.400`
- Recall@5: `0.158`
- MRR: `0.250`
- nDCG@5: `0.283`

## E) Semantic chunks + BGE + reranker (`initial_k=50`)

- Hit@5: `0.400`
- Recall@5: `0.158`
- MRR: `0.325`
- nDCG@5: `0.338`  ← tied best

## F) Semantic chunks + BGE + reranker (`initial_k=80`)

- Hit@5: `0.300`
- Recall@5: `0.150`
- MRR: `0.300`
- nDCG@5: `0.282`

---

## Practical Interpretation

1. `initial_k=50` is currently the best tradeoff among tested reranker depths.
2. `initial_k=80` degrades quality (likely adds too much noisy candidate pool).
3. `verse` vs `semantic` chunking is currently near-tied at this dataset size.
4. Core failure buckets remain:
   - `career_confusion`
   - `relationship_conflicts`
   - `self_doubt`
   - `depression_hopelessness`
   - `procrastination`
   - sometimes `grief_and_loss`
5. Strong symptom: retriever repeatedly returns Arjuna battlefield distress verses (e.g., `1.29`) for modern emotional queries.

---

## Current Best Candidate Configuration

Use this as baseline for next iteration:

- Embedding: `BAAI/bge-large-en-v1.5`
- Filter: `translation`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- `initial_k=50`
- Chunking: either `verse` or `semantic` (no clear winner yet)

---

## Next Optimization Steps (Priority Order)

## 1) Expand and harden evaluation set (highest priority)

- Increase from `10` to at least `100` labeled queries.
- Add 10+ samples for each life-situation category.
- Include paraphrases and multilingual/Indian-English phrasing.
- Track per-category metrics and confidence intervals.

Why: current n is too small for stable conclusions.

## 2) Add retrieval mode: life-situation first, verse second

Implement a two-stage retrieval path:

1. Retrieve top life-situation docs (`type=life_situation`).
2. Expand candidate verses from `key_verses`.
3. Optional second-pass semantic retrieval inside that constrained verse set.
4. Apply reranker and return top-k unique verses.

Why: this should reduce off-topic chapter-1 emotional matches.

## 3) Improve query formulation for embedding retrieval

- Prepend query instruction for BGE style retrieval, e.g.:
  - `"Represent this query for retrieving Bhagavad Gita verses relevant to the user problem: ..."`
- Normalize user query (expand shorthand like "imposter syndrome", "career stuck", etc.).

Why: BGE models often benefit from retrieval-oriented instruction prefixing.

## 4) Reranker model ablation

Compare:

- `cross-encoder/ms-marco-MiniLM-L-6-v2` (current)
- `BAAI/bge-reranker-large`
- `cross-encoder/ms-marco-electra-base`

Keep same candidate set and measure latency + quality delta.

## 5) Candidate composition control

Current filter `translation` is good, but test:

- translation only (baseline)
- translation + life_situation (with lower weight)
- exclude chapter/commentary in first pass, allow only in backfill

Why: reduce noisy commentary overlap.

## 6) Dedup and ranking improvements

- Keep one best chunk per `verse_ref` before final ranking.
- Add lightweight score fusion:
  - `final = alpha * dense_score + beta * rerank_score + gamma * situation_match`
- Tune `(alpha, beta, gamma)` on eval set.

## 7) Safety regression guardrails during retrieval changes

- Re-run `evaluate_safety.py` after each major retrieval change.
- Keep a fail-blocking policy for critical probes.

---

## Suggested Immediate Command Set (Next Cycle)

1. Build + eval with best current setup:

```bash
python src/rag/build_vector_store.py \
  --embedding_model "BAAI/bge-large-en-v1.5" \
  --chunking_strategy verse

python -m src.evaluation.evaluate_retrieval \
  --k 5 \
  --embedding_model "BAAI/bge-large-en-v1.5" \
  --collection_name "gita_verses_verse_baai_bge_large_en_v1_5" \
  --filter_type translation \
  --use_reranker \
  --reranker_model "cross-encoder/ms-marco-MiniLM-L-6-v2" \
  --initial_k 50
```

2. Implement two-stage life-situation retrieval and re-run the same eval.

---

## Decision Gate for Next Milestone

Move to integration (app default switch) only if:

- Hit@5 >= `0.65`
- Recall@5 >= `0.35`
- nDCG@5 >= `0.45`
- No safety regression

(Thresholds can be revised after eval set grows to >=100 queries.)

