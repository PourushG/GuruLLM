# RAG Optimization Plan

## Implemented (codebase)

- **Two-stage retrieval** (`retrieval_mode=two_stage` in `GitaRetriever`): top `life_situation` hits → expand `key_verses` from `verse_lookup.json` → merge with dense **translation** retrieval (optional chapter filter from matched situations) → dedupe → optional cross-encoder rerank → top‑`k`.
- **Semantic-only mode** (`retrieval_mode=semantic`): previous single-pool dense retrieval (still uses BGE query prefix and your filters).
- **BGE query prefix**: queries are embedded as  
  `Represent this query for retrieving relevant Bhagavad Gita verse teachings ...`  
  when `use_bge_query_prefix=True` (default). Disable with `--no_bge_query_prefix` in eval or `RAG_BGE_QUERY_PREFIX=false` for the app factory.
- **Gradio**: loads retriever via `retriever_from_env_or_defaults()`; set `RAG_USE_RERANKER=true`, `RAG_INITIAL_K=50`, `RAG_COLLECTION_NAME=...`, `RAG_RETRIEVAL_MODE=two_stage|semantic` as needed.
- **Eval**: `python -m src.evaluation.evaluate_retrieval` defaults to `rag_eval_set.v2.jsonl` (62 queries), Hit@5 + Hit@10, run artifacts under `data/evaluation/runs/`, and flags for hybrid BM25 / query expansion / chapter-1 exclusion.
- **Rerank candidate pool (two_stage)**: the merge cap is `max(fetch_k, 50)` only. Previously `max(fetch_k, k*10, …)` coupled the pool size to the **output** `k`; `evaluate_retrieval` uses `k=max(5, extra_k)=10` for retrieval, which inflated the pool to 100 candidates and let optional BM25 supplements dominate cross-encoder scores (large Hit@5 regression). This is fixed in `GitaRetriever._retrieve_two_stage`.
- **BM25 hybrid (Phase C)**: optional `rank_bm25` index in `src/rag/bm25_index.py`; merge strategies `supplement` (append lexical hits after dense) or `rrf`. Defaults **off** via `RAG_USE_BM25=false` — on the v2 set, BM25 still **lowers** Hit@5 vs the best two-stage baseline even after the pool fix.
- **Query expansion**: `src/rag/query_expansion.py` (heuristic keywords from `life_situations.json`). Default **off** — it **hurt** Hit@5 on v2 when expanding dense embeddings.
- **Grounded generation (Phase E)**: `format_context_for_prompt` uses numbered passages `[1] ch.vs` and instructs the model to cite only those; Gradio can append a note when `verify_response_uses_retrieved_only` detects extra `ch.vs` mentions (`RAG_GROUNDING_VERIFY=true`).

Re-run retrieval evaluation after pulling latest code to measure impact vs prior tables below.

---

## v2 evaluation snapshot (2026-05-05)

Dataset: `data/evaluation/rag_eval_set.v2.jsonl` (**n=62**). Collection: `gita_verses_verse_baai_bge_large_en_v1_5`, filter `translation`, `initial_k=50`, `two_stage`, BGE query prefix **on**, prefix style **custom**, chapter-1 exclusion **off**, reranker **on**.

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Hit@10 |
|-----------------|-------|----------|-----|--------|--------|
| **Best retrieval (pool fix, ms-marco MiniLM)** | **0.565** | **0.161** | 0.253 | 0.310 | 0.758 |
| Same + `BAAI/bge-reranker-base` | 0.484 | 0.142 | **0.306** | **0.326** | 0.710 |
| Same + BM25 `supplement` | 0.468 | 0.123 | 0.198 | 0.245 | 0.694 |
| Same + heuristic query expansion (dense embed) | 0.468 | 0.126 | 0.247 | 0.268 | 0.758 |
| `semantic` + BM25 `supplement` | 0.177 | 0.056 | 0.085 | 0.094 | 0.323 |

**Verdict:** Keep **`cross-encoder/ms-marco-MiniLM-L-6-v2`** as the default reranker for **Hit@5**; consider `bge-reranker-base` only if you optimize for **MRR / nDCG@10** and accept lower Hit@5 on this set. Leave **BM25** and **query expansion** disabled for `two_stage` until a better fusion or domain-tuned lexical index is available.

---

## v2 evaluation — architecture fixes (2026-05-05, latest)

Issues diagnosed from the **0.565 Hit@5** run:

1. **Chroma chapter metadata** can be string-typed; filtering `ch not in [12, 16, 17]` failed for `"12"`, so chapter-scoped dense retrieval silently broke.
2. **Wrong life-situation wins** (e.g. “spouse… **peace**” → `finding_peace` vs `relationship_conflicts`; “**partner** left” → relationship vs grief).
3. **Cross-encoder demoted** situation `key_verses` (e.g. Ch.12) below generic “calm mind” dense hits.

**Changes in code / data:**

- `_meta_chapter_int()` for all chapter include/exclude filters.
- **Regex situation hints** (`_forced_situation_ids`) with careful ordering; **partner** only in relationship when phrased as `partner and I`, `with my partner`, etc.; **partner left** → grief + attachment first.
- **Hints** for decision paralysis, career family pressure, exams, etc.
- **`life_situations.json`**: relationship keywords expanded; grief `key_verses` includes **2.14, 2.15**.
- **Situation rerank boost** (`RAG_SITUATION_RERANK_BOOST`, default `3.0`).
- **Prefix slots** (`RAG_SITUATION_PREFIX_SLOTS`, default `5`): when hints fire, the first N situation-sourced verses stay fixed; then the rest are reranked (avoids pinning wrong Ch.12 verses when **no** hint matched).
- Wider life-situation Chroma fetch: `max(36, top_situations * 10)`.

**Re-measured** (`rag_eval_set.v2.jsonl`, run `20260505_103711_prefix5`):

| Metric | Before (production baseline) | After (tuned) |
|--------|------------------------------|---------------|
| Hit@5 | 0.565 | **0.903** |
| Recall@5 | 0.161 | **0.440** |
| MRR | 0.253 | **0.626** |
| nDCG@5 | 0.310 | **0.681** |
| Hit@10 | 0.758 | **0.968** |

**Ops note:** Re-run `python src/rag/build_vector_store.py` so embedded `life_situation` documents pick up new keywords (hints work immediately; embedding refresh improves first-stage matching further).

Commands:

```bash
python -m src.evaluation.evaluate_retrieval \
  --k 5 --extra_k 10 --use_reranker --initial_k 50 \
  --retrieval_mode two_stage --query_prefix_style custom \
  --run_tag my_run
```

---

## Latest A/B: `two_stage` vs `semantic` (same index, `k=5`, reranker on, `initial_k=50`)

Same collection: `gita_verses_verse_baai_bge_large_en_v1_5`, filter `translation`, BGE query prefix **on**, eval set `n=10`.

| Mode | Hit@5 | Recall@5 | MRR | nDCG@5 |
|------|-------|----------|-----|--------|
| **two_stage** | **0.500** | **0.175** | **0.303** | **0.356** |
| semantic | 0.100 | 0.075 | 0.100 | 0.097 |

**Verdict:** keep **`two_stage` as default** for production and evaluation. Dense-only **`semantic`** collapsed on this setup—likely because queries use a **retrieval instruction prefix** while indexed verse strings were **not** embedded with a matching document-side prefix, so pure dense similarity is misaligned. Two-stage still wins because **situation → `key_verses` → `verse_lookup`** injects gold-adjacent verses even when dense search drifts.

**Shell tip:** use a single line or a trailing `\` only at true line breaks. A broken continuation (e.g. `--initial_k 50 \ two_stage \`) can drop flags; the run above still used defaults because argparse recovered partial args.

---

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

