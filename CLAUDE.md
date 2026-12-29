# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Gita Guru LLM — a spiritual-guidance chatbot that answers real-life problems (career, grief, anxiety, anger…) using Bhagavad Gita verses. It is a **hybrid RAG + fine-tuning** system: RAG grounds verse citations to prevent hallucination, while an (optional) fine-tuned LoRA gives the guru persona. The base/generation model is Gemma 4 (`google/gemma-4-31B-it`).

## Pipeline order (must run in sequence)

The data and vector store are **not** checked into git (see `.gitignore`: `data/raw/verses/*.json`, `data/processed/vector_store/`). They must be regenerated before anything works:

```bash
pip install -r requirements.txt
python src/data_processing/collect_gita_data.py    # downloads 700 verses from github.com/gita/gita → data/processed/*.json
python src/rag/build_vector_store.py               # embeds into ChromaDB at data/processed/vector_store/
python app/gradio_app.py                            # serves UI on http://localhost:7860
```

`setup_project.py` automates the install + collect + build steps interactively. Note: `data/processed/*.json` (verses, lookups, life_situations, chapter_summaries) **are** committed, so step 1 (collect) can be skipped — but the `vector_store/` is not, so `build_vector_store.py` always needs to run on a fresh clone.

## Critical gotcha: collection name mismatch

`build_vector_store.py` derives the collection name from the embedding model + chunking strategy, e.g. default → **`gita_verses_verse_baai_bge_large_en_v1_5`** (see `_sanitize_model_name`). There are **two different defaults** for the read side, and they disagree:
- `GitaRetriever()` (direct constructor) defaults to the bare name **`gita_verses`** (`COLLECTION_NAME` in `retriever.py`).
- `retriever_from_env_or_defaults()` (the factory the **Gradio app** uses) defaults to the **long derived name** `gita_verses_verse_baai_bge_large_en_v1_5`, overridable via `RAG_COLLECTION_NAME`.

So a default build + default app launch **matches** (both long), but a default build + `python src/rag/retriever.py` smoke test **fails** (smoke test instantiates `GitaRetriever()` → bare name). The retriever does **not** read collection_name from `configs/model_config.yaml`; names come from constructor args or `RAG_*` env vars. To pin a name regardless:
```bash
python src/rag/build_vector_store.py --collection_name gita_verses   # build under the bare name
RAG_COLLECTION_NAME=gita_verses python app/gradio_app.py             # point the app at it
```
The evaluation scripts and `rag.collection_name` in config expect the long derived name. Building with `--passage_prefix` appends `_ppfx` to the derived name, so the app/eval won't find it unless you pass that name explicitly. Keep this in mind whenever you touch builds, the app, the retriever smoke test, or eval.

## Running, testing, evaluating

```bash
# Backends are selectable at runtime (in-app radio) or via env:
USE_MOCK=true python app/gradio_app.py        # no GPU — keyword-matched canned responses (MockGitaGuruModel)
GURU_BACKEND=ollama python app/gradio_app.py  # Ollama Cloud gemma4:31b-cloud (needs OLLAMA_API_KEY)
# default backend = "local" (Hugging Face Gemma; needs GPU, falls back to mock on load failure)

python src/rag/retriever.py                   # smoke-test retrieval with sample queries
python src/inference/model.py                 # smoke-test the mock model

# Retrieval metrics (Hit@k / Recall@k / MRR / nDCG@k). Default eval set is v2
# (data/evaluation/rag_eval_set.v2.jsonl, 62 queries); v1 is kept for history — validate retrieval changes on v2.
# Canonical config matching the app defaults (Hit@5 0.903 / Recall@5 0.635 / MRR 0.776 / nDCG@5 0.801):
python -m src.evaluation.evaluate_retrieval --k 5 \
  --collection_name gita_verses_verse_baai_bge_large_en_v1_5 --filter_type translation \
  --use_emotion --emotion_weight 0.6 --run_tag my_experiment
# add --use_reranker --initial_k 30 to rerank with a cross-encoder; --eval_path to pick another set
# Each run writes data/evaluation/runs/<timestamp>_<run_tag>/{queries.jsonl,summary.json} (--no_save to skip).
# Compare against the baseline in data/evaluation/runs/*_FINAL_emotion_w06/summary.json.

# Safety regression probes (must-include / must-not-include), set: data/evaluation/safety_probes.v1.jsonl
python -m src.evaluation.evaluate_safety --backend local   # or --backend ollama
```

There is no test runner configured despite `pytest` being in requirements; the `tests/` dir referenced in the README does not exist. "Tests" here means the eval scripts above and the `__main__` smoke tests in modules.

## Fine-tuning (GPU only)

```bash
python src/training/train_lora.py   # QLoRA SFT via TRL, reads configs/training_config.yaml
```
Needs `data/training/train.jsonl` (generate with `src/data_processing/generate_training_data.py`). Outputs a LoRA adapter to `outputs/gita-guru-lora/final`. To serve it: `GitaGuruModel(lora_path="outputs/gita-guru-lora/final")`. Training data formats accepted by `format_conversation`: `conversations` (multi-turn), `instruction`/`response`, or `user`/`assistant` (+ optional `system`).

## Architecture

**Request flow** (`app/gradio_app.py` → `respond()`): user message → `GitaRetriever.retrieve_with_context()` builds verse context → backend `.generate(user_message, context, chat_history)` → response → `verify_response_uses_retrieved_only()` flags any verse refs the model cited that were **not** in the retrieved set (anti-hallucination guard). RAG can be toggled off in the UI.

**Two backends share one `generate()` contract** so the app treats them interchangeably:
- `src/inference/model.py` — `GitaGuruModel` (HF Transformers, 4-bit QLoRA, optional LoRA adapter) and `MockGitaGuruModel` (keyword templates). `get_model(use_mock=...)` is the factory; it falls back to mock if the real model fails to load.
- `src/inference/ollama_guru.py` — `GitaGuruOllamaModel` (LangChain `ChatOllama` → Ollama Cloud). `_content_to_plain_text` normalizes structured LangChain content blocks to a plain string for Gradio.

Both build the prompt the same way: system prompt (from `configs/model_config.yaml` `system_prompt`, with a hardcoded `_default_system_prompt` fallback) + retrieved verse context appended to the system message + chat history + user message.

**RAG layer** (`src/rag/`):
- `build_vector_store.py` — explodes each verse into multiple ChromaDB documents (Sanskrit, each translation, each commentary) plus life-situation and chapter-summary docs. Each doc carries metadata (`type`, `verse_ref`, `chapter`, `author`…). CPU-only. Two chunking strategies: `verse` (one doc per translation/commentary) and `semantic` (sentence-grouped chunks via `_split_semantic_chunks`).
- `retriever.py` — `GitaRetriever`. **Important:** it encodes the query with the *same* SentenceTransformer used at index time and passes `query_embeddings` (not `query_texts`) to avoid a dimension mismatch — BGE is 1024-d, Chroma's default embedder is 384-d. Dedups by `verse_ref`. `retrieve_with_context` resolves refs against `verse_lookup.json` for full verse data. **Construct the app's retriever via `retriever_from_env_or_defaults()`, not `GitaRetriever(...)` directly** — the factory reads the `RAG_*` env vars below and applies the tuned two-stage defaults.
- `bm25_index.py` — `GitaBM25Index` (lexical retrieval over processed verses) + `reciprocal_rank_fusion`. Used only when BM25 is enabled.
- `query_expansion.py` — `match_situations` (token-overlap match to `life_situations.json`) + `expand_query` (heuristic keyword expansion). Used only when query expansion is enabled.

**RAG optimization layer** (the substance behind commits "optimization strategies" / "RAG accuracy optimized by 80%"; benchmarks in `docs/optimization_plan.md`, e.g. Hit@5 ~0.565 → ~0.903). The pipeline inside `retrieve()`:
1. **Two-stage retrieval** (`retrieval_mode="two_stage"`, the default): regex `_SITUATION_QUERY_HINTS` detect a life situation (career, grief, anger…) and force its curated key verses (`_forced_situation_ids`) into the candidate pool / prefix slots before dense merge. This is the single biggest accuracy lever — tuned via `situation_rerank_boost` and `situation_prefix_slots`.
2. **BGE query prefix** (`use_bge_query_prefix`): prepends one of `BGE_QUERY_PREFIXES` (`none`/`official`/`custom`); default `custom`, empirically best for situation matching.
3. **Emotion/sentiment-aware situation selection** (`src/rag/emotion.py`, `use_emotion`, **on by default**): a distilbert emotion classifier (`bhadresh-savani/distilbert-base-uncased-emotion`, CPU, safetensors) + VADER sentiment score the query's emotion distribution; `_emotion_order_situations` re-ranks the embedding-matched life-situations by `embed_rank + emotion_weight·affinity` (affinity = emotion·situation signature in `SITUATION_EMOTIONS`), so the emotionally-congruent situation is forced/prefix-pinned first, and a strong-affinity situation the embedding missed can be *rescued*. `emotion_weight=0.6` is the tuned optimum (1.0 ok, 1.5 collapses Hit@5). Falls back to a keyword lexicon if the model can't load. **This supersedes the cross-encoder reranker**: on v2 both hit Hit@5 0.903, but emotion gives far better Recall@5 (0.64 vs 0.44) / MRR (0.78 vs 0.62) / nDCG@5 (0.80 vs 0.68) and skips the rerank pass. Backend-independent (no LLM), so retrieval eval still measures it.
4. **Cross-encoder rerank** (`reranker.enabled`, now **off** by default): fetch `initial_k` candidates, rerank to top-k. Trades Recall/MRR/nDCG for a marginal Hit@5/Hit@10 gain; enable only if you specifically need higher Hit@10.
5. **BM25 hybrid** (`use_bm25`, off by default): `supplement` (add lexical hits) or `rrf` (reciprocal-rank fusion).
6. **Query expansion** (`use_query_expansion`, off by default): expand with situation keywords, optionally fold into the embedding (`expand_embedding_with_keywords`).

Toggle all of the above at runtime via env vars read by `retriever_from_env_or_defaults()`: `RAG_COLLECTION_NAME`, `RAG_EMBEDDING_MODEL`, `RAG_RETRIEVAL_MODE`, `RAG_BGE_QUERY_PREFIX`, `RAG_QUERY_PREFIX_STYLE`, `RAG_TOP_SITUATIONS`, `RAG_USE_EMOTION`/`RAG_EMOTION_METHOD`/`RAG_EMOTION_WEIGHT`/`RAG_EMOTION_MIN_AFFINITY`/`RAG_EMOTION_RESCUE`, `RAG_USE_RERANKER`/`RAG_RERANKER_MODEL`, `RAG_USE_BM25`/`RAG_HYBRID_STRATEGY`/`RAG_BM25_SUPPLEMENT_K`/`RAG_RRF_K`, `RAG_USE_QUERY_EXPANSION`/`RAG_EXPAND_EMBEDDING`, `RAG_SITUATION_RERANK_BOOST`, `RAG_SITUATION_PREFIX_SLOTS`, `RAG_EXCLUDE_CH1`. The `rag:` block in `configs/model_config.yaml` documents the same knobs but the retriever does **not** read that file — env vars / constructor args only. Note `RAG_USE_EMOTION` defaults to **true** in the factory but the `GitaRetriever` constructor defaults `use_emotion=False` (the eval passes `--use_emotion` explicitly).

**Data layer** (`data/processed/`, produced by `collect_gita_data.py`): `gita_verses.json` (structured verses), `verse_lookup.json` (keyed by `"chapter.verse"`), `life_situations.json` (14 curated situation→verse mappings, defined inline in `create_life_situation_mappings`), `chapter_summaries.json` (18 summaries, inline in `create_chapter_summaries`). The life-situation and chapter content is hand-authored in `collect_gita_data.py`, not downloaded — edit it there.

## Conventions

- All scripts compute `PROJECT_ROOT = Path(__file__).parent.parent.parent` and use absolute paths from it; they're runnable both as modules (`python -m src...`) and as files.
- Verse references appear in two forms: storage/retrieval uses `"BG 2.47"`, lookups and eval gold use `"2.47"`. `_verse_ref_to_key` normalizes between them.
- `configs/model_config.yaml` is the runtime config (model, RAG, inference, ollama_cloud, system_prompt). `configs/training_config.yaml` is training-only. The retriever does not read RAG config — pass embedding model / collection name as constructor args.
- `PLAN.md` is roadmap/design notes — treat as intent, not current state. `docs/optimization_plan.md` is different: it logs **realized** retrieval experiments with before/after metrics and is the reference for why the two-stage / reranker / prefix defaults are set as they are.
