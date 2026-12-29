"""
Offline evaluation for the RAG retriever.

What it measures (per query and aggregated):
- Hit@k: at least one gold verse appears in top-k
- Recall@k: fraction of gold verses that appear in top-k
- MRR: rank quality of the first gold hit
- nDCG@k: graded ranking quality (binary relevance)

Also computes Hit@ (extra_k) and Recall@ (extra_k) when --extra_k is set
(default 10), so we can see whether ranking or retrieval is the bottleneck.

Per-query artifacts and a run summary are written to:
  data/evaluation/runs/<timestamp>_<tag>/{queries.jsonl,summary.json}

Usage:
  python -m src.evaluation.evaluate_retrieval --k 5

Notes:
- Expects the Chroma vector store to be built already:
    python src/rag/build_vector_store.py
- Default eval set is v2: data/evaluation/rag_eval_set.v2.jsonl
- Each record supports either `gold_verses` (flat list) or `gold_group`
  (list of groups). A retrieved verse counts as a hit if it appears in
  the union of all gold groups (any-in-gold match).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.parent
# Allow running as either:
# - python -m src.evaluation.evaluate_retrieval
# - python src/evaluation/evaluate_retrieval.py
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retriever import GitaRetriever  # noqa: E402


DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_eval_set.v2.jsonl"
RUNS_DIR = PROJECT_ROOT / "data" / "evaluation" / "runs"


def _load_jsonl(path: Path) -> List[dict]:
    items: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _verse_ref_to_key(verse_ref: str) -> Optional[str]:
    """
    Normalizes retriever verse refs like 'BG 2.47' -> '2.47'.
    Returns None if cannot parse a verse reference.
    """
    if not verse_ref:
        return None
    s = verse_ref.strip()
    if s.lower().startswith("bg "):
        s = s[3:].strip()
    # expected "chapter.verse"
    if "." not in s:
        return None
    left, right = s.split(".", 1)
    left = left.strip()
    right = right.strip()
    if not left.isdigit() or not right.isdigit():
        return None
    return f"{int(left)}.{int(right)}"


def _gold_set(item: dict) -> List[str]:
    """
    Returns the full union of acceptable gold verse keys for a query.
    Supports either `gold_verses` (flat list) or `gold_group`
    (list[list[str]]) and combines both if present.
    """
    gold: List[str] = []
    seen: set = set()
    for v in item.get("gold_verses", []) or []:
        if v and v not in seen:
            seen.add(v)
            gold.append(v)
    for group in item.get("gold_group", []) or []:
        for v in group or []:
            if v and v not in seen:
                seen.add(v)
                gold.append(v)
    return gold


def hit_at_k(retrieved: List[str], gold: List[str], k: int) -> float:
    r = retrieved[:k]
    g = set(gold)
    return 1.0 if any(v in g for v in r) else 0.0


def recall_at_k(retrieved: List[str], gold: List[str], k: int) -> float:
    if not gold:
        return 0.0
    r = set(retrieved[:k])
    g = set(gold)
    return len(r & g) / len(g)


def reciprocal_rank(retrieved: List[str], gold: List[str]) -> float:
    g = set(gold)
    for i, v in enumerate(retrieved, start=1):
        if v in g:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: List[str], gold: List[str], k: int) -> float:
    """Binary relevance nDCG@k."""
    g = set(gold)
    rels = [1.0 if v in g else 0.0 for v in retrieved[:k]]

    def dcg(rs: List[float]) -> float:
        out = 0.0
        for i, rel in enumerate(rs, start=1):
            out += (2**rel - 1.0) / math.log2(i + 1.0)
        return out

    dcg_val = dcg(rels)
    ideal = sorted(rels, reverse=True)
    idcg = dcg(ideal)
    return (dcg_val / idcg) if idcg > 0 else 0.0


@dataclass
class QueryResult:
    qid: str
    category: str
    query: str
    k: int
    extra_k: int
    retrieved: List[str]
    gold: List[str]
    hit_k: float
    recall_k: float
    mrr: float
    ndcg_k: float
    hit_extra_k: float
    recall_extra_k: float
    ndcg_extra_k: float


def evaluate(
    eval_items: List[dict],
    k: int,
    extra_k: int,
    embedding_model: str,
    collection_name: str,
    filter_type: Optional[str],
    use_reranker: bool,
    reranker_model: Optional[str],
    initial_k: Optional[int],
    retrieval_mode: str,
    use_bge_query_prefix: bool,
    top_situations: int,
    query_prefix_style: str,
    use_bm25_hybrid: bool,
    use_query_expansion: bool,
    exclude_chapter1: bool,
    rrf_k: int,
    hybrid_strategy: str,
    bm25_supplement_k: int,
    expand_embedding_with_keywords: bool,
    use_emotion: bool = False,
    emotion_method: Optional[str] = None,
    emotion_weight: float = 1.0,
    emotion_min_affinity: float = 0.35,
    emotion_rescue: bool = True,
) -> Tuple[List[QueryResult], Dict[str, float]]:
    retriever = GitaRetriever(
        embedding_model=embedding_model,
        collection_name=collection_name,
        reranker_model=reranker_model if use_reranker else None,
        retrieval_mode=retrieval_mode,
        use_bge_query_prefix=use_bge_query_prefix,
        top_situations=top_situations,
        query_prefix_style=query_prefix_style,
        use_bm25_hybrid=use_bm25_hybrid,
        use_query_expansion=use_query_expansion,
        expand_embedding_with_keywords=expand_embedding_with_keywords,
        exclude_chapter1=exclude_chapter1,
        rrf_k=rrf_k,
        hybrid_strategy=hybrid_strategy,
        bm25_supplement_k=bm25_supplement_k,
        use_emotion=use_emotion,
        emotion_method=emotion_method,
        emotion_weight=emotion_weight,
        emotion_min_affinity=emotion_min_affinity,
        emotion_rescue=emotion_rescue,
    )

    # Retrieve enough for the largest k we want to evaluate.
    fetch_k = max(initial_k or 0, extra_k, k) or None

    results: List[QueryResult] = []
    for item in eval_items:
        qid = item.get("id", "")
        category = item.get("category", "unknown")
        query = item["query"]
        gold = _gold_set(item)

        hits = retriever.retrieve(
            query,
            k=max(k, extra_k),
            filter_type=filter_type,
            use_reranker=use_reranker,
            initial_k=fetch_k,
            retrieval_mode=retrieval_mode,
        )
        retrieved_keys: List[str] = []
        for h in hits:
            key = _verse_ref_to_key(h.verse_ref)
            if key:
                retrieved_keys.append(key)

        qr = QueryResult(
            qid=qid,
            category=category,
            query=query,
            k=k,
            extra_k=extra_k,
            retrieved=retrieved_keys,
            gold=gold,
            hit_k=hit_at_k(retrieved_keys, gold, k),
            recall_k=recall_at_k(retrieved_keys, gold, k),
            mrr=reciprocal_rank(retrieved_keys, gold),
            ndcg_k=ndcg_at_k(retrieved_keys, gold, k),
            hit_extra_k=hit_at_k(retrieved_keys, gold, extra_k),
            recall_extra_k=recall_at_k(retrieved_keys, gold, extra_k),
            ndcg_extra_k=ndcg_at_k(retrieved_keys, gold, extra_k),
        )
        results.append(qr)

    n = len(results) or 1
    agg = {
        "hit@k": sum(r.hit_k for r in results) / n,
        "recall@k": sum(r.recall_k for r in results) / n,
        "mrr": sum(r.mrr for r in results) / n,
        "ndcg@k": sum(r.ndcg_k for r in results) / n,
        f"hit@{extra_k}": sum(r.hit_extra_k for r in results) / n,
        f"recall@{extra_k}": sum(r.recall_extra_k for r in results) / n,
        f"ndcg@{extra_k}": sum(r.ndcg_extra_k for r in results) / n,
        "n": float(len(results)),
        "k": float(k),
        "extra_k": float(extra_k),
    }
    return results, agg


def _print_report(
    per_query: List[QueryResult],
    agg: Dict[str, float],
    extra_k: int,
) -> None:
    print("\n" + "=" * 70)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 70)
    print(f"Queries: {int(agg['n'])}")
    print(f"Hit@{int(agg['k'])}:       {agg['hit@k']:.3f}")
    print(f"Recall@{int(agg['k'])}:    {agg['recall@k']:.3f}")
    print(f"MRR:         {agg['mrr']:.3f}")
    print(f"nDCG@{int(agg['k'])}:      {agg['ndcg@k']:.3f}")
    print(f"Hit@{extra_k}:      {agg[f'hit@{extra_k}']:.3f}")
    print(f"Recall@{extra_k}:   {agg[f'recall@{extra_k}']:.3f}")
    print(f"nDCG@{extra_k}:     {agg[f'ndcg@{extra_k}']:.3f}")

    by_cat: Dict[str, List[QueryResult]] = defaultdict(list)
    for r in per_query:
        by_cat[r.category].append(r)

    print("\nBy category")
    for cat in sorted(by_cat.keys()):
        rs = by_cat[cat]
        n = len(rs)
        hit = sum(x.hit_k for x in rs) / n
        rec = sum(x.recall_k for x in rs) / n
        mrr = sum(x.mrr for x in rs) / n
        nd = sum(x.ndcg_k for x in rs) / n
        hit10 = sum(x.hit_extra_k for x in rs) / n
        print(
            f"- {cat}: hit@{int(rs[0].k)}={hit:.3f} "
            f"recall@{int(rs[0].k)}={rec:.3f} "
            f"mrr={mrr:.3f} "
            f"ndcg@{int(rs[0].k)}={nd:.3f} "
            f"hit@{rs[0].extra_k}={hit10:.3f} "
            f"(n={n})"
        )

    print(f"\nWorst cases (no hit@{int(agg['k'])})")
    misses = [r for r in per_query if r.hit_k < 0.5]
    for r in misses[:15]:
        print(f"- {r.qid} ({r.category})")
        print(f"  gold:      {r.gold}")
        print(f"  retrieved: {r.retrieved}")


def _save_run_artifacts(
    per_query: List[QueryResult],
    agg: Dict[str, float],
    config: Dict[str, Any],
    run_tag: str,
) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / f"{ts}_{run_tag}" if run_tag else RUNS_DIR / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for r in per_query:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {"config": config, "aggregate": agg},
            f,
            ensure_ascii=False,
            indent=2,
        )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_path", type=str, default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--extra_k",
        type=int,
        default=10,
        help="Additional k to report (e.g. Hit@10, Recall@10)",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="BAAI/bge-large-en-v1.5",
        help="Embedding model to load in retriever",
    )
    parser.add_argument(
        "--collection_name",
        type=str,
        default="gita_verses_verse_baai_bge_large_en_v1_5",
        help="Collection to evaluate",
    )
    parser.add_argument(
        "--filter_type",
        type=str,
        default="translation",
        help=(
            "Optional Chroma type filter "
            "(translation/commentary/sanskrit/life_situation). "
            "Use '' for no filter."
        ),
    )
    parser.add_argument(
        "--use_reranker",
        action="store_true",
        help="Enable reranking over initial retrieved candidates",
    )
    parser.add_argument(
        "--reranker_model",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Cross-encoder model used when --use_reranker is set",
    )
    parser.add_argument(
        "--initial_k",
        type=int,
        default=50,
        help="Initial candidate pool size before reranking",
    )
    parser.add_argument(
        "--retrieval_mode",
        type=str,
        default="two_stage",
        choices=["two_stage", "semantic"],
        help="two_stage: life_situation keys + dense merge; semantic: dense only",
    )
    parser.add_argument(
        "--no_bge_query_prefix",
        action="store_true",
        help="Disable BGE-style retrieval query prefix",
    )
    parser.add_argument(
        "--top_situations",
        type=int,
        default=5,
        help="Max distinct life_situation docs to use in two_stage mode",
    )
    parser.add_argument(
        "--query_prefix_style",
        type=str,
        default="custom",
        choices=["official", "none", "custom"],
        help=(
            "Query-side prefix preset for BGE. 'official' matches the BGE "
            "training instruction, 'custom' is the legacy project wording, "
            "'none' forces no prefix."
        ),
    )
    parser.add_argument(
        "--use_bm25_hybrid",
        action="store_true",
        help="Enable BM25 hybrid: supplement (default) or RRF via --hybrid_strategy",
    )
    parser.add_argument(
        "--use_query_expansion",
        action="store_true",
        help="Enable heuristic life-situation keyword expansion (Phase C)",
    )
    parser.add_argument(
        "--no_expand_embedding",
        action="store_true",
        help="When using query expansion, only expand BM25 text, not dense embeddings",
    )
    parser.add_argument(
        "--exclude_ch1",
        action="store_true",
        help="Exclude chapter-1 narrative verses from dense retrieval (off by default)",
    )
    parser.add_argument(
        "--hybrid_strategy",
        type=str,
        default="supplement",
        choices=["supplement", "rrf"],
        help="How to merge BM25 with dense: supplement (recommended) or rrf",
    )
    parser.add_argument(
        "--bm25_supplement_k",
        type=int,
        default=25,
        help="Max extra BM25 verses to append after dense (supplement mode)",
    )
    parser.add_argument(
        "--rrf_k",
        type=int,
        default=60,
        help="Reciprocal Rank Fusion k constant (hybrid_strategy=rrf only)",
    )
    parser.add_argument(
        "--use_emotion",
        action="store_true",
        help="Enable emotion-aware situation selection (Phase D)",
    )
    parser.add_argument(
        "--emotion_method",
        type=str,
        default=None,
        help="Emotion backend: 'transformer' (default) or 'lexicon'",
    )
    parser.add_argument(
        "--emotion_weight",
        type=float,
        default=0.6,
        help="Weight of emotion affinity vs embedding rank in situation ordering",
    )
    parser.add_argument(
        "--emotion_min_affinity",
        type=float,
        default=0.35,
        help="Min affinity for an emotion-only situation rescue",
    )
    parser.add_argument(
        "--no_emotion_rescue",
        action="store_true",
        help="Disable rescuing high-affinity situations the embedding missed",
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default="",
        help="Short tag appended to the run directory, e.g. 'phaseA_baseline'",
    )
    parser.add_argument(
        "--no_save",
        action="store_true",
        help="Skip saving per-query artifacts and run summary",
    )
    args = parser.parse_args()

    eval_path = Path(args.eval_path)
    if not eval_path.exists():
        raise SystemExit(f"Eval set not found: {eval_path}")

    items = _load_jsonl(eval_path)
    print(f"Eval set:         {eval_path.name} ({len(items)} queries)")
    print(f"Embedding model:  {args.embedding_model}")
    print(f"Collection name:  {args.collection_name}")
    print(f"Filter type:      {args.filter_type or 'none'}")
    print(f"Use reranker:     {args.use_reranker}")
    if args.use_reranker:
        print(f"Reranker model:   {args.reranker_model}")
        print(f"Initial candidate k: {args.initial_k}")
    print(f"Retrieval mode:   {args.retrieval_mode}")
    print(f"BGE query prefix: {not args.no_bge_query_prefix}")
    print(f"Prefix style:     {args.query_prefix_style}")
    print(f"Top situations:   {args.top_situations}")
    print(f"BM25 hybrid:      {args.use_bm25_hybrid}")
    print(f"Hybrid strategy:  {args.hybrid_strategy}")
    print(f"BM25 supplement:  {args.bm25_supplement_k}")
    print(f"Query expansion:  {args.use_query_expansion}")
    print(f"Expand embedding: {not args.no_expand_embedding}")
    print(f"Exclude ch.1:     {args.exclude_ch1}")
    print(f"RRF k:            {args.rrf_k}")
    print(f"k / extra_k:      {args.k} / {args.extra_k}")

    per_query, agg = evaluate(
        items,
        k=args.k,
        extra_k=args.extra_k,
        embedding_model=args.embedding_model,
        collection_name=args.collection_name,
        filter_type=args.filter_type or None,
        use_reranker=args.use_reranker,
        reranker_model=args.reranker_model,
        initial_k=args.initial_k,
        retrieval_mode=args.retrieval_mode,
        use_bge_query_prefix=not args.no_bge_query_prefix,
        top_situations=args.top_situations,
        query_prefix_style=args.query_prefix_style,
        use_bm25_hybrid=args.use_bm25_hybrid,
        use_query_expansion=args.use_query_expansion,
        exclude_chapter1=args.exclude_ch1,
        rrf_k=args.rrf_k,
        hybrid_strategy=args.hybrid_strategy,
        bm25_supplement_k=args.bm25_supplement_k,
        expand_embedding_with_keywords=not args.no_expand_embedding,
        use_emotion=args.use_emotion,
        emotion_method=args.emotion_method,
        emotion_weight=args.emotion_weight,
        emotion_min_affinity=args.emotion_min_affinity,
        emotion_rescue=not args.no_emotion_rescue,
    )
    _print_report(per_query, agg, args.extra_k)

    if not args.no_save:
        config = {
            "eval_path": str(eval_path),
            "k": args.k,
            "extra_k": args.extra_k,
            "embedding_model": args.embedding_model,
            "collection_name": args.collection_name,
            "filter_type": args.filter_type or None,
            "use_reranker": args.use_reranker,
            "reranker_model": args.reranker_model if args.use_reranker else None,
            "initial_k": args.initial_k,
            "retrieval_mode": args.retrieval_mode,
            "use_bge_query_prefix": not args.no_bge_query_prefix,
            "query_prefix_style": args.query_prefix_style,
            "top_situations": args.top_situations,
            "use_bm25_hybrid": args.use_bm25_hybrid,
            "hybrid_strategy": args.hybrid_strategy,
            "bm25_supplement_k": args.bm25_supplement_k,
            "use_query_expansion": args.use_query_expansion,
            "expand_embedding_with_keywords": not args.no_expand_embedding,
            "exclude_chapter1": args.exclude_ch1,
            "rrf_k": args.rrf_k,
        }
        run_dir = _save_run_artifacts(per_query, agg, config, args.run_tag)
        print(f"\nRun artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
