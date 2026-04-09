"""
Offline evaluation for the RAG retriever.

What it measures (per query and aggregated):
- Hit@k: at least one gold verse appears in top-k
- Recall@k: fraction of gold verses that appear in top-k
- MRR: rank quality of the first gold hit
- nDCG@k: graded ranking quality (binary relevance)

Usage:
  python -m src.evaluation.evaluate_retrieval --k 5

Notes:
- Expects the Chroma vector store to be built already:
    python src/rag/build_vector_store.py
- Expects evaluation set at: data/evaluation/rag_eval_set.v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.parent
# Allow running as either:
# - python -m src.evaluation.evaluate_retrieval
# - python src/evaluation/evaluate_retrieval.py
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retriever import GitaRetriever  # noqa: E402


DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_eval_set.v1.jsonl"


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
    """
    Binary relevance nDCG@k.
    """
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
    k: int
    retrieved: List[str]
    gold: List[str]
    hit_k: float
    recall_k: float
    mrr: float
    ndcg_k: float


def evaluate(
    eval_items: List[dict],
    k: int,
    embedding_model: str,
    collection_name: str,
    filter_type: Optional[str],
    use_reranker: bool,
    reranker_model: Optional[str],
    initial_k: Optional[int],
) -> Tuple[List[QueryResult], Dict[str, float]]:
    retriever = GitaRetriever(
        embedding_model=embedding_model,
        collection_name=collection_name,
        reranker_model=reranker_model if use_reranker else None,
    )

    results: List[QueryResult] = []
    for item in eval_items:
        qid = item.get("id", "")
        category = item.get("category", "unknown")
        query = item["query"]
        gold = item.get("gold_verses", [])

        hits = retriever.retrieve(
            query,
            k=k,
            filter_type=filter_type,
            use_reranker=use_reranker,
            initial_k=initial_k,
        )
        retrieved_keys: List[str] = []
        for h in hits:
            key = _verse_ref_to_key(h.verse_ref)
            if key:
                retrieved_keys.append(key)

        qr = QueryResult(
            qid=qid,
            category=category,
            k=k,
            retrieved=retrieved_keys,
            gold=gold,
            hit_k=hit_at_k(retrieved_keys, gold, k),
            recall_k=recall_at_k(retrieved_keys, gold, k),
            mrr=reciprocal_rank(retrieved_keys, gold),
            ndcg_k=ndcg_at_k(retrieved_keys, gold, k),
        )
        results.append(qr)

    agg = {
        "hit@k": sum(r.hit_k for r in results) / len(results) if results else 0.0,
        "recall@k": sum(r.recall_k for r in results) / len(results) if results else 0.0,
        "mrr": sum(r.mrr for r in results) / len(results) if results else 0.0,
        "ndcg@k": sum(r.ndcg_k for r in results) / len(results) if results else 0.0,
        "n": float(len(results)),
    }
    return results, agg


def _print_report(per_query: List[QueryResult], agg: Dict[str, float]) -> None:
    print("\n" + "=" * 70)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 70)
    print(f"Queries: {int(agg['n'])}")
    print(f"Hit@k:   {agg['hit@k']:.3f}")
    print(f"Recall@k:{agg['recall@k']:.3f}")
    print(f"MRR:     {agg['mrr']:.3f}")
    print(f"nDCG@k:  {agg['ndcg@k']:.3f}")

    by_cat: Dict[str, List[QueryResult]] = defaultdict(list)
    for r in per_query:
        by_cat[r.category].append(r)

    print("\nBy category")
    for cat in sorted(by_cat.keys()):
        rs = by_cat[cat]
        hit = sum(x.hit_k for x in rs) / len(rs)
        rec = sum(x.recall_k for x in rs) / len(rs)
        mrr = sum(x.mrr for x in rs) / len(rs)
        nd = sum(x.ndcg_k for x in rs) / len(rs)
        print(f"- {cat}: hit@k={hit:.3f} recall@k={rec:.3f} mrr={mrr:.3f} ndcg@k={nd:.3f} (n={len(rs)})")

    print("\nWorst cases (no hit)")
    misses = [r for r in per_query if r.hit_k < 0.5]
    for r in misses[:10]:
        print(f"- {r.qid} ({r.category})")
        print(f"  gold:      {r.gold}")
        print(f"  retrieved: {r.retrieved}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_path", type=str, default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--k", type=int, default=5)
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
        help="Optional Chroma type filter (translation/commentary/sanskrit/life_situation). Use '' for no filter.",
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
        default=30,
        help="Initial candidate pool size before reranking",
    )
    args = parser.parse_args()

    eval_path = Path(args.eval_path)
    if not eval_path.exists():
        raise SystemExit(f"Eval set not found: {eval_path}")

    items = _load_jsonl(eval_path)
    print(f"Embedding model:  {args.embedding_model}")
    print(f"Collection name:  {args.collection_name}")
    print(f"Filter type:      {args.filter_type or 'none'}")
    print(f"Use reranker:     {args.use_reranker}")
    if args.use_reranker:
        print(f"Reranker model:   {args.reranker_model}")
        print(f"Initial candidate k: {args.initial_k}")

    per_query, agg = evaluate(
        items,
        k=args.k,
        embedding_model=args.embedding_model,
        collection_name=args.collection_name,
        filter_type=args.filter_type or None,
        use_reranker=args.use_reranker,
        reranker_model=args.reranker_model,
        initial_k=args.initial_k,
    )
    _print_report(per_query, agg)


if __name__ == "__main__":
    main()

