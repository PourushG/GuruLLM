"""
RAG Pipeline for Gita Guru LLM
Retrieves relevant Gita verses based on user queries.

Modes:
- semantic: dense retrieval over filtered doc types (default filter: translation)
- two_stage: retrieve life_situation docs first, expand key_verses, merge with dense
  translation retrieval, then optional cross-encoder rerank
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from dataclasses import dataclass

try:
    from sentence_transformers import CrossEncoder
    from sentence_transformers import SentenceTransformer
    import chromadb
    from chromadb.config import Settings
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install sentence-transformers chromadb")
    raise

# Phase C imports (BM25 hybrid + heuristic query expansion).
# Both are optional at runtime: failures degrade gracefully to dense-only.
try:
    from src.rag.bm25_index import GitaBM25Index, reciprocal_rank_fusion
except Exception:  # pragma: no cover - allow import even if rank_bm25 missing
    GitaBM25Index = None  # type: ignore
    reciprocal_rank_fusion = None  # type: ignore

try:
    from src.rag.query_expansion import expand_query as _expand_query
except Exception:  # pragma: no cover
    _expand_query = None  # type: ignore

# Configuration
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
COLLECTION_NAME = "gita_verses"

# Query-side prefix presets. Keys:
#   "none"      -> no prefix (symmetric with a passage index that has no prefix)
#   "official"  -> the BGE-large-en-v1.5 recommended query instruction
#   "custom"    -> the previous project-specific wording (kept for A/B)
# Default query_prefix_style in ``GitaRetriever`` is "custom" (see __init__
# docstring): it empirically helps two-stage life_situation matching.
BGE_QUERY_PREFIXES = {
    "none": "",
    "official": "Represent this sentence for searching relevant passages: ",
    "custom": (
        "Represent this query for retrieving relevant Bhagavad Gita verse "
        "teachings that help with the user's life situation: "
    ),
}

# Doc-side prefix used when the index was built with a matching passage
# prefix (symmetric retrieval). Empty string = no passage prefix (default).
BGE_PASSAGE_PREFIX = "Represent this passage for retrieval: "

# Kept for backward compatibility with older imports.
BGE_QUERY_PREFIX = BGE_QUERY_PREFIXES["official"]

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_STORE_DIR = PROCESSED_DATA_DIR / "vector_store"


@dataclass
class RetrievalResult:
    """A single retrieval result."""
    verse_ref: str
    text: str
    metadata: Dict[str, Any]
    score: float


def _verse_ref_from_lookup_key(ch: int, vs: int) -> str:
    return f"BG {ch}.{vs}"


def _normalize_verse_key(verse_ref: str) -> Optional[str]:
    if not verse_ref:
        return None
    s = verse_ref.strip()
    if s.lower().startswith("bg "):
        s = s[3:].strip()
    if "." not in s:
        return None
    a, b = s.split(".", 1)
    a, b = a.strip(), b.strip()
    if not a.isdigit() or not b.isdigit():
        return None
    return f"{int(a)}.{int(b)}"


def _meta_chapter_int(meta: Dict[str, Any]) -> Optional[int]:
    """Chroma often stores metadata as strings; normalize for chapter filters."""
    ch = meta.get("chapter")
    if ch is None:
        return None
    try:
        return int(ch)
    except (TypeError, ValueError):
        return None


# If the user query clearly matches a life situation, bias two-stage retrieval
# toward that situation *before* embedding retrieval (fixes cases like
# “spouse… peace” matching ``finding_peace`` over ``relationship_conflicts``).
_SITUATION_QUERY_HINTS: List[Tuple[re.Pattern[str], List[str]]] = [
    (
        re.compile(
            r"\b(?:my\s+)?(?:partner|spouse)\s+left|left\s+me|walked\s+out\s+on|"
            r"broke\s*up\s+with\s+me|end of (?:our|the) relationship\b",
            re.I,
        ),
        ["grief_and_loss", "attachment_issues"],
    ),
    (
        re.compile(
            r"\b(can'?t decide|can not decide|can'?t choose|stuck between|"
            r"which (?:job|college|city|offer|path)|dilemma|"
            r"paralyz(?:ed|ing)|frozen between)\b",
            re.I,
        ),
        ["decision_paralysis"],
    ),
    (
        re.compile(
            r"\b(family (?:wants|expects|pressures?)|parents want me to)\b",
            re.I,
        ),
        ["career_confusion"],
    ),
    (
        re.compile(
            r"\b(spouse|husband|wife|married|marriage|partner and I|with my partner|"
            r"in-?laws?|mother-?in-?law|father-?in-?law|toxic parent|"
            r"relationship with my (?:mother|father|parent|brother|sister)|"
            r"sibling|brother and I|sister and I|my brother|my sister|"
            r"family fight|arguing with my)\b",
            re.I,
        ),
        ["relationship_conflicts"],
    ),
    (
        re.compile(
            r"\b(break\s*up|broke\s*up|my\s+ex|ex-?(?:boy|girl)?friend|divorc)\b",
            re.I,
        ),
        ["grief_and_loss", "attachment_issues"],
    ),
    (
        re.compile(
            r"\b(procrastinat|inertia|lazy\b|put(?:ting)?\s+off|snooze|"
            r"unmotivated)\b",
            re.I,
        ),
        ["procrastination"],
    ),
    (
        re.compile(
            r"\b(public speak|presentation|stage fright|imposter|impostor|"
            r"not good enough at work)\b",
            re.I,
        ),
        ["self_doubt"],
    ),
    (
        re.compile(
            r"\b(exam|test\b|studying|study for)\b",
            re.I,
        ),
        ["anxiety_and_fear"],
    ),
    (
        re.compile(
            r"\b(resent(?:ment)?|resentful|yell(?:ing)? at my (?:kids|children))\b",
            re.I,
        ),
        ["anger_management"],
    ),
    (
        re.compile(
            r"\b(material|worldly|wealth guilt|money vs\.? spirituality|"
            r"spiritual but need money)\b",
            re.I,
        ),
        ["material_vs_spiritual"],
    ),
]


def _forced_situation_ids(query: str) -> List[str]:
    out: List[str] = []
    seen: set = set()
    for pat, sids in _SITUATION_QUERY_HINTS:
        if not pat.search(query or ""):
            continue
        for sid in sids:
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    return out


class GitaRetriever:
    """Retrieves relevant Gita verses for a given query."""

    def __init__(
        self,
        vector_store_dir: Optional[Path] = None,
        embedding_model: str = EMBEDDING_MODEL,
        collection_name: str = COLLECTION_NAME,
        reranker_model: Optional[str] = None,
        retrieval_mode: str = "two_stage",
        use_bge_query_prefix: bool = True,
        top_situations: int = 5,
        query_prefix_style: str = "custom",
        use_bm25_hybrid: bool = False,
        bm25_weight: float = 1.0,
        use_query_expansion: bool = False,
        expand_embedding_with_keywords: bool = True,
        exclude_chapter1: bool = False,
        rrf_k: int = 60,
        hybrid_strategy: str = "supplement",
        bm25_supplement_k: int = 25,
        situation_rerank_boost: float = 3.0,
        situation_prefix_slots: int = 5,
        use_emotion: bool = False,
        emotion_method: Optional[str] = None,
        emotion_weight: float = 0.6,
        emotion_min_affinity: float = 0.35,
        emotion_rescue: bool = True,
    ):
        """Initialize the retriever.

        query_prefix_style: which preset prefix to use when
            ``use_bge_query_prefix`` is True. One of "none" / "official" /
            "custom".

        Empirically (Phase B A/B test on the v2 eval set), the "custom"
        prefix outperforms both "official" and "none" for the two-stage
        retrieval mode because its domain tokens ("Bhagavad Gita",
        "life situation") act as implicit query expansion that strengthens
        the first-stage life_situation match. Default is therefore "custom".
        """
        self.vector_store_dir = vector_store_dir or VECTOR_STORE_DIR
        self.collection_name = collection_name
        self.reranker_model = reranker_model
        self.retrieval_mode = (retrieval_mode or "semantic").strip().lower()
        if self.retrieval_mode not in ("semantic", "two_stage"):
            self.retrieval_mode = "two_stage"
        self.use_bge_query_prefix = use_bge_query_prefix
        self.top_situations = max(1, int(top_situations))
        style = (query_prefix_style or "official").strip().lower()
        if style not in BGE_QUERY_PREFIXES:
            style = "official"
        self.query_prefix_style = style
        self._query_prefix = (
            BGE_QUERY_PREFIXES[style] if use_bge_query_prefix else ""
        )

        # Phase C knobs.
        self.use_bm25_hybrid = bool(use_bm25_hybrid)
        self.bm25_weight = float(bm25_weight)
        self.use_query_expansion = bool(use_query_expansion)
        self.expand_embedding_with_keywords = bool(expand_embedding_with_keywords)
        self.exclude_chapter1 = bool(exclude_chapter1)
        self.rrf_k = int(rrf_k)
        strat = (hybrid_strategy or "supplement").strip().lower()
        if strat not in ("supplement", "rrf"):
            strat = "supplement"
        self.hybrid_strategy = strat
        self.bm25_supplement_k = max(0, int(bm25_supplement_k))
        self.situation_rerank_boost = float(situation_rerank_boost)
        self.situation_prefix_slots = max(0, int(situation_prefix_slots))

        # Emotion-aware situation selection (complements regex hints + embedding
        # match). When on, the query's emotion distribution re-orders the
        # candidate life-situations so the emotionally-congruent one is forced
        # / prefix-pinned first, and can rescue a strong-affinity situation the
        # other two signals missed.
        self.use_emotion = bool(use_emotion)
        self.emotion_method = emotion_method
        self.emotion_weight = float(emotion_weight)
        self.emotion_min_affinity = float(emotion_min_affinity)
        self.emotion_rescue = bool(emotion_rescue)
        self._emotion = None
        if self.use_emotion:
            try:
                from . import emotion as _emotion_mod

                self._emotion = _emotion_mod
                print(
                    f"Emotion-aware retrieval ON (method="
                    f"{self.emotion_method or 'env/default'})"
                )
            except Exception as exc:
                print(f"Emotion module unavailable ({exc}); disabling emotion.")
                self.use_emotion = False
        self._bm25: Optional["GitaBM25Index"] = None
        if self.use_bm25_hybrid:
            if GitaBM25Index is None:
                print(
                    "BM25 hybrid requested but rank_bm25 is not installed; "
                    "falling back to dense-only retrieval."
                )
                self.use_bm25_hybrid = False
            else:
                print("Building BM25 index over translations...")
                self._bm25 = GitaBM25Index.build_from_processed(
                    exclude_chapter1=self.exclude_chapter1,
                )
                print(f"BM25 index ready ({len(self._bm25)} verses)")

        print(f"Loading embedding model: {embedding_model}")
        self.encoder = SentenceTransformer(embedding_model, device="cpu")

        print(f"Connecting to vector store: {self.vector_store_dir}")
        self.client = chromadb.PersistentClient(
            path=str(self.vector_store_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_collection(self.collection_name)
        print(
            f"Loaded collection '{self.collection_name}' with "
            f"{self.collection.count()} documents"
        )

        self.reranker = None
        if self.reranker_model:
            print(f"Loading reranker model: {self.reranker_model}")
            self.reranker = CrossEncoder(self.reranker_model, device="cpu")

        lookup_path = PROCESSED_DATA_DIR / "verse_lookup.json"
        if lookup_path.exists():
            with open(lookup_path, "r", encoding="utf-8") as f:
                self.verse_lookup = json.load(f)
        else:
            self.verse_lookup = {}

    def _expanded_for_lexical(self, query: str) -> str:
        """Return the query string used for lexical (BM25) search."""
        if self.use_query_expansion and _expand_query is not None:
            expanded, _ = _expand_query(query)
            return expanded
        return query

    def _query_text_for_embedding(self, query: str) -> str:
        """Text embedded for dense + life_situation retrieval."""
        q = query
        if (
            self.use_query_expansion
            and self.expand_embedding_with_keywords
            and _expand_query is not None
        ):
            expanded, _ = _expand_query(query)
            q = expanded
        return q

    def _embed_query(self, query: str) -> List[List[float]]:
        body = self._query_text_for_embedding(query)
        text = f"{self._query_prefix}{body}" if self._query_prefix else body
        return self.encoder.encode([text], show_progress_bar=False).tolist()

    def _bm25_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not (self.use_bm25_hybrid and self._bm25):
            return []
        excluded = [1] if self.exclude_chapter1 else None
        return self._bm25.search(
            self._expanded_for_lexical(query),
            k=k,
            exclude_chapters=excluded,
        )

    def _bm25_results(
        self, query: str, k: int
    ) -> List[RetrievalResult]:
        """Return BM25 hits hydrated as ``RetrievalResult`` objects."""
        out: List[RetrievalResult] = []
        for verse_ref, score in self._bm25_search(query, k):
            key = _normalize_verse_key(verse_ref)
            verse = self.verse_lookup.get(key) if key else None
            if not verse:
                continue
            translations = verse.get("translations") or {}
            if translations:
                author, trans = next(iter(translations.items()))
                doc_text = f"{verse_ref} ({author})\n{trans}"
            else:
                doc_text = f"{verse_ref}\n{verse.get('sanskrit', '')}"
            out.append(
                RetrievalResult(
                    verse_ref=verse_ref,
                    text=doc_text,
                    metadata={
                        "chapter": verse.get("chapter"),
                        "verse": verse.get("verse"),
                        "verse_ref": verse_ref,
                        "type": "translation",
                        "source": "bm25",
                    },
                    score=float(score),
                )
            )
        return out

    def _fuse_with_bm25_rrf(
        self,
        query: str,
        dense: List[RetrievalResult],
        fetch_k: int,
    ) -> List[RetrievalResult]:
        """Merge dense + BM25 ranks via Reciprocal Rank Fusion (legacy)."""
        if not (self.use_bm25_hybrid and self._bm25 and reciprocal_rank_fusion):
            return dense
        bm25_hits = self._bm25_results(query, k=max(fetch_k, 50))
        if not bm25_hits:
            return dense
        dense_refs = [r.verse_ref for r in dense]
        bm25_refs = [r.verse_ref for r in bm25_hits]
        fused = reciprocal_rank_fusion(
            [dense_refs, bm25_refs], k_rrf=self.rrf_k
        )
        by_ref: Dict[str, RetrievalResult] = {}
        for r in dense + bm25_hits:
            by_ref.setdefault(r.verse_ref, r)
        out: List[RetrievalResult] = []
        for ref, score in fused:
            if ref in by_ref:
                hit = by_ref[ref]
                out.append(
                    RetrievalResult(
                        verse_ref=hit.verse_ref,
                        text=hit.text,
                        metadata={**hit.metadata, "source": "rrf"},
                        score=float(score),
                    )
                )
        return out

    def _supplement_dense_with_bm25(
        self,
        query: str,
        dense: List[RetrievalResult],
        fetch_k: int,
    ) -> List[RetrievalResult]:
        """
        Keep dense rank order, then append top BM25 verses not already present.

        RRF often hurt two-stage on the v2 eval set by reordering dense hits
        away from gold; supplementing preserves semantic ordering while adding
        lexical recall for the reranker.
        """
        if not (self.use_bm25_hybrid and self._bm25):
            return dense
        cap = max(fetch_k + self.bm25_supplement_k, fetch_k, 50)
        want_bm25 = max(self.bm25_supplement_k, 30)
        bm25_hits = self._bm25_results(query, k=want_bm25)
        if not bm25_hits:
            return dense
        seen: set = set()
        for r in dense:
            k = _normalize_verse_key(r.verse_ref)
            if k:
                seen.add(k)
        out: List[RetrievalResult] = list(dense)
        for r in bm25_hits:
            k = _normalize_verse_key(r.verse_ref)
            if k and k in seen:
                continue
            if k:
                seen.add(k)
            out.append(
                RetrievalResult(
                    verse_ref=r.verse_ref,
                    text=r.text,
                    metadata={**r.metadata, "source": "bm25_supplement"},
                    score=r.score,
                )
            )
            if len(out) >= cap:
                break
        return out

    def _merge_bm25_into_dense(
        self,
        query: str,
        dense: List[RetrievalResult],
        fetch_k: int,
    ) -> List[RetrievalResult]:
        if not self.use_bm25_hybrid:
            return dense
        if self.hybrid_strategy == "rrf":
            return self._fuse_with_bm25_rrf(query, dense, fetch_k)
        return self._supplement_dense_with_bm25(query, dense, fetch_k)

    def _rows_from_chroma_query(
        self,
        query_embedding: List[List[float]],
        n_results: int,
        where_filter: Optional[Dict[str, Any]],
        include_chapters: Optional[List[int]],
        exclude_chapters: Optional[List[int]] = None,
    ) -> List[Tuple[str, Dict[str, Any], float]]:
        # When excluding chapters we may need to over-fetch so that, after
        # filtering, we still have ``n_results`` worth of usable rows.
        request_n = n_results
        if exclude_chapters:
            request_n = max(n_results * 2, n_results + 20)
        out = self.collection.query(
            query_embeddings=query_embedding,
            n_results=request_n,
            include=["documents", "metadatas", "distances"],
            where=where_filter,
        )
        rows: List[Tuple[str, Dict[str, Any], float]] = []
        excl = set(int(c) for c in (exclude_chapters or []))
        for doc, meta, dist in zip(
            out["documents"][0],
            out["metadatas"][0],
            out["distances"][0],
        ):
            ch_i = _meta_chapter_int(meta)
            if ch_i is not None:
                if include_chapters and ch_i not in include_chapters:
                    continue
                if excl and ch_i in excl:
                    continue
            rows.append((doc, meta, float(dist)))
            if len(rows) >= n_results:
                break
        return rows

    def _rows_to_deduped_results(
        self, rows: List[Tuple[str, Dict[str, Any], float]]
    ) -> List[RetrievalResult]:
        seen: set = set()
        results: List[RetrievalResult] = []
        for doc, meta, dist in rows:
            verse_ref = meta.get("verse_ref", "")
            key = _normalize_verse_key(verse_ref) if verse_ref else None
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            results.append(
                RetrievalResult(
                    verse_ref=verse_ref or meta.get("type", "unknown"),
                    text=doc,
                    metadata=meta,
                    score=1.0 - dist,
                )
            )
        return results

    def _rerank(
        self, query: str, candidates: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        if not (self.reranker and candidates):
            return candidates
        pairs = [[query, r.text] for r in candidates]
        scores = self.reranker.predict(pairs)
        boost = self.situation_rerank_boost
        for r, s in zip(candidates, scores):
            base = float(s)
            if r.metadata.get("source") == "two_stage_situation" and boost:
                base += boost
            r.score = base
        return sorted(candidates, key=lambda x: x.score, reverse=True)

    def _rerank_two_stage_with_prefix(
        self,
        query: str,
        merged: List[RetrievalResult],
        from_situation: List[RetrievalResult],
        k: int,
    ) -> List[RetrievalResult]:
        """
        Keep the first ``situation_prefix_slots`` situation-sourced verses in
        ``from_situation`` order at the front, then rerank the remaining pool.

        Stops the cross-encoder from pushing gold Ch.12 (etc.) situation keys
        out of the top-k when dense noise scores slightly higher.
        """
        slots = min(self.situation_prefix_slots, k, len(from_situation))
        if slots <= 0 or not self.reranker:
            return self._rerank(query, merged)

        prefix_keys: List[str] = []
        for r in from_situation:
            key = _normalize_verse_key(r.verse_ref)
            if key and key not in prefix_keys:
                prefix_keys.append(key)
            if len(prefix_keys) >= slots:
                break
        key_set = set(prefix_keys)
        prefix_out: List[RetrievalResult] = []
        for r in from_situation:
            vk = _normalize_verse_key(r.verse_ref)
            if vk and vk in key_set:
                prefix_out.append(r)
            if len(prefix_out) >= slots:
                break

        rest = [
            r
            for r in merged
            if _normalize_verse_key(r.verse_ref) not in key_set
        ]
        if not rest:
            return prefix_out
        reranked_rest = self._rerank(query, rest)
        return prefix_out + reranked_rest

    def _dense_retrieve(
        self,
        query: str,
        fetch_k: int,
        filter_type: Optional[str],
        include_chapters: Optional[List[int]],
    ) -> List[RetrievalResult]:
        emb = self._embed_query(query)
        where_filter = {"type": filter_type} if filter_type else None
        # Apply chapter-1 guardrail unless caller explicitly opted into ch.1
        # via include_chapters. Life_situation docs have no chapter field so
        # they are unaffected by this filter.
        excl = None
        if self.exclude_chapter1 and (
            not include_chapters or 1 not in include_chapters
        ):
            excl = [1]
        rows = self._rows_from_chroma_query(
            emb, fetch_k, where_filter, include_chapters, exclude_chapters=excl
        )
        return self._rows_to_deduped_results(rows)

    def _situation_key_verses(self, query: str) -> Tuple[List[str], List[str]]:
        """
        Return (ordered_unique_verse_keys, situation_ids) from top life_situation hits.
        Takes up to ``top_situations`` distinct situations in Chroma order, then merges
        their ``key_verses`` fields (deduped, order preserved).
        """
        emb = self._embed_query(query)
        rows = self._rows_from_chroma_query(
            emb,
            max(36, self.top_situations * 10),
            {"type": "life_situation"},
            None,
        )
        ordered_keys: List[str] = []
        situation_ids: List[str] = []
        seen_k: set = set()
        seen_sit: set = set()
        for _doc, meta, _dist in rows:
            sid = meta.get("situation_id")
            if sid:
                if sid not in seen_sit:
                    if len(seen_sit) >= self.top_situations:
                        continue
                    seen_sit.add(sid)
                    situation_ids.append(str(sid))
                if sid in seen_sit:
                    kv = meta.get("key_verses", "")
                    if isinstance(kv, str):
                        for part in kv.split(","):
                            v = part.strip()
                            if v and v not in seen_k:
                                seen_k.add(v)
                                ordered_keys.append(v)
        return ordered_keys, situation_ids

    def _emotion_order_situations(
        self,
        query: str,
        embedding_sids: List[str],
        situations: Dict[str, Any],
    ) -> List[str]:
        """Re-order the embedding-matched situations by emotional congruence,
        and (optionally) rescue a strong-affinity situation the embedding miss-
        ed. Returns a best-first list of situation ids (regex-forced ids are
        handled separately and always keep priority). No-op if emotion is off.
        """
        if not (self.use_emotion and self._emotion):
            return embedding_sids
        try:
            res = self._emotion.analyze(query, self.emotion_method)
            table = self._emotion.load_situation_emotions(situations)
        except Exception:
            return embedding_sids

        candidates = list(dict.fromkeys(embedding_sids))
        if self.emotion_rescue:
            for sid, aff in self._emotion.rank_situations(
                res, list(situations.keys()), table
            ):
                if aff >= self.emotion_min_affinity and sid not in candidates:
                    candidates.append(sid)

        n = max(1, len(embedding_sids))
        embed_score = {
            sid: (n - i) / n for i, sid in enumerate(embedding_sids)
        }
        scored = []
        for sid in candidates:
            if sid not in situations:
                continue
            e = embed_score.get(sid, 0.0)
            a = self._emotion.situation_affinity(res, sid, table)
            scored.append((sid, e + self.emotion_weight * a))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return [sid for sid, _ in scored]

    def _results_from_verse_keys(
        self, verse_keys: List[str], source_tag: str
    ) -> List[RetrievalResult]:
        out: List[RetrievalResult] = []
        for vk in verse_keys:
            if vk not in self.verse_lookup:
                continue
            verse = self.verse_lookup[vk]
            ch = verse.get("chapter")
            vs = verse.get("verse")
            if ch is None or vs is None:
                continue
            verse_ref = _verse_ref_from_lookup_key(int(ch), int(vs))
            translations = verse.get("translations") or {}
            if translations:
                first = list(translations.items())[0]
                author, trans = first[0], first[1]
                doc_text = f"{verse_ref} ({author})\n{trans}"
            else:
                doc_text = f"{verse_ref}\n{verse.get('sanskrit', '')}"
            out.append(
                RetrievalResult(
                    verse_ref=verse_ref,
                    text=doc_text,
                    metadata={
                        "chapter": ch,
                        "verse": vs,
                        "verse_ref": verse_ref,
                        "type": "translation",
                        "source": source_tag,
                    },
                    score=1.0,
                )
            )
        return out

    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_type: Optional[str] = None,
        include_chapters: Optional[List[int]] = None,
        initial_k: Optional[int] = None,
        use_reranker: bool = False,
        retrieval_mode: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant verses.

        retrieval_mode: 'semantic' | 'two_stage' (default: instance setting)
        """
        mode = (retrieval_mode or self.retrieval_mode or "semantic").strip().lower()
        fetch_k = initial_k or (k * 2)

        if mode == "two_stage":
            return self._retrieve_two_stage(
                query,
                k=k,
                filter_type=filter_type,
                include_chapters=include_chapters,
                fetch_k=fetch_k,
                use_reranker=use_reranker,
            )

        pre_results = self._dense_retrieve(
            query, fetch_k, filter_type, include_chapters
        )
        if self.use_bm25_hybrid:
            pre_results = self._merge_bm25_into_dense(query, pre_results, fetch_k)
        if use_reranker and self.reranker and pre_results:
            pre_results = self._rerank(query, pre_results)
        return pre_results[:k]

    def _retrieve_two_stage(
        self,
        query: str,
        k: int,
        filter_type: Optional[str],
        include_chapters: Optional[List[int]],
        fetch_k: int,
        use_reranker: bool,
    ) -> List[RetrievalResult]:
        key_verses, situation_ids = self._situation_key_verses(query)
        situations: Dict[str, Any] = {}
        situations_path = PROCESSED_DATA_DIR / "life_situations.json"
        if situations_path.exists():
            with open(situations_path, "r", encoding="utf-8") as f:
                situations = json.load(f)

        forced = _forced_situation_ids(query)
        # Emotion-aware re-ordering of the embedding-matched situations (no-op
        # when emotion is disabled). Regex-forced situations always keep
        # priority; emotion only reorders / rescues the embedding side.
        ordered_situation_ids = self._emotion_order_situations(
            query, situation_ids, situations
        )

        merged_sids: List[str] = []
        seen_sid: set = set()
        for sid in forced + ordered_situation_ids:
            if sid in seen_sid or sid not in situations:
                continue
            seen_sid.add(sid)
            merged_sids.append(sid)

        # Build forced key_verses in *situation* order so the emotionally-
        # congruent situation's verses occupy the prefix-pinned slots. Fall
        # back to the embedding key_verses for anything not covered.
        merged_keys: List[str] = []
        seen_vk: set = set()
        for sid in merged_sids:
            for v in situations[sid].get("key_verses", []):
                if v not in seen_vk:
                    seen_vk.add(v)
                    merged_keys.append(v)
        for v in key_verses:
            if v not in seen_vk:
                seen_vk.add(v)
                merged_keys.append(v)

        chapter_union: Optional[List[int]] = None
        if merged_sids:
            ch_set: set = set()
            for sid in merged_sids:
                for c in situations[sid].get("chapters", []):
                    ch_set.add(int(c))
            if ch_set:
                chapter_union = sorted(ch_set)

        from_situation = self._results_from_verse_keys(
            merged_keys[: max(k * 8, 40)],
            "two_stage_situation",
        )
        dense_filter = filter_type if filter_type is not None else "translation"
        dense = self._dense_retrieve(
            query,
            fetch_k,
            dense_filter,
            include_chapters or chapter_union,
        )

        if self.use_bm25_hybrid:
            dense = self._merge_bm25_into_dense(query, dense, fetch_k)

        merged: List[RetrievalResult] = []
        seen: set = set()
        for r in from_situation + dense:
            key = _normalize_verse_key(r.verse_ref)
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            merged.append(r)

        if not merged:
            merged = self._dense_retrieve(
                query, fetch_k, dense_filter, include_chapters
            )

        # Candidate pool for the reranker: tie to retrieval depth, not output k.
        # Using ``k * 10`` made eval (and any caller with k>5) inflate the pool
        # (e.g. k=10 → 100 candidates), which lets BM25 supplements dominate
        # cross-encoder scores and hurts Hit@5.
        pool_cap = max(int(fetch_k), 50)
        merged = merged[:pool_cap]

        if use_reranker and self.reranker and merged:
            # Pinning prefix slots helps when hints align the situation list; if
            # only embedding ranked situations (no regex hint), pinning can
            # freeze wrong chapters (e.g. Ch.12 for a college-choice query).
            if self.situation_prefix_slots and forced:
                merged = self._rerank_two_stage_with_prefix(
                    query, merged, from_situation, k
                )
            else:
                merged = self._rerank(query, merged)
        return merged[:k]

    def retrieve_with_context(
        self,
        query: str,
        k: int = 5,
        filter_type: str = "translation",
        use_reranker: bool = False,
        initial_k: Optional[int] = None,
        retrieval_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = retrieval_mode or self.retrieval_mode
        results = self.retrieve(
            query,
            k=k,
            filter_type=filter_type,
            use_reranker=use_reranker,
            initial_k=initial_k,
            retrieval_mode=mode,
        )

        verse_refs: set = set()
        life_situations: List[Dict[str, Any]] = []

        for result in results:
            if result.metadata.get("type") == "life_situation":
                life_situations.append(
                    {
                        "situation_id": result.metadata.get("situation_id"),
                        "key_verses": result.metadata.get("key_verses", "").split(","),
                    }
                )
            else:
                verse_refs.add(result.verse_ref)

        verses: List[Dict[str, Any]] = []
        for ref in verse_refs:
            clean_ref = ref.replace("BG ", "").strip()
            if clean_ref in self.verse_lookup:
                verses.append(self.verse_lookup[clean_ref])

        context_parts = []
        for verse in verses[:k]:
            verse_text = f"\n--- {verse.get('chapter', '?')}.{verse.get('verse', '?')} ---\n"
            verse_text += f"Sanskrit: {verse.get('sanskrit', 'N/A')}\n"
            verse_text += f"Transliteration: {verse.get('transliteration', 'N/A')}\n"
            translations = verse.get("translations", {})
            if translations:
                first_trans = list(translations.values())[0]
                verse_text += f"Translation: {first_trans}\n"
            context_parts.append(verse_text)

        context_text = "\n".join(context_parts)

        return {
            "verses": verses,
            "context_text": context_text,
            "life_situations": life_situations,
            "retrieval_results": results,
        }

    def get_verses_for_situation(self, situation_id: str) -> List[Dict]:
        situations_path = PROCESSED_DATA_DIR / "life_situations.json"
        with open(situations_path, "r", encoding="utf-8") as f:
            situations = json.load(f)
        if situation_id not in situations:
            return []
        key_verses = situations[situation_id].get("key_verses", [])
        verses = []
        for ref in key_verses:
            if ref in self.verse_lookup:
                verses.append(self.verse_lookup[ref])
        return verses


def format_context_for_prompt(
    retrieval_result: Dict[str, Any], max_verses: int = 5
) -> str:
    """
    Build numbered, grounded context for the LLM. Passages are labeled [1], [2], ...
    so the model can cite them without inventing new verse IDs.
    """
    verses = retrieval_result.get("verses", [])[:max_verses]
    parts: List[str] = [
        "The following numbered passages are the ONLY Bhagavad Gita verses you may "
        "quote or paraphrase as scripture in this turn.",
        "When referencing one, use the exact chapter.verse form shown (e.g. 2.47). "
        "Do not cite any other verse numbers.\n",
    ]
    for i, verse in enumerate(verses, 1):
        chapter = verse.get("chapter", "?")
        verse_num = verse.get("verse", "?")
        parts.append(f"**[{i}] {chapter}.{verse_num}**\n")
        parts.append(f"Sanskrit: {verse.get('sanskrit', '')}\n")
        parts.append(f"Transliteration: {verse.get('transliteration', '')}\n")
        translations = verse.get("translations", {})
        if translations:
            trans = list(translations.values())[0]
            parts.append(f"Meaning: {trans}\n")
        parts.append("\n")
    return "".join(parts)


# Matches "2.47", "12.13", "BG 2.47" in model output (common citation shapes).
_VERSE_CITE_RE = re.compile(
    r"(?<![0-9])(?:BG\s*)?([1-9]?\d)\.(\d{1,3})(?![0-9])", re.IGNORECASE
)


def allowed_verse_keys_from_retrieval(retrieval_result: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for verse in retrieval_result.get("verses", []) or []:
        ch, vs = verse.get("chapter"), verse.get("verse")
        if ch is None or vs is None:
            continue
        out.add(f"{int(ch)}.{int(vs)}")
    return out


def verse_refs_mentioned_in_text(text: str) -> Set[str]:
    """Extract normalized ch.vs keys from free text."""
    found: Set[str] = set()
    for m in _VERSE_CITE_RE.finditer(text or ""):
        found.add(f"{int(m.group(1))}.{int(m.group(2))}")
    return found


def verify_response_uses_retrieved_only(
    response: str, retrieval_result: Dict[str, Any]
) -> Tuple[bool, List[str]]:
    """
    Return (ok, hallucinated_refs). ``hallucinated_refs`` lists ch.vs strings
    that appear in ``response`` but were not in the retrieved verse list.
    """
    allowed = allowed_verse_keys_from_retrieval(retrieval_result)
    cited = verse_refs_mentioned_in_text(response)
    bad = sorted(cited - allowed, key=lambda s: tuple(map(int, s.split("."))))
    return (len(bad) == 0, bad)


def retriever_from_env_or_defaults() -> "GitaRetriever":
    """Build GitaRetriever from environment (optional) + sensible defaults."""
    collection = os.environ.get(
        "RAG_COLLECTION_NAME",
        "gita_verses_verse_baai_bge_large_en_v1_5",
    )
    emb = os.environ.get("RAG_EMBEDDING_MODEL", EMBEDDING_MODEL)
    mode = os.environ.get("RAG_RETRIEVAL_MODE", "two_stage")
    prefix = os.environ.get("RAG_BGE_QUERY_PREFIX", "true").lower() == "true"
    prefix_style = os.environ.get("RAG_QUERY_PREFIX_STYLE", "custom")
    top_s = int(os.environ.get("RAG_TOP_SITUATIONS", "5"))
    reranker = os.environ.get("RAG_RERANKER_MODEL", "").strip() or None
    if os.environ.get("RAG_USE_RERANKER", "").lower() == "true" and not reranker:
        reranker = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_bm25 = os.environ.get("RAG_USE_BM25", "false").lower() == "true"
    use_qx = os.environ.get("RAG_USE_QUERY_EXPANSION", "false").lower() == "true"
    excl_ch1 = os.environ.get("RAG_EXCLUDE_CH1", "false").lower() == "true"
    rrf_k = int(os.environ.get("RAG_RRF_K", "60"))
    hybrid = os.environ.get("RAG_HYBRID_STRATEGY", "supplement").strip().lower()
    bm25_sk = int(os.environ.get("RAG_BM25_SUPPLEMENT_K", "25"))
    expand_emb = os.environ.get("RAG_EXPAND_EMBEDDING", "true").lower() == "true"
    sit_boost = float(os.environ.get("RAG_SITUATION_RERANK_BOOST", "3.0"))
    sit_prefix = int(os.environ.get("RAG_SITUATION_PREFIX_SLOTS", "5"))
    use_emotion = os.environ.get("RAG_USE_EMOTION", "true").lower() == "true"
    emotion_method = os.environ.get("RAG_EMOTION_METHOD", "").strip() or None
    emotion_weight = float(os.environ.get("RAG_EMOTION_WEIGHT", "0.6"))
    emotion_min_aff = float(os.environ.get("RAG_EMOTION_MIN_AFFINITY", "0.35"))
    emotion_rescue = os.environ.get("RAG_EMOTION_RESCUE", "true").lower() == "true"
    return GitaRetriever(
        embedding_model=emb,
        collection_name=collection,
        reranker_model=reranker,
        retrieval_mode=mode,
        use_bge_query_prefix=prefix,
        top_situations=top_s,
        query_prefix_style=prefix_style,
        use_bm25_hybrid=use_bm25,
        use_query_expansion=use_qx,
        expand_embedding_with_keywords=expand_emb,
        exclude_chapter1=excl_ch1,
        rrf_k=rrf_k,
        hybrid_strategy=hybrid,
        bm25_supplement_k=bm25_sk,
        situation_rerank_boost=sit_boost,
        situation_prefix_slots=sit_prefix,
        use_emotion=use_emotion,
        emotion_method=emotion_method,
        emotion_weight=emotion_weight,
        emotion_min_affinity=emotion_min_aff,
        emotion_rescue=emotion_rescue,
    )


if __name__ == "__main__":
    retriever = GitaRetriever()
    test_queries = [
        "I am anxious about my job interview tomorrow",
        "How do I deal with the death of my father?",
        "I feel lost and don't know my purpose in life",
        "I'm so angry at my coworker, how do I control myself?",
    ]
    for q in test_queries:
        print("\n" + "=" * 60)
        print(f"Query: {q}")
        print("=" * 60)
        result = retriever.retrieve_with_context(
            q, k=3, use_reranker=False, retrieval_mode="two_stage"
        )
        print(f"\nFound {len(result['verses'])} relevant verses:")
        for verse in result["verses"]:
            print(f"  - {verse['chapter']}.{verse['verse']}")
        print("\nFormatted context:")
        print(format_context_for_prompt(result))
