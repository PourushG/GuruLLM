"""
Lightweight BM25 index over Bhagavad Gita verse translations.

This is the lexical complement to the dense Chroma index. It indexes one
document per verse (the concatenation of all available translations), keyed
by verse reference like "BG 2.47". The index is built from the on-disk
``data/processed/gita_verses.json`` so it stays in sync with the corpus
without any additional preprocessing pipeline.

Usage:
    from src.rag.bm25_index import GitaBM25Index
    bm = GitaBM25Index.build_from_processed()
    hits = bm.search("anxiety job interview", k=20)
    # hits = [("BG 2.47", 7.42), ("BG 6.35", 6.10), ...]
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from rank_bm25 import BM25Okapi
except ImportError as e:
    raise ImportError(
        "rank_bm25 is required for BM25 hybrid retrieval. "
        "Install with: pip install rank_bm25"
    ) from e


PROJECT_ROOT = Path(__file__).parent.parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

_STOPWORDS = set(
    """
    a an the of in on at to from by for with about as is are was were be been
    being am do does did doing have has had having i you he she it we they me
    him her us them my your his its our their this that these those there here
    so but and or if then than not no nor too very can could should would may
    might will shall would also just only such even more most some any all each
    both few many one two three any one
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [
        t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS
    ]


@dataclass
class _Doc:
    verse_ref: str
    chapter: int
    verse: int
    text: str
    tokens: List[str]


class GitaBM25Index:
    """In-memory BM25 index over verse translations."""

    def __init__(self, docs: Sequence[_Doc]):
        self._docs: List[_Doc] = list(docs)
        self._bm25 = BM25Okapi([d.tokens for d in self._docs]) if self._docs else None

    @classmethod
    def build_from_processed(
        cls,
        verses_path: Optional[Path] = None,
        exclude_chapter1: bool = False,
    ) -> "GitaBM25Index":
        path = verses_path or (PROCESSED_DATA_DIR / "gita_verses.json")
        if not path.exists():
            raise FileNotFoundError(f"gita_verses.json not found at {path}")
        with open(path, "r", encoding="utf-8") as f:
            verses = json.load(f)

        docs: List[_Doc] = []
        for v in verses:
            ch = int(v.get("chapter", 0))
            vs = int(v.get("verse", 0))
            if exclude_chapter1 and ch == 1:
                continue
            verse_ref = f"BG {ch}.{vs}"
            translations = v.get("translations", {}) or {}
            text = " ".join(translations.values())
            if not text.strip():
                text = v.get("transliteration", "") or ""
            tokens = _tokenize(text)
            if not tokens:
                continue
            docs.append(_Doc(verse_ref=verse_ref, chapter=ch, verse=vs,
                             text=text, tokens=tokens))
        return cls(docs)

    def __len__(self) -> int:
        return len(self._docs)

    def search(
        self,
        query: str,
        k: int = 20,
        exclude_chapters: Optional[Sequence[int]] = None,
    ) -> List[Tuple[str, float]]:
        """Return [(verse_ref, score), ...] sorted by descending BM25 score."""
        if not self._bm25 or not self._docs:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        excl = set(int(c) for c in (exclude_chapters or []))
        ranked = [
            (i, float(s)) for i, s in enumerate(scores)
            if self._docs[i].chapter not in excl
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        out: List[Tuple[str, float]] = []
        for i, s in ranked[:k]:
            if s <= 0.0:
                break
            out.append((self._docs[i].verse_ref, s))
        return out

    def text_for(self, verse_ref: str) -> Optional[str]:
        for d in self._docs:
            if d.verse_ref == verse_ref:
                return d.text
        return None


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k_rrf: int = 60,
) -> List[Tuple[str, float]]:
    """
    Merge multiple ranked lists of verse refs using Reciprocal Rank Fusion.
    Returns [(verse_ref, fused_score), ...] sorted by descending score.

    This is intentionally score-free on the input side: it only needs the
    rank order of each list, which makes it robust to score scale mismatch
    between e.g. cosine distance (Chroma) and BM25.
    """
    fused: Dict[str, float] = {}
    for ranking in rankings:
        for rank, ref in enumerate(ranking, start=1):
            if not ref:
                continue
            fused[ref] = fused.get(ref, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
