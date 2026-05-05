"""
Heuristic query expansion using life-situation keywords.

Why this exists:
- User queries are written in modern emotional language ("I freeze before
  presentations", "I keep procrastinating") whose surface tokens often do not
  match Bhagavad Gita translations ("desire", "anger", "duty", "renunciation").
- The corpus already ships with a curated ``life_situations.json`` whose
  ``keywords`` field maps situation IDs to common modern phrases.
- This module turns the query into a small set of expansion tokens by:
    1. Matching the query against each situation's keywords / description.
    2. Adding a few canonical doctrine words for each matched situation.

The result is a single expanded text that is appended to the user query
before it is sent to BM25 (and optionally to dense retrieval), boosting
lexical overlap with the relevant verses.

This is intentionally heuristic and dependency-free so it always works,
even when the LLM backend is unavailable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Curated doctrine keywords per life-situation. These are the canonical
# Gita vocabulary that tends to actually appear in relevant translations.
_DOCTRINE_TERMS: Dict[str, List[str]] = {
    "anxiety_and_fear": [
        "fear", "anxious", "duty", "result", "fruits", "action", "steady",
        "renounce attachment",
    ],
    "grief_and_loss": [
        "grief", "soul", "eternal", "immortal", "death", "born", "wise",
        "imperishable",
    ],
    "anger_management": [
        "anger", "desire", "delusion", "passion", "lust", "wrath",
        "self-controlled", "tolerate",
    ],
    "career_confusion": [
        "duty", "own duty", "svadharma", "prescribed", "another's duty",
        "qualities", "nature",
    ],
    "decision_paralysis": [
        "intellect", "discrimination", "doubt", "guidance", "surrender",
        "reflection", "act",
    ],
    "attachment_issues": [
        "attachment", "non-attachment", "renounce", "fruits of action",
        "equanimity", "let go", "without craving",
    ],
    "depression_hopelessness": [
        "arise", "do not yield", "weakness", "surrender", "uplift", "self",
        "refuge",
    ],
    "relationship_conflicts": [
        "forgiveness", "compassion", "friendly", "non-enmity", "even-minded",
        "tolerant", "humble",
    ],
    "self_doubt": [
        "self", "uplift the self", "friend of self", "knowledge", "faith",
        "confidence",
    ],
    "material_vs_spiritual": [
        "material", "wealth", "offering", "duty", "world", "spiritual",
        "yoga of action",
    ],
    "procrastination": [
        "action", "inactivity", "duty", "inertia", "tamas", "do",
        "prescribed",
    ],
    "ego_pride": [
        "humility", "ego", "pride", "absence of pride", "modesty", "surrender",
    ],
    "envy_jealousy": [
        "envy", "jealous", "free from envy", "equal to all", "non-jealous",
    ],
    "finding_peace": [
        "peace", "tranquility", "controlled mind", "senses", "calm",
        "established", "steady wisdom",
    ],
}


def _load_situations(path: Optional[Path] = None) -> Dict[str, dict]:
    p = path or (PROCESSED_DATA_DIR / "life_situations.json")
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


_TOKEN_RE = re.compile(r"[a-z][a-z\-]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def match_situations(
    query: str,
    situations: Dict[str, dict],
    max_situations: int = 3,
) -> List[Tuple[str, float]]:
    """
    Score each situation by overlap between query tokens and the situation's
    keywords + description. Returns the top ``max_situations`` (id, score).
    """
    q_tokens = set(_tokens(query))
    if not q_tokens:
        return []
    scored: List[Tuple[str, float]] = []
    for sid, data in situations.items():
        terms: List[str] = []
        for kw in data.get("keywords", []) or []:
            terms.extend(_tokens(kw))
        terms.extend(_tokens(data.get("description", "")))
        if not terms:
            continue
        # Sum of unique-token hits, weighted slightly higher for keyword hits.
        kw_tokens = set()
        for kw in data.get("keywords", []) or []:
            kw_tokens.update(_tokens(kw))
        kw_hits = len(q_tokens & kw_tokens)
        any_hits = len(q_tokens & set(terms))
        score = 2.0 * kw_hits + 1.0 * any_hits
        if score > 0.0:
            scored.append((sid, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:max_situations]


def expand_query(
    query: str,
    situations: Optional[Dict[str, dict]] = None,
    max_situations: int = 3,
    max_terms: int = 12,
) -> Tuple[str, List[str]]:
    """
    Return (expanded_text, added_terms).

    expanded_text is the original query followed by a flat space-joined string
    of expansion terms drawn from the matched situations' keywords and the
    curated doctrine vocabulary above. The expansion is bounded by
    ``max_terms`` to avoid drowning the original signal.
    """
    sits = situations if situations is not None else _load_situations()
    if not sits:
        return query, []

    matched = match_situations(query, sits, max_situations=max_situations)
    if not matched:
        return query, []

    added: List[str] = []
    seen = set()
    for sid, _score in matched:
        # 1. Doctrine terms tied to this situation.
        for t in _DOCTRINE_TERMS.get(sid, []):
            tok = t.lower()
            if tok not in seen:
                seen.add(tok)
                added.append(tok)
                if len(added) >= max_terms:
                    break
        if len(added) >= max_terms:
            break
        # 2. The situation's own keywords (lightly).
        for kw in sits[sid].get("keywords", [])[:3]:
            tok = kw.lower()
            if tok not in seen:
                seen.add(tok)
                added.append(tok)
                if len(added) >= max_terms:
                    break
        if len(added) >= max_terms:
            break

    if not added:
        return query, []
    return f"{query.strip()} {' '.join(added)}", added
