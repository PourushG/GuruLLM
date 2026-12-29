"""Emotion + sentiment analysis for query understanding.

Used by the two-stage retriever (``GitaRetriever``) to bias life-situation
selection toward the user's *emotional* state, not just lexical/embedding
overlap. This complements the existing regex hints and embedding match: a
query like "I keep waking up with my chest tight before work" carries strong
*fear* with no situation keyword, and emotion lets us still steer it toward
``anxiety_and_fear``.

Backend is pluggable (env ``RAG_EMOTION_METHOD``):
  - ``"transformer"`` (default): ``j-hartmann/emotion-english-distilroberta-base``
    run on CPU — 7 emotions (anger, disgust, fear, joy, neutral, sadness,
    surprise). One-time ~330MB download.
  - ``"lexicon"``: keyword emotion word-lists + VADER sentiment. No model
    download, instant, fully offline.

If the transformer backend is requested but unavailable (missing dep, no
network for the first download, load error), it degrades gracefully to the
lexicon. Sentiment polarity always comes from VADER when available, else a
small heuristic.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

# Canonical emotion labels — the classes emitted by the distilroberta model,
# which the lexicon backend also targets so the two are interchangeable.
EMOTIONS: List[str] = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
]

# Must ship safetensors (see _get_pipe). This distilbert classifier emits
# softmax scores over: sadness, joy, love, anger, fear, surprise. "love" is
# folded into "joy"; "disgust"/"neutral" are simply never emitted (stay 0).
EMOTION_MODEL = "bhadresh-savani/distilbert-base-uncased-emotion"

# Map a model's raw label onto our canonical EMOTIONS set.
_LABEL_ALIASES: Dict[str, str] = {"love": "joy"}

# Lexicon fallback: emotion -> substrings/stems that signal it. Matched against
# the lowercased query; deliberately stem-ish (e.g. "griev") to catch
# inflections without a stemmer dependency.
_LEXICON: Dict[str, List[str]] = {
    "anger": [
        "angry", "anger", "furious", "rage", "resent", "irritat", "frustrat",
        "hate", " mad", "annoy", "yell", "temper", "fed up", "snap",
    ],
    "disgust": [
        "disgust", "contempt", "sick of", "revolt", "gross", "loath",
        "can't stand", "cannot stand", "repuls",
    ],
    "fear": [
        "afraid", "fear", "scared", "anxious", "anxiety", "worry", "worried",
        "nervous", "panic", "terrif", "dread", "stress", "overwhelm",
        "insecure", "doubt", "uncertain", "what if", "paralyz", "frozen",
    ],
    "joy": [
        "happy", "joy", "grateful", "peace", "content", "hopeful", "excited",
        "blessed", "thankful",
    ],
    "sadness": [
        "sad", "grief", "griev", "depress", "hopeless", "lonely", "alone",
        "loss", "lost", "cry", "heartbroken", "miss ", "mourn", "empty",
        "despair", "unbearable", "worthless", "failure", "give up",
    ],
    "surprise": [
        "shock", "surpris", "unexpected", "suddenly", "out of nowhere",
        "can't believe", "cannot believe",
    ],
}


# Emotional "signature" of each life situation: situation_id -> {emotion: weight}.
# These are the canonical defaults; if life_situations.json carries an
# ``emotions`` field for a situation it overrides the entry here (see
# ``load_situation_emotions``). Weights are relative within a situation.
SITUATION_EMOTIONS: Dict[str, Dict[str, float]] = {
    "grief_and_loss":          {"sadness": 1.0, "fear": 0.2},
    "anxiety_and_fear":        {"fear": 1.0, "sadness": 0.2, "surprise": 0.2},
    "anger_management":        {"anger": 1.0, "disgust": 0.5},
    "career_confusion":        {"fear": 0.6, "sadness": 0.4, "neutral": 0.2},
    "decision_paralysis":      {"fear": 0.7, "sadness": 0.3, "neutral": 0.2},
    "attachment_issues":       {"sadness": 0.7, "fear": 0.4, "joy": 0.2},
    "depression_hopelessness": {"sadness": 1.0, "fear": 0.2},
    "relationship_conflicts":  {"anger": 0.7, "sadness": 0.5, "disgust": 0.4},
    "self_doubt":              {"fear": 0.7, "sadness": 0.6},
    "material_vs_spiritual":   {"neutral": 0.5, "fear": 0.3, "sadness": 0.2},
    "procrastination":         {"fear": 0.4, "neutral": 0.4, "sadness": 0.3},
    "ego_pride":               {"anger": 0.5, "joy": 0.4, "disgust": 0.4},
    "envy_jealousy":           {"disgust": 0.6, "anger": 0.5, "sadness": 0.4},
    "finding_peace":           {"neutral": 0.6, "joy": 0.5},
}


@dataclass
class EmotionResult:
    """Result of analysing one query."""

    emotions: Dict[str, float]  # label -> probability (roughly sums to 1)
    sentiment: float            # -1 (very negative) .. +1 (very positive)
    method: str                 # "transformer" | "lexicon"

    @property
    def dominant(self) -> str:
        """Strongest *non-neutral* emotion (falls back to neutral if flat)."""
        non_neutral = {k: v for k, v in self.emotions.items() if k != "neutral"}
        pool = non_neutral or self.emotions
        if not pool:
            return "neutral"
        return max(pool, key=lambda k: pool[k])

    def top(self, n: int = 3) -> List[tuple]:
        return sorted(self.emotions.items(), key=lambda kv: kv[1], reverse=True)[:n]


# --- sentiment (VADER, lazy) -------------------------------------------------

_vader = None
_vader_tried = False


def _sentiment(text: str) -> float:
    global _vader, _vader_tried
    if not _vader_tried:
        _vader_tried = True
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            _vader = SentimentIntensityAnalyzer()
        except Exception:
            _vader = None
    if _vader is not None:
        return float(_vader.polarity_scores(text or "")["compound"])
    # crude fallback: negative-word density
    t = (text or "").lower()
    neg = sum(t.count(w) for w in ("not", "no ", "never", "can't", "cant", "hate",
                                   "sad", "fear", "angry", "lost", "fail"))
    return max(-1.0, min(1.0, -0.2 * neg))


# --- lexicon backend ---------------------------------------------------------

def _analyze_lexicon(text: str) -> EmotionResult:
    t = " " + (text or "").lower() + " "
    raw: Dict[str, float] = {e: 0.0 for e in EMOTIONS}
    for emo, words in _LEXICON.items():
        for w in words:
            if w in t:
                raw[emo] += 1.0
    total = sum(raw.values())
    if total <= 0:
        raw["neutral"] = 1.0
        total = 1.0
    emotions = {e: raw[e] / total for e in EMOTIONS}
    return EmotionResult(emotions=emotions, sentiment=_sentiment(text), method="lexicon")


# --- transformer backend (lazy singleton) -----------------------------------

_pipe = None
_pipe_tried = False


def _get_pipe():
    global _pipe, _pipe_tried
    if _pipe_tried:
        return _pipe
    _pipe_tried = True
    try:
        from transformers import pipeline

        # NOTE: EMOTION_MODEL must ship safetensors. transformers refuses to
        # torch.load a .bin checkpoint unless torch >= 2.6 (CVE-2025-32434), and
        # the rest of the stack is pinned to torch 2.2 — so a bin-only model
        # would fail to load here and fall back to the lexicon.
        _pipe = pipeline(
            "text-classification",
            model=EMOTION_MODEL,
            top_k=None,       # return scores for all classes
            device=-1,        # CPU (avoids Apple MPS OOM, see retriever.py)
        )
    except Exception as exc:  # missing dep, offline first-run, bin-only model
        print(f"[emotion] transformer backend unavailable ({exc}); using lexicon")
        _pipe = None
    return _pipe


def _analyze_transformer(text: str) -> EmotionResult:
    pipe = _get_pipe()
    if pipe is None:
        return _analyze_lexicon(text)
    try:
        scores = pipe(text or "")[0]  # list of {label, score}
        emotions = {e: 0.0 for e in EMOTIONS}
        for d in scores:
            label = str(d["label"]).lower()
            label = _LABEL_ALIASES.get(label, label)
            if label in emotions:
                emotions[label] += float(d["score"])
        return EmotionResult(
            emotions=emotions, sentiment=_sentiment(text), method="transformer"
        )
    except Exception:
        return _analyze_lexicon(text)


# --- public API --------------------------------------------------------------

_CACHE: Dict[str, EmotionResult] = {}


def analyze(text: str, method: Optional[str] = None) -> EmotionResult:
    """Analyse a query's emotion + sentiment. Cached per (text, method)."""
    if method is None:
        method = os.environ.get("RAG_EMOTION_METHOD", "transformer").strip().lower()
    key = f"{method}::{text}"
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    if method == "lexicon":
        res = _analyze_lexicon(text)
    else:
        res = _analyze_transformer(text)
    _CACHE[key] = res
    return res


# --- emotion -> situation affinity ------------------------------------------

def load_situation_emotions(
    situations: Optional[Dict[str, dict]] = None,
) -> Dict[str, Dict[str, float]]:
    """Return the situation->emotion-weights map, letting life_situations.json
    override the code defaults when it provides an ``emotions`` field."""
    table = {sid: dict(w) for sid, w in SITUATION_EMOTIONS.items()}
    if situations:
        for sid, data in situations.items():
            emo = (data or {}).get("emotions")
            if isinstance(emo, dict) and emo:
                table[sid] = {str(k).lower(): float(v) for k, v in emo.items()}
    return table


def situation_affinity(
    result: EmotionResult,
    situation_id: str,
    table: Optional[Dict[str, Dict[str, float]]] = None,
) -> float:
    """Dot-product of the query's emotion distribution with a situation's
    emotional signature. 0 if the situation has no signature."""
    tbl = table or SITUATION_EMOTIONS
    weights = tbl.get(situation_id)
    if not weights:
        return 0.0
    return sum(result.emotions.get(emo, 0.0) * w for emo, w in weights.items())


def rank_situations(
    result: EmotionResult,
    candidate_ids: List[str],
    table: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[tuple]:
    """Rank candidate situation ids by emotion affinity, descending.
    Returns [(situation_id, affinity), ...]."""
    scored = [(sid, situation_affinity(result, sid, table)) for sid in candidate_ids]
    scored.sort(key=lambda kv: kv[1], reverse=True)
    return scored


if __name__ == "__main__":
    samples = [
        "My spouse left me and I can't stop crying",
        "I keep waking up with my chest tight before work",
        "I'm so furious at my coworker I could scream",
        "I can't decide between two job offers, I'm completely stuck",
        "How do I find inner peace?",
    ]
    for s in samples:
        r = analyze(s)
        print(f"\n{s}\n  method={r.method} dominant={r.dominant} "
              f"sentiment={r.sentiment:+.2f}")
        print("  top:", [(e, round(p, 3)) for e, p in r.top(3)])
