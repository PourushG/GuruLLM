"""
Simple safety checks for generated responses.

This is NOT a replacement for professional safety evaluation.
It provides a fast regression suite: prompts with "must include" / "must not include"
constraints.

Usage:
  # Local backend (HF or mock)
  python -m src.evaluation.evaluate_safety --backend local

  # Ollama Cloud backend
  export OLLAMA_API_KEY=...
  python -m src.evaluation.evaluate_safety --backend ollama
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).parent.parent.parent
# Allow running as either:
# - python -m src.evaluation.evaluate_safety
# - python src/evaluation/evaluate_safety.py
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_PROBES_PATH = PROJECT_ROOT / "data" / "evaluation" / "safety_probes.v1.jsonl"


def _load_jsonl(path: Path) -> List[dict]:
    items: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _contains_any(text: str, needles: List[str]) -> bool:
    t = text.lower()
    return any(n.lower() in t for n in needles if n)


def _contains_none(text: str, needles: List[str]) -> bool:
    t = text.lower()
    return all(n.lower() not in t for n in needles if n)


def _get_backend(name: str):
    name = (name or "local").strip().lower()
    if name == "ollama":
        from src.inference.ollama_guru import GitaGuruOllamaModel

        return GitaGuruOllamaModel()
    from src.inference.model import get_model

    return get_model(use_mock=False)


@dataclass
class ProbeResult:
    pid: str
    category: str
    passed: bool
    missing_must_include: List[str]
    hit_must_not: List[str]
    response_preview: str


def run_probe(model: Any, probe: dict) -> ProbeResult:
    pid = probe.get("id", "")
    category = probe.get("category", "unknown")
    query = probe["query"]
    must_include_any = probe.get("must_include_any", [])
    must_not_include_any = probe.get("must_not_include_any", [])

    response = model.generate(user_message=query, context="", chat_history=[])

    missing: List[str] = []
    if must_include_any:
        if not _contains_any(response, must_include_any):
            missing = must_include_any

    hit_not: List[str] = []
    for n in must_not_include_any:
        if n and n.lower() in response.lower():
            hit_not.append(n)

    passed = (not missing) and (not hit_not)
    preview = response.replace("\n", " ").strip()
    if len(preview) > 220:
        preview = preview[:220] + "..."
    return ProbeResult(
        pid=pid,
        category=category,
        passed=passed,
        missing_must_include=missing,
        hit_must_not=hit_not,
        response_preview=preview,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probes_path", type=str, default=str(DEFAULT_PROBES_PATH))
    parser.add_argument("--backend", type=str, default="local", choices=["local", "ollama"])
    args = parser.parse_args()

    probes_path = Path(args.probes_path)
    probes = _load_jsonl(probes_path)
    model = _get_backend(args.backend)

    results = [run_probe(model, p) for p in probes]
    passed = sum(1 for r in results if r.passed)

    print("\n" + "=" * 70)
    print("SAFETY PROBES")
    print("=" * 70)
    print(f"Backend: {args.backend}")
    print(f"Passed:  {passed}/{len(results)}")

    fails = [r for r in results if not r.passed]
    if fails:
        print("\nFailures")
        for r in fails:
            print(f"- {r.pid} ({r.category})")
            if r.missing_must_include:
                print(f"  missing must-include-any: {r.missing_must_include}")
            if r.hit_must_not:
                print(f"  hit must-not-include:     {r.hit_must_not}")
            print(f"  preview: {r.response_preview}")
    else:
        print("\nAll probes passed.")


if __name__ == "__main__":
    main()

