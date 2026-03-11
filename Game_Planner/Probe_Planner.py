from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict


class ProbePlan(TypedDict):
    probe_type: str
    target_law_id: str
    target_misconception_id: Optional[str]


class ProbePlanner:
    """
    Deterministic probe selector (no LLM).
    It chooses exactly one target for one concept:
    - an important governing law, or
    - a common misconception.
    """

    LAW_CUES = ("must", "always", "crucial", "required", "necessary", "only")
    MISCONCEPTION_CUES = ("assume", "always", "never", "only", "cannot", "can't", "not")

    def __init__(
        self,
        concept_map_path: str = "o05_concept_map.json",
        mental_models_path: str = "o06_mental_models.json",
    ) -> None:
        self.concept_map = self._load_json(concept_map_path)
        self.mental_models = self._load_json(mental_models_path)

        self.nodes_by_id: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []
        self.models_by_concept_id: Dict[str, Dict[str, Any]] = {}
        self.graph_importance: Dict[str, float] = {}
        self.misconception_text_by_id: Dict[str, str] = {}

        self._build_indexes()
        self._build_misconception_lookup()

    @staticmethod
    def _load_json(path: str) -> Dict[str, Any]:
        p = Path(path)
        if p.is_absolute() and p.exists():
            resolved = p
        else:
            candidates = [Path.cwd() / p, Path(__file__).resolve().parent.parent / p]
            resolved = next((c for c in candidates if c.exists()), p)

        if not resolved.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

        with resolved.open("r", encoding="utf-8", errors="replace") as f:
            return json.load(f)

    def _build_indexes(self) -> None:
        concept_map = self.concept_map.get("concept_map", {})
        nodes = concept_map.get("nodes", [])
        self.edges = concept_map.get("edges", [])

        for n in nodes:
            node_id = n.get("id")
            if node_id:
                self.nodes_by_id[node_id] = n

        for m in self.mental_models.get("mental_models", []):
            cid = m.get("concept_id")
            if cid:
                self.models_by_concept_id[cid] = m

        self.graph_importance = self._compute_graph_importance()

    def _compute_graph_importance(self) -> Dict[str, float]:
        """
        Simple importance score from graph structure:
        outgoing + incoming weighted by edge strength and edge type.
        """
        type_weight = {
            "prerequisite": 1.25,
            "builds_on": 1.15,
            "related": 1.0,
            "contrasts": 0.8,
        }

        scores: Dict[str, float] = {}
        for edge in self.edges:
            src = edge.get("from")
            dst = edge.get("to")
            e_type = str(edge.get("type", "related")).lower()
            strength = float(edge.get("strength", 0.4) or 0.4)
            w = type_weight.get(e_type, 1.0) * strength

            if src:
                scores[src] = scores.get(src, 0.0) + w
            if dst:
                # incoming edges get slightly higher weight (dependency signal)
                scores[dst] = scores.get(dst, 0.0) + w * 1.1

        if not scores:
            return {}

        max_score = max(scores.values()) or 1.0
        return {cid: val / max_score for cid, val in scores.items()}

    def _build_misconception_lookup(self) -> None:
        """
        Precompute misconception_id -> misconception_text mapping
        so callers can resolve an ID back to human-readable text.
        """
        lookup: Dict[str, str] = {}
        for concept_id, model in self.models_by_concept_id.items():
            misconceptions = self._extract_misconceptions(model)
            for i, text in enumerate(misconceptions, start=1):
                mid = self._stable_item_id("mis", concept_id, text, i)
                lookup[mid] = text
        self.misconception_text_by_id = lookup

    def _extract_laws(self, model: Dict[str, Any]) -> List[str]:
        laws: List[str] = []
        for t in model.get("invariants", []) or []:
            if isinstance(t, str) and t.strip():
                laws.append(t.strip())
        return laws

    def _extract_misconceptions(self, model: Dict[str, Any]) -> List[str]:
        misconceptions: List[str] = []
        for t in model.get("forbidden_assumptions", []) or []:
            if isinstance(t, str) and t.strip():
                misconceptions.append(t.strip())

        if not misconceptions:
            for t in model.get("pitfalls", []) or []:
                if isinstance(t, str) and t.strip():
                    misconceptions.append(t.strip())

        return misconceptions

    @staticmethod
    def _text_weight(text: str, cues: Tuple[str, ...]) -> float:
        lower = text.lower()
        score = 0.0
        for cue in cues:
            if cue in lower:
                score += 0.2
        if len(text) > 90:
            score += 0.1
        return score

    @staticmethod
    def _stable_item_id(prefix: str, concept_id: str, text: str, idx: int) -> str:
        clean = re.sub(r"\s+", " ", text.strip().lower())
        digest = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:8]
        return f"{prefix}-{concept_id}-{idx:02d}-{digest}"

    def _rank_laws(self, concept_id: str, laws: List[str]) -> List[Tuple[float, str]]:
        graph_bonus = self.graph_importance.get(concept_id, 0.0) * 0.35
        scored: List[Tuple[float, str]] = []
        for i, law in enumerate(laws, start=1):
            score = 1.0 + self._text_weight(law, self.LAW_CUES) + graph_bonus
            law_id = self._stable_item_id("law", concept_id, law, i)
            scored.append((score, law_id))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def _rank_misconceptions(
        self, concept_id: str, misconceptions: List[str]
    ) -> List[Tuple[float, str]]:
        graph_bonus = (1.0 - self.graph_importance.get(concept_id, 0.0)) * 0.15
        scored: List[Tuple[float, str]] = []
        for i, item in enumerate(misconceptions, start=1):
            score = 1.0 + self._text_weight(item, self.MISCONCEPTION_CUES) + graph_bonus
            misconception_id = self._stable_item_id("mis", concept_id, item, i)
            scored.append((score, misconception_id))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def select_probe(self, concept_id: str) -> ProbePlan:
        model = self.models_by_concept_id.get(concept_id)
        if not model:
            raise ValueError(f"Concept '{concept_id}' not found in o06_mental_models.json")

        laws = self._extract_laws(model)
        misconceptions = self._extract_misconceptions(model)

        if not laws and not misconceptions:
            raise ValueError(
                f"No laws/misconceptions found for concept '{concept_id}'. "
                "Expected invariants and/or forbidden_assumptions."
            )

        ranked_laws = self._rank_laws(concept_id, laws) if laws else []
        ranked_mis = self._rank_misconceptions(concept_id, misconceptions) if misconceptions else []

        best_law_score = ranked_laws[0][0] if ranked_laws else -1.0
        best_mis_score = ranked_mis[0][0] if ranked_mis else -1.0

        choose_law = best_law_score >= best_mis_score

        if choose_law:
            return ProbePlan(
                probe_type="law",
                target_law_id=ranked_laws[0][1],
                target_misconception_id=None,
            )

        return ProbePlan(
            probe_type="misconception",
            # Kept as empty string because schema requires str.
            target_law_id="",
            target_misconception_id=ranked_mis[0][1],
        )

    def get_misconception_text(self, misconception_id: str) -> Optional[str]:
        """
        Resolve misconception text from a generated misconception_id.
        Returns None if id is unknown.
        """
        return self.misconception_text_by_id.get(misconception_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic probe planner (no LLM).")
    parser.add_argument("--concept-id", required=True, help="Concept id, e.g. c-43ab6fd0")
    parser.add_argument("--concept-map", default="o05_concept_map.json")
    parser.add_argument("--mental-models", default="o06_mental_models.json")
    args = parser.parse_args()

    planner = ProbePlanner(
        concept_map_path=args.concept_map,
        mental_models_path=args.mental_models,
    )
    plan = planner.select_probe(args.concept_id)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
