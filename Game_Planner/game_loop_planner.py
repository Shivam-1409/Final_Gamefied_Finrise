from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from Probe_Planner import ProbePlanner


class GameStep(TypedDict):
    step_no: int
    stage: str
    objective: str
    prompt: str
    target_law_id: str
    target_misconception_id: Optional[str]
    transfer_concept_id: Optional[str]


class GameLoopPlan(TypedDict):
    concept_id: str
    concept_name: str
    sequence_type: str
    probe_plan: Dict[str, Any]
    steps: List[GameStep]


class GameLoopPlanner:
    """
    Deterministic mini-game planner.
    Produces a 4-step learning sequence:
    1) activation
    2) core law challenge
    3) misconception trigger
    4) transfer challenge
    """

    def __init__(
        self,
        concept_map_path: str = "o05_concept_map.json",
        mental_models_path: str = "o06_mental_models.json",
        concepts_path: str = "o03_concepts.json",
    ) -> None:
        self.probe_planner = ProbePlanner(
            concept_map_path=concept_map_path,
            mental_models_path=mental_models_path,
        )
        self.concepts = self._load_json(concepts_path)
        self.concepts_by_id = self._build_concepts_index()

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

    def _build_concepts_index(self) -> Dict[str, Dict[str, str]]:
        idx: Dict[str, Dict[str, str]] = {}
        for c in self.concepts.get("concepts", []) or []:
            cid = c.get("concept_id")
            if cid:
                idx[cid] = {
                    "name": c.get("name", cid),
                    "brief_description": c.get("brief_description", ""),
                }
        return idx

    def _concept_name(self, concept_id: str) -> str:
        if concept_id in self.probe_planner.nodes_by_id:
            return self.probe_planner.nodes_by_id[concept_id].get("label", concept_id)
        if concept_id in self.concepts_by_id:
            return self.concepts_by_id[concept_id].get("name", concept_id)
        model = self.probe_planner.models_by_concept_id.get(concept_id, {})
        return model.get("concept_name", concept_id)

    def _select_top_law(self, concept_id: str) -> Optional[Dict[str, str]]:
        model = self.probe_planner.models_by_concept_id.get(concept_id)
        if not model:
            return None
        laws = self.probe_planner._extract_laws(model)
        if not laws:
            return None
        ranked = self.probe_planner._rank_laws(concept_id, laws)
        best_law_id = ranked[0][1]
        for i, law_text in enumerate(laws, start=1):
            law_id = self.probe_planner._stable_item_id("law", concept_id, law_text, i)
            if law_id == best_law_id:
                return {"law_id": law_id, "law_text": law_text}
        return None

    def _select_top_misconception(self, concept_id: str) -> Optional[Dict[str, str]]:
        model = self.probe_planner.models_by_concept_id.get(concept_id)
        if not model:
            return None
        misconceptions = self.probe_planner._extract_misconceptions(model)
        if not misconceptions:
            return None
        ranked = self.probe_planner._rank_misconceptions(concept_id, misconceptions)
        best_id = ranked[0][1]
        text = self.probe_planner.get_misconception_text(best_id) or misconceptions[0]
        return {"misconception_id": best_id, "misconception_text": text}

    def _neighbor_candidates(self, concept_id: str) -> List[Dict[str, Any]]:
        type_bonus = {
            "prerequisite": 0.35,
            "builds_on": 0.3,
            "related": 0.2,
            "contrasts": 0.1,
        }
        out: List[Dict[str, Any]] = []
        for e in self.probe_planner.edges:
            src = e.get("from")
            dst = e.get("to")
            if src != concept_id and dst != concept_id:
                continue
            other = dst if src == concept_id else src
            if not other:
                continue
            strength = float(e.get("strength", 0.3) or 0.3)
            et = str(e.get("type", "related")).lower()
            score = strength + type_bonus.get(et, 0.15)
            out.append(
                {
                    "concept_id": other,
                    "edge_type": et,
                    "score": score,
                }
            )
        out.sort(key=lambda x: x["score"], reverse=True)
        return out

    def _select_transfer_concept(self, concept_id: str) -> Optional[str]:
        candidates = self._neighbor_candidates(concept_id)
        return candidates[0]["concept_id"] if candidates else None

    def build_game_loop(self, concept_id: str) -> GameLoopPlan:
        concept_name = self._concept_name(concept_id)
        probe_plan = self.probe_planner.select_probe(concept_id)
        top_law = self._select_top_law(concept_id)
        top_mis = self._select_top_misconception(concept_id)
        transfer_id = self._select_transfer_concept(concept_id)
        transfer_name = self._concept_name(transfer_id) if transfer_id else "a nearby concept"

        if not top_law and not top_mis:
            raise ValueError(f"No law/misconception data found for concept '{concept_id}'.")

        law_id = top_law["law_id"] if top_law else ""
        law_text = top_law["law_text"] if top_law else "Use the core rule of this concept."
        mis_id = top_mis["misconception_id"] if top_mis else None
        mis_text = (
            top_mis["misconception_text"]
            if top_mis
            else "A tempting but incorrect assumption about this concept."
        )

        steps: List[GameStep] = [
            {
                "step_no": 1,
                "stage": "activation",
                "objective": "Warm up and activate prior understanding with low friction.",
                "prompt": (
                    f"Quick warm-up: In one line, explain what '{concept_name}' means "
                    "in everyday language."
                ),
                "target_law_id": "",
                "target_misconception_id": None,
                "transfer_concept_id": None,
            },
            {
                "step_no": 2,
                "stage": "core_law_challenge",
                "objective": "Check whether the learner can apply the governing law.",
                "prompt": (
                    f"Core challenge: Apply this rule to a concrete scenario.\n"
                    f"Rule: {law_text}\n"
                    "Explain your reasoning in 2-3 steps."
                ),
                "target_law_id": law_id,
                "target_misconception_id": None,
                "transfer_concept_id": None,
            },
            {
                "step_no": 3,
                "stage": "misconception_trigger",
                "objective": "Expose incorrect reasoning by presenting a tempting wrong idea.",
                "prompt": (
                    f"Trap check: Consider this claim.\n"
                    f"Claim: {mis_text}\n"
                    "Do you accept or reject it? Justify with the concept rule."
                ),
                "target_law_id": law_id,
                "target_misconception_id": mis_id,
                "transfer_concept_id": None,
            },
            {
                "step_no": 4,
                "stage": "transfer_test",
                "objective": "Test transfer by applying the same idea in a nearby context.",
                "prompt": (
                    f"Transfer test: Now use the same rule from '{concept_name}' "
                    f"in the context of '{transfer_name}'. "
                    "What stays the same and what changes?"
                ),
                "target_law_id": law_id,
                "target_misconception_id": None,
                "transfer_concept_id": transfer_id,
            },
        ]

        return GameLoopPlan(
            concept_id=concept_id,
            concept_name=concept_name,
            sequence_type="mini_game_v1",
            probe_plan=probe_plan,
            steps=steps
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic mini-game loop planner.")
    parser.add_argument("--concept-id", required=True, help="Concept id, e.g. c-43ab6fd0")
    parser.add_argument("--concept-map", default="o05_concept_map.json")
    parser.add_argument("--mental-models", default="o06_mental_models.json")
    parser.add_argument("--concepts", default="o03_concepts.json")
    args = parser.parse_args()

    planner = GameLoopPlanner(
        concept_map_path=args.concept_map,
        mental_models_path=args.mental_models,
        concepts_path=args.concepts,
    )
    output = planner.build_game_loop(args.concept_id)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
