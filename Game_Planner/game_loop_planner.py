from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from Probe_Planner import ProbePlanner
from llm_helper import LLMHelper


class GameStep(TypedDict):
    step_no: int
    questions: List[Dict[str, str]]


class GameLoopPlan(TypedDict):
    concept_name: str
    steps: List[GameStep]
    ui_steps: List[Dict[str, Any]]


class GameLoopPlanner:
    """
    Two-step LLM planner:
    1) Generate 4-step questions from the concept bundle
    2) Convert all steps into fixed UI game formats
    """

    def __init__(
        self,
        concept_map_path: str = "o05_concept_map.json",
        mental_models_path: str = "o06_mental_models.json",
        ui_cache_path: str = "Game_Planner/ui_format_cache.json",
    ) -> None:
        self.probe_planner = ProbePlanner(
            concept_map_path=concept_map_path,
            mental_models_path=mental_models_path,
        )
        self.llm_helper = LLMHelper()
        self.ui_cache_path = self._resolve_path(ui_cache_path)
        self.ui_cache = self._load_ui_cache()

    @staticmethod
    def _resolve_path(path: str) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        candidates = [Path.cwd() / p, Path(__file__).resolve().parent.parent / p]
        return next((c for c in candidates if c.exists()), candidates[0])

    def _load_ui_cache(self) -> Dict[str, Any]:
        if not self.ui_cache_path.exists():
            return {}
        try:
            with self.ui_cache_path.open("r", encoding="utf-8", errors="replace") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}

    def _save_ui_cache(self) -> None:
        self.ui_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ui_cache_path.open("w", encoding="utf-8") as f:
            json.dump(self.ui_cache, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _extract_json_block(text: str) -> Dict[str, Any]:
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        if fenced:
            return json.loads(fenced.group(1))

        # Fallback: extract first JSON object by brace matching
        obj = GameLoopPlanner._first_json_object(text)
        if obj:
            return json.loads(obj)

        raise ValueError("LLM output did not contain valid JSON object.")

    @staticmethod
    def _first_json_object(text: str) -> str | None:
        start = text.find("{")
        if start == -1:
            return None
        in_str = False
        escape = False
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1]
        return None

    def _prompt_reasoning(self, concept_bundle: Dict[str, Any]) -> str:
        schema = {
            "concept_name": "string",
            "CORE_LAWS": ["max 3"],
            "FAILURE_SCENARIOS": ["3-5 real-world break cases"],
            "MISCONCEPTION_TRAPS": ["3 decision-framed wrong beliefs"],
            "CAUSAL_CHAINS": [["cause -> effect steps"]],
            "ANALOGY": "single simple analogy",
        }
        return (
            "Extract structured reasoning components.\n\n"
            "Return ONLY the following sections as JSON with exact keys:\n"
            "1. CORE_LAWS (max 3)\n"
            "2. FAILURE_SCENARIOS (3â€“5 real-world situations where concept breaks)\n"
            "3. MISCONCEPTION_TRAPS (3 common wrong beliefs framed as decisions)\n"
            "4. CAUSAL_CHAINS (step-by-step cause â†’ effect flows)\n"
            "5. ANALOGY (1 simple analogy)\n\n"
            "Be concise. No explanations.\n\n"
            f"Concept bundle:\n{json.dumps(concept_bundle, indent=2)}\n\n"
            f"Output JSON schema (exact):\n{json.dumps(schema, indent=2)}"
        )

    def _prompt_questions_from_bundle(self, concept_bundle: Dict[str, Any]) -> str:
        schema = {
            "concept_name": "string",
            "steps": [
                {
                    "step_no": 1,
                    "questions": [
                        {
                            "question": "high-reasoning question",
                            "answer": "short correct answer",
                        }
                    ],
                }
            ],
        }
        return (
            "Create 4-step questions directly from the concept bundle below.\n"
            "Return ONLY JSON. No extra text.\n\n"
            "Guidance:\n"
            "- First, internally derive the core laws, misconceptions, and causal chains.\n"
            "- Use that reasoning to craft the questions, but do NOT output the reasoning.\n\n"
            "Rules:\n"
            "- Create EXACTLY 4 steps.\n"
            "- Each step_no must map to:\n"
            "  1 -> activation\n"
            "  2 -> core_law_challenge\n"
            "  3 -> misconception_trigger\n"
            "  4 -> transfer_test\n\n"
            "Stage context (guidance only):\n"
            "1) activation - easy - Warm up and activate prior understanding.\n"
            "2) core_law_challenge - medium - Apply the governing law in a scenario.\n"
            "3) misconception_trigger - medium - Expose a tempting wrong idea.\n"
            "4) transfer_test - hard - Apply the idea in a new context.\n\n"
            "- Each step MUST:\n"
            "  - include 2 to 3 high-reasoning questions\n"
            "  - use a DIFFERENT scenario across steps\n"
            "  - target a DIFFERENT law or misconception across steps\n"
            "  - include a REAL decision-making situation (not definitions)\n"
            "  - include a psychologically plausible trap (not obvious)\n"
            "  - provide a short, correct answer for each question\n\n"
            f"Concept bundle:\n{json.dumps(concept_bundle, indent=2)}\n\n"
            f"Output JSON schema (exact):\n{json.dumps(schema, indent=2)}"
        )

    def _prompt_questions(self, reasoning_json: Dict[str, Any]) -> str:
        schema = {
            "concept_name": "string",
            "steps": [
                {
                    "step_no": 1,
                    "questions": [
                        {
                            "question": "high-reasoning question",
                            "answer": "short correct answer",
                        }
                    ],
                }
            ],
        }
        return (
            "Create 4-step questions from the reasoning JSON below.\n"
            "Return ONLY JSON. No extra text.\n\n"
            "Rules:\n"
            "- Create EXACTLY 4 steps.\n"
            "- Each step_no must map to:\n"
            "  1 -> activation\n"
            "  2 -> core_law_challenge\n"
            "  3 -> misconception_trigger\n"
            "  4 -> transfer_test\n\n"
            "Stage context (guidance only):\n"
            "1) activation â€” easy â€” Warm up and activate prior understanding.\n"
            "2) core_law_challenge â€” medium â€” Apply the governing law in a scenario.\n"
            "3) misconception_trigger â€” medium â€” Expose a tempting wrong idea.\n"
            "4) transfer_test â€” hard â€” Apply the idea in a new context.\n\n"
            "- Each step MUST:\n"
            "  - include 2 to 3 high-reasoning questions\n"
            "  - use a DIFFERENT scenario across steps\n"
            "  - target a DIFFERENT law or misconception across steps\n"
            "  - include a REAL decision-making situation (not definitions)\n"
            "  - include a psychologically plausible trap (not obvious)\n"
            "  - provide a short, correct answer for each question\n\n"
            f"Reasoning JSON:\n{json.dumps(reasoning_json, indent=2)}\n\n"
            f"Output JSON schema (exact):\n{json.dumps(schema, indent=2)}"
        )

    def _prompt_ui_activation(self, step_json: Dict[str, Any]) -> str:
        return (
            "You are converting learning questions into the Signal vs Noise game format.\n\n"
            "Goal:\n"
            "- Keep the SAME questions (do not change intent)\n"
            "- Turn each question into a round with 5â€“7 cards\n"
            "- Exactly 2â€“3 cards are true signals, the rest are noise\n\n"
            "Rules:\n"
            "- Do NOT rewrite the core question intent\n"
            "- Signals must be correct based on the given answers\n"
            "- Noise must be plausible distractions (not silly)\n"
            "- Include short rationale per card (optional but preferred)\n\n"
            f"INPUT:\n{json.dumps(step_json, indent=2)}\n\n"
            "OUTPUT (JSON only):\n"
            "{\n"
            '  "game_title": "Signal vs Noise",\n'
            '  "step_no": number,\n'
            '  "rounds": [\n'
            "    {\n"
            '      "round_no": 1,\n'
            '      "question": "...",\n'
            '      "cards": [\n'
            "        {\n"
            '          "text": "...",\n'
            '          "is_signal": true,\n'
            '          "rationale": "short reason"\n'
            "        }\n"
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}\n"
        )

    def _prompt_ui_core(self, step_json: Dict[str, Any]) -> str:
        return (
            "You are converting learning questions into the Complete the Ladder game format.\n\n"
            "Goal:\n"
            "- Use the core law questions to build a logical ladder\n"
            "- The ladder should test reasoning flow, not recall\n\n"
            "Your task:\n"
            "- Convert each question into a ladder round\n"
            "- Each round has 2 fixed bottom rungs\n"
            "- Provide 4â€“5 candidate pieces, only 3 are correct\n"
            "- The correct 3 must complete a cause â†’ effect chain\n\n"
            "RULES:\n"
            "- Do NOT change question intent\n"
            "- Use realistic decision/flow steps\n"
            "- Wrong pieces must be plausible distractions\n"
            "- Correct order must require understanding of the law\n\n"
            f"INPUT:\n{json.dumps(step_json, indent=2)}\n\n"
            "OUTPUT (JSON only):\n"
            "{\n"
            '  "game_title": "Complete the Ladder",\n'
            '  "step_no": number,\n'
            '  "rounds": [\n'
            "    {\n"
            '      "round_no": 1,\n'
            '      "prompt": "...",\n'
            '      "fixed": ["...", "..."],\n'
            '      "slots": 3,\n'
            '      "pieces": [\n'
            '        {"id": "p1", "text": "..."},\n'
            '        {"id": "p2", "text": "..."}\n'
            "      ],\n"
            '      "answer": ["p1", "p2", "p3"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
        )

    def _prompt_ui_misconception(self, step_json: Dict[str, Any]) -> str:
        return (
            "You are a learning designer creating a SWIPE game (Fact or Friction).\n\n"
            "Goal:\n"
            "- Turn misconception questions into swipeable claims\n"
            "- Learners swipe right for Fact, left for Friction\n\n"
            "Your task:\n"
            "- Build a deck of 6 to 8 cards from the input questions\n"
            "- Mix correct claims (facts) and tempting wrong claims (frictions)\n\n"
            "STRICT RULES:\n"
            "- At least 3 facts and 3 frictions\n"
            "- Each claim must be short and concrete\n"
            "- Frictions must be plausible misconceptions\n"
            "- Do NOT include hints like 'incorrect' or 'misconception'\n\n"
            "Return ONLY JSON.\n\n"
            f"INPUT:\n{json.dumps(step_json, indent=2)}\n\n"
            "OUTPUT (JSON only):\n"
            "{\n"
            '  "game_title": "Fact or Friction",\n'
            '  "step_no": number,\n'
            '  "cards": [\n'
            "    {\n"
            '      "text": "...",\n'
            '      "is_fact": true,\n'
            '      "rationale": "short reason"\n'
            "    }\n"
            "  ]\n"
            "}\n"
        )

    def _prompt_ui_transfer(self, step_json: Dict[str, Any]) -> str:
        return (
            "You are a learning designer creating CASE STRATEGY questions.\n\n"
            "Goal:\n"
            "- Present a short case study and 4 strategy options\n"
            "- Exactly one is the best choice based on the concept\n\n"
            "Your task:\n"
            "- Convert each question into a case round\n"
            "- Provide a case prompt, 4 strategies, and the correct answer\n\n"
            "STRICT RULES:\n"
            "- Keep the same reasoning intent\n"
            "- All strategies must be plausible\n"
            "- Only ONE strategy is best\n"
            "- Avoid obvious giveaways\n\n"
            "Return ONLY JSON.\n\n"
            f"INPUT:\n{json.dumps(step_json, indent=2)}\n\n"
            "OUTPUT (JSON only):\n"
            "{\n"
            '  "step_no": number,\n'
            '  "ui_type": "case_strategy",\n'
            '  "ui_questions": [\n'
            "    {\n"
            '      "prompt": "...",\n'
            '      "ui_type": "case_strategy",\n'
            '      "strategies": ["...", "...", "...", "..."],\n'
            '      "answer": "correct strategy text"\n'
            "    }\n"
            "  ]\n"
            "}\n"
        )

    def _prompt_ui_all(self, steps_json: Dict[str, Any]) -> str:
        return (
            "Convert all 4 steps into their fixed UI game formats.\n"
            "Return ONLY JSON. No extra text.\n\n"
            "UI FORMAT RULES:\n"
            "Step 1 (activation) -> Signal vs Noise\n"
            "- For EACH question, create a round with 5-7 cards.\n"
            "- Exactly 2-3 cards are signals, the rest are noise.\n\n"
            "Step 2 (core_law_challenge) -> Complete the Ladder\n"
            "- For EACH question, create a ladder round.\n"
            "- 2 fixed rungs, 3 correct pieces, 1-2 plausible wrong pieces.\n"
            "- The correct 3 must complete a cause -> effect chain.\n\n"
            "Step 3 (misconception_trigger) -> Fact or Friction swipe\n"
            "- Build a deck of 6-8 cards from the step's questions.\n"
            "- At least 3 facts and 3 frictions.\n"
            "- Claims must be short, concrete, and plausible.\n\n"
            "Step 4 (transfer_test) -> Case Strategy\n"
            "- For EACH question, create a case prompt and 4 strategies.\n"
            "- Exactly ONE strategy is best.\n\n"
            "STRICT RULES:\n"
            "- Keep the same reasoning intent.\n"
            "- Do NOT include hints like 'incorrect' or 'misconception'.\n"
            "- All options must be plausible, not silly.\n\n"
            f"INPUT:\n{json.dumps(steps_json, indent=2)}\n\n"
            "OUTPUT (JSON only):\n"
            "{\n"
            '  "ui_steps": [\n'
            "    {\n"
            '      "step_no": 1,\n'
            '      "ui_type": "signal_noise",\n'
            '      "game_title": "Signal vs Noise",\n'
            '      "rounds": [\n'
            "        {\n"
            '          "round_no": 1,\n'
            '          "question": "...",\n'
            '          "cards": [\n'
            '            {"text": "...", "is_signal": true, "rationale": "short reason"}\n'
            "          ]\n"
            "        }\n"
            "      ]\n"
            "    },\n"
            "    {\n"
            '      "step_no": 2,\n'
            '      "ui_type": "ladder",\n'
            '      "game_title": "Complete the Ladder",\n'
            '      "rounds": [\n'
            "        {\n"
            '          "round_no": 1,\n'
            '          "prompt": "...",\n'
            '          "fixed": ["...", "..."],\n'
            '          "slots": 3,\n'
            '          "pieces": [\n'
            '            {"id": "p1", "text": "..."},\n'
            '            {"id": "p2", "text": "..."}\n'
            "          ],\n"
            '          "answer": ["p1", "p2", "p3"]\n'
            "        }\n"
            "      ]\n"
            "    },\n"
            "    {\n"
            '      "step_no": 3,\n'
            '      "ui_type": "swipe",\n'
            '      "game_title": "Fact or Friction",\n'
            '      "cards": [\n'
            '        {"text": "...", "is_fact": true, "rationale": "short reason"}\n'
            "      ]\n"
            "    },\n"
            "    {\n"
            '      "step_no": 4,\n'
            '      "ui_type": "case_strategy",\n'
            '      "ui_questions": [\n'
            "        {\n"
            '          "prompt": "...",\n'
            '          "ui_type": "case_strategy",\n'
            '          "strategies": ["...", "...", "...", "..."],\n'
            '          "answer": "correct strategy text"\n'
            "        }\n"
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}\n"
        )

    def _format_ui_all(self, steps_json: Dict[str, Any], concept_id: str, force_refresh: bool) -> Dict[str, Any]:
        prompt = self._prompt_ui_all(steps_json)
        ui_llm = LLMHelper(model_name="llama-3.3-70b-versatile")
        raw = ui_llm.invoke_for_concept(
            concept_id=concept_id,
            namespace="ui_format_v2",
            prompt=prompt,
            force_refresh=force_refresh,
        )
        return self._extract_json_block(raw)

    def _format_ui_for_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        step_no = step.get("step_no")
        if step_no == 1:
            prompt = self._prompt_ui_activation(step)
        elif step_no == 2:
            prompt = self._prompt_ui_core(step)
        elif step_no == 3:
            prompt = self._prompt_ui_misconception(step)
        elif step_no == 4:
            prompt = self._prompt_ui_transfer(step)
        else:
            raise ValueError(f"Unsupported step_no: {step_no}")

        ui_llm = LLMHelper(model_name="llama-3.3-70b-versatile")
        raw = ui_llm.invoke_for_concept(
            concept_id=f"{step_no}",
            namespace="ui_format_v1",
            prompt=prompt,
            force_refresh=True,
        )
        return self._extract_json_block(raw)

    def build_game_loop(self, concept_id: str, force_refresh: bool = False) -> GameLoopPlan:
        concept_bundle = self.probe_planner.bundle(concept_id)

        # UI cache short-circuit
        if not force_refresh:
            cached = self.ui_cache.get(concept_id)
            if cached and "ui_steps" in cached and "steps" in cached:
                return GameLoopPlan(
                    concept_name=cached.get("concept_name", concept_bundle.get("concept_name", "")),
                    steps=cached.get("steps", []),
                    ui_steps=cached.get("ui_steps", []),
                )

        prompt_1 = self._prompt_questions_from_bundle(concept_bundle)
        raw_1 = self.llm_helper.invoke_for_concept(
            concept_id=concept_id,
            namespace="questions_v2",
            prompt=prompt_1,
            force_refresh=force_refresh,
        )
        steps_payload = self._extract_json_block(raw_1)

        if not isinstance(steps_payload, dict) or "steps" not in steps_payload:
            raise ValueError("Question output missing required 'steps' field.")

        base_steps = steps_payload.get("steps", [])
        ui_payload = self._format_ui_all(steps_payload, concept_id, force_refresh)
        if not isinstance(ui_payload, dict) or "ui_steps" not in ui_payload:
            raise ValueError("UI output missing required 'ui_steps' field.")
        ui_steps = ui_payload.get("ui_steps", [])

        output = GameLoopPlan(
            concept_name=steps_payload.get("concept_name", concept_bundle.get("concept_name", "")),
            steps=base_steps,
            ui_steps=ui_steps,
        )

        # Cache full output per concept_id
        self.ui_cache[concept_id] = {
            "concept_name": output["concept_name"],
            "steps": output["steps"],
            "ui_steps": output["ui_steps"],
            "cached_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._save_ui_cache()

        return output


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM game loop planner.")
    parser.add_argument("--concept-id", required=True, help="Concept id, e.g. c-43ab6fd0")
    parser.add_argument("--concept-map", default="o05_concept_map.json")
    parser.add_argument("--mental-models", default="o06_mental_models.json")
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass concept cache and re-query the LLM.",
    )
    args = parser.parse_args()

    planner = GameLoopPlanner(
        concept_map_path=args.concept_map,
        mental_models_path=args.mental_models,
    )
    output = planner.build_game_loop(args.concept_id, force_refresh=args.force_refresh)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
   main()



