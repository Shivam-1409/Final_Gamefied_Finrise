from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Allow running from repo root or Game_Planner folder
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from game_loop_planner import GameLoopPlanner


def _render_signal_noise(step_no: int, round_idx: int, rnd: dict, correct: bool | None) -> None:
    _render_q_header(round_idx, rnd.get("question", ""), correct)
    cards = rnd.get("cards") or []
    if not cards:
        st.info("Signal vs Noise data missing.")
        return
    options = [c.get("text", "") for c in cards if c.get("text")]
    st.multiselect(
        "Pick the signals",
        options,
        key=f"sn_{step_no}_{round_idx}",
    )


def _render_ladder(step_no: int, round_idx: int, rnd: dict, correct: bool | None) -> None:
    _render_q_header(round_idx, rnd.get("prompt", ""), correct)
    fixed = rnd.get("fixed") or []
    pieces = rnd.get("pieces") or []
    slots = int(rnd.get("slots") or 0)
    if not fixed or not pieces or slots <= 0:
        st.info("Ladder data missing.")
        return
    st.markdown("Fixed rungs")
    st.markdown("\n".join([f"- {item}" for item in fixed]))
    piece_ids = [p.get("id", "") for p in pieces if p.get("id")]
    piece_map = {p.get("id"): p.get("text") for p in pieces}
    for i in range(slots):
        st.selectbox(
            f"Slot {i+1}",
            piece_ids,
            key=f"lad_{step_no}_{round_idx}_{i}",
            format_func=lambda pid, pm=piece_map: pm.get(pid, pid),
        )


def _render_swipe(step_no: int, card_idx: int, card: dict, correct: bool | None) -> None:
    _render_q_header(card_idx, card.get("text", ""), correct)
    st.radio(
        "Swipe decision",
        ["Fact", "Friction"],
        key=f"sw_{step_no}_{card_idx}",
        label_visibility="collapsed",
    )


def _render_case_strategy(step_no: int, q_index: int, q: dict, correct: bool | None) -> None:
    _render_q_header(q_index, q.get("prompt", ""), correct)
    options = q.get("strategies") or []
    if not options:
        st.info("Case strategy options missing.")
        return
    st.radio(
        "Pick one strategy",
        options,
        key=f"cs_{step_no}_{q_index}",
        label_visibility="collapsed",
    )


def _render_ui_block(step_no: int, ui_type: str, ui_payload: dict, results: dict) -> None:
    if ui_type == "signal_noise":
        for idx, rnd in enumerate(ui_payload.get("rounds", []), start=1):
            correct = results.get((step_no, idx))
            _render_signal_noise(step_no, idx, rnd, correct)
    elif ui_type == "ladder":
        for idx, rnd in enumerate(ui_payload.get("rounds", []), start=1):
            correct = results.get((step_no, idx))
            _render_ladder(step_no, idx, rnd, correct)
    elif ui_type == "swipe":
        for idx, card in enumerate(ui_payload.get("cards", []), start=1):
            correct = results.get((step_no, idx))
            _render_swipe(step_no, idx, card, correct)
    elif ui_type == "case_strategy":
        for idx, q in enumerate(ui_payload.get("ui_questions", []), start=1):
            correct = results.get((step_no, idx))
            _render_case_strategy(step_no, idx, q, correct)
    else:
        st.info(f"Unknown ui_type: {ui_type}")


def _render_q_header(q_index: int, prompt: str, correct: bool | None) -> None:
    if correct is True:
        st.markdown(f"<span style='color:#2ecc71'><b>Q{q_index}. {prompt}</b></span>", unsafe_allow_html=True)
    elif correct is False:
        st.markdown(f"<span style='color:#ff6b6b'><b>Q{q_index}. {prompt}</b></span>", unsafe_allow_html=True)
    else:
        st.markdown(f"**Q{q_index}.** {prompt}")


def _normalize(val: str) -> str:
    return str(val).strip().lower()


def _evaluate_answers(ui_steps: list) -> tuple[dict, int, int]:
    results: dict = {}
    correct_count = 0
    total_count = 0

    for ui in ui_steps:
        step_no = ui.get("step_no")
        ui_type = ui.get("ui_type")

        if ui_type == "signal_noise":
            for idx, rnd in enumerate(ui.get("rounds", []), start=1):
                cards = rnd.get("cards") or []
                signals = [c.get("text") for c in cards if c.get("is_signal")]
                if signals:
                    total_count += 1
                    chosen = st.session_state.get(f"sn_{step_no}_{idx}", [])
                    is_correct = set(_map_norm(chosen)) == set(_map_norm(signals))
                    results[(step_no, idx)] = is_correct
                    if is_correct:
                        correct_count += 1

        elif ui_type == "ladder":
            for idx, rnd in enumerate(ui.get("rounds", []), start=1):
                answer = rnd.get("answer") or []
                slots = int(rnd.get("slots") or 0)
                if answer and slots > 0:
                    total_count += 1
                    chosen = []
                    for i in range(slots):
                        chosen.append(st.session_state.get(f"lad_{step_no}_{idx}_{i}", ""))
                    is_correct = [*_map_norm(chosen)] == [*_map_norm(answer)]
                    results[(step_no, idx)] = is_correct
                    if is_correct:
                        correct_count += 1

        elif ui_type == "swipe":
            for idx, card in enumerate(ui.get("cards", []), start=1):
                total_count += 1
                user = st.session_state.get(f"sw_{step_no}_{idx}", "")
                expected = "Fact" if card.get("is_fact") else "Friction"
                is_correct = _normalize(user) == _normalize(expected)
                results[(step_no, idx)] = is_correct
                if is_correct:
                    correct_count += 1

        elif ui_type == "case_strategy":
            for idx, q in enumerate(ui.get("ui_questions", []), start=1):
                answer = q.get("answer")
                if answer is not None:
                    total_count += 1
                    user = st.session_state.get(f"cs_{step_no}_{idx}", "")
                    is_correct = _normalize(user) == _normalize(answer)
                    results[(step_no, idx)] = is_correct
                    if is_correct:
                        correct_count += 1

    return results, correct_count, total_count


def _map_norm(items: list) -> list:
    return [_normalize(x) for x in items]


def main() -> None:
    st.set_page_config(page_title="Model Comparison", layout="wide")
    st.title("Reasoning-Test (qwen/qwen3-32b+llama-3.3-70b-versatile)")

    with st.sidebar:
        st.markdown("### Input")
        concept_id = st.text_input("Concept ID", value="c-43ab6fd0")
        force_refresh = st.checkbox("Force refresh (bypass cache)", value=False)
        run_btn = st.button("Run Prompts")
        show_json = st.checkbox("Show JSON", value=False)

    if "ui_output" not in st.session_state:
        st.session_state["ui_output"] = None
        st.session_state["concept_name"] = ""
        st.session_state["check_results"] = {}
        st.session_state["score"] = None

    if run_btn:
        glp = GameLoopPlanner()
        try:
            output = glp.build_game_loop(concept_id, force_refresh=force_refresh)
            st.session_state["ui_output"] = output
            st.session_state["concept_name"] = output.get("concept_name", "")
        except Exception as e:
            st.error(f"Failed to build output: {e}")
            return

    output = st.session_state.get("ui_output")
    if not output:
        st.info("Click 'Run Prompts' to generate the final gamified output.")
        return

    concept_name = st.session_state.get("concept_name", "")
    ui_steps = output.get("ui_steps", [])

    if st.button("Check Answers"):
        results, correct_count, total_count = _evaluate_answers(ui_steps)
        st.session_state["check_results"] = results
        st.session_state["score"] = (correct_count, total_count)

    score = st.session_state.get("score")
    if score and score[1] > 0:
        st.success(f"Correct: {score[0]} / {score[1]}")

    st.subheader(f"Final Gamified Output ({concept_name})")
    if isinstance(ui_steps, list):
        for ui in ui_steps:
            step_no = ui.get("step_no", "")
            ui_type = ui.get("ui_type", "")
            st.markdown(f"**Type {step_no} - {ui_type}**")
            _render_ui_block(step_no, ui_type, ui, st.session_state.get("check_results", {}))

    if show_json:
        st.markdown("### UI Output JSON")
        st.code(json.dumps(ui_steps, indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()

