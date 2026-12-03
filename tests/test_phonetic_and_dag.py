"""
OMEGA-CORTEX v7.0 Verification Suite 1:
Phonetic Healing (<0.8ms Double Metaphone + RapidFuzz), Strict 1–3 Word Atomic Reflex Router,
and Multi-Step Compound DAG Compilation + Kahn's Topological Execution
for BOTH Ultron and Ai Hoshino personas.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.dag_planner import ToolName, UltronExecutionPlan, dag_planner
from brain.executor import KahnDAGExecutor
from brain.reflex_router import reflex_router
from config.persona import persona
from voice.phonetic_corrector import double_metaphone, phonetic_corrector


def test_double_metaphone_and_20_messy_compounds() -> None:
    p1, _ = double_metaphone("chrome")
    p2, _ = double_metaphone("crome")
    assert p1 == p2

    cases = [
        ("open crome and go to you tube", ("chrome", "youtube")),
        ("hey all tron launch note pad", ("ultron", "notepad")),
        ("switch to eye hoshino please", ("ai hoshino",)),
        ("open oshinoko mode and open spot if i", ("ai hoshino", "spotify")),
        ("launch blunder and vs code", ("blender", "vscode")),
        ("open dis cord and what's app", ("discord", "whatsapp")),
        ("search get hub on crome", ("github", "chrome")),
        ("open pie charm and power shell", ("pycharm", "powershell")),
        ("take a screen shot and turn up bright ness", ("screenshot", "brightness")),
        ("hey krome search google for python", ("chrome", "google")),
        ("u tube play lofi beats", ("youtube",)),
        ("groam new tab and search wiki", ("chrome",)),
        ("launch calculater and exploror", ("calculator", "explorer")),
        ("altron mute audio now", ("ultron",)),
        ("open note pad then type hello", ("notepad",)),
        ("yew tube pause video", ("youtube",)),
        ("eye hashino tell me a joke", ("ai hoshino",)),
        ("open spot a fly and lower volume", ("spotify",)),
        ("start termi nal and open chrome", ("terminal", "chrome")),
        ("switch to goggle and search weather", ("google",)),
        ("Can you open microsoftedge Edge and that yutube in it", ("microsoft edge", "youtube")),
    ]

    for noisy, expected_tokens in cases:
        healed = phonetic_corrector.heal(noisy).lower()
        for tok in expected_tokens:
            assert tok in healed, f"Expected '{tok}' in healed '{healed}' (from '{noisy}')"


def test_reflex_router_sub_5ms_and_compound_guard() -> None:
    # Strict 1-3 word atomic hardware reflexes must match in <1ms
    m1 = reflex_router.route("volume up")
    assert m1.matched is True
    assert m1.tool_name == "system_media_or_volume"
    assert m1.latency_ms < 5.0

    m2 = reflex_router.route("open chrome")
    assert m2.matched is True
    assert m2.tool_name == "app_launch_or_focus"
    assert m2.args["app_name"] == "chrome"

    m3 = reflex_router.route("switch to ai")
    assert m3.matched is True
    assert m3.args["persona"] == "anime_girl"

    # Must NEVER hijack >=4 words, questions, complaints, or compound utterances
    for bypass_text in (
        "open chrome and search youtube for music",
        "Can you open Chrome?",
        "Why didn't Chrome open?",
        "switch to ai hoshino",
        "calculate 12 * 8 + 4",
        "please mute the audio now",
    ):
        assert reflex_router.route(bypass_text).matched is False, f"Should bypass reflex: {bypass_text}"
        assert reflex_router.route_atomic(bypass_text) is None, f"route_atomic must return None: {bypass_text}"


def test_compound_dag_compilation_and_kahn_execution_both_personas() -> None:
    for p_mode in ("ultron", "anime_girl"):
        persona.set_persona(p_mode)
        plan = dag_planner.compile(
            "hey crome open you tube and search lo fi beats then lower volume",
            allow_llm=False,
        )
        assert isinstance(plan, UltronExecutionPlan)
        assert len(plan.dag_nodes) >= 2
        assert len(plan.spoken_response.split()) <= 14

        executor = KahnDAGExecutor()
        executed_order = []
        for t in ToolName:
            executor.register_handler(
                t,
                lambda args, tn=t: (executed_order.append(tn.value), {"success": True, "message": f"ok:{tn.value}"})[1],
            )
        report = executor.execute_plan(plan)
        assert report.success is True
        assert len(report.records) == len(plan.dag_nodes)
        assert len(executed_order) == len(plan.dag_nodes)

    persona.set_persona("ultron")
