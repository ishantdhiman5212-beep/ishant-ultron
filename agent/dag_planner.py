"""
Project Ultron v4.0 - Hierarchical DAG Task Planner
Decomposes complex multi-app directives into verifiable Directed Acyclic Graph (DAG) nodes
mapped to the optimal execution modality (Win32 Fast-Path, Browser CDP, Dynamic Skill Forge, or SoM GUI).
"""

import re
import logging
from typing import List, Dict, Any, Optional

from agent.schemas import DAGPlan, DAGNode, ExecutionModality, NodeStatus, AgentStepPlan, ActionType
from core.episodic_memory import episodic_memory

logger = logging.getLogger("Ultron.DAGPlanner")


class DAGPlanner:
    """Decomposes user directives into discrete, verifiable modality-specific DAG nodes."""

    def __init__(self) -> None:
        pass

    _NON_APP_PHRASES = (
        "in general", "in fact", "in case", "in my", "in the ", "in this ",
        "in your", "in an ", "in a ", "in our", "in one ", "in two ", "in order",
        "in mind", "in love", "in advance", "use a ", "use the ", "use of ",
        "use cases", "use to ", "use your ", "use this ", "use that ",
    )

    _SCREEN_VISION_PATTERNS = (
        "on my screen", "on the screen", "look at my screen", "look at the screen",
        "see my screen", "see what is on my screen", "read my screen", "read the screen",
        "analyze my screen", "inspect my screen", "what's on my screen", "what is on my screen",
        "what am i looking at", "explain this error", "what is this error", "fix this error on screen",
    )

    _LAPTOP_ACTION_TERMS = (
        # Autonomous Blender 3D Engine & Physical Control
        "in blender", "use blender", "open blender", "launch blender",
        "make 3d model", "create 3d model", "make a 3d model", "create a 3d model",
        "3d model from image", "model from image", "generate 3d", "image to 3d",
        "edit 3d model", "refine 3d", "refine the model", "refine model", "refine the 3d",
        "look more real", "make it look real", "sculpt in blender", "sculpt ",
        "subdivide in blender", "subdivide", "subdivision", "shade smooth",
        "extrude in blender", "bevel in blender", "bevel ", "orbit view",
        "wireframe", "export 3d model",
        # Autonomous Physical Mouse & Cursor Control
        "click on", "click the", "click ", "double click", "right click",
        "move mouse", "move cursor", "scroll down", "scroll up", "drag mouse",
        # Universal App Launching, Switching & Closing
        "open ", "launch ", "start ", "run ", "switch to ", "focus ",
        # Window & Process Control
        "close window", "close active", "close app", "close this", "close notepad",
        "close chrome", "close edge", "close blender", "close spotify", "close discord",
        "minimize window", "minimize active", "minimize this", "minimize all", "show desktop",
        "maximize window", "maximize active", "maximize this",
        "snap window", "snap left", "snap right", "switch window", "switch app",
        "what window", "active window", "focused window",
        # Typing & Keyboard
        "type ", "write ",
        "press enter", "press escape", "press esc", "press tab", "press space", "press backspace", "press delete",
        "save file", "save this", "save work", "save it", "save", "ctrl+s", "ctrl s",
        "select all", "ctrl+a", "ctrl a",
        "copy that", "copy this", "copy selection", "ctrl+c", "ctrl c",
        "paste that", "paste this", "paste clipboard", "ctrl+v", "ctrl v",
        "undo that", "undo this", "undo last", "ctrl+z", "ctrl z",
        "new tab", "close tab",
        # Clipboard Intelligence
        "clipboard", "read clipboard", "summarize clipboard", "rewrite clipboard",
        # System, Brightness & Hardware Telemetry Controls
        "volume up", "increase volume", "turn up volume", "louder",
        "volume down", "decrease volume", "turn down volume", "lower volume",
        "mute", "unmute",
        "brightness", "screen brighter", "screen dimmer",
        "pc health", "system health", "hardware health", "ram usage", "memory usage", "top memory",
        "purge cache", "optimize memory", "optimize ram", "clean cache",
        "play pause", "pause music", "play music", "next track", "next song", "previous track",
        "lock laptop", "lock workstation", "lock screen",
        "screenshot", "take a screenshot", "capture screen",
        "battery", "power status", "ip address", "network status", "wifi status",
        "what time", "current time", "what is the date", "today's date",
        # Desktop Filesystem & Search
        "create folder", "create a folder", "make folder",
        "create file", "create a file", "make file",
        "list files", "show desktop files",
        "open desktop", "open downloads", "open documents", "open folder",
    )

    _PURE_QA_PREFIXES = (
        "what is ", "what are ", "who is ", "who was ", "why is ", "why are ", "why do ",
        "when was ", "when did ", "where is ", "how does ", "how do ", "how can ",
        "explain ", "tell me about ", "tell me ", "describe ", "can you explain ", "calculate "
    )

    @classmethod
    def is_screen_vision_query(cls, goal: str) -> bool:
        """True when Ishu asks Ultron/Ai to look at, read, or explain what is currently on screen."""
        g = goal.strip().lower()
        if any(k in g for k in ("click ", "double click", "right click", "scroll ", "drag ")):
            return False
        return any(pat in g for pat in cls._SCREEN_VISION_PATTERNS)

    @classmethod
    def _is_universal_in_app(cls, goal_lower: str) -> bool:
        """Detects natural 'In <App> <action>' or 'Use <App> to <action>' phrasing for any app."""
        if any(goal_lower.startswith(na) for na in cls._NON_APP_PHRASES):
            return False
        if re.match(r"^(?:in|use)\s+[a-z0-9._+-]{2,24}(?:\s|,|$)", goal_lower):
            # Guard English questions starting with "In 2025..." or "Use..." conversational questions
            if re.match(r"^(?:in\s+\d{4}|use\s+(?:a|the|my|this|that)\b)", goal_lower):
                return False
            return True
        if any(f" in {app}" in goal_lower for app in (
            "notepad", "blender", "chrome", "edge", "vscode", "vs code", "word", "excel", "spotify", "discord", "terminal"
        )):
            return True
        return False

    @classmethod
    def is_conversational_intent(cls, goal: str) -> bool:
        """Canonical single source of truth determining if a directive should go straight to conversational voice QA."""
        g = goal.strip().lower()
        if not g:
            return True
        if cls.is_screen_vision_query(g):
            return False
        if cls._is_universal_in_app(g):
            return False
        question_starters = cls._PURE_QA_PREFIXES + (
            "can you explain", "could you explain", "do you know", "do you think",
            "should i ", "would you ", "is it ", "are there ", "how would ", "why would ", "tell me why",
            "why didn't ", "why didnt ", "why won't ", "why wont ", "why isn't ", "why isnt ",
        )
        if re.search(
            r"\b(?:not\s+able\s+to|unable\s+to|cannot|can'?t|not\s+opening|isn'?t\s+opening|didn'?t\s+open|won'?t\s+open|failed\s+to\s+open)\b",
            g,
        ):
            return True
        # Questions starting with Why/How/What/When/Where/Who are conversational Q&A even if they mention "open" or "chrome"
        if re.match(r"^(?:why|how|who|when|where)\b", g):
            return True
        action_override = (
            "open ", "launch ", "type ", "screenshot", "volume", "brightness", "battery",
            "clipboard", "ip address", "network", "what time", "current time", "date", "window", "switch to ", "blender", "3d ", "health"
        )
        if (g.startswith(question_starters) or g.endswith("?")) and not any(k in g for k in action_override):
            return True
        if any(term in g for term in cls._LAPTOP_ACTION_TERMS):
            return False
        if re.search(
            r"\b(?:create|make|build|generate|design|model|sculpt|craft|render|spawn)\b[\w\s,'-]{0,60}?(?:\b3d(?:\s+(?:model|asset|mesh|object|scene))?\b|\b(?:in|with|using|inside)\s+blender\b)",
            g,
            re.IGNORECASE,
        ):
            return False
        if any(term in g for term in ("batch rename", "convert csv", "parse json", "extract zip", "compress folder", "batch ", "convert ", "merge ", "extract ", "plot ")):
            return False
        if any(term in g for term in ("navigate to ", "go to https://", "go to http://", "browse to ", "open url ", "search for ", "google ", "youtube ", "wikipedia")):
            return False
        if any(kw in g for kw in ("click on", "click the", "double click", "right click", "on the screen", "press button", "check box", "checkbox", "scroll down", "scroll up", "drag ")):
            return False
        return True

    @staticmethod
    def _split_compound_directive(goal: str) -> List[str]:
        """
        Recursively decomposes multi-action compound directives (2, 3, or N sequential actions)
        such as 'open notepad and type hello then save it' while leaving single conversational clauses whole.
        """
        g = goal.strip()
        if not g:
            return [g]

        # Split sequentially on strong compound connectors across arbitrary step counts
        seq_pattern = re.compile(r"\s*(?:;\s+|\band\s+then\s+|,\s*then\s+|\bthen\s+)\s*", re.IGNORECASE)
        chunks = [c.strip() for c in seq_pattern.split(g) if c and c.strip()]

        action_starters = (
            "type ", "write ", "press ", "save", "select all", "copy", "paste", "undo",
            "close ", "open ", "launch ", "start ", "search ", "take a screenshot",
            "screenshot", "create ", "make ", "lock ", "mute ", "volume ", "brightness",
            "switch to ", "focus ", "read clipboard", "summarize clipboard", "refine ", "export "
        )
        final_steps: List[str] = []
        for chunk in chunks:
            c_low = chunk.lower()
            if " and " in c_low:
                parts = chunk.split(" and ", 1)
                p1, p2 = parts[0].strip(), parts[1].strip()
                if p1 and p2 and p2.lower().startswith(action_starters):
                    final_steps.append(p1)
                    final_steps.append(p2)
                    continue
            final_steps.append(chunk)

        return final_steps or [g]

    def _create_single_node(self, goal: str, node_id: str = "node_1") -> DAGNode:
        """Decomposes a single sub-action goal into a concrete DAGNode."""
        goal_lower = goal.lower()
        is_3d_intent = bool(
            re.search(
                r"\b(?:create|make|build|generate|design|model|sculpt|craft|render|spawn)\b[\w\s,'-]{0,60}?(?:\b3d(?:\s+(?:model|asset|mesh|object|scene))?\b|\b(?:in|with|using|inside)\s+blender\b)"
                r"|\b(?:in|with|using|inside)\s+blender\b[\w\s,'-]{0,40}?\b(?:create|make|build|generate|design|model|sculpt|craft|render|spawn)\b",
                goal_lower,
                re.IGNORECASE,
            )
        )

        # 1. Check Episodic Memory for Learned Skills (skip Blender/3D & require real token similarity >= 0.78)
        if not is_3d_intent and "blender" not in goal_lower:
            learned_skills = episodic_memory.search_skills(goal, limit=1)
            if learned_skills:
                skill = learned_skills[0]
                sim = skill.get("similarity")
                if sim is None:
                    g_toks = set(re.findall(r"[a-z0-9]+", goal_lower))
                    s_toks = set(re.findall(r"[a-z0-9]+", str(skill.get("intent_description", "")).lower()))
                    sim = (len(g_toks & s_toks) / max(1, len(g_toks | s_toks))) if (g_toks and s_toks) else 0.0
                if float(sim) > 0.78:
                    logger.info("Recalled pre-mastered skill from episodic memory: '%s'", skill["skill_name"])
                    return DAGNode(
                        node_id=node_id,
                        title=f"Execute Mastered Skill: {skill['skill_name']}",
                        modality=ExecutionModality.DYNAMIC_SKILL,
                        status=NodeStatus.PENDING,
                        action_plan=AgentStepPlan(
                            thought=f"Executing recalled skill: {skill['intent_description']}",
                            action_type=ActionType.DYNAMIC_PYTHON,
                            script_code=skill["python_code"],
                            target_name=skill["skill_name"]
                        )
                    )

        # 2. Native Ultron UI Fast-Path
        if any(term in goal_lower for term in [
            "open ultron", "wake up ultron", "show ultron", "sleep ultron",
            "maximize ultron", "restore ultron", "minimize ultron", "unhide ultron",
            "return ultron", "return ai", "maximize ui", "restore ui", "open ui", "minimize ui"
        ]):
            return DAGNode(
                node_id=node_id,
                title=f"Internal System Command: {goal}",
                modality=ExecutionModality.WIN32_FAST_PATH,
                status=NodeStatus.COMPLETED,
                action_plan=AgentStepPlan(
                    thought="Ultron internal UI command handled by supervisor fast-path.",
                    action_type=ActionType.UIA_INVOKE,
                    target_name="UltronSupervisor"
                )
            )

        # 3. Win32 & Sovereign Laptop Control Fast-Path (or Universal In-App / 3D command)
        if is_3d_intent or any(term in goal_lower for term in self._LAPTOP_ACTION_TERMS) or self._is_universal_in_app(goal_lower):
            action_type = ActionType.LAUNCH_APP
            if any(k in goal_lower for k in ["click", "mouse", "scroll", "drag"]):
                action_type = ActionType.CLICK
            elif any(k in goal_lower for k in ["type ", "write "]):
                action_type = ActionType.TYPE_TEXT
            elif self._is_universal_in_app(goal_lower):
                action_type = ActionType.LAUNCH_APP
            elif any(k in goal_lower for k in ["press ", "ctrl+", "ctrl ", "save", "select all", "copy", "paste", "undo"]):
                action_type = ActionType.HOTKEY
            elif any(k in goal_lower for k in [
                "volume", "mute", "unmute", "brightness", "health", "ram usage", "memory",
                "play", "pause", "screenshot", "lock", "battery", "ip address", "time", "date", "clipboard"
            ]):
                action_type = ActionType.SYSTEM_CONTROL

            return DAGNode(
                node_id=node_id,
                title=f"Execute Laptop Control: {goal}",
                modality=ExecutionModality.WIN32_FAST_PATH,
                status=NodeStatus.PENDING,
                action_plan=AgentStepPlan(
                    thought="Executing directly via sovereign LaptopController with sub-50ms latency.",
                    action_type=action_type,
                    target_name=goal
                )
            )

        # 4. Dynamic Skill Forge
        if any(term in goal_lower for term in ["batch", "convert", "merge", "extract", "download", "calculate", "plot", "analyze", "csv", "json", "pdf"]):
            return DAGNode(
                node_id=node_id,
                title=f"Synthesize Dynamic Skill: {goal}",
                modality=ExecutionModality.DYNAMIC_SKILL,
                status=NodeStatus.PENDING,
                action_plan=AgentStepPlan(
                    thought="Directing instruction to Dynamic Skill Forge for live code synthesis.",
                    action_type=ActionType.DYNAMIC_PYTHON,
                    target_name="dynamic_synthesized_task"
                )
            )

        # 5. Browser CDP DOM Bridge
        if any(term in goal_lower for term in ["browse", "google", "search for", "navigate to", "open url", "youtube", "wikipedia"]):
            return DAGNode(
                node_id=node_id,
                title=f"Browser CDP Navigation: {goal}",
                modality=ExecutionModality.BROWSER_CDP,
                status=NodeStatus.PENDING,
                action_plan=AgentStepPlan(
                    thought="Directing web task to Chrome/Edge DevTools Protocol.",
                    action_type=ActionType.CDP_NAVIGATE,
                    text_input=goal
                )
            )

        # 6. Conversational AI Assistant
        explicit_gui_keywords = ["click on", "click the", "double click", "right click", "on the screen", "tap", "press button", "checkbox", "scroll down", "scroll up"]
        if not any(kw in goal_lower for kw in explicit_gui_keywords):
            return DAGNode(
                node_id=node_id,
                title=f"Conversational Synthesis: {goal}",
                modality=ExecutionModality.CONVERSATIONAL,
                status=NodeStatus.PENDING,
                action_plan=AgentStepPlan(
                    thought="Directing query to Omni-Brain for direct verbal and textual response.",
                    action_type=ActionType.SPEAK_REPLY,
                    target_name=goal
                )
            )

        # 7. Explicit Set-of-Mark (SoM) Visual GUI Agent
        return DAGNode(
            node_id=node_id,
            title=f"Visual GUI Interaction: {goal}",
            modality=ExecutionModality.SOM_GUI,
            status=NodeStatus.PENDING,
            action_plan=AgentStepPlan(
                thought="Grounding action using Set-of-Mark visual bounding boxes.",
                action_type=ActionType.CLICK,
                target_name=goal
            )
        )

    def plan_task(self, goal: str) -> DAGPlan:
        """
        Decomposes high-level goal into structured DAG nodes.
        Supports multi-action compound directives via sequential dependency chaining.
        """
        logger.info("Decomposing directive into DAG nodes: '%s'", goal)
        sub_goals = self._split_compound_directive(goal)

        nodes: List[DAGNode] = []
        for idx, sub_g in enumerate(sub_goals, 1):
            n_id = f"node_{idx}"
            node = self._create_single_node(sub_g, node_id=n_id)
            if idx > 1:
                node.dependencies.append(f"node_{idx-1}")
            nodes.append(node)

        return DAGPlan(goal=goal, nodes=nodes)


dag_planner = DAGPlanner()
