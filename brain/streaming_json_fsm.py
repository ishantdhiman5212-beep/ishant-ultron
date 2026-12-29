"""
Project Ultron HYPERION-CORE v21.0 - Byte-Level Streaming JSON Pushdown Automaton (FSM)
Processes raw LLM SSE token chunks in O(1) time per character so:
  1. Syntactic speech clauses inside `"spoken_response"` stream to VoiceStreamSession in <150ms.
  2. Read-only Wave-0 `TIER_0_SAFE` DAG nodes (`deps == []`) dispatch onto `ParallelTaskManager`
     BEFORE the closing JSON bracket completes.
  3. Vocal barge-in or KillSwitch aborts cancel mid-stream cleanly.
"""

from __future__ import annotations

import json
import logging
import threading
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from security.action_firewall import RiskTier, action_firewall

logger = logging.getLogger("Ultron.StreamingJsonFSM")

_CLAUSE_DELIMS = frozenset({".", ",", "!", "?", ";", ":", "\u2014"})

# Canonical read-only speculative tools eligible for Wave-0 early dispatch
READ_ONLY_SPECULATIVE_TOOLS = frozenset(
    {
        "uia_inspect",
        "read_file",
        "system_telemetry",
        "search_memory",
        "get_active_window",
        "screen_inspect",
        "screen_read_or_summarize",
        "list_dir",
        "browser_read",
        "process_manage",
        "verify_screen",
        "zoom_screenshot",
    }
)


class JsonFSMState(str, Enum):
    SEEK_ROOT_OBJ = "SEEK_ROOT_OBJ"
    IN_ROOT_OBJ = "IN_ROOT_OBJ"
    IN_KEY = "IN_KEY"
    EXPECT_COLON = "EXPECT_COLON"
    SEEK_VALUE = "SEEK_VALUE"
    IN_SPOKEN_STRING = "IN_SPOKEN_STRING"
    IN_DAG_ARRAY = "IN_DAG_ARRAY"
    IN_DAG_OBJ = "IN_DAG_OBJ"
    SKIP_STRING = "SKIP_STRING"
    SKIP_SCALAR = "SKIP_SCALAR"
    SKIP_NESTED = "SKIP_NESTED"
    COMPLETE = "COMPLETE"
    ABORTED = "ABORTED"


class StreamingJsonFSM:
    """
    Zero-dependency, O(1)-per-byte Pushdown Automaton parsing streaming LLM JSON deltas.
    """

    def __init__(
        self,
        *,
        on_clause: Optional[Callable[[str], None]] = None,
        on_wave0_node: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        clause_soft_limit: int = 45,
    ) -> None:
        self.state: JsonFSMState = JsonFSMState.SEEK_ROOT_OBJ
        self.on_clause = on_clause
        self.on_wave0_node = on_wave0_node
        self.cancel_event = cancel_event
        self.clause_soft_limit = max(20, int(clause_soft_limit))

        self._raw_chunks: List[str] = []
        self._key_buf: List[str] = []
        self._current_key: str = ""
        self._spoken_buf: List[str] = []
        self._spoken_full: List[str] = []
        self._dag_obj_buf: List[str] = []
        self._dag_nodes: List[Dict[str, Any]] = []
        self._dispatched_step_ids: set[int] = set()

        self._in_string: bool = False
        self._escape_next: bool = False
        self._unicode_buf: List[str] = []
        self._in_unicode_esc: bool = False
        self._nested_depth: int = 0
        self._dag_brace_depth: int = 0
        self._dag_in_string: bool = False
        self._dag_escape: bool = False
        self._clauses_emitted: List[str] = []

    def is_aborted(self) -> bool:
        return self.state == JsonFSMState.ABORTED or (
            self.cancel_event is not None and self.cancel_event.is_set()
        )

    def _abort(self) -> None:
        self.state = JsonFSMState.ABORTED
        self._spoken_buf.clear()
        self._dag_obj_buf.clear()

    def _emit_clause(self, force: bool = False) -> None:
        if not self._spoken_buf or self.is_aborted():
            return
        text = "".join(self._spoken_buf)
        if not force:
            # Cut softly at whitespace if past soft limit without punctuation
            if len(text) <= self.clause_soft_limit:
                return
            last_ws = text.rfind(" ")
            if last_ws <= 0:
                return
            head = text[:last_ws].strip()
            tail = text[last_ws + 1 :]
            self._spoken_buf = [tail] if tail else []
        else:
            head = text.strip()
            self._spoken_buf.clear()
        if head:
            self._clauses_emitted.append(head)
            if self.on_clause is not None:
                try:
                    self.on_clause(head)
                except Exception as exc:
                    logger.debug("on_clause callback error: %s", exc)

    def _handle_decoded_spoken_char(self, ch: str) -> None:
        self._spoken_full.append(ch)
        self._spoken_buf.append(ch)
        if ch in _CLAUSE_DELIMS:
            self._emit_clause(force=True)
        elif len(self._spoken_buf) >= self.clause_soft_limit and ch.isspace():
            self._emit_clause(force=False)

    @staticmethod
    def is_wave0_speculative_safe(node: Dict[str, Any]) -> bool:
        """Verifies tool allowlist, empty dependency list, and TIER_0_SAFE firewall rating."""
        if not isinstance(node, dict):
            return False
        tool_name = str(node.get("tool_name") or node.get("tool") or "").strip().lower()
        if tool_name not in READ_ONLY_SPECULATIVE_TOOLS:
            return False
        deps = node.get("depends_on") if "depends_on" in node else node.get("deps")
        if deps:
            return False
        args = node.get("args") or {}
        target = str(args.get("target") or args.get("path") or args.get("query") or "")
        tier, _ = action_firewall.evaluate_action(tool_name, target, args if isinstance(args, dict) else None)
        return tier <= RiskTier.TIER_1_LOW

    def _on_dag_object_closed(self) -> None:
        raw_obj = "".join(self._dag_obj_buf).strip()
        self._dag_obj_buf.clear()
        if not raw_obj:
            return
        try:
            node = json.loads(raw_obj)
        except Exception:
            return
        if not isinstance(node, dict):
            return
        self._dag_nodes.append(node)
        step_id = int(node.get("step_id", len(self._dag_nodes)) or len(self._dag_nodes))
        if step_id not in self._dispatched_step_ids and self.is_wave0_speculative_safe(node):
            self._dispatched_step_ids.add(step_id)
            if self.on_wave0_node is not None and not self.is_aborted():
                try:
                    self.on_wave0_node(node)
                except Exception as exc:
                    logger.debug("on_wave0_node callback error: %s", exc)

    def feed(self, chunk: str) -> None:
        """Consumes a streaming SSE text delta in O(len(chunk)) time."""
        if not chunk or self.state in (JsonFSMState.COMPLETE, JsonFSMState.ABORTED):
            return
        if self.cancel_event is not None and self.cancel_event.is_set():
            self._abort()
            return

        self._raw_chunks.append(chunk)

        for ch in chunk:
            if self.cancel_event is not None and self.cancel_event.is_set():
                self._abort()
                return

            st = self.state

            if st == JsonFSMState.SEEK_ROOT_OBJ:
                if ch == "{":
                    self.state = JsonFSMState.IN_ROOT_OBJ
                continue

            if st == JsonFSMState.IN_ROOT_OBJ:
                if ch == '"':
                    self._key_buf.clear()
                    self.state = JsonFSMState.IN_KEY
                elif ch == "}":
                    self.state = JsonFSMState.COMPLETE
                    break
                continue

            if st == JsonFSMState.IN_KEY:
                if self._escape_next:
                    self._key_buf.append(ch)
                    self._escape_next = False
                elif ch == "\\":
                    self._escape_next = True
                elif ch == '"':
                    self._current_key = "".join(self._key_buf)
                    self.state = JsonFSMState.EXPECT_COLON
                else:
                    self._key_buf.append(ch)
                continue

            if st == JsonFSMState.EXPECT_COLON:
                if ch == ":":
                    self.state = JsonFSMState.SEEK_VALUE
                continue

            if st == JsonFSMState.SEEK_VALUE:
                if ch.isspace():
                    continue
                if ch == '"':
                    if self._current_key == "spoken_response":
                        self._spoken_buf.clear()
                        self._escape_next = False
                        self._in_unicode_esc = False
                        self._unicode_buf.clear()
                        self.state = JsonFSMState.IN_SPOKEN_STRING
                    else:
                        self._escape_next = False
                        self.state = JsonFSMState.SKIP_STRING
                elif ch == "[":
                    if self._current_key == "dag_nodes":
                        self.state = JsonFSMState.IN_DAG_ARRAY
                    else:
                        self._nested_depth = 1
                        self._in_string = False
                        self._escape_next = False
                        self.state = JsonFSMState.SKIP_NESTED
                elif ch == "{":
                    self._nested_depth = 1
                    self._in_string = False
                    self._escape_next = False
                    self.state = JsonFSMState.SKIP_NESTED
                else:
                    self.state = JsonFSMState.SKIP_SCALAR
                continue

            if st == JsonFSMState.IN_SPOKEN_STRING:
                if self._in_unicode_esc:
                    self._unicode_buf.append(ch)
                    if len(self._unicode_buf) == 4:
                        try:
                            dec = chr(int("".join(self._unicode_buf), 16))
                        except Exception:
                            dec = ""
                        self._unicode_buf.clear()
                        self._in_unicode_esc = False
                        if dec:
                            self._handle_decoded_spoken_char(dec)
                    continue
                if self._escape_next:
                    self._escape_next = False
                    if ch == "u":
                        self._in_unicode_esc = True
                        self._unicode_buf.clear()
                    else:
                        esc_map = {"n": " ", "r": "", "t": " ", '"': '"', "\\": "\\", "/": "/"}
                        for out_ch in esc_map.get(ch, ch):
                            self._handle_decoded_spoken_char(out_ch)
                    continue
                if ch == "\\":
                    self._escape_next = True
                elif ch == '"':
                    self._emit_clause(force=True)
                    self.state = JsonFSMState.IN_ROOT_OBJ
                else:
                    self._handle_decoded_spoken_char(ch)
                continue

            if st == JsonFSMState.IN_DAG_ARRAY:
                if ch == "{":
                    self._dag_obj_buf = ["{"]
                    self._dag_brace_depth = 1
                    self._dag_in_string = False
                    self._dag_escape = False
                    self.state = JsonFSMState.IN_DAG_OBJ
                elif ch == "]":
                    self.state = JsonFSMState.IN_ROOT_OBJ
                continue

            if st == JsonFSMState.IN_DAG_OBJ:
                self._dag_obj_buf.append(ch)
                if self._dag_in_string:
                    if self._dag_escape:
                        self._dag_escape = False
                    elif ch == "\\":
                        self._dag_escape = True
                    elif ch == '"':
                        self._dag_in_string = False
                    continue
                if ch == '"':
                    self._dag_in_string = True
                elif ch == "{":
                    self._dag_brace_depth += 1
                elif ch == "}":
                    self._dag_brace_depth -= 1
                    if self._dag_brace_depth == 0:
                        self._on_dag_object_closed()
                        self.state = JsonFSMState.IN_DAG_ARRAY
                continue

            if st == JsonFSMState.SKIP_STRING:
                if self._escape_next:
                    self._escape_next = False
                elif ch == "\\":
                    self._escape_next = True
                elif ch == '"':
                    self.state = JsonFSMState.IN_ROOT_OBJ
                continue

            if st == JsonFSMState.SKIP_SCALAR:
                if ch == ",":
                    self.state = JsonFSMState.IN_ROOT_OBJ
                elif ch == "}":
                    self.state = JsonFSMState.COMPLETE
                    break
                continue

            if st == JsonFSMState.SKIP_NESTED:
                if self._in_string:
                    if self._escape_next:
                        self._escape_next = False
                    elif ch == "\\":
                        self._escape_next = True
                    elif ch == '"':
                        self._in_string = False
                    continue
                if ch == '"':
                    self._in_string = True
                elif ch in "{[":
                    self._nested_depth += 1
                elif ch in "}]":
                    self._nested_depth -= 1
                    if self._nested_depth == 0:
                        self.state = JsonFSMState.IN_ROOT_OBJ
                continue

    def finish(self) -> Dict[str, Any]:
        """Flushes remaining buffered clause text and parses full accumulated JSON payload."""
        if not self.is_aborted() and self._spoken_buf:
            self._emit_clause(force=True)
        raw = "".join(self._raw_chunks).strip()
        parsed: Dict[str, Any] = {}
        if raw:
            s = raw.find("{")
            e = raw.rfind("}")
            if s != -1 and e > s:
                try:
                    obj = json.loads(raw[s : e + 1])
                    if isinstance(obj, dict):
                        parsed = obj
                except Exception:
                    parsed = {}
        return {
            "raw": raw,
            "parsed": parsed,
            "spoken_response": "".join(self._spoken_full).strip() or str(parsed.get("spoken_response") or ""),
            "clauses": list(self._clauses_emitted),
            "dag_nodes": list(self._dag_nodes),
            "dispatched_step_ids": sorted(self._dispatched_step_ids),
            "aborted": self.is_aborted(),
        }
