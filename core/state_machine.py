"""
Project Ultron v4.0 - Atomic State Machine
Deterministic agent lifecycle state management with <5ms global abort interrupt.
"""

import time
import logging
import threading
from enum import Enum, auto
from typing import Callable, Dict, List, Optional

from core.event_bus import event_bus, EventPriority

logger = logging.getLogger("Ultron.StateMachine")


class AgentState(Enum):
    """Core operational states of Project Ultron."""
    INITIALIZING = auto()
    SLEEP = auto()                   # Deep low-power hibernation, listening only for 'Wake up Ultron'
    STANDBY = auto()                 # Idle, listening for wake word or gesture
    LISTENING = auto()               # Active audio capture / STT transcription
    THINKING = auto()                # VLM / DAG reasoning & plan synthesis
    ACTING = auto()                  # Actuating Win32, UIA, DOM, or dynamic code
    WAITING_CONFIRMATION = auto()    # Tier-2 HITL gate frozen for voice/PIN auth
    EMERGENCY_HALT = auto()          # Hard kill-switch tripped, decoupled actuators


class StateMachine:
    """Thread-safe state machine with global abort event and transition callbacks."""

    _instance: Optional["StateMachine"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "StateMachine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(StateMachine, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self._state: AgentState = AgentState.INITIALIZING
        self._state_lock = threading.RLock()
        self.abort_event = threading.Event()
        self._transition_callbacks: List[Callable[[AgentState, AgentState], None]] = []
        self._initialized = True
        logger.info("Ultron StateMachine initialized in state: %s", self._state.name)

    @property
    def current_state(self) -> AgentState:
        with self._state_lock:
            return self._state

    def is_aborted(self) -> bool:
        """Sub-5ms check for active abort interrupt."""
        return self.abort_event.is_set()

    def request_abort(self, reason: str = "Unspecified") -> None:
        """
        Triggers instant (<5ms) global abort:
        Sets abort_event, transitions to EMERGENCY_HALT, and broadcasts emergency event.
        """
        logger.critical("EMERGENCY ABORT TRIGGERED: %s", reason)
        self.abort_event.set()
        self.transition_to(AgentState.EMERGENCY_HALT, reason=reason)
        event_bus.publish(
            topic="agent/emergency_abort",
            payload={"reason": reason, "timestamp": time.time()},
            priority=EventPriority.EMERGENCY,
            source="state_machine"
        )

    def reset_abort(self) -> None:
        """Clears the abort event and returns to STANDBY."""
        with self._state_lock:
            self.abort_event.clear()
            self._state = AgentState.STANDBY
            logger.info("Abort flag cleared. Returned to STANDBY state.")
            event_bus.publish(
                topic="agent/state_changed",
                payload={"from_state": "EMERGENCY_HALT", "to_state": "STANDBY", "reason": "Abort reset"},
                priority=EventPriority.HIGH,
                source="state_machine"
            )

    def register_transition_callback(self, callback: Callable[[AgentState, AgentState], None]) -> None:
        """Registers a listener function called on every state transition."""
        with self._state_lock:
            if callback not in self._transition_callbacks:
                self._transition_callbacks.append(callback)

    def transition_to(self, new_state: AgentState, reason: str = "") -> bool:
        """
        Atomically changes state if valid, invoking callbacks and publishing state_changed event.
        Returns True if transition occurred, False if blocked by abort or already in state.
        """
        with self._state_lock:
            # If abort event is active, reject transitions to non-halt states
            if self.abort_event.is_set() and new_state not in (AgentState.EMERGENCY_HALT, AgentState.STANDBY):
                logger.warning(
                    "Transition to %s rejected: global abort_event is active.",
                    new_state.name
                )
                return False

            if self._state == new_state:
                return True

            old_state = self._state
            self._state = new_state
            logger.info("State transition: %s -> %s (Reason: %s)", old_state.name, new_state.name, reason)

            # Fire local callbacks
            for cb in self._transition_callbacks:
                try:
                    cb(old_state, new_state)
                except Exception as exc:
                    logger.error("Error in state transition callback: %s", exc)

            # Broadcast on EventBus
            event_bus.publish(
                topic="agent/state_changed",
                payload={
                    "from_state": old_state.name,
                    "to_state": new_state.name,
                    "reason": reason
                },
                priority=EventPriority.HIGH,
                source="state_machine"
            )
            return True


state_machine = StateMachine()
