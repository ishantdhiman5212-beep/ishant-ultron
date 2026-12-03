"""
Project Ultron v4.0 - Structured Agent Schemas & Type Contracts
Strict Pydantic v2 data models for multi-modal DAG planning, GUI actions, and tool invocations.
"""

from enum import Enum
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field


class ExecutionModality(str, Enum):
    """The specialized execution modalities of Ultron v4.0."""
    CONVERSATIONAL = "CONVERSATIONAL"    # Direct LLM reasoning, question answering & spoken voice reply
    WIN32_FAST_PATH = "WIN32_FAST_PATH"  # Win32 / Office COM (<30ms, zero vision needed)
    BROWSER_CDP = "BROWSER_CDP"          # Direct Chromium DevTools Protocol DOM / network
    DYNAMIC_SKILL = "DYNAMIC_SKILL"      # Live synthesized Python in sandbox
    SOM_GUI = "SOM_GUI"                  # Hybrid Set-of-Mark visual grounding


class ActionType(str, Enum):
    """Atomic agent action verbs."""
    SPEAK_REPLY = "SPEAK_REPLY"
    CLICK = "CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    TYPE_TEXT = "TYPE_TEXT"
    HOTKEY = "HOTKEY"
    SCROLL = "SCROLL"
    DRAG_AND_DROP = "DRAG_AND_DROP"
    UIA_INVOKE = "UIA_INVOKE"
    UIA_SET_VALUE = "UIA_SET_VALUE"
    LAUNCH_APP = "LAUNCH_APP"
    CDP_NAVIGATE = "CDP_NAVIGATE"
    DYNAMIC_PYTHON = "DYNAMIC_PYTHON"
    SYSTEM_CONTROL = "SYSTEM_CONTROL"
    WAIT = "WAIT"
    FINISH = "FINISH"
    ABORT = "ABORT"


class NodeStatus(str, Enum):
    """Lifecycle status of a DAG execution node."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class AgentStepPlan(BaseModel):
    """Plan for a single discrete atomic action on the desktop or subsystem."""
    thought: str = Field(description="Clinical tactical reasoning leading to this action")
    action_type: ActionType = Field(description="Type of action to execute")
    target_badge_id: Optional[int] = Field(default=None, description="Set-of-Mark badge number [1]..[N]")
    target_name: Optional[str] = Field(default="", description="Name or identifier of UI element or target")
    coordinates: Optional[Tuple[int, int]] = Field(default=None, description="(X, Y) pixel coordinates")
    text_input: Optional[str] = Field(default="", description="Text to type or insert")
    hotkey_combo: Optional[List[str]] = Field(default=None, description="List of keys for hotkey e.g. ['ctrl', 'c']")
    script_code: Optional[str] = Field(default="", description="Python or PowerShell script code for Dynamic Skill Forge")
    risk_tier: int = Field(default=0, description="Evaluated Risk Tier (0=Safe, 1=Low, 2=Critical Gate, 3=Blocked)")
    requires_hitl: bool = Field(default=False, description="Whether this step requires human PIN / voice authorization")


class DAGNode(BaseModel):
    """A verifiable node in Ultron's hierarchical task decomposition graph."""
    node_id: str = Field(description="Unique identifier e.g. 'node_1'")
    title: str = Field(description="Short imperative step summary")
    modality: ExecutionModality = Field(description="Target execution modality")
    dependencies: List[str] = Field(default_factory=list, description="List of prerequisite node_ids")
    status: NodeStatus = Field(default=NodeStatus.PENDING, description="Current node status")
    action_plan: Optional[AgentStepPlan] = Field(default=None, description="Detailed action parameters")
    output_data: Optional[Dict[str, Any]] = Field(default=None, description="Data yielded from node completion")
    error_message: Optional[str] = Field(default=None, description="Error details if execution failed")


class DAGPlan(BaseModel):
    """Hierarchical task plan composed of interconnected verifiable DAG nodes."""
    goal: str = Field(description="Original user instruction or directive")
    nodes: List[DAGNode] = Field(description="Sequential or parallel DAG nodes")
    current_node_index: int = Field(default=0, description="Active node pointer")


class ExecutionResult(BaseModel):
    """Result of an executed agent action."""
    success: bool
    changed_visuals: bool = False
    hamming_distance: int = 0
    message: str = ""
    error: Optional[str] = None
    duration_ms: float = 0.0
