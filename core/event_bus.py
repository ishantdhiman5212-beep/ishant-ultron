"""
Project Ultron OMEGA-SPEC v5.0 - Priority Asyncio + Cross-Thread/IPC Event Bus
Sub-millisecond priority event dispatch with synchronous, threaded, asyncio,
and cross-process IPC listener support.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from multiprocessing.connection import Client, Listener
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger("Ultron.EventBus")


class EventPriority(IntEnum):
    """Event priority levels (lower integer = higher priority)."""

    EMERGENCY = 0  # Hard kill switch, safety violations, barge-in (<1ms)
    HIGH = 1       # Human voice interrupts, HITL auth results, VRAM Stage-2 alerts
    NORMAL = 2     # Standard OS actions, VLM inferences, gesture commands
    LOW = 3        # Telemetry broadcasts, housekeeping, audit logging


@dataclass(order=True)
class UltronEvent:
    """Strongly-typed prioritised event envelope."""

    priority: int
    timestamp: float = field(compare=False)
    topic: str = field(compare=False)
    payload: Dict[str, Any] = field(compare=False, default_factory=dict)
    source: str = field(compare=False, default="system")

    @classmethod
    def create(
        cls,
        topic: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: EventPriority = EventPriority.NORMAL,
        source: str = "system",
    ) -> "UltronEvent":
        return cls(
            priority=int(priority),
            timestamp=time.time(),
            topic=topic,
            payload=payload or {},
            source=source,
        )


class EventBus:
    """Thread-safe priority EventBus with wildcard, asyncio, and cross-process IPC routing."""

    _instance: Optional["EventBus"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "EventBus":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self._queue: queue.PriorityQueue[UltronEvent] = queue.PriorityQueue()
        self._subscribers: Dict[str, List[Callable[[UltronEvent], None]]] = {}
        self._async_subscribers: Dict[str, List[Tuple[asyncio.AbstractEventLoop, Callable[[UltronEvent], Awaitable[None]]]]] = {}
        self._subscribers_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._dispatcher_thread: Optional[threading.Thread] = None
        self._ipc_listener: Optional[Listener] = None
        self._ipc_thread: Optional[threading.Thread] = None
        self._ipc_address: Optional[str] = None
        self._initialized = True
        logger.info("Ultron OMEGA EventBus initialized.")

    def subscribe(self, topic: str, handler: Callable[[UltronEvent], None]) -> None:
        """Subscribes a synchronous callable handler to a topic (or '*' for all events)."""
        with self._subscribers_lock:
            bucket = self._subscribers.setdefault(topic, [])
            if handler not in bucket:
                bucket.append(handler)

    def unsubscribe(self, topic: str, handler: Callable[[UltronEvent], None]) -> None:
        """Removes a subscriber handler from a topic."""
        with self._subscribers_lock:
            if topic in self._subscribers and handler in self._subscribers[topic]:
                self._subscribers[topic].remove(handler)

    def subscribe_async(
        self,
        topic: str,
        coro_handler: Callable[[UltronEvent], Awaitable[None]],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        """Subscribes an asyncio coroutine handler bound to `loop` (or running loop)."""
        target_loop = loop or asyncio.get_running_loop()
        with self._subscribers_lock:
            bucket = self._async_subscribers.setdefault(topic, [])
            entry = (target_loop, coro_handler)
            if entry not in bucket:
                bucket.append(entry)

    def publish(
        self,
        topic: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: EventPriority = EventPriority.NORMAL,
        source: str = "system",
    ) -> None:
        """Pushes an event into the priority dispatch queue (<1ms)."""
        event = UltronEvent.create(topic=topic, payload=payload, priority=priority, source=source)
        if priority == EventPriority.EMERGENCY:
            self._dispatch_immediate(event)
            return
        self._queue.put(event)
        if not (self._dispatcher_thread and self._dispatcher_thread.is_alive()):
            self._dispatch_immediate(event)

    def publish_sync(
        self,
        topic: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: EventPriority = EventPriority.NORMAL,
        source: str = "system",
    ) -> None:
        """Dispatches an event synchronously to all matching subscribers immediately."""
        event = UltronEvent.create(topic=topic, payload=payload, priority=priority, source=source)
        self._dispatch_immediate(event)

    async def publish_async(
        self,
        topic: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: EventPriority = EventPriority.NORMAL,
        source: str = "system",
    ) -> None:
        """Asyncio-friendly event publish dispatching sync + async subscribers."""
        event = UltronEvent.create(topic=topic, payload=payload, priority=priority, source=source)
        self._dispatch_immediate(event)

    def _dispatch_immediate(self, event: UltronEvent) -> None:
        """Dispatches to registered synchronous & asyncio handlers immediately."""
        handlers_to_call: List[Callable[[UltronEvent], None]] = []
        async_targets: List[Tuple[asyncio.AbstractEventLoop, Callable[[UltronEvent], Awaitable[None]]]] = []

        with self._subscribers_lock:
            if event.topic in self._subscribers:
                handlers_to_call.extend(self._subscribers[event.topic])
            if "*" in self._subscribers:
                handlers_to_call.extend(self._subscribers["*"])
            if event.topic in self._async_subscribers:
                async_targets.extend(self._async_subscribers[event.topic])
            if "*" in self._async_subscribers:
                async_targets.extend(self._async_subscribers["*"])

        for handler in handlers_to_call:
            try:
                handler(event)
            except Exception as exc:
                logger.error("Error executing event handler %s for topic '%s': %s", handler, event.topic, exc)

        for target_loop, coro_fn in async_targets:
            try:
                if not target_loop.is_closed():
                    asyncio.run_coroutine_threadsafe(coro_fn(event), target_loop)
            except Exception as exc:
                logger.debug("Async handler dispatch skipped: %s", exc)

    def start_ipc_server(self, pipe_name: Optional[str] = None) -> str:
        """Starts cross-process Windows named-pipe IPC receiver for worker processes."""
        if self._ipc_address:
            return self._ipc_address
        address = pipe_name or rf"\\.\pipe\ultron_ipc_{int(time.time() * 1000)}"
        self._ipc_listener = Listener(address, family="AF_PIPE")
        self._ipc_address = address
        self._ipc_thread = threading.Thread(target=self._ipc_accept_loop, name="EventBusIPC", daemon=True)
        self._ipc_thread.start()
        return address

    @staticmethod
    def publish_ipc(
        address: str,
        topic: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: EventPriority = EventPriority.NORMAL,
        source: str = "worker",
    ) -> bool:
        """Sends an event from a child process over Windows named pipe to main EventBus."""
        try:
            with Client(address, family="AF_PIPE") as conn:
                conn.send({"topic": topic, "payload": payload or {}, "priority": int(priority), "source": source})
            return True
        except Exception:
            return False

    def _ipc_accept_loop(self) -> None:
        while not self._stop_event.is_set() and self._ipc_listener is not None:
            try:
                conn = self._ipc_listener.accept()
                msg = conn.recv()
                conn.close()
                if isinstance(msg, dict) and "topic" in msg:
                    self.publish(
                        topic=str(msg["topic"]),
                        payload=msg.get("payload", {}),
                        priority=EventPriority(int(msg.get("priority", EventPriority.NORMAL))),
                        source=str(msg.get("source", "ipc")),
                    )
            except Exception:
                if self._stop_event.is_set():
                    break
                time.sleep(0.05)

    def start_dispatcher(self) -> None:
        """Starts the background worker thread that drains the priority queue."""
        if self._dispatcher_thread and self._dispatcher_thread.is_alive():
            return
        self._stop_event.clear()
        self._dispatcher_thread = threading.Thread(
            target=self._dispatch_loop,
            name="EventBusDispatcher",
            daemon=True,
        )
        self._dispatcher_thread.start()

    def stop_dispatcher(self) -> None:
        """Stops dispatcher and IPC listener cleanly."""
        self._stop_event.set()
        self._queue.put(UltronEvent.create("__SHUTDOWN__", priority=EventPriority.LOW))
        if self._dispatcher_thread:
            self._dispatcher_thread.join(timeout=2.0)
        if self._ipc_listener:
            try:
                self._ipc_listener.close()
            except Exception:
                pass
            self._ipc_listener = None

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event = self._queue.get(timeout=0.5)
                if event.topic == "__SHUTDOWN__":
                    break
                self._dispatch_immediate(event)
                self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as exc:
                logger.error("EventBus dispatcher exception: %s", exc)


event_bus = EventBus()
