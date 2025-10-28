# filename: my_workflow.py
"""
Streaming workflow that feeds agents with full history every turn.
"""

from __future__ import annotations
import asyncio
from collections.abc import AsyncIterator
from typing import Callable

from agents import Agent, Runner, TResponseInputItem, result
from agents.voice import VoiceWorkflowBase
from agents.items import(
    ItemHelpers,
    ReasoningItem,
    MessageOutputItem,
    ToolCallOutputItem
)
from agents.result import RunResultStreaming
from pkg_agents import triage_agent

__all__ = ["MyWorkflow"]



class MyWorkflow(VoiceWorkflowBase):
    """
    Hands VoicePipeline transcriptions → runs the agent chain → yields bot text.
    """

    def __init__(self, on_start: Callable[[str], None] | None = None) -> None:
        super().__init__() # calls parent class VoiceWorkflowBase
        self._history: list[TResponseInputItem] = []
        self._current_agent: Agent = triage_agent  # on conversation, if more agents then its value changes
        self._on_start = on_start or (lambda x: None)
    
    # Called by VoicePipeline when VAD decides the user finished speaking
    async def run(self, transcription: str) -> AsyncIterator[str]:
        # Normalize STT payloads (sometimes dicts) to plain text
        text = transcription
        if isinstance(transcription, dict):
            text = (
                transcription.get("text")
                or transcription.get("transcript")
                or transcription.get("content")
                or ""
            )
        self._on_start(text)
        self._history.append({"role": "user", "content": text})

        # Run the active agent and stream items as they arrive
        result: RunResultStreaming = Runner.run_streamed(
            self._current_agent,
            self._history,
        )

        async for ev in result.stream_events():
            if ev.type != "run_item_stream_event":
                continue
            
            item = ev.item
            if isinstance(item, ReasoningItem):           # thinking updates
                txt = ItemHelpers.extract_last_content(item.raw_item).strip()
                if txt:
                    yield txt
            elif isinstance(item, MessageOutputItem):     # user-facing text
                txt = ItemHelpers.text_message_output(item).strip()
                if txt:
                    print(f"Assistant: {txt}")
                    yield txt
            elif isinstance(item, ToolCallOutputItem):    # tool_results
                summary = ItemHelpers.extract_last_content(item.raw_item).strip()
                if summary:
                    yield summary

        # Persist conversation state
        self._history = result.to_input_list()
        self._current_agent = result.last_agent
