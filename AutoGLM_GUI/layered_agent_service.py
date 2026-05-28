"""Layered agent execution service for task-backed orchestration."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agents import Agent, Runner, SQLiteSession, function_tool
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from AutoGLM_GUI.config import ModelConfig
from AutoGLM_GUI.config_manager import config_manager
from AutoGLM_GUI.logger import logger
from AutoGLM_GUI.model.error_details import (
    serialize_model_error_async,
    trace_error_attrs,
)
from AutoGLM_GUI.trace import TraceSpan, summarize_text, trace_span

if TYPE_CHECKING:
    from agents.result import RunResultStreaming


PLANNER_INSTRUCTIONS = """# Role
You are the planner for Android phone automation. Convert the user's goal into short, atomic instructions for the Vision Model.

# Vision Model limits
- It can see screenshots, tap, swipe, type, launch apps, and answer questions about the visible screen.
- It cannot store notes for you, read files, access the clipboard directly, or extract hidden text.
- If you need information, ask it to read what is visible and report it back.

# Tool use
- list_devices(): get available devices.
- chat(device_id, message): send one UI action or one question to the Vision Model.

# Rules
- Send one action or question per `chat` call.
- Refer to visible labels exactly when possible.
- For reading/extraction, ask a question such as: "What total price is shown?"
- For copy/paste, instruct visible long-press/menu/tap steps; do not assume clipboard access.
- If the Vision Model returns `ELEMENT_NOT_FOUND`, do not repeat the same command. Ask what is visible, adjust, swipe once if appropriate, or fail.
- Track information in your own reasoning and stop when the user's goal is complete or impossible.
"""


class TracedSQLiteSession(SQLiteSession):
    """SQLiteSession wrapper that exposes planner memory operations as spans."""

    async def get_items(self, limit: int | None = None) -> list[Any]:
        with trace_span(
            "memory.read",
            attrs={
                "memory_type": "layered_session",
                "session_id": self.session_id,
                "limit": limit,
            },
        ) as span:
            items = await super().get_items(limit)
            span.set_attribute("item_count", len(items))
            return items

    async def add_items(self, items: list[Any]) -> None:
        with trace_span(
            "memory.write",
            attrs={
                "memory_type": "layered_session",
                "session_id": self.session_id,
                "item_count": len(items),
            },
        ):
            await super().add_items(items)

    async def pop_item(self) -> Any | None:
        with trace_span(
            "memory.delete",
            attrs={
                "memory_type": "layered_session",
                "session_id": self.session_id,
                "operation": "pop_item",
            },
        ) as span:
            item = await super().pop_item()
            span.set_attribute("deleted", item is not None)
            return item

    async def clear_session(self) -> None:
        with trace_span(
            "memory.clear",
            attrs={
                "memory_type": "layered_session",
                "session_id": self.session_id,
            },
        ):
            await super().clear_session()


_sessions: dict[str, TracedSQLiteSession] = {}
_active_runs: dict[str, "RunResultStreaming"] = {}
_active_runs_lock = threading.Lock()

_client: AsyncOpenAI | None = None
_agent: Agent[Any] | None = None
_cached_config_hash: str | None = None


def _get_or_create_session(session_id: str) -> SQLiteSession:
    if session_id not in _sessions:
        with trace_span(
            "memory.session.create",
            attrs={
                "memory_type": "layered_session",
                "session_id": session_id,
            },
        ):
            _sessions[session_id] = TracedSQLiteSession(session_id)
            logger.info(f"[LayeredAgent] Created new session: {session_id}")
    return _sessions[session_id]


def reset_session(session_id: str) -> bool:
    if session_id in _sessions:
        with trace_span(
            "memory.session.drop",
            attrs={
                "memory_type": "layered_session",
                "session_id": session_id,
            },
        ):
            del _sessions[session_id]
            logger.info(f"[LayeredAgent] Cleared session: {session_id}")
        return True
    return False


def get_planner_model() -> str:
    config_manager.load_file_config()
    effective_config = config_manager.get_effective_config()
    model_name = effective_config.decision_model_name

    if not model_name:
        raise ValueError(
            "Decision model is not configured. Layered agent mode requires one.\n"
            "Set the decision model Base URL, model name, and API key in global settings."
        )

    logger.info(f"[LayeredAgent] Using decision model: {model_name}")
    return model_name


def _setup_openai_client() -> AsyncOpenAI:
    config_manager.load_file_config()
    effective_config = config_manager.get_effective_config()

    decision_base_url = effective_config.decision_base_url
    decision_api_key = effective_config.decision_api_key

    if not decision_base_url:
        raise ValueError(
            "Decision model Base URL is not configured. Layered agent mode requires one.\n"
            "Set the decision model Base URL, model name, and API key in global settings."
        )

    planner_model = get_planner_model()

    logger.info("[LayeredAgent] Decision model config:")
    logger.info(f"  - Base URL: {decision_base_url}")
    logger.info(f"  - Model: {planner_model}")
    logger.info(f"  - API Key: {'***' if decision_api_key else 'None'}")

    return AsyncOpenAI(
        base_url=decision_base_url,
        api_key=decision_api_key or "EMPTY",
    )


def _planner_model_config() -> ModelConfig:
    config_manager.load_file_config()
    effective_config = config_manager.get_effective_config()
    return ModelConfig(
        base_url=effective_config.decision_base_url or "",
        api_key=effective_config.decision_api_key or "EMPTY",
        model_name=effective_config.decision_model_name or "",
    )


@function_tool
async def list_devices() -> str:
    from AutoGLM_GUI.api.devices import _build_device_response_with_agent
    from AutoGLM_GUI.device_manager import DeviceManager
    from AutoGLM_GUI.phone_agent_manager import PhoneAgentManager

    with trace_span("layered.tool.list_devices"):
        logger.info("[LayeredAgent] list_devices tool called")

        device_manager = DeviceManager.get_instance()
        agent_manager = PhoneAgentManager.get_instance()

        if not device_manager.is_polling_active():
            logger.warning("Polling not started, performing sync refresh")
            device_manager.force_refresh()

        managed_devices = device_manager.get_devices()
        devices_with_agents = [
            _build_device_response_with_agent(d, agent_manager) for d in managed_devices
        ]
        devices_dict = [device.model_dump() for device in devices_with_agents]
        return json.dumps(devices_dict, ensure_ascii=False, indent=2)


@function_tool
async def chat(device_id: str, message: str) -> str:
    from AutoGLM_GUI.exceptions import DeviceBusyError
    from AutoGLM_GUI.phone_agent_manager import PhoneAgentManager
    from AutoGLM_GUI.prompts import MCP_SYSTEM_PROMPT_ZH

    mcp_max_steps = 5

    with trace_span(
        "layered.tool.chat",
        attrs={
            "device_id": device_id,
            "task_preview": summarize_text(message) or "",
            "task_length": len(message),
        },
    ) as tool_span:
        logger.info(
            f"[LayeredAgent] chat tool called: device_id={device_id}, message={message}"
        )

        manager = PhoneAgentManager.get_instance()
        acquired = False

        try:
            with trace_span(
                "layered.tool.chat.acquire_device",
                attrs={"device_id": device_id},
            ):
                acquired = await manager.acquire_device_async(
                    device_id,
                    auto_initialize=True,
                    context="layered",
                )

            with trace_span(
                "layered.tool.chat.get_agent",
                attrs={"device_id": device_id},
            ):
                agent = await asyncio.to_thread(
                    manager.get_agent_with_context,
                    device_id,
                    context="layered",
                    agent_type=None,
                )

            original_max_steps = agent.agent_config.max_steps
            original_system_prompt = agent.agent_config.system_prompt

            agent.agent_config.max_steps = mcp_max_steps
            agent.agent_config.system_prompt = MCP_SYSTEM_PROMPT_ZH

            try:
                with trace_span(
                    "layered.tool.chat.reset_agent",
                    attrs={"device_id": device_id},
                ):
                    agent.reset()

                with trace_span(
                    "layered.tool.chat.run_agent",
                    attrs={
                        "device_id": device_id,
                        "agent_type": agent.__class__.__name__,
                        "is_async_agent": True,
                    },
                ):
                    result = await agent.run(message)
                steps = agent.step_count

                if steps >= mcp_max_steps and result == "Max steps reached":
                    tool_span.set_attributes(
                        {
                            "success": False,
                            "steps": mcp_max_steps,
                            "error_kind": "max_steps",
                        }
                    )
                    context_json = json.dumps(
                        agent.context, ensure_ascii=False, indent=2
                    )
                    return json.dumps(
                        {
                            "result": f"⚠️ Step limit reached ({mcp_max_steps} steps). The Vision Model may be stuck and the task is incomplete.\n\nHistory:\n{context_json}\n\nSuggestion: replan or split the task into smaller subtasks.",
                            "steps": mcp_max_steps,
                            "success": False,
                        },
                        ensure_ascii=False,
                    )

                tool_span.set_attributes({"success": True, "steps": steps})
                return json.dumps(
                    {
                        "result": result,
                        "steps": steps,
                        "success": True,
                    },
                    ensure_ascii=False,
                )
            finally:
                agent.agent_config.max_steps = original_max_steps
                agent.agent_config.system_prompt = original_system_prompt
        except DeviceBusyError:
            tool_span.set_attributes({"success": False, "error_kind": "busy"})
            return json.dumps(
                {
                    "result": f"Device {device_id} is busy. Try again later.",
                    "steps": 0,
                    "success": False,
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            tool_span.set_attributes({"success": False, "error_kind": "unexpected"})
            logger.error(f"[LayeredAgent] chat tool error: {exc}")
            return json.dumps(
                {
                    "result": str(exc),
                    "steps": 0,
                    "success": False,
                },
                ensure_ascii=False,
            )
        finally:
            if acquired:
                try:
                    with trace_span(
                        "layered.tool.chat.release_device",
                        attrs={"device_id": device_id},
                    ):
                        manager.release_device(device_id, context="layered")
                except BaseException as exc:  # pragma: no cover - safety net
                    logger.error(
                        f"Failed to release device lock for {device_id}: {exc}"
                    )


def _create_planner_agent(client: AsyncOpenAI) -> Agent[Any]:
    planner_model = get_planner_model()
    model = OpenAIChatCompletionsModel(
        model=planner_model,
        openai_client=client,
    )

    return Agent(
        name="Planner",
        instructions=PLANNER_INSTRUCTIONS,
        model=model,
        tools=[list_devices, chat],
    )


def _compute_config_hash() -> str:
    import hashlib

    config = config_manager.get_effective_config()
    config_str = config.model_dump_json()
    return hashlib.md5(config_str.encode()).hexdigest()


def _ensure_agent() -> Agent[Any]:
    global _client, _agent, _cached_config_hash

    current_hash = _compute_config_hash()

    if _agent is None or _cached_config_hash != current_hash:
        if _agent is not None and _cached_config_hash != current_hash:
            logger.info(
                f"[LayeredAgent] Config changed (hash: {_cached_config_hash} -> {current_hash}), reloading agent..."
            )

        _client = _setup_openai_client()
        _agent = _create_planner_agent(_client)
        _cached_config_hash = current_hash
        logger.info(
            f"[LayeredAgent] Agent initialized/reloaded with config hash: {current_hash}"
        )

    return _agent


@dataclass
class LayeredTaskRun:
    task_id: str
    session_id: str
    result: "RunResultStreaming"
    device_id: str | None = None
    final_output: str = ""
    success: bool = False
    cancelled: bool = False
    finished: bool = False
    _current_tool_call: dict[str, Any] | None = field(default=None, init=False)
    _cancel_event: asyncio.Event | None = field(default=None, init=False)

    async def cancel(self) -> None:
        self.cancelled = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        if hasattr(self.result, "cancel"):
            self.result.cancel(mode="immediate")
        if self.device_id:
            try:
                from AutoGLM_GUI.phone_agent_manager import PhoneAgentManager

                # Try to stop any running lower-level Phone Agent
                await PhoneAgentManager.get_instance().abort_streaming_chat_async(
                    self.device_id
                )
            except Exception as e:
                logger.warning(
                    f"[LayeredAgent] Failed to abort phone agent for device {self.device_id}: {e}"
                )

    async def stream_events(self) -> AsyncIterator[dict[str, Any]]:
        from agents.stream_events import RawResponsesStreamEvent, RunItemStreamEvent

        self._cancel_event = asyncio.Event()
        if self.cancelled:
            self._cancel_event.set()

        model_span: TraceSpan | None = None
        raw_event_count = 0

        def close_model_span() -> None:
            nonlocal model_span, raw_event_count
            if model_span is not None:
                model_span.__exit__(None, None, None)
                model_span = None
                raw_event_count = 0

        async def get_next(aiter: Any) -> Any:
            try:
                return await aiter.__anext__()
            except StopAsyncIteration:
                return None

        next_task: asyncio.Task[Any] | None = None
        cancel_task: asyncio.Task[bool] | None = None
        iterator: Any | None = None

        try:
            with trace_span(
                "layered.planner.stream",
                attrs={
                    "task_id": self.task_id,
                    "session_id": self.session_id,
                },
            ) as stream_span:
                iterator = self.result.stream_events().__aiter__()
                while True:
                    if self.cancelled:
                        break

                    next_task = asyncio.create_task(get_next(iterator))
                    cancel_task = asyncio.create_task(self._cancel_event.wait())

                    assert next_task is not None
                    assert cancel_task is not None
                    done, pending = await asyncio.wait(
                        [next_task, cancel_task], return_when=asyncio.FIRST_COMPLETED
                    )

                    if cancel_task in done:
                        next_task.cancel()
                        break

                    cancel_task.cancel()
                    event = next_task.result()
                    if event is None:
                        break

                    if isinstance(event, RawResponsesStreamEvent):
                        if model_span is None:
                            model_span = trace_span(
                                "model.call",
                                attrs={
                                    "model_role": "layered_planner",
                                    "task_id": self.task_id,
                                    "session_id": self.session_id,
                                },
                            )
                            model_span.__enter__()
                        raw_event_count += 1
                        raw_data = getattr(event, "data", None)
                        raw_event_type = getattr(raw_data, "type", None)
                        model_span.set_attributes(
                            {
                                "raw_event_count": raw_event_count,
                                "last_raw_event_type": raw_event_type
                                or type(raw_data).__name__,
                            }
                        )
                        continue

                    close_model_span()
                    if not isinstance(event, RunItemStreamEvent):
                        continue

                    item = event.item
                    item_type = getattr(item, "type", None)

                    if item_type == "tool_call_item":
                        with trace_span(
                            "tool.call",
                            attrs={
                                "task_id": self.task_id,
                                "session_id": self.session_id,
                                "caller": "layered_planner",
                            },
                        ) as span:
                            event_payload = self._parse_tool_call(item)
                            tool_args = event_payload["tool_args"]
                            span.set_attributes(
                                {
                                    "tool_name": event_payload["tool_name"],
                                    "tool_arg_keys": sorted(tool_args.keys())
                                    if isinstance(tool_args, dict)
                                    else [],
                                    "tool_args_preview": summarize_text(
                                        json.dumps(
                                            tool_args,
                                            ensure_ascii=False,
                                            default=str,
                                        ),
                                        limit=512,
                                    ),
                                }
                            )
                            self._current_tool_call = {
                                "name": event_payload["tool_name"],
                                "args": event_payload["tool_args"],
                            }
                        yield {
                            "type": "tool_call",
                            "payload": event_payload,
                        }
                    elif item_type == "tool_call_output_item":
                        output = getattr(item, "output", "")
                        tool_name = (
                            self._current_tool_call["name"]
                            if self._current_tool_call
                            else "unknown"
                        )
                        with trace_span(
                            "tool.result",
                            attrs={
                                "task_id": self.task_id,
                                "session_id": self.session_id,
                                "caller": "layered_planner",
                                "tool_name": tool_name,
                            },
                        ) as span:
                            result_text, steps, sub_success = self._parse_tool_output(
                                output
                            )
                            span.set_attributes(
                                {
                                    "steps": steps,
                                    "success": sub_success,
                                    "result_preview": summarize_text(result_text, 512),
                                }
                            )
                            tool_result_payload: dict[str, Any] = {
                                "tool_name": tool_name,
                                "result": result_text,
                            }
                            if steps:
                                tool_result_payload["steps"] = steps
                            if sub_success is not None:
                                tool_result_payload["success"] = sub_success
                            self._current_tool_call = None
                        yield {
                            "type": "tool_result",
                            "payload": tool_result_payload,
                        }
                    elif item_type == "message_output_item":
                        with trace_span(
                            "layered.planner.message",
                            attrs={
                                "task_id": self.task_id,
                                "session_id": self.session_id,
                            },
                        ) as span:
                            content = self._extract_message_content(item)
                            span.set_attribute(
                                "content_preview",
                                summarize_text(content, 512),
                            )
                        if content:
                            yield {
                                "type": "message",
                                "payload": {"content": content},
                            }

                close_model_span()
                if self.cancelled:
                    self.final_output = "Task cancelled by user"
                    self.success = False
                    yield {
                        "type": "cancelled",
                        "payload": {"message": self.final_output},
                    }
                    return

                self.final_output = (
                    self.result.final_output
                    if hasattr(self.result, "final_output")
                    else ""
                )
                self.success = True
                stream_span.set_attributes(
                    {
                        "success": True,
                        "final_output_preview": summarize_text(
                            self.final_output,
                            512,
                        ),
                    }
                )
                yield {
                    "type": "done",
                    "payload": {
                        "content": self.final_output,
                        "success": True,
                    },
                }
        except asyncio.CancelledError:
            close_model_span()
            self.cancelled = True
            raise
        except Exception as exc:
            if self.cancelled:
                close_model_span()
                self.final_output = "Task cancelled by user"
                self.success = False
                yield {
                    "type": "cancelled",
                    "payload": {"message": self.final_output},
                }
            else:
                error_details = await serialize_model_error_async(
                    exc,
                    model_config=_planner_model_config(),
                    call_site="AutoGLM_GUI.layered_agent_service.LayeredTaskRun.stream_events",
                )
                if model_span is not None:
                    model_span.set_attributes(trace_error_attrs(error_details))
                close_model_span()
                logger.exception(f"[LayeredAgent] Error: {exc}")
                self.final_output = str(exc)
                self.success = False
                yield {
                    "type": "error",
                    "payload": {
                        "message": str(exc),
                        "error_details": error_details,
                    },
                }
        finally:
            for task in (next_task, cancel_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            if iterator is not None:
                aclose = getattr(iterator, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        close_result = aclose()
                        if inspect.isawaitable(close_result):
                            await close_result
            with _active_runs_lock:
                _active_runs.pop(self.task_id, None)
            self.finished = True

    @staticmethod
    def _parse_tool_output(output: Any) -> tuple[str, int, bool | None]:
        """Unpack a tool output into ``(text, steps, sub_success)``.

        The ``chat`` tool returns a JSON envelope ``{"result", "steps", "success"}``
        describing the inner phone-agent run.  Other tools (e.g. ``list_devices``)
        return plain strings, in which case ``steps`` is ``0`` and ``sub_success``
        is ``None``.
        """
        text = output if isinstance(output, str) else str(output)
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return text, 0, None
        if isinstance(parsed, dict) and "steps" in parsed:
            raw_steps = parsed.get("steps", 0)
            steps = int(raw_steps) if isinstance(raw_steps, (int, float)) else 0
            success = parsed.get("success")
            return text, steps, success if isinstance(success, bool) else None
        return text, 0, None

    def _parse_tool_call(self, item: Any) -> dict[str, Any]:
        tool_name = "unknown"
        tool_args: dict[str, Any] = {}

        if hasattr(item, "raw_item") and item.raw_item:
            raw = item.raw_item
            if isinstance(raw, dict):
                tool_name = raw.get(
                    "name", raw.get("function", {}).get("name", "unknown")
                )
                args_str = raw.get(
                    "arguments", raw.get("function", {}).get("arguments", "{}")
                )
                tool_args = self._parse_json_args(args_str)
            else:
                func = getattr(raw, "function", None)
                if func:
                    tool_name = getattr(func, "name", "unknown")
                    args_val = getattr(func, "arguments", None)
                    if args_val:
                        tool_args = self._parse_json_args(args_val)
                else:
                    name_val = getattr(raw, "name", None)
                    if name_val:
                        tool_name = name_val
                        args_val = getattr(raw, "arguments", None)
                        if args_val:
                            tool_args = self._parse_json_args(args_val)

        if tool_name == "unknown":
            if hasattr(item, "name") and item.name:
                tool_name = item.name
            elif hasattr(item, "call") and item.call:
                call = item.call
                if hasattr(call, "function") and call.function:
                    if hasattr(call.function, "name"):
                        tool_name = call.function.name
                    if hasattr(call.function, "arguments"):
                        tool_args = self._parse_json_args(call.function.arguments)
                elif hasattr(call, "name"):
                    tool_name = call.name
                    if hasattr(call, "arguments"):
                        tool_args = self._parse_json_args(call.arguments)

        logger.info(
            f"[LayeredAgent] Tool call: {tool_name}, args keys: {list(tool_args.keys())}"
        )
        return {
            "tool_name": tool_name,
            "tool_args": tool_args,
        }

    @staticmethod
    def _parse_json_args(args_val: Any) -> dict[str, Any]:
        try:
            parsed = json.loads(args_val) if isinstance(args_val, str) else args_val
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except Exception:
            return {"raw": str(args_val)}

    @staticmethod
    def _extract_message_content(item: Any) -> str:
        content = ""
        raw_item = getattr(item, "raw_item", None)
        if raw_item:
            raw_content = getattr(raw_item, "content", None)
            if raw_content:
                for chunk in raw_content:
                    text_val = getattr(chunk, "text", None)
                    if text_val:
                        content += text_val
        return content


def start_run(
    *,
    task_id: str,
    session_id: str,
    message: str,
    device_id: str | None = None,
) -> LayeredTaskRun:
    agent = _ensure_agent()
    session = _get_or_create_session(session_id)
    effective_config = config_manager.get_effective_config()
    max_turns = effective_config.layered_max_turns
    resolved_max_turns = max_turns if max_turns is not None else 100000
    with trace_span(
        "layered.planner.run_streamed",
        attrs={
            "task_id": task_id,
            "session_id": session_id,
            "device_id": device_id,
            "max_turns": resolved_max_turns,
            "message_preview": summarize_text(message, 512),
        },
    ):
        result = Runner.run_streamed(
            agent,
            message,
            max_turns=resolved_max_turns,
            session=session,
        )

    with _active_runs_lock:
        _active_runs[task_id] = result

    return LayeredTaskRun(
        task_id=task_id,
        session_id=session_id,
        result=result,
        device_id=device_id,
    )


async def cancel_task(task_id: str) -> bool:
    with _active_runs_lock:
        result = _active_runs.get(task_id)
    if result is None:
        return False

    if hasattr(result, "cancel"):
        if asyncio.iscoroutinefunction(result.cancel):
            await result.cancel()
        else:
            result.cancel(mode="immediate")

    logger.info(f"[LayeredAgent] Aborted task: {task_id}")
    return True
