import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, message_to_dict

from prompts import (
    CUSTOMER_COMMS_PROMPT,
    LOGISTICS_SPECIALIST_PROMPT,
    ORCHESTRATOR_PROMPT,
    POLICY_SPECIALIST_PROMPT,
)
from tools import (
    estimate_refund_amount,
    get_specialist_memory,
    get_order_snapshot,
    lookup_customer_profile,
    save_specialist_memory,
    suggest_shipping_resolution,
)


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)

    return str(content)


def _safe_json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _safe_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json_value(v) for v in value]
    return str(value)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceCallbackHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    def _event(self, event_type: str, **payload: Any) -> None:
        record = {
            "ts": _utc_now_iso(),
            "event": event_type,
            **{k: _safe_json_value(v) for k, v in payload.items()},
        }
        self.events.append(record)

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        serialized = serialized or {}
        self._event(
            "chain_start",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            name=serialized.get("name", ""),
            tags=tags or [],
            metadata=metadata or {},
        )

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._event(
            "chain_end",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tags=tags or [],
        )

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        serialized = serialized or {}
        self._event(
            "llm_start",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            name=serialized.get("name", ""),
            tags=tags or [],
            prompt_preview=prompts[0][:300] if prompts else "",
        )

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._event(
            "llm_end",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tags=tags or [],
        )

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        serialized = serialized or {}
        preview = ""
        if messages and messages[0]:
            preview = _content_to_text(getattr(messages[0][-1], "content", ""))[:300]

        self._event(
            "chat_model_start",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            name=serialized.get("name", ""),
            tags=tags or [],
            metadata=metadata or {},
            message_preview=preview,
        )

    def on_chat_model_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._event(
            "chat_model_end",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tags=tags or [],
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        serialized = serialized or {}
        self._event(
            "tool_start",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tool_name=serialized.get("name", ""),
            tags=tags or [],
            metadata=metadata or {},
            input_preview=input_str[:300],
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._event(
            "tool_end",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tags=tags or [],
            output_preview=str(output)[:300],
        )

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._event(
            "chain_error",
            run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            tags=tags or [],
            error=str(error),
        )


def _message_role(message: Any) -> str:
    msg_type = getattr(message, "type", None)
    if msg_type:
        return str(msg_type)
    return message.__class__.__name__.lower()


def _message_name(message: Any) -> str:
    name = getattr(message, "name", None)
    if name:
        return str(name)
    return ""


def _extract_tool_calls(message: Any) -> list[dict[str, Any]]:
    tool_calls = getattr(message, "tool_calls", None)
    if not tool_calls:
        return []

    normalized = []
    for call in tool_calls:
        if isinstance(call, dict):
            normalized.append(
                {
                    "id": str(call.get("id", "")),
                    "name": str(call.get("name", "")),
                    "args": _safe_json_value(call.get("args", {})),
                }
            )
        else:
            normalized.append({"raw": str(call)})
    return normalized


def _build_timeline(messages: list[Any]) -> list[dict[str, Any]]:
    timeline = []
    for idx, message in enumerate(messages, start=1):
        content_text = _content_to_text(getattr(message, "content", ""))
        timeline.append(
            {
                "step": idx,
                "role": _message_role(message),
                "name": _message_name(message),
                "tool_calls": _extract_tool_calls(message),
                "content_preview": content_text[:300],
            }
        )
    return timeline


def _serialize_messages(messages: list[Any]) -> list[dict[str, Any]]:
    serialized = []
    for message in messages:
        if isinstance(message, BaseMessage):
            serialized.append(_safe_json_value(message_to_dict(message)))
        else:
            serialized.append(_safe_json_value(message))
    return serialized


def _write_run_log(
    base_dir: Path,
    user_query: str,
    messages: list[Any],
    final_text: str,
    log_dir_name: str,
    status: str,
    trace_events: list[dict[str, Any]],
    error_text: str = "",
) -> Path:
    logs_dir = base_dir / log_dir_name
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    log_path = logs_dir / f"run-{run_stamp}.json"

    payload = {
        "run_utc": _utc_now_iso(),
        "status": status,
        "query": user_query,
        "timeline": _build_timeline(messages),
        "trace_events": trace_events,
        "messages": _serialize_messages(messages),
        "final_response": final_text,
        "error": error_text,
    }

    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return log_path


def _print_timeline(timeline: list[dict[str, Any]]) -> None:
    print("\n=== Agent Timeline ===\n")
    for row in timeline:
        name_part = f" [{row['name']}]" if row.get("name") else ""
        print(f"{row['step']:02d}. {row['role']}{name_part}")

        for tc in row.get("tool_calls", []):
            tool_name = tc.get("name") or "unknown_tool"
            print(f"    tool_call -> {tool_name}")


def _print_trace_events(events: list[dict[str, Any]]) -> None:
    if not events:
        return
    print("\n=== Runtime Events ===\n")
    for item in events:
        event = item.get("event", "unknown_event")
        ts = item.get("ts", "")
        name = item.get("tool_name") or item.get("name") or ""
        detail = f" [{name}]" if name else ""
        print(f"{ts} {event}{detail}")


def create_support_deep_agent():
    base_dir = Path(__file__).resolve().parent

    model_name = os.getenv("MODEL_NAME", "openai:gpt-4.1-mini")
    model = init_chat_model(model=model_name, temperature=0.1)

    common_tools = [
        lookup_customer_profile,
        get_order_snapshot,
        estimate_refund_amount,
        suggest_shipping_resolution,
        get_specialist_memory,
        save_specialist_memory,
    ]

    policy_subagent = {
        "name": "policy-specialist",
        "description": "Interprets refund and compensation policy for complex cases.",
        "system_prompt": POLICY_SPECIALIST_PROMPT,
        "tools": common_tools,
    }

    comms_subagent = {
        "name": "customer-comms-specialist",
        "description": "Converts internal decisions into customer-ready messages.",
        "system_prompt": CUSTOMER_COMMS_PROMPT,
        "tools": [get_specialist_memory, save_specialist_memory],
    }

    logistics_subagent = {
        "name": "logistics-specialist",
        "description": "Owns shipping-delay and fulfillment-remedy decisions.",
        "system_prompt": LOGISTICS_SPECIALIST_PROMPT,
        "tools": [
            get_order_snapshot,
            lookup_customer_profile,
            suggest_shipping_resolution,
            get_specialist_memory,
            save_specialist_memory,
        ],
    }

    return create_deep_agent(
        model=model,
        tools=common_tools,
        system_prompt=ORCHESTRATOR_PROMPT,
        subagents=[policy_subagent, logistics_subagent, comms_subagent],
        memory=[str(base_dir / "AGENTS.md")],
        backend=FilesystemBackend(root_dir=str(base_dir), virtual_mode=True),
    )


def main():
    load_dotenv()
    base_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Deep Agent PoC: E-commerce support escalation using LangChain Deep Agents."
    )
    parser.add_argument(
        "query",
        type=str,
        nargs="+",
        help="Support case to resolve. Example: Customer CUST-1001 with order ORD-9001 received a defective item and asks for refund.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print timeline of messages and tool calls in terminal.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory name for JSON execution logs (relative to project root).",
    )
    args = parser.parse_args()

    user_query = " ".join(args.query)

    agent = create_support_deep_agent()
    trace_handler = TraceCallbackHandler()
    final_text = ""
    messages: list[Any] = []
    status = "success"
    error_text = ""

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_query}]},
            config={"callbacks": [trace_handler]},
        )
        messages = result.get("messages", [])
    except Exception as exc:
        status = "error"
        error_text = str(exc)

    if not messages:
        if status == "success":
            status = "empty_response"
            error_text = "No response messages returned by the agent."
        final_text = ""
    else:
        final_message = messages[-1]
        final_text = _content_to_text(getattr(final_message, "content", final_message))

    timeline = _build_timeline(messages)
    log_path = _write_run_log(
        base_dir=base_dir,
        user_query=user_query,
        messages=messages,
        final_text=final_text,
        log_dir_name=args.log_dir,
        status=status,
        trace_events=trace_handler.events,
        error_text=error_text,
    )

    if final_text:
        print("\n=== Deep Agent Response ===\n")
        print(final_text)
    elif error_text:
        print("\n=== Deep Agent Error ===\n")
        print(error_text)

    print(f"\nLog file: {log_path}")

    if args.show_trace:
        _print_trace_events(trace_handler.events)
        _print_timeline(timeline)


if __name__ == "__main__":
    main()
