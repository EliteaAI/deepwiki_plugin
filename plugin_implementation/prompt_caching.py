"""Shared LLM builder, Anthropic rolling prompt-caching middleware, and token telemetry.

Addresses two cross-cutting runtime issues in ``AskEngine`` and ``DeepResearchEngine``:
1. ``AnthropicPromptCachingMiddleware`` stamps block-level breakpoints on ``system_message``
   and ``tools``, but relies on top-level ``model_settings['cache_control']`` when talking
   to ``ChatAnthropic`` with default ``_llm_type == 'anthropic-chat'``. Proxies such as
   Bedrock / LiteLLM / AI DIAL behind ``/llm/v1/messages`` commonly drop top-level
   ``cache_control`` while honoring block-level ``cache_control`` inside ``messages[]``.
   ``RollingAnthropicCacheMiddleware`` converts that top-level setting into a single
   rolling block-level breakpoint on the last eligible message content block (keeping
   total breakpoints within Anthropic's 4-breakpoint cap).
2. Centralizes ``build_chat_model`` (honoring ``provider == 'anthropic'`` consistently
   across fallback paths and subprocess workers) and ``UsageAccumulator`` (recording
   input, output, cache-read, and cache-creation tokens from streamed ``AIMessage``s).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from .llm_content import model_temperature

logger = logging.getLogger(__name__)

_CACHE_BREAKPOINT: Dict[str, str] = {"type": "ephemeral"}
_INELIGIBLE_BLOCK_TYPES = frozenset({
    "thinking",
    "redacted_thinking",
    "server_tool_use",
    "web_search_tool_result",
    "code_execution_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "mcp_tool_use",
    "mcp_tool_result",
})


def resolve_llm_provider(llm_settings: Optional[Dict[str, Any]]) -> str:
    """Resolve normalized provider name from ``llm_settings`` without overriding explicit values."""
    if not isinstance(llm_settings, dict):
        return "openai"
    provider = (llm_settings.get("provider") or "").strip().lower()
    if provider:
        return provider
    model_name = str(llm_settings.get("model_name") or "").lower()
    api_base = str(
        llm_settings.get("api_base") or llm_settings.get("openai_api_base") or ""
    ).rstrip("/")
    if "claude" in model_name and not api_base.endswith("/v1"):
        return "anthropic"
    return "openai"


def build_chat_model(
    llm_settings: Optional[Dict[str, Any]],
    default_max_tokens: int = 8192,
    max_tokens_cap: Optional[int] = None,
) -> BaseChatModel:
    """Build a LangChain chat model honoring provider, headers, max_tokens, and temperature."""
    settings = llm_settings if isinstance(llm_settings, dict) else {}
    provider = resolve_llm_provider(settings)
    api_base = (
        settings.get("api_base") or settings.get("openai_api_base") or ""
    )
    api_key = (
        settings.get("api_key") or settings.get("openai_api_key") or ""
    )
    model_name = settings.get("model_name", "gpt-4o-mini")
    organization = (
        settings.get("organization") or settings.get("openai_organization")
    )
    default_headers = dict(settings.get("default_headers") or {})
    max_tokens = int(settings.get("max_tokens") or default_max_tokens)
    if max_tokens_cap is not None and max_tokens_cap > 0:
        max_tokens = min(max_tokens, int(max_tokens_cap))
    temperature = model_temperature(settings)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        anthropic_base_url = api_base.rstrip("/")
        if anthropic_base_url.endswith("/v1"):
            anthropic_base_url = anthropic_base_url[:-3]

        if organization and "openai-organization" not in default_headers:
            default_headers["openai-organization"] = organization
        if api_key and "Authorization" not in default_headers:
            default_headers["Authorization"] = f"Bearer {api_key}"

        return ChatAnthropic(
            model=model_name,
            api_key=api_key,
            base_url=anthropic_base_url or None,
            default_headers=default_headers or None,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=api_base or None,
        default_headers=default_headers or None,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _is_chat_anthropic(model: Any) -> bool:
    """Return True if ``model`` is a ``ChatAnthropic`` instance."""
    try:
        from langchain_anthropic import ChatAnthropic
        return isinstance(model, ChatAnthropic)
    except Exception:
        return False


def _strip_block_cache_control(msg: BaseMessage) -> BaseMessage:
    """Return a shallow copy of ``msg`` with ``cache_control`` removed from content blocks."""
    content = msg.content
    if not isinstance(content, list):
        return msg
    changed = False
    new_blocks: List[Any] = []
    for block in content:
        if isinstance(block, dict) and "cache_control" in block:
            changed = True
            new_blocks.append({k: v for k, v in block.items() if k != "cache_control"})
        else:
            new_blocks.append(block)
    if not changed:
        return msg
    return msg.model_copy(update={"content": new_blocks})


def _attach_cache_control_to_message(msg: BaseMessage) -> Optional[BaseMessage]:
    """Return a copy of ``msg`` with a breakpoint on its last eligible block, else ``None``."""
    content = msg.content
    if isinstance(content, str):
        if not content.strip():
            return None
        return msg.model_copy(
            update={
                "content": [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": dict(_CACHE_BREAKPOINT),
                    }
                ]
            }
        )

    if isinstance(content, list) and content:
        for idx in range(len(content) - 1, -1, -1):
            block = content[idx]
            if isinstance(block, str):
                if not block.strip():
                    continue
                new_blocks = list(content)
                new_blocks[idx] = {
                    "type": "text",
                    "text": block,
                    "cache_control": dict(_CACHE_BREAKPOINT),
                }
                return msg.model_copy(update={"content": new_blocks})
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "")
            if block_type in _INELIGIBLE_BLOCK_TYPES:
                continue
            if block_type == "text" and not str(block.get("text") or "").strip():
                continue
            new_blocks = list(content)
            copied_block = dict(block)
            copied_block["cache_control"] = dict(_CACHE_BREAKPOINT)
            new_blocks[idx] = copied_block
            return msg.model_copy(update={"content": new_blocks})

    return None


class RollingAnthropicCacheMiddleware(AgentMiddleware):
    """Move top-level Anthropic ``cache_control`` onto the last eligible message block.

    Pairs with ``AnthropicPromptCachingMiddleware`` so multi-turn ``messages[]`` prefixes
    receive a single rolling block-level breakpoint (max 3 total breakpoints: system,
    tools, and message tail) across direct Anthropic and Bedrock/LiteLLM proxy backends.
    """

    def _rewrite_request(self, request: ModelRequest) -> ModelRequest:
        if not _is_chat_anthropic(request.model):
            return request

        overrides: Dict[str, Any] = {}

        if isinstance(request.model_settings, dict) and "cache_control" in request.model_settings:
            cleaned_settings = {
                k: v for k, v in request.model_settings.items() if k != "cache_control"
            }
            overrides["model_settings"] = cleaned_settings

        messages = list(request.messages or ())
        if not messages:
            return request.override(**overrides) if overrides else request

        cleaned_messages = [_strip_block_cache_control(m) for m in messages]
        attached = False
        for idx in range(len(cleaned_messages) - 1, -1, -1):
            updated = _attach_cache_control_to_message(cleaned_messages[idx])
            if updated is not None:
                cleaned_messages[idx] = updated
                attached = True
                break

        if attached or any(a is not b for a, b in zip(cleaned_messages, messages)):
            overrides["messages"] = cleaned_messages

        return request.override(**overrides) if overrides else request

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> Any:
        return handler(self._rewrite_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[Any]],
    ) -> Any:
        return await handler(self._rewrite_request(request))


def build_agent_middleware(
    model: Any,
    *,
    summarize_max_tokens: int = 90_000,
    keep_messages: int = 8,
) -> List[Any]:
    """Construct the standard Ask/DeepResearch middleware stack with early compaction and caching."""
    from langchain.agents.middleware.summarization import SummarizationMiddleware
    from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
    from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware

    profile = getattr(model, "profile", None)
    if isinstance(profile, dict) and isinstance(profile.get("max_input_tokens"), int):
        trigger_tokens = min(int(profile["max_input_tokens"] * 0.45), summarize_max_tokens)
        trigger: tuple[str, int | float] = ("tokens", max(16_000, trigger_tokens))
    else:
        trigger = ("tokens", summarize_max_tokens)

    return [
        SummarizationMiddleware(
            model=model,
            trigger=trigger,
            keep=("messages", keep_messages),
            trim_tokens_to_summarize=None,
        ),
        AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
        RollingAnthropicCacheMiddleware(),
        PatchToolCallsMiddleware(),
    ]


@dataclass
class UsageAccumulator:
    """Aggregate token and Anthropic cache usage across streamed ``AIMessage`` chunks."""

    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    _by_msg_id: Dict[str, Dict[str, int]] = field(default_factory=dict, repr=False)
    _anon_turns: int = field(default=0, repr=False)

    def record(self, message: AIMessage) -> None:
        """Record usage metadata from an ``AIMessage`` without double-counting streamed chunks."""
        usage_meta = getattr(message, "usage_metadata", None)
        resp_meta = getattr(message, "response_metadata", None) or {}
        raw_usage = resp_meta.get("usage") if isinstance(resp_meta, dict) else None

        in_tok = 0
        out_tok = 0
        tot_tok = 0
        cache_read = 0
        cache_create = 0

        if isinstance(usage_meta, dict):
            in_tok = int(usage_meta.get("input_tokens") or 0)
            out_tok = int(usage_meta.get("output_tokens") or 0)
            tot_tok = int(usage_meta.get("total_tokens") or 0)
            details = usage_meta.get("input_token_details") or {}
            if isinstance(details, dict):
                cache_read = int(details.get("cache_read") or 0)
                cache_create = int(details.get("cache_creation") or 0)

        if isinstance(raw_usage, dict):
            in_tok = max(in_tok, int(raw_usage.get("input_tokens") or 0))
            out_tok = max(out_tok, int(raw_usage.get("output_tokens") or 0))
            cache_read = max(cache_read, int(raw_usage.get("cache_read_input_tokens") or 0))
            cache_create = max(
                cache_create, int(raw_usage.get("cache_creation_input_tokens") or 0)
            )

        if not (in_tok or out_tok or tot_tok or cache_read or cache_create):
            return

        if tot_tok == 0:
            tot_tok = in_tok + out_tok

        msg_id = getattr(message, "id", None)
        if not msg_id:
            self._anon_turns += 1
            msg_id = f"__anon_{self._anon_turns}"

        prev = self._by_msg_id.get(msg_id)
        if prev is None:
            self._by_msg_id[msg_id] = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_create,
            }
        else:
            prev["input_tokens"] = max(prev["input_tokens"], in_tok)
            prev["output_tokens"] = max(prev["output_tokens"], out_tok)
            prev["total_tokens"] = max(prev["total_tokens"], tot_tok)
            prev["cache_read_input_tokens"] = max(prev["cache_read_input_tokens"], cache_read)
            prev["cache_creation_input_tokens"] = max(
                prev["cache_creation_input_tokens"], cache_create
            )

        self._recompute()

    def _recompute(self) -> None:
        vals: Iterable[Dict[str, int]] = self._by_msg_id.values()
        self.turns = len(self._by_msg_id)
        self.input_tokens = sum(v["input_tokens"] for v in vals)
        self.output_tokens = sum(v["output_tokens"] for v in self._by_msg_id.values())
        self.total_tokens = sum(v["total_tokens"] for v in self._by_msg_id.values())
        self.cache_read_input_tokens = sum(
            v["cache_read_input_tokens"] for v in self._by_msg_id.values()
        )
        self.cache_creation_input_tokens = sum(
            v["cache_creation_input_tokens"] for v in self._by_msg_id.values()
        )

    def to_dict(self) -> Dict[str, int]:
        """Return serializable usage metrics dictionary."""
        return {
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
        }

    def summary_line(self, label: str = "LLM usage") -> str:
        """Return a concise single-line log summary."""
        return (
            f"{label}: turns={self.turns}, input={self.input_tokens:,}, "
            f"output={self.output_tokens:,}, total={self.total_tokens:,}, "
            f"cache_read={self.cache_read_input_tokens:,}, "
            f"cache_creation={self.cache_creation_input_tokens:,}"
        )


async def synthesize_on_recursion_limit(
    model: Any,
    question: str,
    findings: List[str],
    *,
    is_research: bool = True,
    max_evidence_chars: int = 40_000,
) -> str:
    """Produce a grounded synthesis when a tool loop hits LangGraph ``GraphRecursionError``."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from .llm_content import message_text

    evidence_parts: List[str] = []
    remaining = max_evidence_chars
    for item in findings:
        snippet = (item or "").strip()
        if not snippet:
            continue
        if len(snippet) > remaining:
            if remaining > 200:
                evidence_parts.append(snippet[:remaining] + "\n... [truncated]")
            break
        evidence_parts.append(snippet)
        remaining -= len(snippet) + 2

    evidence = "\n\n".join(evidence_parts) if evidence_parts else "(no tool outputs recorded)"
    mode_label = "research report" if is_research else "concise answer"
    sys_msg = SystemMessage(
        content=(
            f"You are writing a strictly grounded {mode_label} from partial repository investigation.\n"
            "Rules:\n"
            "- Only state facts, file paths, symbol names, and behaviors explicitly shown in the Evidence below.\n"
            "- Never invent or infer unverified classes, fields, configs, or flows.\n"
            "- Explicitly note under 'Evidence Gaps / Unverified' anything that was not reached before the step budget ended."
        )
    )
    user_msg = HumanMessage(
        content=f"## Question\n{question}\n\n## Collected Evidence\n{evidence}"
    )
    reply = await model.ainvoke([sys_msg, user_msg])
    return message_text(reply) or (
        "Investigation reached step limit before a full answer could be written. "
        "Please narrow the question or target specific files/symbols."
    )

