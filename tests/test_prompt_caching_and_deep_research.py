"""Unit tests for Anthropic rolling prompt caching, LLM builder, UsageAccumulator, and DeepResearchEngine."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from plugin_implementation.prompt_caching import (
    RollingAnthropicCacheMiddleware,
    UsageAccumulator,
    build_agent_middleware,
    build_chat_model,
    resolve_llm_provider,
)
from plugin_implementation.deep_research.research_engine import (
    DeepResearchEngine,
    ResearchConfig,
    create_deep_research_engine,
)
from plugin_implementation.deep_research.research_prompts import (
    RESEARCH_INSTRUCTIONS,
    get_research_instructions,
)


def _fake_chat_anthropic_cls():
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic


def test_resolve_llm_provider_respects_explicit_and_infers_claude_without_v1():
    assert resolve_llm_provider({"provider": "anthropic", "model_name": "gpt"}) == "anthropic"
    assert resolve_llm_provider({"provider": "openai", "model_name": "claude-opus-5-5"}) == "openai"
    assert resolve_llm_provider(
        {"model_name": "anthropic.claude-opus-5-5", "api_base": "http://host/llm"}
    ) == "anthropic"
    assert resolve_llm_provider(
        {"model_name": "anthropic.claude-opus-5-5", "api_base": "http://host/llm/v1"}
    ) == "openai"


def test_build_chat_model_switches_between_anthropic_and_openai():
    ChatAnthropic = _fake_chat_anthropic_cls()

    anthropic_model = build_chat_model(
        {
            "provider": "anthropic",
            "model_name": "claude-opus-5-5",
            "api_base": "http://llm-proxy.local/llm/v1",
            "api_key": "test-key",
            "organization": "proj-1",
            "max_tokens": 32000,
        },
        default_max_tokens=16384,
        max_tokens_cap=16384,
    )
    assert isinstance(anthropic_model, ChatAnthropic)
    assert anthropic_model.max_tokens == 16384

    from langchain_openai import ChatOpenAI

    openai_model = build_chat_model(
        {
            "provider": "openai",
            "model_name": "gpt-4o",
            "api_base": "http://llm-proxy.local/v1",
            "api_key": "test-key",
        },
        default_max_tokens=4096,
    )
    assert isinstance(openai_model, ChatOpenAI)
    assert openai_model.max_tokens == 4096


def test_rolling_anthropic_cache_middleware_sync_and_async_without_mutating_inputs():
    mw = RollingAnthropicCacheMiddleware()
    model = build_chat_model(
        {
            "provider": "anthropic",
            "model_name": "claude-opus-5-5",
            "api_base": "http://llm-proxy.local/llm",
            "api_key": "test-key",
        }
    )

    msg1 = HumanMessage(
        content=[{"type": "text", "text": "older user msg", "cache_control": {"type": "ephemeral"}}]
    )
    msg2 = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal trace", "signature": "sig"},
            {"type": "text", "text": "calling search"},
        ]
    )
    msg3 = ToolMessage(content="tool output text", tool_call_id="call_1", name="search_symbols")
    original_msg1_block = dict(msg1.content[0])

    req = ModelRequest(
        model=model,
        messages=[msg1, msg2, msg3],
        model_settings={"cache_control": {"type": "ephemeral", "ttl": "5m"}, "temperature": 0.2},
    )

    captured = {}

    def sync_handler(modified_req: ModelRequest):
        captured["req"] = modified_req
        return AIMessage(content="done")

    mw.wrap_model_call(req, sync_handler)
    mod_req = captured["req"]

    # Top-level cache_control stripped (proxy safe)
    assert "cache_control" not in mod_req.model_settings
    assert mod_req.model_settings.get("temperature") == 0.2

    # Stale cache_control cleared from earlier messages; only last eligible message stamped
    assert "cache_control" not in mod_req.messages[0].content[0]
    assert "cache_control" not in mod_req.messages[1].content[0]
    assert "cache_control" not in mod_req.messages[1].content[1]
    assert mod_req.messages[2].content == [
        {"type": "text", "text": "tool output text", "cache_control": {"type": "ephemeral"}}
    ]
    # Original message objects were not mutated
    assert msg1.content[0] == original_msg1_block
    assert isinstance(msg3.content, str)

    async def async_handler(modified_req: ModelRequest):
        return modified_req

    async_mod = asyncio.run(mw.awrap_model_call(req, async_handler))
    assert async_mod.messages[2].content[0]["cache_control"] == {"type": "ephemeral"}


def test_rolling_anthropic_cache_skips_thinking_trailing_block_and_non_anthropic_models():
    mw = RollingAnthropicCacheMiddleware()
    anthropic_model = build_chat_model(
        {
            "provider": "anthropic",
            "model_name": "claude-opus-5-5",
            "api_base": "http://llm-proxy.local/llm",
            "api_key": "test-key",
        }
    )
    human = HumanMessage(content="Find auth logic")
    ai_only_thinking = AIMessage(content=[{"type": "thinking", "thinking": "hmm"}])
    req = ModelRequest(
        model=anthropic_model,
        messages=[human, ai_only_thinking],
        model_settings={"cache_control": {"type": "ephemeral"}},
    )
    out = mw.wrap_model_call(req, lambda r: r)
    # Skipped trailing thinking-only AIMessage and stamped HumanMessage instead
    assert out.messages[0].content == [
        {"type": "text", "text": "Find auth logic", "cache_control": {"type": "ephemeral"}}
    ]
    assert "cache_control" not in out.messages[1].content[0]

    from langchain_openai import ChatOpenAI

    openai_model = ChatOpenAI(model="gpt-4o", api_key="k", base_url="http://x/v1")
    req_openai = ModelRequest(
        model=openai_model,
        messages=[human],
        model_settings={"cache_control": {"type": "ephemeral"}},
    )
    out_openai = mw.wrap_model_call(req_openai, lambda r: r)
    assert out_openai is req_openai


def test_usage_accumulator_deduplicates_chunk_ids_and_captures_cache_metrics():
    acc = UsageAccumulator()
    acc.record(
        AIMessage(
            id="msg_1",
            content="",
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 50,
                "total_tokens": 1050,
                "input_token_details": {"cache_read": 800, "cache_creation": 200},
            },
        )
    )
    # Repeated streaming chunk for same id with higher output count
    acc.record(
        AIMessage(
            id="msg_1",
            content="",
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 120,
                "total_tokens": 1120,
                "input_token_details": {"cache_read": 800, "cache_creation": 200},
            },
        )
    )
    acc.record(
        AIMessage(
            id="msg_2",
            content="done",
            usage_metadata={"input_tokens": 1150, "output_tokens": 80, "total_tokens": 1230},
            response_metadata={
                "usage": {"cache_read_input_tokens": 1050, "cache_creation_input_tokens": 100}
            },
        )
    )
    stats = acc.to_dict()
    assert stats["turns"] == 2
    assert stats["input_tokens"] == 2150
    assert stats["output_tokens"] == 200
    assert stats["cache_read_input_tokens"] == 1850
    assert stats["cache_creation_input_tokens"] == 300
    assert "cache_read=1,850" in acc.summary_line()


def test_deep_research_engine_uses_create_agent_progressive_tools_and_no_subagents():
    captured = {}

    def fake_create_agent(*, model, tools, system_prompt, middleware):
        captured["model"] = model
        captured["tool_names"] = [t.name for t in tools]
        captured["system_prompt"] = system_prompt
        captured["middleware_types"] = [type(m).__name__ for m in middleware]
        return MagicMock()

    mock_model = MagicMock()
    mock_model.profile = {"max_input_tokens": 200_000}

    with patch("langchain.agents.create_agent", side_effect=fake_create_agent):
        engine = create_deep_research_engine(
            retriever_stack=MagicMock(),
            graph_manager=MagicMock(fts_index=None),
            code_graph=MagicMock(),
            llm_client=mock_model,
            query_service=MagicMock(),
            max_iterations=12,
        )
        engine._create_agent()

    names = set(captured["tool_names"])
    assert {
        "search_symbols",
        "get_relationships_tool",
        "get_code",
        "search_docs",
        "search_wiki_pages",
        "list_wiki_pages",
        "read_wiki_page",
        "grep_indexed_code",
        "query_graph",
        "think",
    }.issubset(names)
    assert "search_codebase" not in names
    assert "write_todos" not in names
    assert "write_file" not in names
    assert "task" not in names

    assert "SummarizationMiddleware" in captured["middleware_types"]
    assert "AnthropicPromptCachingMiddleware" in captured["middleware_types"]
    assert "RollingAnthropicCacheMiddleware" in captured["middleware_types"]
    assert "PatchToolCallsMiddleware" in captured["middleware_types"]

    assert "Not found in indexed repository" in RESEARCH_INSTRUCTIONS
    prompt_12 = get_research_instructions(max_iterations=12)
    assert "write_file('/findings/" not in prompt_12
    assert "ls('/findings/')" not in prompt_12
    assert "12 iterations" in captured["system_prompt"]


def test_deep_research_enforces_recursion_limit_and_synthesizes_on_limit():
    mock_model = MagicMock()
    mock_model.ainvoke = AsyncMock(return_value=AIMessage(content="Grounded partial report."))

    tool_msg = ToolMessage(
        content="Verified AuthService in src/auth/service.py",
        tool_call_id="c1",
        name="search_symbols",
    )

    class FakeAgent:
        def __init__(self):
            self.seen_config = None

        async def astream(self, stream_input, stream_mode=None, config=None):
            self.seen_config = config
            yield (
                "messages",
                (
                    AIMessage(
                        id="m1",
                        content="",
                        tool_calls=[{"id": "c1", "name": "search_symbols", "args": {"query": "Auth"}}],
                        usage_metadata={"input_tokens": 500, "output_tokens": 20, "total_tokens": 520},
                    ),
                    {},
                ),
            )
            yield ("messages", (tool_msg, {"tool": "search_symbols"}))
            raise GraphRecursionError("limit reached")

    fake_agent = FakeAgent()
    engine = DeepResearchEngine(
        retriever_stack=MagicMock(),
        graph_manager=MagicMock(),
        code_graph=MagicMock(),
        llm_client=mock_model,
        config=ResearchConfig(max_iterations=10),
    )

    async def _collect():
        with patch.object(engine, "_create_agent", return_value=fake_agent):
            return [ev async for ev in engine.research("Explain AuthService")]

    events = asyncio.run(_collect())
    assert fake_agent.seen_config == {"recursion_limit": 25}
    complete = [e for e in events if e["event_type"] == "research_complete"]
    assert len(complete) == 1
    assert complete[0]["data"]["report"] == "Grounded partial report."
    assert complete[0]["data"]["usage"]["input_tokens"] == 500
    mock_model.ainvoke.assert_awaited_once()
