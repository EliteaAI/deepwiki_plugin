"""
Agentic Ask Engine — LangGraph-based Q&A with progressive disclosure tools.

Optimised for Q&A (not long-form research):
- Fewer iterations (max 8 vs 15 for deep research)
- No TodoListMiddleware, no FilesystemMiddleware, no SubAgentMiddleware
  → only graph/search tools (search_symbols, get_relationships, get_code,
    search_docs, query_graph, think)
- Uses create_agent (not create_deep_agent) with minimal middleware:
  SummarizationMiddleware + PatchToolCallsMiddleware + AnthropicPromptCachingMiddleware
- Streams events compatible with the deep-research UI

Gated behind DEEPWIKI_ASK_AGENTIC=1 feature flag.
"""

import logging
import os
from typing import Any, Optional, Dict, AsyncGenerator, List
from dataclasses import dataclass
from datetime import datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage

from .budget_errors import budget_error_result
from .llm_content import message_text
from .prompt_caching import (
    RollingAnthropicCacheMiddleware,
    UsageAccumulator,
    build_chat_model,
    synthesize_on_recursion_limit,
)

logger = logging.getLogger(__name__)

# Safety limits — Ask is lighter than deep research
ASK_MAX_ITERATIONS = int(os.environ.get("DEEPWIKI_ASK_MAX_ITERATIONS", "8"))

# Feature flag
ASK_AGENTIC_ENABLED = os.environ.get("DEEPWIKI_ASK_AGENTIC", "").strip() in ("1", "true", "yes")


@dataclass
class AskConfig:
    """Configuration for an agentic Ask session."""
    max_iterations: int = ASK_MAX_ITERATIONS
    max_search_results: int = 20
    enable_graph_analysis: bool = True


class AskEngine:
    """
    Agentic Q&A engine using DeepAgents (LangGraph-based).

    Creates an agent with progressive disclosure tools that follows
    the workflow: search_symbols → get_relationships → get_code → answer.

    Events are streamed via LangGraph's astream with dual mode
    (messages + updates), matching the deep research pattern for
    UI compatibility.

    Usage:
        engine = AskEngine(
            retriever_stack=retriever_stack,
            graph_manager=graph_manager,
            code_graph=code_graph,
            llm_client=llm,
        )

        # Async streaming
        async for event in engine.ask("How does auth work?"):
            handle_event(event)

        # Synchronous convenience
        answer = engine.ask_sync("How does auth work?")
    """

    def __init__(
        self,
        retriever_stack: Any,   # WikiRetrieverStack
        graph_manager: Any,     # GraphManager
        code_graph: Any,        # NetworkX graph
        repo_analysis: Optional[Dict] = None,
        llm_client: Optional[BaseChatModel] = None,
        backend: Optional[object] = None,
        llm_settings: Optional[Dict] = None,
        query_service: Any = None,
        config: Optional[AskConfig] = None,
    ):
        """
        Initialize the Ask engine.

        Args:
            retriever_stack: WikiRetrieverStack for vector search
            graph_manager: GraphManager for relationship graph + FTS5
            code_graph: Loaded NetworkX code graph
            repo_analysis: Pre-loaded repository analysis dict
            llm_client: Pre-built LangChain chat model (preferred)
            backend: DeepAgents backend factory or instance
            llm_settings: LLM config (used only if llm_client is None)
            config: Ask configuration
        """
        self.retriever_stack = retriever_stack
        self.graph_manager = graph_manager
        self.code_graph = code_graph
        self.repo_analysis = repo_analysis or {}
        self.llm_client = llm_client
        self.backend = backend
        self.llm_settings = llm_settings or {}
        self.query_service = query_service
        self.config = config or AskConfig()

        # Session state
        self.final_answer: str = ""
        self.status: str = "idle"
        self.error: Optional[str] = None

    def _build_model(self) -> BaseChatModel:
        """Build the LLM from settings, respecting provider and token settings."""
        return build_chat_model(self.llm_settings, default_max_tokens=8192)

    def _create_agent(self, system_prompt: str):
        """
        Create a LangGraph agent with progressive codebase search tools.

        Uses ``create_agent`` (not ``create_deep_agent``) with early compaction,
        Anthropic prompt caching + rolling message breakpoint, and PatchToolCallsMiddleware.
        """
        from langchain.agents import create_agent
        from langchain.agents.middleware.summarization import SummarizationMiddleware
        from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
        from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
        from .deep_research.research_tools import create_codebase_tools

        model = self.llm_client or self._build_model()

        # Get FTS5 index from graph_manager if available
        fts_index = getattr(self.graph_manager, "fts_index", None) if self.graph_manager else None

        # Force progressive tools for the agentic Ask (env kept for backwards-compat tests)
        _orig = os.environ.get("DEEPWIKI_PROGRESSIVE_TOOLS", "")
        os.environ["DEEPWIKI_PROGRESSIVE_TOOLS"] = "1"
        try:
            custom_tools = create_codebase_tools(
                retriever_stack=self.retriever_stack,
                graph_manager=self.graph_manager,
                code_graph=self.code_graph,
                repo_analysis=self.repo_analysis,
                event_callback=None,  # Events come from LangGraph stream
                graph_text_index=fts_index,
                query_service=self.query_service,
                progressive=True,
            )
        finally:
            if _orig:
                os.environ["DEEPWIKI_PROGRESSIVE_TOOLS"] = _orig
            else:
                os.environ.pop("DEEPWIKI_PROGRESSIVE_TOOLS", None)

        summarize_cap = int(os.environ.get("DEEPWIKI_ASK_SUMMARIZE_TOKENS", "80000"))
        _profile = getattr(model, "profile", None)
        if isinstance(_profile, dict) and isinstance(_profile.get("max_input_tokens"), int):
            trigger = ("tokens", max(16_000, min(int(_profile["max_input_tokens"] * 0.45), summarize_cap)))
            keep = ("messages", 6)
        else:
            trigger = ("tokens", summarize_cap)
            keep = ("messages", 6)

        agent_middleware = [
            SummarizationMiddleware(
                model=model,
                trigger=trigger,
                keep=keep,
                trim_tokens_to_summarize=None,
            ),
            AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
            RollingAnthropicCacheMiddleware(),
            PatchToolCallsMiddleware(),
        ]

        agent = create_agent(
            model=model,
            tools=custom_tools,
            system_prompt=system_prompt,
            middleware=agent_middleware,
        )

        return agent

    async def ask(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        session_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict, None]:
        """
        Answer a question about the repository using agentic tool calling.

        Streams events for UI display, matching the deep research event format.

        Args:
            question: The user's question
            chat_history: Optional list of {"role": "user"|"assistant", "content": "..."}
            session_id: Optional session identifier

        Yields:
            Event dictionaries:
            - ask_start: session begins
            - thinking_step: tool_call / tool_result events
            - ask_complete: final answer
            - ask_error: on failure
        """
        from .ask_prompts import get_ask_instructions, get_ask_prompt

        session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.status = "running"
        self.final_answer = ""
        self.error = None
        step_count = 0
        usage = UsageAccumulator()
        collected_findings: List[str] = []

        yield {
            "event_type": "ask_start",
            "data": {
                "session_id": session_id,
                "question": question,
                "timestamp": datetime.now().isoformat(),
            },
        }

        try:
            from langgraph.errors import GraphRecursionError

            system_prompt = get_ask_instructions(max_iterations=self.config.max_iterations)

            repo_context = self._get_repo_context()
            history_str = ""
            if chat_history:
                history_str = "\n".join(
                    f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:300]}"
                    for m in chat_history[-4:]
                )

            user_prompt = get_ask_prompt(
                question=question,
                repo_context=repo_context,
                chat_history=history_str,
            )

            agent = self._create_agent(system_prompt)

            stream_input = {"messages": [{"role": "user", "content": user_prompt}]}
            recursion_limit = max(15, int(self.config.max_iterations) * 2 + 5)

            try:
                async for chunk in agent.astream(
                    stream_input,
                    stream_mode=["messages", "updates"],
                    config={"recursion_limit": recursion_limit},
                ):
                    if not isinstance(chunk, tuple) or len(chunk) != 2:
                        continue

                    stream_mode, data = chunk

                    if stream_mode == "updates":
                        if isinstance(data, dict):
                            for _node_name, node_data in data.items():
                                if isinstance(node_data, dict) and "todos" in node_data:
                                    yield {
                                        "event_type": "todo_update",
                                        "data": {
                                            "todos": node_data["todos"],
                                            "timestamp": datetime.now().isoformat(),
                                        },
                                    }

                    elif stream_mode == "messages":
                        if not isinstance(data, tuple) or len(data) != 2:
                            continue

                        message, metadata = data

                        if isinstance(message, AIMessage):
                            usage.record(message)
                            if hasattr(message, "tool_calls") and message.tool_calls:
                                for tool_call in message.tool_calls:
                                    step_count += 1
                                    tool_call_id = tool_call.get("id", f"call_{step_count}")
                                    tool_name = tool_call.get("name", "unknown")
                                    yield {
                                        "event_type": "thinking_step",
                                        "data": {
                                            "step": step_count,
                                            "type": "tool_call",
                                            "tool": tool_name,
                                            "tool_call_id": tool_call_id,
                                            "call_id": tool_call_id,
                                            "input": str(tool_call.get("args", {}))[:500],
                                            "timestamp": datetime.now().isoformat(),
                                        },
                                    }

                            final_text = message_text(message)
                            if final_text and not message.tool_calls:
                                self.final_answer = final_text

                        elif isinstance(message, ToolMessage):
                            step_count += 1
                            content_str = str(message.content) if message.content else ""
                            tool_name = getattr(message, "name", None) or metadata.get("tool", "tool")
                            if content_str and len(collected_findings) < 25:
                                collected_findings.append(f"[{tool_name}]\n{content_str[:2500]}")
                            yield {
                                "event_type": "thinking_step",
                                "data": {
                                    "step": step_count,
                                    "type": "tool_result",
                                    "tool": tool_name,
                                    "tool_call_id": message.tool_call_id,
                                    "call_id": message.tool_call_id,
                                    "output_length": len(content_str),
                                    "output_preview": content_str[:300] + "..." if len(content_str) > 300 else content_str,
                                    "output": content_str[:500],
                                    "timestamp": datetime.now().isoformat(),
                                },
                            }
            except GraphRecursionError:
                logger.warning(
                    "AskEngine hit recursion_limit=%d; synthesizing collected findings",
                    recursion_limit,
                )
                if not self.final_answer:
                    synth_model = self.llm_client or self._build_model()
                    self.final_answer = await synthesize_on_recursion_limit(
                        synth_model, question, collected_findings, is_research=False
                    )

            logger.info(usage.summary_line("Ask usage"))
            self.status = "completed"

            yield {
                "event_type": "ask_complete",
                "data": {
                    "session_id": session_id,
                    "answer": self.final_answer,
                    "steps": step_count,
                    "usage": usage.to_dict(),
                    "timestamp": datetime.now().isoformat(),
                },
            }

        except Exception as e:
            logger.error(f"Agentic Ask failed: {e}", exc_info=True)
            self.status = "failed"
            budget_result = budget_error_result(e)
            self.error = budget_result["error"] if budget_result else str(e)

            yield {
                "event_type": "ask_error",
                "data": {
                    "session_id": session_id,
                    "error": self.error,
                    **({
                        "error_category": budget_result["error_category"],
                        "budget_error_code": budget_result["budget_error_code"],
                    } if budget_result else {}),
                    "timestamp": datetime.now().isoformat(),
                },
            }

    def _get_repo_context(self) -> str:
        """Build repository context string from analysis."""
        parts = []

        if self.repo_analysis.get("summary"):
            parts.append(f"Repository Summary: {self.repo_analysis['summary']}")

        if self.repo_analysis.get("key_components"):
            parts.append(f"Key Components: {self.repo_analysis['key_components']}")

        if self.repo_analysis.get("languages"):
            parts.append(f"Languages: {self.repo_analysis['languages']}")

        return "\n".join(parts) if parts else "No repository overview available."

    def ask_sync(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        on_event: Optional[Any] = None,
    ) -> str:
        """
        Synchronous wrapper for the agentic Ask.

        Args:
            question: User's question
            chat_history: Optional conversation history
            on_event: Optional callback for events

        Returns:
            Final answer string
        """
        import asyncio

        async def _run():
            answer = ""
            async for event in self.ask(question, chat_history=chat_history):
                if on_event:
                    on_event(event)
                if event.get("event_type") == "ask_complete":
                    answer = event["data"].get("answer", "")
            return answer

        return asyncio.run(_run())


def create_ask_engine(
    retriever_stack: Any,
    graph_manager: Any,
    code_graph: Any,
    repo_analysis: Optional[Dict] = None,
    llm_client: Optional[BaseChatModel] = None,
    backend: Optional[object] = None,
    llm_settings: Optional[Dict] = None,
    query_service: Any = None,
    **kwargs,
) -> AskEngine:
    """
    Factory function to create an AskEngine.

    Args:
        retriever_stack: WikiRetrieverStack for codebase search
        graph_manager: GraphManager for relationship analysis
        code_graph: Loaded NetworkX code graph
        repo_analysis: Pre-loaded repository analysis
        llm_client: Pre-built LangChain chat model
        backend: DeepAgents backend factory or instance
        llm_settings: LLM configuration
        **kwargs: Additional config options

    Returns:
        Configured AskEngine instance
    """
    config = AskConfig(**{k: v for k, v in kwargs.items() if hasattr(AskConfig, k)})

    return AskEngine(
        retriever_stack=retriever_stack,
        graph_manager=graph_manager,
        code_graph=code_graph,
        repo_analysis=repo_analysis,
        llm_client=llm_client,
        backend=backend,
        llm_settings=llm_settings,
        query_service=query_service,
        config=config,
    )
