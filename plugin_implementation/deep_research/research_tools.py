"""
Research Tools - Custom tools for DeepAgents

These tools wrap our existing infrastructure with bounded, high-quality results.
EmbeddingsFilter provides semantic reranking and threshold filtering to ensure
only relevant results are returned.

Tools included:
- search_codebase: Search repository using vector store + code graph hybrid
- get_symbol_relationships: Analyze code graph relationships
- think: Strategic reflection and planning

Note: File reading is handled by FilesystemMiddleware's read_file tool,
which reads actual files from the cloned repository.
"""

from collections import deque
import logging
import os
import re
from fnmatch import fnmatch
from typing import List, Optional, Any, Callable, Dict
from datetime import datetime

from langchain_core.tools import tool
from langchain_core.documents import Document

from ..constants import (
    DOC_SYMBOL_TYPES,
    ARCHITECTURAL_SYMBOLS,
    CODE_SYMBOL_TYPES,
    SYNTHETIC_EDGE_CLASSES,
)
from ..budget_errors import raise_if_budget_exceeded
from ..code_graph.graph_query_service import GraphQueryService
from .hybrid_fusion import (
    fuse_search_results,
    HYBRID_FUSION_ENABLED,
)
from ..kv_catalog import create_kv_lookup_tool

logger = logging.getLogger(__name__)

# Feature flag: use UnifiedWikiDB for deep-research graph search
UNIFIED_RETRIEVER_ENABLED = True

# Container types that can own child methods/functions via 'defines' edges.
# Used by orphan FTS fallback to discover string-based references.
CONTAINER_SYMBOL_TYPES = frozenset({'class', 'interface', 'struct', 'enum', 'trait'})
PROGRESSIVE_SYMBOL_TYPES = frozenset(CODE_SYMBOL_TYPES | {'method'})

# Try to import EmbeddingsFilter for semantic reranking
try:
    from langchain_classic.retrievers.document_compressors.embeddings_filter import EmbeddingsFilter
    EMBEDDINGS_FILTER_AVAILABLE = True
except ImportError:
    EmbeddingsFilter = None
    EMBEDDINGS_FILTER_AVAILABLE = False
    logger.warning("langchain_classic EmbeddingsFilter not available - search results won't be reranked")


def _search_graph_by_text(code_graph: Any, query: str, k: int = 10) -> List[Document]:
    """Full-text search over code graph node names, content, and docstrings.
    
    This is the graph-as-first-class-citizen search: queries go directly to the
    graph instead of (or in addition to) the vector store.  Works even when
    SEPARATE_DOC_INDEX is enabled and the vector store only contains docs.
    
    Matching strategy (scored):
      1. Exact symbol name match (highest priority)
      2. Substring match in symbol name
      3. Keyword match in content/docstring
    """
    if code_graph is None or code_graph.number_of_nodes() == 0:
        return []
    
    # Tokenize query into searchable keywords
    query_lower = query.lower()
    keywords = [w for w in re.split(r'\W+', query_lower) if len(w) >= 2]
    if not keywords:
        return []
    
    scored: List[tuple] = []  # (score, node_id, node_data)
    
    for node_id, node_data in code_graph.nodes(data=True):
        symbol_name = (node_data.get('symbol_name', '') or 
                       node_data.get('name', '')).lower()
        symbol_type = (node_data.get('symbol_type') or '').lower()
        content = (node_data.get('content', '') or '').lower()
        docstring = (node_data.get('docstring', '') or '').lower()
        if not docstring:
            _sym_obj = node_data.get('symbol')
            if _sym_obj and hasattr(_sym_obj, 'docstring') and _sym_obj.docstring:
                docstring = _sym_obj.docstring.lower()
        
        # Skip doc nodes — those come from the vector store
        if symbol_type in DOC_SYMBOL_TYPES:
            continue
        
        score = 0
        
        # 1. Exact symbol name match (case-insensitive)
        if query_lower == symbol_name:
            score += 100
        # 2. Query appears as substring in symbol name
        elif query_lower in symbol_name:
            score += 50
        
        # 3. Individual keyword matches in name
        name_kw_hits = sum(1 for kw in keywords if kw in symbol_name)
        score += name_kw_hits * 10
        
        # 4. Keyword matches in docstring (medium value)
        if docstring:
            doc_kw_hits = sum(1 for kw in keywords if kw in docstring)
            score += doc_kw_hits * 3
        
        # 5. Keyword matches in content (lower value — content is large)
        if content and score < 20:  # Only check content if no strong name match
            content_kw_hits = sum(1 for kw in keywords if kw in content[:2000])
            score += content_kw_hits * 1
        
        if score > 0:
            scored.append((score, node_id, node_data))
    
    # Sort by score descending, take top k
    scored.sort(key=lambda x: -x[0])
    
    documents = []
    for score, node_id, node_data in scored[:k]:
        content = node_data.get('content', '') or node_data.get('docstring', '') or ''
        if not content:
            # Comprehensive parser nodes store source/docstring inside Symbol object
            _sym_obj = node_data.get('symbol')
            if _sym_obj:
                content = getattr(_sym_obj, 'source_text', '') or getattr(_sym_obj, 'docstring', '') or ''
        if not content.strip():
            continue
        
        doc = Document(
            page_content=content,
            metadata={
                'source': node_data.get('rel_path', node_data.get('file_path', 'unknown')),
                'rel_path': node_data.get('rel_path', ''),
                'symbol_name': node_data.get('symbol_name', '') or node_data.get('name', ''),
                'symbol_type': node_data.get('symbol_type', 'unknown'),
                'start_line': node_data.get('start_line', ''),
                'end_line': node_data.get('end_line', ''),
                'search_score': score,
                'search_source': 'graph',
            }
        )
        documents.append(doc)
    
    return documents


# ---------------------------------------------------------------------------
# Unified-DB-backed helpers (used when DEEPWIKI_UNIFIED_RETRIEVER=1 and
# there is no in-memory NX code_graph or FTS5 index).
# ---------------------------------------------------------------------------

def _open_unified_db_readonly(db_path: str):
    """Open a UnifiedWikiDB in read-only mode, or return None on failure."""
    try:
        from ..unified_db import UnifiedWikiDB
        return UnifiedWikiDB(db_path, readonly=True)
    except Exception as exc:
        logger.warning("[RESEARCH_TOOLS] Failed to open unified DB %s: %s", db_path, exc)
        return None


def _search_unified_db_fts(db_path: str, query: str, k: int = 10) -> List[Document]:
    """FTS5 full-text search against the unified .wiki.db.

    Equivalent of _search_graph_by_text / graph_text_index.search_smart but
    backed by the SQLite FTS5 index in repo_fts.

    Returns up to *k* LangChain Documents.
    """
    db = _open_unified_db_readonly(db_path)
    if db is None:
        return []
    try:
        conn = db.conn
        # Build FTS5 query: split on non-word chars, join with OR
        keywords = [w for w in re.split(r'\W+', query) if len(w) >= 2]
        if not keywords:
            return []
        fts_query = ' OR '.join(keywords)

        sql = """
            SELECT n.node_id, n.symbol_name, n.symbol_type,
                   n.rel_path, n.start_line, n.end_line,
                   n.source_text, n.docstring,
                   rank
            FROM repo_fts f
            JOIN repo_nodes n ON n.node_id = f.node_id
            WHERE repo_fts MATCH ?
              AND n.symbol_type NOT IN ('module_doc', 'file_doc', 'readme')
            ORDER BY rank
            LIMIT ?
        """
        rows = conn.execute(sql, (fts_query, k)).fetchall()

        docs: List[Document] = []
        for row in rows:
            (node_id, sym_name, sym_type, rel_path,
             start_line, end_line, source_text, docstring, _rank) = row
            page_content = source_text or docstring or ''
            if not page_content.strip():
                continue
            docs.append(Document(
                page_content=page_content,
                metadata={
                    'source': rel_path or 'unknown',
                    'rel_path': rel_path or '',
                    'symbol_name': sym_name or '',
                    'symbol_type': sym_type or 'unknown',
                    'start_line': start_line or '',
                    'end_line': end_line or '',
                    'search_source': 'unified_db_fts',
                },
            ))
        return docs
    except Exception as exc:
        logger.warning("[RESEARCH_TOOLS] Unified DB FTS search failed: %s", exc)
        return []
    finally:
        try:
            db.close()
        except Exception:
            pass


def _cap_tool_output(text: str, max_chars: int = 12_000, hint: str = "") -> str:
    """Clamp tool response length to a safe character budget."""
    if not text or len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rstrip()
    suffix = f"\n\n... [output truncated at {max_chars} chars]"
    if hint:
        suffix += f" {hint}"
    return clipped + suffix


def _slice_lines(
    content: str,
    offset: int = 0,
    limit: int = 200,
    max_lines: int = 200,
) -> tuple[list[str], int, int, int, bool]:
    """Slice ``content`` into `[start_idx : end_idx]` returning line metadata."""
    lines = (content or "").split("\n")
    total = len(lines)
    raw_limit = limit if limit != 200 else max_lines
    eff_limit = max(1, min(int(raw_limit or 200), 400))
    eff_offset = max(0, int(offset or 0))
    if eff_offset >= total:
        return [], total, eff_offset, eff_offset, False
    sliced = lines[eff_offset : eff_offset + eff_limit]
    end_idx = eff_offset + len(sliced)
    truncated = end_idx < total
    return sliced, total, eff_offset + 1, end_idx, truncated


def _get_unified_db_relationships(
    db_or_path: Any,
    symbol_name: str,
    max_depth: int = 2,
    direction: str = "both",
) -> Optional[str]:
    """Look up non-synthetic symbol relationships via BFS against unified DB edges table.

    Accepts either an open ``UnifiedWikiDB`` instance or a file path string.
    Returns a formatted Markdown string, or None if the DB is unavailable.
    """
    owns_db = isinstance(db_or_path, str)
    db = _open_unified_db_readonly(db_or_path) if owns_db else db_or_path
    if db is None:
        return None
    try:
        conn = db.conn

        rows = conn.execute(
            "SELECT node_id, symbol_name, symbol_type FROM repo_nodes "
            "WHERE LOWER(symbol_name) = LOWER(?) LIMIT 5",
            (symbol_name,),
        ).fetchall()
        if not rows:
            rows = conn.execute(
                "SELECT node_id, symbol_name, symbol_type FROM repo_nodes "
                "WHERE LOWER(symbol_name) LIKE ? LIMIT 5",
                (f"%{symbol_name.lower()}%",),
            ).fetchall()
        if not rows:
            return f"Symbol '{symbol_name}' not found in unified DB."

        root_id = rows[0][0]
        root_name = rows[0][1]

        depth_cap = max(1, min(int(max_depth or 2), 3))
        dir_norm = (direction or "both").lower()
        synth = sorted(SYNTHETIC_EDGE_CLASSES)
        synth_ph = ",".join("?" * len(synth))
        synth_clause = f"AND COALESCE(e.edge_class, 'structural') NOT IN ({synth_ph})"

        visited = {root_id}
        frontier: deque[tuple[str, int]] = deque([(root_id, 0)])
        seen_edges: set[tuple[str, str, str]] = set()
        outgoing: list[tuple[str, str, str, str, int]] = []
        incoming: list[tuple[str, str, str, str, int]] = []

        while frontier and (len(outgoing) + len(incoming)) < 80:
            current, depth = frontier.popleft()
            if depth >= depth_cap:
                continue

            if dir_norm in ("both", "outgoing", "out"):
                out_rows = conn.execute(
                    f"SELECT e.target_id, e.rel_type, n.symbol_name, n.symbol_type "
                    f"FROM repo_edges e "
                    f"JOIN repo_nodes n ON n.node_id = e.target_id "
                    f"WHERE e.source_id = ? {synth_clause} LIMIT 50",
                    [current] + synth,
                ).fetchall()
                for tid, rel_type, sym_name, sym_type in out_rows:
                    key = (current, tid, str(rel_type))
                    if key in seen_edges:
                        continue
                    seen_edges.add(key)
                    outgoing.append((current, tid, str(rel_type), f"{sym_name}` ({sym_type})", depth + 1))
                    if tid not in visited:
                        visited.add(tid)
                        frontier.append((tid, depth + 1))

            if dir_norm in ("both", "incoming", "in"):
                in_rows = conn.execute(
                    f"SELECT e.source_id, e.rel_type, n.symbol_name, n.symbol_type "
                    f"FROM repo_edges e "
                    f"JOIN repo_nodes n ON n.node_id = e.source_id "
                    f"WHERE e.target_id = ? {synth_clause} LIMIT 50",
                    [current] + synth,
                ).fetchall()
                for sid, rel_type, sym_name, sym_type in in_rows:
                    key = (sid, current, str(rel_type))
                    if key in seen_edges:
                        continue
                    seen_edges.add(key)
                    incoming.append((sid, current, str(rel_type), f"{sym_name}` ({sym_type})", depth + 1))
                    if sid not in visited:
                        visited.add(sid)
                        frontier.append((sid, depth + 1))

        lines = [
            f"# Relationships for `{root_name}`\n",
            f"**Matched Node:** `{root_id}`",
            f"**Outgoing:** {len(outgoing)}, **Incoming:** {len(incoming)}\n",
        ]

        if len(rows) > 1:
            others = ", ".join(f"`{r[1]}`" for r in rows[1:])
            lines.append(f"**Other Matches:** {others}\n")

        if outgoing:
            lines.append("\n## Outgoing Relationships")
            for src_id, _tid, rel_type, target_desc, hop in outgoing[:40]:
                hop_str = f" (hop {hop})" if hop > 1 else ""
                src_label = root_name if src_id == root_id else src_id.split("::")[-1]
                lines.append(f"- `{src_label}` → `{target_desc} [{rel_type}]{hop_str}")

        if incoming:
            lines.append("\n## Incoming Relationships")
            for _sid, tgt_id, rel_type, src_desc, hop in incoming[:40]:
                hop_str = f" (hop {hop})" if hop > 1 else ""
                tgt_label = root_name if tgt_id == root_id else tgt_id.split("::")[-1]
                lines.append(f"- `{src_desc} → `{tgt_label}` [{rel_type}]{hop_str}")

        return _cap_tool_output("\n".join(lines), 12_000)
    except Exception as exc:
        logger.warning("[RESEARCH_TOOLS] Unified DB relationship query failed: %s", exc)
        return None
    finally:
        if owns_db:
            try:
                db.close()
            except Exception:
                pass


def _get_code_from_unified_db(
    db_or_path: Any,
    symbol_name: str = "",
    *,
    file_path: str = "",
    offset: int = 0,
    limit: int = 200,
    max_lines: int = 200,
) -> Optional[str]:
    """Retrieve source code for a symbol or file from unified .wiki.db with line pagination."""
    owns_db = isinstance(db_or_path, str)
    db = _open_unified_db_readonly(db_or_path) if owns_db else db_or_path
    if db is None:
        return None
    try:
        conn = db.conn
        norm_fp = (file_path or "").strip().replace("\\", "/").lstrip("/")

        if norm_fp and not symbol_name:
            nodes = db.get_file_nodes(norm_fp)
            if not nodes:
                return f"File '{file_path}' not found in indexed repository."
            combined_parts: list[str] = []
            shown_path = nodes[0].get("rel_path") or norm_fp
            for node in nodes:
                txt = node.get("source_text") or node.get("docstring") or node.get("signature") or ""
                if str(txt).strip():
                    combined_parts.append(str(txt).rstrip())
            combined = "\n\n".join(combined_parts)
            if not combined.strip():
                return f"File `{shown_path}` has no indexed source text."
            sliced, total, s_line, e_line, truncated = _slice_lines(
                combined, offset=offset, limit=limit, max_lines=max_lines
            )
            header = f"### File: `{shown_path}` (lines {s_line}-{e_line} of {total})\n"
            suffix = (
                f"\n... (truncated; pass offset={e_line} limit={len(sliced)} to continue)"
                if truncated
                else ""
            )
            return _cap_tool_output(f"{header}\n```\n" + "\n".join(sliced) + f"\n```{suffix}", 24_000)

        row = None
        if norm_fp and symbol_name:
            row = conn.execute(
                "SELECT node_id, symbol_name, symbol_type, rel_path, "
                "       start_line, end_line, source_text, docstring, signature "
                "FROM repo_nodes WHERE LOWER(symbol_name) = LOWER(?) "
                "  AND (rel_path = ? OR rel_path GLOB ?) "
                "ORDER BY length(rel_path) ASC LIMIT 1",
                (symbol_name, norm_fp, f"*{norm_fp}"),
            ).fetchone()

        if row is None:
            row = conn.execute(
                "SELECT node_id, symbol_name, symbol_type, rel_path, "
                "       start_line, end_line, source_text, docstring, signature "
                "FROM repo_nodes WHERE LOWER(symbol_name) = LOWER(?) LIMIT 1",
                (symbol_name,),
            ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT node_id, symbol_name, symbol_type, rel_path, "
                "       start_line, end_line, source_text, docstring, signature "
                "FROM repo_nodes WHERE LOWER(symbol_name) LIKE ? "
                "ORDER BY length(symbol_name) LIMIT 1",
                (f"%{symbol_name.lower()}%",),
            ).fetchone()
        if not row:
            return None

        (_nid, sym_name, sym_type, rel_path,
         start_line, end_line, source_text, docstring, signature) = row

        content = source_text or docstring or ""
        if not content.strip():
            if signature:
                content = signature
            else:
                return (
                    f"### `{sym_name}` ({sym_type}) — {rel_path}\n\n"
                    f"Source code not stored for this symbol.\n"
                    f"Tip: use search_docs or grep_indexed_code for context."
                )

        sliced, total, s_idx, e_idx, truncated = _slice_lines(
            content, offset=offset, limit=limit, max_lines=max_lines
        )
        loc = f":{start_line}-{end_line}" if start_line else ""
        header = f"### `{sym_name}` ({sym_type}) — {rel_path}{loc} [showing lines {s_idx}-{e_idx} of {total}]\n"
        code_block = "\n".join(sliced)
        suffix = (
            f"\n... (truncated; pass offset={e_idx} to read more)"
            if truncated
            else ""
        )
        return _cap_tool_output(f"{header}\n```\n{code_block}\n```{suffix}", 24_000)
    except Exception as exc:
        logger.warning("[RESEARCH_TOOLS] Unified DB get_code failed: %s", exc)
        return None
    finally:
        if owns_db:
            try:
                db.close()
            except Exception:
                pass


def _find_graph_node(code_graph: Any, symbol_name: str, rel_path: str = '') -> Optional[str]:
    """Find the best-matching node ID in the graph for a given symbol.

    Tries exact node_id first (often ``rel_path::symbol_name``), then falls
    back to substring matching on symbol_name.
    """
    if code_graph is None or not symbol_name:
        return None

    # Strategy 1: exact composite key (common format: "path/file.py::ClassName")
    if rel_path:
        candidate = f"{rel_path}::{symbol_name}"
        if candidate in code_graph:
            return candidate

    # Strategy 2: scan for best substring match
    candidates = []
    name_lower = symbol_name.lower()
    for node_id in code_graph.nodes():
        if name_lower in node_id.lower():
            candidates.append(node_id)

    if not candidates:
        return None

    # Prefer shortest (most specific) match
    return min(candidates, key=len)


def _format_neighbors(code_graph: Any, node_id: str, max_per_direction: int = 8) -> List[str]:
    """Format 1-hop neighbors of *node_id* as readable lines.

    Returns a list like:
        - → `ChildClass` [inherits]
        - ← `CallerFunction` [calls]
    """
    lines: List[str] = []

    # Outgoing edges
    out_count = 0
    for successor in code_graph.successors(node_id):
        if out_count >= max_per_direction:
            remaining = sum(1 for _ in code_graph.successors(node_id)) - max_per_direction
            if remaining > 0:
                lines.append(f"  - → ... and {remaining} more")
            break
        edge_data = code_graph.get_edge_data(node_id, successor)
        rel_type = _extract_rel_type(edge_data)
        lines.append(f"  - → `{successor}` [{rel_type}]")
        out_count += 1

    # Incoming edges
    in_count = 0
    for predecessor in code_graph.predecessors(node_id):
        if in_count >= max_per_direction:
            remaining = sum(1 for _ in code_graph.predecessors(node_id)) - max_per_direction
            if remaining > 0:
                lines.append(f"  - ← ... and {remaining} more")
            break
        edge_data = code_graph.get_edge_data(predecessor, node_id)
        rel_type = _extract_rel_type(edge_data)
        lines.append(f"  - ← `{predecessor}` [{rel_type}]")
        in_count += 1

    return lines


def _extract_rel_type(edge_data: Any) -> str:
    """Extract relationship type from edge data (handles MultiDiGraph format)."""
    if not edge_data:
        return 'related'
    # MultiDiGraph: edge_data is {key: {attr_dict}}
    if isinstance(edge_data, dict):
        for key, data in edge_data.items():
            if isinstance(data, dict):
                return data.get('relationship_type', 'related')
    return 'related'


def create_codebase_tools(
    retriever_stack: Any,  # WikiRetrieverStack
    graph_manager: Any,    # GraphManager
    code_graph: Any,       # NetworkX graph
    repo_analysis: Optional[Dict] = None,
    event_callback: Optional[Callable] = None,
    similarity_threshold: float = 0.75,
    graph_text_index: Any = None,  # GraphTextIndex (FTS5)
    unified_db_path: Optional[str] = None,  # Path to .wiki.db (Phase 6)
    query_service: Any = None,  # Pre-built GraphQueryService/StorageQueryService
    progressive: Optional[bool] = None,
) -> List:
    """
    Create custom tools for deep research.
    
    search_codebase now uses EmbeddingsFilter for:
    - Semantic reranking of results
    - Bounded output (configurable k)
    - Threshold filtering (default 0.75)
    
    When ``code_graph`` is None but ``unified_db_path`` is set (i.e. the
    Unified Retriever is active), graph search branches fall back to FTS5
    queries against the ``.wiki.db`` file.  Gated by
    ``DEEPWIKI_UNIFIED_RETRIEVER=1``.
    
    Args:
        retriever_stack: WikiRetrieverStack instance for codebase search
        graph_manager: GraphManager instance for graph operations
        code_graph: The loaded code graph (NetworkX)
        repo_analysis: Pre-loaded repository analysis (optional)
        event_callback: Callback for emitting thinking events
        similarity_threshold: Minimum similarity for EmbeddingsFilter (0.0-1.0)
        unified_db_path: Path to unified .wiki.db (used when code_graph is None)
        
    Returns:
        List of LangChain tools for DeepAgents
    """
    emit = event_callback or (lambda x: None)

    # Build unified query service (SPEC-1: replaces scattered O(N) scans)
    if query_service is None:
        query_service = GraphQueryService(code_graph, fts_index=graph_text_index) if code_graph else None
    
    # Resolve unified_db_path: auto-detect when flag is on but path not provided
    _udb_path = unified_db_path
    if _udb_path is None and UNIFIED_RETRIEVER_ENABLED and code_graph is None:
        # Try to get path from retriever_stack (UnifiedRetriever stores it)
        _udb_path = getattr(getattr(retriever_stack, 'db', None), 'db_path', None)
        if _udb_path:
            _udb_path = str(_udb_path)
    _active_udb = getattr(query_service, 'storage', None) or getattr(retriever_stack, 'db', None)
    if _udb_path is None and _active_udb is not None:
        _udb_path = getattr(_active_udb, 'db_path', None)
        if _udb_path:
            _udb_path = str(_udb_path)
    # Only use DB fallback when there's genuinely no NX graph
    _use_db_fallback = bool((_active_udb is not None or _udb_path) and code_graph is None)

    def _get_ro_db():
        """Return ``(db, should_close)`` reusing the active DB when available."""
        if _active_udb is not None:
            return _active_udb, False
        if _udb_path:
            return _open_unified_db_readonly(_udb_path), True
        return None, False
    if _use_db_fallback:
        logger.info("[RESEARCH_TOOLS] Unified DB fallback enabled: %s", _udb_path)
        if query_service is None:
            db = getattr(retriever_stack, 'db', None)
            if db is not None:
                try:
                    from ..code_graph.storage_query_service import StorageQueryService
                    query_service = StorageQueryService(db)
                except Exception as exc:
                    logger.debug("[RESEARCH_TOOLS] Could not create storage query service: %s", exc)
    
    _kv_db_path = unified_db_path or getattr(getattr(retriever_stack, 'db', None), 'db_path', None)

    def _get_ro_kv_db():
        if _kv_db_path:
            opened = _open_unified_db_readonly(str(_kv_db_path))
            if opened is not None:
                return opened, True
        mem_db = getattr(retriever_stack, 'db', None)
        if mem_db is not None and getattr(mem_db, 'conn', None) is not None:
            return mem_db, False
        return None, False

    lookup_kv_entry = create_kv_lookup_tool(_get_ro_kv_db, emit=emit)

    # Get embeddings from retriever_stack for reranking
    embeddings = None
    if retriever_stack and hasattr(retriever_stack, 'vectorstore_manager'):
        embeddings = getattr(retriever_stack.vectorstore_manager, 'embeddings', None)
    
    # Doc search cap: the vector store mostly holds documentation chunks,
    # so we cap its contribution to avoid drowning out code results from FTS5.
    _MAX_DOC_RESULTS = int(os.environ.get("DEEPWIKI_MAX_DOC_RESULTS", "3"))

    def _doc_from_symbol_result(result: Any, search_source: str) -> Optional[Document]:
        """Materialize a query-service symbol hit into a tool result document."""
        data: Dict[str, Any] = {}
        if query_service is not None and hasattr(query_service, 'get_node'):
            try:
                data = query_service.get_node(result.node_id) or {}
            except Exception:
                data = {}
        if not data and code_graph is not None:
            try:
                data = code_graph.nodes.get(result.node_id, {}) or {}
            except Exception:
                data = {}

        content = (
            data.get('source_text')
            or data.get('content')
            or data.get('docstring')
            or result.docstring
            or data.get('signature')
            or ''
        )
        if not str(content).strip():
            return None

        rel_path = result.rel_path or result.file_path or data.get('rel_path', '') or data.get('file_path', '')
        return Document(
            page_content=str(content),
            metadata={
                'source': rel_path or 'unknown',
                'rel_path': rel_path,
                'file_path': result.file_path or data.get('file_path', ''),
                'symbol_name': result.symbol_name or data.get('symbol_name', ''),
                'symbol_type': result.symbol_type or data.get('symbol_type', 'unknown'),
                'start_line': data.get('start_line', ''),
                'end_line': data.get('end_line', ''),
                'node_id': result.node_id,
                'search_score': result.score,
                'search_source': search_source,
            },
        )

    @tool(parse_docstring=True)
    def search_codebase(query: str, k: int = 10) -> str:
        """Search the repository codebase for relevant code, classes, functions, and documentation.
        
        Uses hybrid search: vector store (semantic, capped at 3 doc results)
        + code graph FTS5 (full-text, up to k results).
        Returns actual code symbols even when docs are separated from code.
        
        Args:
            query: Search query describing what you're looking for
            k: Maximum number of results after reranking (default 10)
        """
        emit({
            "type": "tool_start",
            "tool": "search_codebase",
            "input": query,
            "timestamp": datetime.now().isoformat()
        })
        
        try:
            all_docs = []
            
            # === Branch 1: Vector store search (semantic — doc-heavy, capped) ===
            # The vector store primarily contains documentation chunks.
            # We cap results to _MAX_DOC_RESULTS (default 3) so code results
            # from FTS5 aren't drowned out.
            k_doc = min(k, _MAX_DOC_RESULTS)
            if retriever_stack:
                try:
                    initial_k = min(k_doc * 4, 20)
                    vs_docs = retriever_stack.search_repository(
                        query=query,
                        k=initial_k,
                        apply_expansion=False
                    )
                    
                    # Apply EmbeddingsFilter for semantic reranking if available
                    if EMBEDDINGS_FILTER_AVAILABLE and EmbeddingsFilter and embeddings:
                        try:
                            embeddings_filter = EmbeddingsFilter(
                                embeddings=embeddings,
                                k=k_doc,
                                similarity_threshold=similarity_threshold
                            )
                            vs_docs = list(embeddings_filter.compress_documents(
                                documents=vs_docs,
                                query=query
                            ))
                        except Exception as e:
                            raise_if_budget_exceeded(e)
                            logger.warning(f"EmbeddingsFilter failed, using top-k: {e}")
                            vs_docs = vs_docs[:k_doc]
                    else:
                        vs_docs = vs_docs[:k_doc]
                    
                    for doc in vs_docs:
                        doc.metadata['search_source'] = 'vectorstore'
                    all_docs.extend(vs_docs)
                    logger.info(
                        f"[SEARCH_CODEBASE] VS returned {len(vs_docs)} docs "
                        f"(cap={k_doc}, query={query!r:.60})"
                    )
                except Exception as e:
                    raise_if_budget_exceeded(e)
                    logger.warning(f"[SEARCH_CODEBASE] Vector store search failed: {e}")
            
            # === Branch 2: Graph full-text search (code symbols, at least k) ===
            # Always run graph search to ensure code symbols are found even when
            # SEPARATE_DOC_INDEX routes docs away from the graph.
            k_code = max(k, 10)  # At least 10 code results from FTS5
            graph_docs = []
            try:
                if graph_text_index is not None and graph_text_index.is_open:
                    # FTS5-backed search: use search_smart for better query
                    # construction (keyword extraction + intent-aware FTS5).
                    graph_docs = graph_text_index.search_smart(
                        query, k=k_code,
                        intent='general',
                        exclude_types=DOC_SYMBOL_TYPES,
                    )
                    if graph_docs:
                        top_names = [d.metadata.get('symbol_name', '?') for d in graph_docs[:5]]
                        logger.info(
                            f"[SEARCH_CODEBASE][FTS5] {len(graph_docs)} results "
                            f"(k={k_code}, query={query!r:.60}, "
                            f"top={top_names})"
                        )
                    else:
                        logger.info(
                            f"[SEARCH_CODEBASE][FTS5] 0 results (query={query!r:.60})"
                        )
                elif code_graph is not None:
                    # Fallback: brute-force keyword scan
                    graph_docs = _search_graph_by_text(code_graph, query, k=k_code)
                    logger.info(
                        f"[SEARCH_CODEBASE][BRUTE] {len(graph_docs)} results "
                        f"(query={query!r:.60})"
                    )
                elif _use_db_fallback:
                    # Phase 6 fallback: FTS5 search against unified .wiki.db
                    graph_docs = _search_unified_db_fts(_udb_path, query, k=k_code)
                    logger.info(
                        f"[SEARCH_CODEBASE][UNIFIED_DB] {len(graph_docs)} results "
                        f"(query={query!r:.60})"
                    )
            except Exception as e:
                logger.warning(f"[SEARCH_CODEBASE] Graph search failed: {e}")

            # Tag graph results with source (preserve 'graph_fts' if set by FTS5)
            for doc in graph_docs:
                doc.metadata.setdefault('search_source', 'graph')

            # === Fusion: combine VS + graph results ===
            if HYBRID_FUSION_ENABLED and (all_docs or graph_docs):
                # Reciprocal Rank Fusion: rank-based merging of both lists.
                # Produces a single ranked list where documents appearing in
                # BOTH sources get boosted.
                ranked_lists = {}
                if all_docs:
                    ranked_lists['vectorstore'] = all_docs
                if graph_docs:
                    ranked_lists['graph'] = graph_docs
                all_docs = fuse_search_results(
                    ranked_lists,
                    cap=k * 2,
                    dedup_key='symbol_name',
                )
                logger.info(
                    f"[SEARCH_CODEBASE][RRF] Fused {len(all_docs)} results "
                    f"from {list(ranked_lists.keys())}"
                )
            else:
                # Legacy path: simple concatenation (VS first, graph deduped)
                if graph_docs:
                    vs_symbols = {
                        doc.metadata.get('symbol_name', '').lower()
                        for doc in all_docs if doc.metadata.get('symbol_name')
                    }
                    for doc in graph_docs:
                        sym = doc.metadata.get('symbol_name', '').lower()
                        if sym and sym not in vs_symbols:
                            all_docs.append(doc)
                            vs_symbols.add(sym)

                # Sort: prefer vector store results (semantic), then graph
                all_docs.sort(key=lambda d: (
                    0 if d.metadata.get('search_source') == 'vectorstore' else 1
                ))

                # Cap total results
                all_docs = all_docs[:k * 2]
            
            results = []
            for i, doc in enumerate(all_docs):
                source = doc.metadata.get('source', doc.metadata.get('rel_path', 'unknown'))
                symbol = doc.metadata.get('symbol_name', '')
                symbol_type = doc.metadata.get('symbol_type', '')
                start_line = doc.metadata.get('start_line', '')
                end_line = doc.metadata.get('end_line', '')
                search_src = doc.metadata.get('search_source', '?')
                
                result_block = f"""
### [{i+1}] {source} ({search_src})
**Symbol:** `{symbol}` ({symbol_type})
**Lines:** {start_line}-{end_line}

```
{doc.page_content}
```
"""
                results.append(result_block)
            
            emit({
                "type": "tool_end",
                "tool": "search_codebase",
                "result_count": len(all_docs),
                "timestamp": datetime.now().isoformat()
            })
            
            if not results:
                return f"No results found for query: {query}"
            
            return f"## Search Results for: {query}\n\nFound {len(all_docs)} relevant items:\n" + "\n---\n".join(results)
            
        except Exception as e:
            raise_if_budget_exceeded(e)
            logger.error(f"Search failed: {e}", exc_info=True)
            emit({
                "type": "tool_error",
                "tool": "search_codebase",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            return f"Search failed: {str(e)}"
    
    @tool(parse_docstring=True)
    def get_symbol_relationships(symbol_name: str, max_depth: int = 2) -> str:
        """Get relationships for a code symbol (class, function, module).
        
        Use this to understand how a symbol connects to other parts of the codebase:
        - What classes it inherits from or implements
        - What functions it calls or is called by
        - What modules depend on it
        
        Args:
            symbol_name: Name of the symbol to analyze (e.g., "AuthService", "login")
            max_depth: How many relationship levels to traverse (default 2)
        """
        emit({
            "type": "tool_start",
            "tool": "get_symbol_relationships",
            "input": symbol_name,
            "timestamp": datetime.now().isoformat()
        })
        
        if code_graph is None:
            # Phase 6: try unified DB fallback for relationships
            if _use_db_fallback:
                db_result = _get_unified_db_relationships(_udb_path, symbol_name, max_depth)
                if db_result:
                    emit({
                        "type": "tool_end",
                        "tool": "get_symbol_relationships",
                        "result_count": 1,
                        "timestamp": datetime.now().isoformat()
                    })
                    return db_result
            return "Code graph not available for relationship analysis"
        
        try:
            # Use GraphQueryService for O(1) resolution (SPEC-1)
            target_node = None
            matching_nodes = []
            if query_service:
                target_node = query_service.resolve_symbol(symbol_name)
                if target_node:
                    matching_nodes = [target_node]
            
            # Fallback: brute-force scan if service didn't find it
            if not target_node:
                for node_id in code_graph.nodes():
                    if symbol_name.lower() in node_id.lower():
                        matching_nodes.append(node_id)
                if matching_nodes:
                    target_node = min(matching_nodes, key=len)
            
            if not target_node:
                return f"Symbol '{symbol_name}' not found in code graph. Try using search_codebase first to find exact symbol names."
            
            # Use service for bounded traversal (SPEC-1)
            if query_service:
                rels = query_service.get_relationships(
                    target_node, direction='both',
                    max_depth=max_depth, max_results=50,
                )
                
                lines = [f"# Relationships for `{symbol_name}`\n"]
                lines.append(f"**Matched Node:** `{target_node}`")
                lines.append(f"**Total Related Nodes:** {len(rels)}\n")
                
                if len(matching_nodes) > 1:
                    lines.append(f"**Other Matching Nodes:** {', '.join(f'`{n}`' for n in matching_nodes[:10] if n != target_node)}\n")
                
                # Group by depth and direction
                outgoing = [r for r in rels if r.source_name != symbol_name or r.hop_distance > 0]
                incoming = [r for r in rels if r.target_name == target_node or
                           (r.source_name != target_node and
                            any(r.target_name == target_node for _ in [1]))]
                
                by_depth = {}
                for r in rels:
                    depth = r.hop_distance
                    if depth not in by_depth:
                        by_depth[depth] = []
                    by_depth[depth].append(r)
                
                for depth in sorted(by_depth.keys()):
                    depth_rels = by_depth[depth]
                    lines.append(f"\n## Depth {depth} Relationships")
                    for rel in depth_rels:
                        lines.append(f"- `{rel.source_name}` → `{rel.target_name}` [{rel.relationship_type}]")
                
                emit({
                    "type": "tool_end",
                    "tool": "get_symbol_relationships",
                    "result_count": len(rels),
                    "timestamp": datetime.now().isoformat()
                })
                
                return "\n".join(lines)
            
            # Legacy fallback: manual graph traversal
            
            # Get neighbors at different depths
            neighbors_by_depth = {}
            visited = {target_node}
            current_level = {target_node}
            
            for depth in range(1, max_depth + 1):
                next_level = set()
                for node in current_level:
                    for neighbor in code_graph.neighbors(node):
                        if neighbor not in visited:
                            if depth not in neighbors_by_depth:
                                neighbors_by_depth[depth] = []
                            neighbors_by_depth[depth].append({
                                'node': neighbor,
                                'from': node,
                                'edge_data': code_graph.get_edge_data(node, neighbor)
                            })
                            next_level.add(neighbor)
                            visited.add(neighbor)
                current_level = next_level
            
            # Also check incoming edges
            incoming = []
            for predecessor in code_graph.predecessors(target_node):
                edge_data = code_graph.get_edge_data(predecessor, target_node)
                incoming.append({
                    'node': predecessor,
                    'edge_data': edge_data
                })
            
            # Format comprehensive output (NO truncation)
            lines = [f"# Relationships for `{symbol_name}`\n"]
            lines.append(f"**Matched Node:** `{target_node}`")
            lines.append(f"**Total Related Nodes:** {len(visited) - 1}\n")
            
            if matching_nodes and len(matching_nodes) > 1:
                lines.append(f"**Other Matching Nodes:** {', '.join(f'`{n}`' for n in matching_nodes[:10] if n != target_node)}\n")
            
            # Outgoing relationships by depth
            for depth, neighbors in neighbors_by_depth.items():
                lines.append(f"\n## Depth {depth} Relationships (Outgoing)")
                for rel in neighbors:
                    edge_info = ""
                    if rel['edge_data']:
                        for key, data in rel['edge_data'].items():
                            if isinstance(data, dict):
                                rel_type = data.get('relationship_type', 'related')
                                edge_info = f" [{rel_type}]"
                    lines.append(f"- `{rel['from']}` → `{rel['node']}`{edge_info}")
            
            # Incoming relationships
            if incoming:
                lines.append(f"\n## Incoming Relationships (called by / used by)")
                for rel in incoming:
                    edge_info = ""
                    if rel['edge_data']:
                        for key, data in rel['edge_data'].items():
                            if isinstance(data, dict):
                                rel_type = data.get('relationship_type', 'related')
                                edge_info = f" [{rel_type}]"
                    lines.append(f"- `{rel['node']}` → `{target_node}`{edge_info}")
            
            emit({
                "type": "tool_end",
                "tool": "get_symbol_relationships",
                "result_count": len(visited) - 1,
                "timestamp": datetime.now().isoformat()
            })
            
            return "\n".join(lines)
            
        except Exception as e:
            logger.error(f"Graph analysis failed: {e}")
            return f"Relationship analysis failed: {str(e)}"
    
    @tool(parse_docstring=True)
    def search_graph(query: str, k: int = 5, include_neighbors: bool = True) -> str:
        """Search for code symbols and return them with their graph relationships.

        Combines FTS5 full-text search with graph traversal to return rich context:
        each matched symbol comes with its immediate neighbors (callers, callees,
        parent classes, implementations, etc.).

        Use this when you need to understand HOW a symbol fits into the codebase,
        not just WHAT it contains.  For pure content search, use search_codebase.

        Args:
            query: Search query (symbol name, concept, or keywords)
            k: Maximum number of primary symbols to return (default 5)
            include_neighbors: Whether to include 1-hop graph neighbors (default True)
        """
        emit({
            "type": "tool_start",
            "tool": "search_graph",
            "input": query,
            "timestamp": datetime.now().isoformat()
        })

        if query_service is None and code_graph is None:
            # Phase 6 compatibility fallback when no query service was provided.
            if _use_db_fallback:
                db_docs = _search_unified_db_fts(_udb_path, query, k=k)
                if db_docs:
                    sections = []
                    for i, doc in enumerate(db_docs[:k]):
                        sym_name = doc.metadata.get('symbol_name', '')
                        sym_type = doc.metadata.get('symbol_type', '')
                        rel_path = doc.metadata.get('rel_path', '')
                        start_line = doc.metadata.get('start_line', '')
                        end_line = doc.metadata.get('end_line', '')
                        content_preview = (doc.page_content or '')[:500]
                        if len(doc.page_content or '') > 500:
                            content_preview += "\n... (truncated)"
                        sections.append(
                            f"### [{i + 1}] `{sym_name}` ({sym_type})\n"
                            f"**File:** {rel_path}  **Lines:** {start_line}-{end_line}\n"
                            f"\n```\n{content_preview}\n```\n"
                            f"*(graph neighbors unavailable — unified DB mode)*"
                        )
                    emit({"type": "tool_end", "tool": "search_graph",
                          "result_count": len(sections),
                          "timestamp": datetime.now().isoformat()})
                    return f"## Graph Search: {query}\n\nFound {len(sections)} symbols (unified DB):\n\n" + "\n\n---\n\n".join(sections)
            return "Code graph not available for graph search."

        try:
            # Step 1: Find matching symbols via FTS5 or brute-force
            matched_docs: List[Document] = []
            if query_service is not None:
                svc_results = query_service.search(
                    query,
                    k=k,
                    exclude_types=DOC_SYMBOL_TYPES,
                )
                matched_docs = [
                    doc for result in svc_results
                    if (doc := _doc_from_symbol_result(result, 'graph_query')) is not None
                ]
            elif graph_text_index is not None and graph_text_index.is_open:
                matched_docs = graph_text_index.search_smart(
                    query, k=k, intent='symbol',
                    exclude_types=DOC_SYMBOL_TYPES,
                )
            if not matched_docs and code_graph is not None:
                matched_docs = _search_graph_by_text(code_graph, query, k=k)

            if not matched_docs:
                return f"No symbols found matching: {query}"

            # Step 2: For each match, gather graph neighbors
            sections: List[str] = []
            for i, doc in enumerate(matched_docs[:k]):
                sym_name = doc.metadata.get('symbol_name', '') or doc.metadata.get('name', '')
                sym_type = doc.metadata.get('symbol_type', '')
                rel_path = doc.metadata.get('rel_path', doc.metadata.get('source', ''))
                start_line = doc.metadata.get('start_line', '')
                end_line = doc.metadata.get('end_line', '')

                section_lines = [
                    f"### [{i + 1}] `{sym_name}` ({sym_type})",
                    f"**File:** {rel_path}  **Lines:** {start_line}-{end_line}",
                ]

                # Truncate content for summary (full content in search_codebase)
                content_preview = (doc.page_content or '')[:500]
                if len(doc.page_content or '') > 500:
                    content_preview += "\n... (truncated, use search_codebase for full)"
                section_lines.append(f"\n```\n{content_preview}\n```")

                if include_neighbors:
                    # Use GraphQueryService for O(1) resolution (SPEC-1)
                    node_id = doc.metadata.get('node_id') or None
                    if query_service:
                        node_id = node_id or query_service.resolve_symbol(sym_name, file_path=rel_path)
                    if not node_id and code_graph is not None:
                        node_id = _find_graph_node(code_graph, sym_name, rel_path)
                    if node_id:
                        neighbor_lines = []
                        if query_service is not None:
                            rels = query_service.get_relationships(
                                node_id,
                                direction='both',
                                max_depth=1,
                                max_results=8,
                            )
                            for rel in rels:
                                neighbor_lines.append(
                                    f"  - `{rel.source_name}` -> `{rel.target_name}` [{rel.relationship_type}]"
                                )
                        elif code_graph is not None:
                            neighbor_lines = _format_neighbors(code_graph, node_id)
                        if neighbor_lines:
                            section_lines.append("\n**Relationships:**")
                            section_lines.extend(neighbor_lines)

                sections.append("\n".join(section_lines))

            emit({
                "type": "tool_end",
                "tool": "search_graph",
                "result_count": len(sections),
                "timestamp": datetime.now().isoformat()
            })

            header = f"## Graph Search: {query}\n\nFound {len(sections)} symbols with relationships:\n"
            return header + "\n\n---\n\n".join(sections)

        except Exception as e:
            logger.error(f"search_graph failed: {e}", exc_info=True)
            return f"Graph search failed: {str(e)}"

    @tool(parse_docstring=True)
    def think(reflection: str) -> str:
        """Strategic reflection tool for analyzing findings and planning next steps.
        
        Use this to:
        - Analyze what you've learned so far
        - Identify gaps in your understanding
        - Plan your next research steps
        - Synthesize information from multiple sources
        - Decide if you have enough information to answer the question
        
        This makes your reasoning visible and helps organize research.
        
        Args:
            reflection: Your full analysis, observations, or reasoning
        """
        emit({
            "type": "thinking",
            "content": reflection,
            "timestamp": datetime.now().isoformat()
        })
        
        # Return full confirmation (the middleware handles this)
        return f"✓ Thinking recorded.\n\nReflection:\n{reflection}"

    # ================================================================
    # SPEC-5: Progressive Disclosure Tools
    # ================================================================
    # Cheap discovery tools (search_symbols, get_relationships_tool, search_docs)
    # + expensive detail tool (get_code).
    # Gated by DEEPWIKI_PROGRESSIVE_TOOLS=1 (off by default).

    @tool(parse_docstring=True)
    def search_symbols(query: str, k: int = 20, symbol_type: str = '', file_prefix: str = '') -> str:
        """Search for code symbols by name or keywords. Returns compact summaries (no source code).

        This is the primary discovery tool. Use it to find relevant classes, functions,
        and constants, then use get_code to read the ones you need.

        Args:
            query: Search query (symbol name, concept, or keywords)
            k: Maximum number of results (default 20)
            symbol_type: Optional filter by type: class, function, constant, interface, etc.
            file_prefix: Optional filter by file path prefix (e.g. 'src/auth')
        """
        emit({
            "type": "tool_start",
            "tool": "search_symbols",
            "input": query,
            "timestamp": datetime.now().isoformat()
        })

        try:
            results = []
            if symbol_type:
                requested_types = frozenset({symbol_type.lower()})
                sym_types = requested_types & PROGRESSIVE_SYMBOL_TYPES
                if not sym_types:
                    supported_types = ", ".join(sorted(PROGRESSIVE_SYMBOL_TYPES))
                    return (
                        f"Unsupported symbol_type '{symbol_type}'. "
                        f"Supported values: {supported_types}"
                    )
            else:
                sym_types = PROGRESSIVE_SYMBOL_TYPES
            path_prefix = file_prefix if file_prefix else None

            if query_service:
                svc_results = query_service.search(
                    query, k=k,
                    symbol_types=sym_types,
                    exclude_types=DOC_SYMBOL_TYPES,
                    path_prefix=path_prefix,
                )
                for r in svc_results:
                    # Extract one-line doc (first sentence of docstring)
                    one_line = ''
                    node_data: Dict[str, Any] = {}
                    if r.node_id and hasattr(query_service, 'get_node'):
                        node_data = query_service.get_node(r.node_id) or {}
                    if not node_data and r.node_id and code_graph is not None and r.node_id in code_graph:
                        node_data = code_graph.nodes.get(r.node_id, {}) or {}
                    doc = node_data.get('docstring', '') or ''
                    if doc:
                        first_line = doc.strip().split('\n')[0].strip()
                        if len(first_line) > 80:
                            first_line = first_line[:77] + '...'
                        one_line = first_line

                    results.append({
                        'name': r.symbol_name,
                        'kind': r.symbol_type,
                        'layer': r.layer,
                        'file': r.rel_path or r.file_path,
                        'refs': r.connections,
                        'doc': one_line,
                    })
            elif graph_text_index and graph_text_index.is_open:
                docs = graph_text_index.search_smart(query, k=k, intent='symbol',
                                                      symbol_types=sym_types,
                                                      exclude_types=DOC_SYMBOL_TYPES)
                for doc in docs:
                    m = doc.metadata
                    results.append({
                        'name': m.get('symbol_name', ''),
                        'kind': m.get('symbol_type', ''),
                        'layer': m.get('layer', ''),
                        'file': m.get('rel_path', m.get('source', '')),
                        'refs': 0,
                        'doc': '',
                    })
            elif _use_db_fallback:
                docs = _search_unified_db_fts(_udb_path, query, k=k)
                for doc in docs:
                    m = doc.metadata
                    st = m.get('symbol_type', '').lower()
                    if sym_types and st not in sym_types:
                        continue
                    rp = m.get('rel_path', m.get('source', ''))
                    if path_prefix and not rp.startswith(path_prefix):
                        continue
                    results.append({
                        'name': m.get('symbol_name', ''),
                        'kind': st,
                        'layer': '',
                        'file': rp,
                        'refs': 0,
                        'doc': '',
                    })
            else:
                return "No search index available. Use search_codebase instead."

            emit({
                "type": "tool_end",
                "tool": "search_symbols",
                "result_count": len(results),
                "timestamp": datetime.now().isoformat()
            })

            if not results:
                return f"No symbols found for: {query}"

            lines = [f"Found {len(results)} symbols for: {query}\n"]
            for i, r in enumerate(results):
                doc_str = f' — {r["doc"]}' if r['doc'] else ''
                layer_str = f' [{r["layer"]}]' if r['layer'] else ''
                lines.append(
                    f'{i+1}. `{r["name"]}` ({r["kind"]}{layer_str}) '
                    f'in {r["file"]} [{r["refs"]} refs]{doc_str}'
                )
            return _cap_tool_output('\n'.join(lines), 12_000)

        except Exception as e:
            logger.error(f"search_symbols failed: {e}", exc_info=True)
            return f"Symbol search failed: {str(e)}"

    # ----------------------------------------------------------------
    # Orphan FTS fallback — shared by get_relationships_tool
    # ----------------------------------------------------------------
    def _orphan_fts_fallback(
        node_id: str,
        graph: Any,
        fts_index: Any,
        emit_fn: Callable,
    ) -> Optional[str]:
        """Discover implicit string-based references for orphan container symbols.

        When a class/struct/trait/enum/interface has zero graph-edge
        relationships its method names may still be referenced as string
        literals in framework or RPC code (e.g. ``Event.on_startup``
        dispatched via ``emit("on_startup")``).

        Extracts child method/function names via ``defines`` edges and
        runs FTS5 text search for each name.  Returns a formatted result
        string if any hits are found, otherwise ``None``.
        """
        if graph is None or fts_index is None:
            return None
        if not (hasattr(fts_index, 'search') and hasattr(fts_index, 'is_open')):
            return None
        if not fts_index.is_open:
            return None

        node_data = graph.nodes.get(node_id, {})
        sym_type = (node_data.get('symbol_type') or '').lower()
        if sym_type not in CONTAINER_SYMBOL_TYPES:
            return None

        sym_name = node_data.get('symbol_name', '') or node_data.get('name', '')

        # Collect child method/function names via 'defines' edges
        method_names: List[str] = []
        for succ in graph.successors(node_id):
            # Check all edges between node_id → succ for a 'defines' relationship
            edge_data = graph.get_edge_data(node_id, succ)
            if edge_data is None:
                continue
            # MultiDiGraph returns {0: {...}, 1: {...}}, DiGraph returns {...}
            edges = edge_data.values() if isinstance(edge_data, dict) and all(
                isinstance(v, dict) for v in edge_data.values()
            ) else [edge_data]
            is_defines = any(
                e.get('relationship_type', '').lower() == 'defines'
                for e in edges
            )
            if not is_defines:
                continue

            succ_data = graph.nodes.get(succ, {})
            succ_type = (succ_data.get('symbol_type') or '').lower()
            if succ_type not in ('method', 'function'):
                continue
            name = succ_data.get('symbol_name', '') or succ_data.get('name', '')
            if name and not name.startswith('__'):
                method_names.append(name)

        if not method_names:
            return None

        logger.debug(
            f"[ORPHAN_FTS] {sym_type} '{sym_name}' has no graph rels, "
            f"searching FTS for child methods: {method_names[:8]}"
        )

        emit_fn({
            "type": "tool_start",
            "tool": "orphan_fts_fallback",
            "input": f"{sym_name} methods: {method_names[:8]}",
            "timestamp": datetime.now().isoformat(),
        })

        # FTS5 search for each method name — look for string-based references
        fts_filter_types = ARCHITECTURAL_SYMBOLS - frozenset({'macro'})
        hits: List[dict] = []
        seen_nodes: set = set()
        for method_name in method_names[:8]:  # Cap to avoid too many FTS queries
            try:
                docs = fts_index.search(
                    method_name, k=3,
                    symbol_types=fts_filter_types,
                )
            except Exception:
                continue
            for doc in docs:
                nid = doc.metadata.get('node_id', '')
                if not nid or nid == node_id or nid in seen_nodes:
                    continue
                seen_nodes.add(nid)
                ref_name = doc.metadata.get('symbol_name', '') or doc.metadata.get('name', '')
                ref_type = doc.metadata.get('symbol_type', '')
                ref_file = doc.metadata.get('rel_path', doc.metadata.get('source', ''))
                hits.append({
                    'method': method_name,
                    'ref_name': ref_name,
                    'ref_type': ref_type,
                    'ref_file': ref_file,
                })

        emit_fn({
            "type": "tool_end",
            "tool": "orphan_fts_fallback",
            "result_count": len(hits),
            "timestamp": datetime.now().isoformat(),
        })

        if not hits:
            return None

        lines = [
            f"`{sym_name}` ({sym_type}) has no direct graph relationships.",
            f"However, its methods are referenced as strings in {len(hits)} symbols:\n",
        ]
        for h in hits:
            lines.append(
                f'  \u26a1 `{h["method"]}` referenced in '
                f'`{h["ref_name"]}` ({h["ref_type"]}) \u2014 {h["ref_file"]}'
            )
        lines.append(
            f"\nTip: use get_code on these referencing symbols to see the full context."
        )
        return '\n'.join(lines)

    @tool(parse_docstring=True)
    def get_relationships_tool(symbol_name: str, direction: str = 'both', max_depth: int = 2) -> str:
        """Get relationships for a code symbol. Returns compact edge list (no source code).

        Use this after search_symbols to understand how a symbol connects to the codebase.

        Args:
            symbol_name: Name of the symbol to analyze (e.g. "AuthService", "login")
            direction: 'both', 'outgoing', or 'incoming'
            max_depth: How many hops to traverse (default 2)
        """
        emit({
            "type": "tool_start",
            "tool": "get_relationships",
            "input": symbol_name,
            "timestamp": datetime.now().isoformat()
        })

        if not query_service:
            if _use_db_fallback:
                result = _get_unified_db_relationships(
                    _active_udb if _active_udb is not None else _udb_path,
                    symbol_name,
                    max_depth=max_depth,
                    direction=direction,
                )
                if result:
                    emit({
                        "type": "tool_end",
                        "tool": "get_relationships",
                        "result_count": 1,
                        "timestamp": datetime.now().isoformat()
                    })
                    return result
            return "Code graph not available for relationship analysis"

        try:
            node_id, rels = query_service.resolve_and_traverse(
                symbol_name, direction=direction,
                max_depth=max_depth, max_results=50,
            )

            if not node_id:
                return f"Symbol '{symbol_name}' not found. Try search_symbols first."

            emit({
                "type": "tool_end",
                "tool": "get_relationships",
                "result_count": len(rels),
                "timestamp": datetime.now().isoformat()
            })

            if not rels:
                # === Orphan FTS fallback ===
                # Container types (class, struct, trait, enum, interface) may
                # have no graph edges but their method names can appear as
                # string literals in framework/RPC code. Extract child method
                # names and search FTS5 for string-based references.
                orphan_hits = _orphan_fts_fallback(
                    node_id, code_graph, graph_text_index, emit,
                )
                if orphan_hits:
                    return orphan_hits
                return f"`{symbol_name}` has no relationships within {max_depth} hops."

            lines = [f"Relationships for `{symbol_name}` (node: `{node_id}`):\n"]
            for r in rels:
                # Determine arrow direction relative to the root symbol:
                # If node_id is the source (or source_name matches), it's outgoing
                src_low = (r.source_name or '').lower()
                is_outgoing = (
                    r.source_name == node_id
                    or src_low == symbol_name.lower()
                    or symbol_name.lower() in src_low
                )
                if is_outgoing:
                    arrow, other, other_type = '→', r.target_name, r.target_type
                else:
                    arrow, other, other_type = '←', r.source_name, r.source_type
                hop_str = f' (hop {r.hop_distance})' if r.hop_distance > 1 else ''
                type_str = f' ({other_type})' if other_type else ''
                # Surface line-precise provenance (route/callsite anchors)
                # so the agent can trace contract consumption to the exact
                # source location rather than guessing.
                via_str = ''
                via_anchors = getattr(r, 'via', None)
                if via_anchors:
                    via_str = ' via ' + ', '.join(via_anchors)
                lines.append(
                    f'  {arrow} `{other}`{type_str} [{r.relationship_type}]{hop_str}{via_str}'
                )

            # If ALL rels are structural 'defines' edges, the container
            # only has child-containment links — also run orphan FTS to
            # discover implicit string-based references.
            if all(r.relationship_type.lower() == 'defines' for r in rels):
                orphan_hits = _orphan_fts_fallback(
                    node_id, code_graph, graph_text_index, emit,
                )
                if orphan_hits:
                    lines.append('')
                    lines.append(orphan_hits)

            return _cap_tool_output('\n'.join(lines), 12_000)

        except Exception as e:
            logger.error(f"get_relationships failed: {e}", exc_info=True)
            return f"Relationship analysis failed: {str(e)}"

    @tool(parse_docstring=True)
    def get_code(
        symbol_name: str = '',
        file_path: str = '',
        offset: int = 0,
        limit: int = 200,
        max_lines: int = 200,
    ) -> str:
        """Retrieve source code for a symbol or file path with optional line slicing.

        Call search_symbols, grep_indexed_code, or get_relationships_tool first,
        then read only the specific symbols or files you need.

        Args:
            symbol_name: Exact symbol name from search results (optional if file_path is given)
            file_path: Optional file path to disambiguate a symbol or read the file directly
            offset: 0-based starting line offset within the symbol/file (default 0)
            limit: Maximum number of lines to return (default 200, max 400)
            max_lines: Legacy alias for limit (default 200)
        """
        emit({
            "type": "tool_start",
            "tool": "get_code",
            "input": symbol_name or file_path,
            "timestamp": datetime.now().isoformat()
        })

        if not symbol_name and not file_path:
            return "Provide at least symbol_name or file_path."

        if code_graph is None:
            if _use_db_fallback:
                result = _get_code_from_unified_db(
                    _active_udb if _active_udb is not None else _udb_path,
                    symbol_name=symbol_name,
                    file_path=file_path,
                    offset=offset,
                    limit=limit,
                    max_lines=max_lines,
                )
                if result:
                    emit({
                        "type": "tool_end",
                        "tool": "get_code",
                        "result_count": 1,
                        "timestamp": datetime.now().isoformat()
                    })
                    return result
            return "Code graph not available"

        try:
            if file_path and not symbol_name:
                norm_fp = file_path.strip().replace('\\', '/').lstrip('/')
                matched_nodes = []
                for nid, ndata in code_graph.nodes(data=True):
                    rp = (ndata.get('rel_path') or ndata.get('file_path') or '').replace('\\', '/')
                    if rp == norm_fp or rp.endswith('/' + norm_fp):
                        matched_nodes.append((int(ndata.get('start_line') or 0), nid, ndata))
                if not matched_nodes:
                    return f"File '{file_path}' not found in code graph."
                matched_nodes.sort(key=lambda item: (item[0], item[1]))
                parts = []
                shown_rp = matched_nodes[0][2].get('rel_path') or norm_fp
                for _sl, _nid, ndata in matched_nodes:
                    sym_obj = ndata.get('symbol')
                    txt = (
                        getattr(sym_obj, 'source_text', None)
                        or ndata.get('content')
                        or ndata.get('source_text')
                        or ndata.get('docstring')
                        or ''
                    )
                    if str(txt).strip():
                        parts.append(str(txt).rstrip())
                combined = '\n\n'.join(parts)
                if not combined.strip():
                    return f"File `{shown_rp}` has no indexed source text."
                sliced, total, s_idx, e_idx, truncated = _slice_lines(
                    combined, offset=offset, limit=limit, max_lines=max_lines
                )
                header = f"### File: `{shown_rp}` (lines {s_idx}-{e_idx} of {total})\n"
                suffix = f"\n... (truncated; pass offset={e_idx} to read more)" if truncated else ''
                return _cap_tool_output(f"{header}\n```\n" + '\n'.join(sliced) + f"\n```{suffix}", 24_000)

            node_id = None
            if query_service:
                node_id = query_service.resolve_symbol(symbol_name, file_path=file_path)
            if not node_id:
                node_id = _find_graph_node(code_graph, symbol_name, rel_path=file_path)
            if not node_id:
                return f"Symbol '{symbol_name}' not found. Check the exact name from search_symbols."

            data = code_graph.nodes.get(node_id, {})
            if not data:
                return f"No data for node '{node_id}'"

            symbol_obj = data.get('symbol')
            if symbol_obj and hasattr(symbol_obj, 'source_text') and symbol_obj.source_text:
                content = symbol_obj.source_text
            else:
                content = (
                    data.get('content')
                    or data.get('source_text')
                    or data.get('docstring')
                    or ''
                )

            sym_name = data.get('symbol_name', '') or data.get('name', symbol_name)
            sym_type = (data.get('symbol_type') or '').lower()
            rel_path = data.get('rel_path', data.get('file_path', ''))
            start_line = data.get('start_line', '')
            end_line = data.get('end_line', '')

            if not content and graph_text_index is not None:
                try:
                    if hasattr(graph_text_index, 'get_by_node_id'):
                        fts_row = graph_text_index.get_by_node_id(node_id)
                        if fts_row:
                            content = fts_row.get('content') or fts_row.get('docstring') or ''
                except Exception:
                    pass

            emit({
                "type": "tool_end",
                "tool": "get_code",
                "result_count": 1,
                "timestamp": datetime.now().isoformat()
            })

            if not content:
                return (
                    f"### `{sym_name}` ({sym_type}) — {rel_path}\n\n"
                    f"Source code not available for this symbol "
                    f"(graph was built without code bodies).\n"
                    f"Tip: use get_relationships_tool to explore connections, "
                    f"or search_docs for documentation."
                )

            sliced, total, s_idx, e_idx, truncated = _slice_lines(
                content, offset=offset, limit=limit, max_lines=max_lines
            )
            loc = f":{start_line}-{end_line}" if start_line else ''
            range_note = f" [lines {s_idx}-{e_idx} of {total}]" if (offset or truncated) else ''
            header = f"### `{sym_name}` ({sym_type}) — {rel_path}{loc}{range_note}\n"
            code_block = '\n'.join(sliced)
            suffix = f"\n... (truncated at line {e_idx} of {total}; pass offset={e_idx} to continue)" if truncated else ''

            return _cap_tool_output(f"{header}\n```\n{code_block}\n```{suffix}", 24_000)

        except Exception as e:
            logger.error(f"get_code failed: {e}", exc_info=True)
            return f"Code retrieval failed: {str(e)}"

    @tool(parse_docstring=True)
    def search_docs(query: str, k: int = 8) -> str:
        """Search documentation, README, guides, schemas, and config files directly.

        Use this when the question involves project documentation, architecture guides,
        XML/YAML/JSON/properties configuration, or schemas.

        Args:
            query: Search query for documentation or configuration content
            k: Maximum number of document chunks to return (default 8)
        """
        emit({
            "type": "tool_start",
            "tool": "search_docs",
            "input": query,
            "timestamp": datetime.now().isoformat()
        })

        try:
            cap = max(1, min(int(k or 8), 20))
            docs: List[Document] = []

            db, should_close = _get_ro_db()
            if db is not None and hasattr(db, 'search_hybrid'):
                try:
                    embed_fn = getattr(retriever_stack, '_embed', None)
                    query_vec = embed_fn(query) if callable(embed_fn) else None
                    rows = db.search_hybrid(
                        query=query,
                        embedding=query_vec,
                        limit=cap,
                        fts_k=max(cap * 2, 16),
                        vec_k=max(cap * 2, 16),
                        is_doc=True,
                        allow_or_fallback=True,
                    )
                    for r in rows:
                        content = r.get('source_text') or r.get('docstring') or ''
                        if not str(content).strip():
                            continue
                        rel_path = r.get('rel_path') or r.get('file_name') or 'unknown'
                        docs.append(Document(
                            page_content=str(content),
                            metadata={'source': rel_path, 'rel_path': rel_path},
                        ))
                except Exception as exc:
                    raise_if_budget_exceeded(exc)
                    logger.warning("search_docs UnifiedDB query failed: %s", exc)
                finally:
                    if should_close:
                        try:
                            db.close()
                        except Exception:
                            pass

            if not docs and retriever_stack:
                try:
                    if hasattr(retriever_stack, 'search_docs_semantic'):
                        docs = list(retriever_stack.search_docs_semantic(query=query, k=cap))
                    else:
                        raw_docs = retriever_stack.search_repository(
                            query=query, k=min(cap * 3, 24), apply_expansion=False
                        )
                        filtered_docs = []
                        for d in raw_docs:
                            meta = getattr(d, 'metadata', {}) or {}
                            stype = str(meta.get('symbol_type', '')).lower()
                            if (
                                meta.get('is_doc')
                                or meta.get('is_documentation')
                                or stype in DOC_SYMBOL_TYPES
                                or stype.endswith(('_document', '_section', '_chunk'))
                            ):
                                filtered_docs.append(d)
                        docs = filtered_docs[:cap]
                except Exception as e:
                    raise_if_budget_exceeded(e)
                    logger.warning(f"search_docs retriever failed: {e}")

            emit({
                "type": "tool_end",
                "tool": "search_docs",
                "result_count": len(docs),
                "timestamp": datetime.now().isoformat()
            })

            if not docs:
                return f"No documentation found for: {query}"

            sections = []
            for i, doc in enumerate(docs[:cap]):
                source = doc.metadata.get('source', doc.metadata.get('rel_path', 'unknown'))
                snippet = str(doc.page_content or '')
                if len(snippet) > 3000:
                    snippet = snippet[:3000].rstrip() + "\n... [chunk truncated; use get_code(file_path=...) for full lines]"
                sections.append(f"### [{i+1}] {source}\n\n{snippet}")

            return _cap_tool_output(
                f"## Documentation: {query}\n\n" + "\n\n---\n\n".join(sections),
                14_000,
            )

        except Exception as e:
            raise_if_budget_exceeded(e)
            logger.error(f"search_docs failed: {e}", exc_info=True)
            return f"Documentation search failed: {str(e)}"

    @tool(parse_docstring=True)
    def search_wiki_pages(query: str, k: int = 6) -> str:
        """Full-text search across already-generated wiki documentation pages.

        Fast high-level architectural map before reading specific code symbols.

        Args:
            query: Search query for wiki pages (topic, feature, component, or term)
            k: Maximum number of wiki pages to return (default 6, max 12)
        """
        emit({
            "type": "tool_start",
            "tool": "search_wiki_pages",
            "input": query,
            "timestamp": datetime.now().isoformat(),
        })
        db, should_close = _get_ro_db()
        if db is None or not hasattr(db, 'search_wiki_pages'):
            return "Wiki pages FTS index is not available for this repository."
        try:
            cap = max(1, min(int(k or 6), 12))
            hits = db.search_wiki_pages(query, limit=cap)
            emit({
                "type": "tool_end",
                "tool": "search_wiki_pages",
                "result_count": len(hits),
                "timestamp": datetime.now().isoformat(),
            })
            if not hits:
                return f"No generated wiki pages matched: {query}"
            lines = [f"## Wiki Page Matches for: {query} ({len(hits)} hits)\n"]
            for i, h in enumerate(hits, 1):
                section = f" [{h['section']}]" if h.get('section') else ''
                snip = (h.get('snippet') or '').strip()
                lines.append(
                    f"{i}. **{h.get('title', h['page_path'])}**{section} "
                    f"— `{h['page_path']}` ({h.get('line_count', 0)} lines)"
                )
                if snip:
                    lines.append(f"   > {snip}")
            lines.append("\nTip: call `read_wiki_page(page_path=\"...\")` to read a page section.")
            return _cap_tool_output('\n'.join(lines), 10_000)
        except Exception as exc:
            logger.warning("search_wiki_pages failed: %s", exc)
            return f"Wiki page search failed: {exc}"
        finally:
            if should_close:
                try:
                    db.close()
                except Exception:
                    pass

    @tool(parse_docstring=True)
    def list_wiki_pages() -> str:
        """List all generated wiki pages grouped by section (repository table of contents)."""
        emit({
            "type": "tool_start",
            "tool": "list_wiki_pages",
            "input": "list",
            "timestamp": datetime.now().isoformat(),
        })
        db, should_close = _get_ro_db()
        if db is None or not hasattr(db, 'list_wiki_pages'):
            return "Wiki pages index is not available for this repository."
        try:
            pages = db.list_wiki_pages()
            emit({
                "type": "tool_end",
                "tool": "list_wiki_pages",
                "result_count": len(pages),
                "timestamp": datetime.now().isoformat(),
            })
            if not pages:
                return "No generated wiki pages are stored in this index yet."
            lines = [f"## Generated Wiki Pages ({len(pages)} total)\n"]
            current_section = None
            for p in pages:
                sec = p.get('section') or 'General'
                if sec != current_section:
                    current_section = sec
                    lines.append(f"\n### {sec}")
                lines.append(f"- `{p['page_path']}` — {p.get('title', '')} ({p.get('line_count', 0)} lines)")
            return _cap_tool_output('\n'.join(lines), 10_000)
        except Exception as exc:
            logger.warning("list_wiki_pages failed: %s", exc)
            return f"Listing wiki pages failed: {exc}"
        finally:
            if should_close:
                try:
                    db.close()
                except Exception:
                    pass

    @tool(parse_docstring=True)
    def read_wiki_page(page_path: str, offset: int = 0, limit: int = 200) -> str:
        """Read a generated markdown wiki page with 0-based line pagination.

        Args:
            page_path: Wiki page path (e.g. 'README.md' or 'section/page.md') from list_wiki_pages or search_wiki_pages
            offset: 0-based starting line offset (default 0)
            limit: Maximum number of lines to return (default 200, max 400)
        """
        emit({
            "type": "tool_start",
            "tool": "read_wiki_page",
            "input": page_path,
            "timestamp": datetime.now().isoformat(),
        })
        db, should_close = _get_ro_db()
        if db is None or not hasattr(db, 'get_wiki_page'):
            return "Wiki pages index is not available for this repository."
        try:
            page = db.get_wiki_page(page_path, offset=offset, limit=limit)
            emit({
                "type": "tool_end",
                "tool": "read_wiki_page",
                "result_count": 1 if page else 0,
                "timestamp": datetime.now().isoformat(),
            })
            if not page:
                return f"Wiki page '{page_path}' not found. Try list_wiki_pages first."
            header = (
                f"## {page['title']} (`{page['page_path']}`) "
                f"[lines {page['start_line']}-{page['end_line']} of {page['total_lines']}]\n\n"
            )
            suffix = (
                f"\n\n... (more lines remain; call read_wiki_page(page_path=\"{page['page_path']}\", offset={page['end_line']}) to continue)"
                if page.get('truncated')
                else ""
            )
            return _cap_tool_output(header + (page.get('content') or '') + suffix, 20_000)
        except Exception as exc:
            logger.warning("read_wiki_page failed: %s", exc)
            return f"Reading wiki page failed: {exc}"
        finally:
            if should_close:
                try:
                    db.close()
                except Exception:
                    pass

    @tool(parse_docstring=True)
    def grep_indexed_code(
        pattern: str,
        file_glob: str = '',
        case_sensitive: bool = False,
        max_matches: int = 30,
    ) -> str:
        """Regex or literal search across all indexed source and config text in UnifiedWikiDB.

        Useful when searching for exact identifiers, error strings, annotations, endpoints,
        or configuration keys across the indexed codebase without needing a disk clone.

        Args:
            pattern: Literal string or Python regex (max 200 chars)
            file_glob: Optional path/extension filter (e.g. '*.py', 'src/auth/*', '*.xml')
            case_sensitive: Whether match is case-sensitive (default False)
            max_matches: Maximum matching lines to return (default 30, max 100)
        """
        emit({
            "type": "tool_start",
            "tool": "grep_indexed_code",
            "input": pattern,
            "timestamp": datetime.now().isoformat(),
        })
        db, should_close = _get_ro_db()
        try:
            res: Optional[Dict[str, Any]] = None
            if db is not None and hasattr(db, 'grep_nodes'):
                res = db.grep_nodes(
                    pattern=pattern,
                    file_glob=file_glob,
                    case_sensitive=case_sensitive,
                    max_matches=max_matches,
                )
            elif code_graph is not None:
                raw = (pattern or '').strip()[:200]
                if not raw:
                    return "Provide a non-empty pattern."
                flags = 0 if case_sensitive else re.IGNORECASE
                try:
                    compiled = re.compile(raw, flags)
                except re.error:
                    compiled = re.compile(re.escape(raw), flags)
                cap = max(1, min(int(max_matches or 30), 100))
                matches = []
                norm_g = (file_glob or '').strip().replace('\\', '/').lstrip('/')
                for nid, data in code_graph.nodes(data=True):
                    rp = (data.get('rel_path') or data.get('file_path') or '').replace('\\', '/')
                    if norm_g and not fnmatch(rp, norm_g if '/' in norm_g else f'*{norm_g}'):
                        continue
                    text = data.get('content') or data.get('source_text') or ''
                    if not text or not compiled.search(text):
                        continue
                    base_line = max(1, int(data.get('start_line') or 1))
                    for idx, line in enumerate(text.splitlines()):
                        if compiled.search(line):
                            matches.append({
                                'rel_path': rp,
                                'symbol_name': data.get('symbol_name', ''),
                                'symbol_type': data.get('symbol_type', ''),
                                'line_number': base_line + idx,
                                'line_text': line.rstrip()[:220],
                            })
                            if len(matches) >= cap:
                                break
                    if len(matches) >= cap:
                        break
                res = {'matches': matches, 'truncated': len(matches) >= cap}
            else:
                return "Indexed code store is not available."

            if res.get('error'):
                return str(res['error'])

            matches = res.get('matches') or []
            emit({
                "type": "tool_end",
                "tool": "grep_indexed_code",
                "result_count": len(matches),
                "timestamp": datetime.now().isoformat(),
            })
            if not matches:
                scope_msg = f" matching `{file_glob}`" if file_glob else ""
                return f"No indexed matches found for `{pattern}`{scope_msg}."

            lines = [f"## Indexed Grep Matches for `{pattern}` ({len(matches)} shown)\n"]
            for m in matches:
                sym = f" [{m['symbol_name']}]" if m.get('symbol_name') else ""
                lines.append(f"- `{m['rel_path']}:{m['line_number']}`{sym}: `{m['line_text']}`")
            if res.get('truncated'):
                lines.append("\n... (match limit reached; narrow file_glob or pattern)")
            return _cap_tool_output('\n'.join(lines), 12_000)
        except Exception as exc:
            logger.warning("grep_indexed_code failed: %s", exc)
            return f"Indexed grep failed: {exc}"
        finally:
            if should_close and db is not None:
                try:
                    db.close()
                except Exception:
                    pass

    # ================================================================
    # SPEC-2: JQL Structured Query Tool
    # ================================================================

    @tool(parse_docstring=True)
    def query_graph(expression: str) -> str:
        """Execute a structured JQL query against the code graph.

        Use this for precise, multi-filter searches when you know what kind of
        symbol you're looking for. Combines type, layer, path, name, relationship,
        and connection count filters in a single expression.

        Syntax: field:value clauses separated by spaces (implicit AND).
        - type:class          — filter by symbol type (class, function, method, interface, etc.)
        - layer:core_type     — filter by architectural layer (core_type, public_api, entry_point, internal, infrastructure, constant)
        - file:src/auth/*     — filter by file path (glob patterns supported)
        - name:AuthService    — filter by symbol name (glob patterns supported)
        - text:authentication — full-text search across names, docstrings, code
        - related:"BaseClass" — filter to symbols connected to a specific symbol
        - dir:outgoing        — direction for related filter (outgoing, incoming, both)
        - has_rel:inheritance — filter to symbols with a specific relationship type.
          Common types: calls, inheritance, implementation, composition, aggregation,
          imports, exports, defines, contains, references, creates, instantiates,
          decorates, annotates, overrides, uses, uses_type, reads, writes,
          defines_body, specializes, captures, alias_of, assigns, returns, parameter.
          Aliases accepted: inherits→inheritance, extends→inheritance,
          implements→implementation, invokes→calls, composes→composition
        - connections:>10     — filter by connection count (>, <, >=, <=)
        - limit:30            — maximum number of results (default 20)

        Examples:
            type:class file:src/auth/*
            related:"AuthService" dir:outgoing has_rel:calls
            type:function connections:>5 limit:10
            layer:core_type text:handler

        Args:
            expression: JQL query expression with field:value clauses
        """
        emit({
            "type": "tool_start",
            "tool": "query_graph",
            "input": expression,
            "timestamp": datetime.now().isoformat()
        })

        try:
            if not query_service:
                return "Graph query service not available."

            results = query_service.query(expression)

            emit({
                "type": "tool_end",
                "tool": "query_graph",
                "result_count": len(results),
                "timestamp": datetime.now().isoformat()
            })

            if not results:
                return f"No symbols matched query: {expression}"

            lines = [f"## Query Results: `{expression}` ({len(results)} matches)\n"]
            for r in results:
                location = r.rel_path or r.file_path or '?'
                layer_tag = f" [{r.layer}]" if r.layer else ""
                conn_tag = f" ({r.connections} connections)" if r.connections else ""
                lines.append(
                    f"- **{r.symbol_name}** ({r.symbol_type}){layer_tag} "
                    f"— `{location}`{conn_tag}"
                )

            return '\n'.join(lines)

        except Exception as e:
            logger.error(f"query_graph failed: {e}", exc_info=True)
            return f"Query failed: {str(e)}"

    # ================================================================
    # Tool Selection: progressive parameter or env-flag gated
    # ================================================================
    if progressive is not None:
        _use_progressive = bool(progressive)
    else:
        _progressive = os.environ.get('DEEPWIKI_PROGRESSIVE_TOOLS', '').strip().lower()
        _use_progressive = _progressive in ('1', 'true', 'yes')

    if _use_progressive:
        logger.info("[RESEARCH_TOOLS] Using progressive disclosure tools (SPEC-5)")
        return [
            search_symbols,
            get_relationships_tool,
            get_code,
            search_docs,
            search_wiki_pages,
            list_wiki_pages,
            read_wiki_page,
            grep_indexed_code,
            query_graph,
            lookup_kv_entry,
            think,
        ]
    else:
        return [
            search_codebase,
            get_symbol_relationships,
            search_graph,
            think,
        ]
