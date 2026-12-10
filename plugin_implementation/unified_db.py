"""
Unified Wiki Database — Single SQLite DB for Graph + FTS5 + Vectors + Metadata

Consolidates 6–8 per-repo artifact files into a single .wiki.db:
- repo_nodes: all node metadata + source text (replaces docstore, pickle)
- repo_edges: all edges with weights/annotations (replaces pickle graph edges)
- repo_fts:   FTS5 virtual table for BM25-ranked text search (replaces .fts5.db + .bm25.sqlite)
- repo_vec:   sqlite-vec virtual table for KNN embeddings (replaces .faiss + .docstore.bin)
- clusters:   pre-computed macro/micro cluster assignments (Phase 3)
- wiki_meta:  build metadata, stats, feature flags

Feature-flagged via DEEPWIKI_UNIFIED_DB=1 (default 0).

Phase 1 scope:
- Schema creation with all tables/indexes
- Node/edge CRUD with batch operations
- from_networkx() bulk import from existing graph
- to_networkx() reconstruction for algorithm phase
- FTS5 search with BM25 ranking + path filtering
- sqlite-vec KNN search (gracefully degrades if extension unavailable)
- Hybrid RRF search combining FTS5 + vec
- Metadata storage
"""

import json
import logging
import math
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import networkx as nx

from .budget_errors import raise_if_budget_exceeded

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

# ---------------------------------------------------------------------------
# SQLite driver selection
# ---------------------------------------------------------------------------
# On macOS / official-site Python builds the stdlib ``sqlite3`` module is
# compiled *without* ``ENABLE_LOAD_EXTENSION``, which means sqlite-vec
# cannot be loaded.  ``pysqlite3`` (``pip install pysqlite3``) ships its
# own libsqlite3 built from source with extensions enabled — we prefer it
# when available so that vector search works locally on every platform.
# The two packages expose an identical DB-API 2.0 interface so the rest of
# the module works unchanged.
# ---------------------------------------------------------------------------
try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError:
    import sqlite3  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# UnifiedWikiDB is the only persistence layer. Kept as a module-level
# constant for backward compatibility with code paths that still imported
# the old feature flag — every call site behaves as if it is enabled.
# ---------------------------------------------------------------------------
UNIFIED_DB_ENABLED = True

# ---------------------------------------------------------------------------
# sqlite-vec availability (graceful degradation)
# ---------------------------------------------------------------------------
_SQLITE_VEC_AVAILABLE = False
try:
    import sqlite_vec  # type: ignore
    _SQLITE_VEC_AVAILABLE = True
except ImportError:
    logger.debug("sqlite-vec not installed — vector search disabled in UnifiedWikiDB")


def _serialize_float32_vec(vec: List[float]) -> bytes:
    """Serialize a list of floats to bytes for sqlite-vec insertion."""
    return struct.pack(f"{len(vec)}f", *vec)


def _deserialize_float32_vec(blob: Optional[bytes]) -> Optional[List[float]]:
    """Deserialize a packed float32 blob back into a Python ``list[float]``.

    Returns ``None`` for empty / malformed blobs so callers can treat
    "no embedding" uniformly.
    """
    if not blob:
        return None
    try:
        n = len(blob) // 4
        if n == 0:
            return None
        return list(struct.unpack(f"{n}f", blob))
    except struct.error:
        logger.debug("Failed to deserialize embedding blob (len=%d)", len(blob))
        return None


def _attach_score_norm(row: Dict[str, Any]) -> Dict[str, Any]:
    """Add a normalised BM25 score in ``[0, 1]`` to an FTS5 hit row.

    SQLite FTS5 ``rank`` (``bm25()``) is "more negative = better": strong
    matches land at e.g. -10, marginal hits near 0. We map it via the
    logistic ``1 / (1 + exp(rank))`` so better hits get a higher
    ``score_norm``. The previous mapping ``1 / (1 + |rank|)`` was
    non-monotone (it folded the sign of rank), making strong hits look
    weaker than mediocre ones and inverting any threshold/RRF that
    consumed ``score_norm``.

    Properties:
            - rank → -∞ ⇒ score_norm → 1.0  (best possible match)
      - rank =  0 ⇒ score_norm = 0.5   (no relevance)
      - rank → +∞ ⇒ score_norm → 0.0  (anti-match, theoretical)

        Floating-point saturation can produce exact ``1.0`` / ``0.0`` at
        extreme finite ranks. Missing, unparsable, or non-finite ranks fall
        back to ``0.0`` so downstream threshold/sort logic never sees NaN.

    Idempotent — a pre-attached ``score_norm`` is left untouched.
    """
    if "score_norm" in row and row["score_norm"] is not None:
        return row
    rank = row.get("fts_rank")
    if rank is None:
        row["score_norm"] = 0.0
        return row
    try:
        r = float(rank)
    except (TypeError, ValueError):
        row["score_norm"] = 0.0
        return row
    if not math.isfinite(r):
        row["score_norm"] = 0.0
        return row
    try:
        row["score_norm"] = 1.0 / (1.0 + math.exp(r))
    except OverflowError:
        # math.exp overflows for very large positive r → score → 0;
        # for very large negative r the expression underflows cleanly to 1.
        row["score_norm"] = 0.0 if r > 0 else 1.0
    return row


def _can_load_extensions() -> bool:
    """Check if the active sqlite3 driver supports loading extensions."""
    try:
        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        conn.close()
        return True
    except (AttributeError, sqlite3.OperationalError):
        return False


_EXTENSIONS_LOADABLE = _can_load_extensions()


# ═══════════════════════════════════════════════════════════════════════════
# Schema DDL
# ═══════════════════════════════════════════════════════════════════════════

_SCHEMA_NODES = """
CREATE TABLE IF NOT EXISTS repo_nodes (
    -- Identity
    node_id         TEXT PRIMARY KEY,

    -- Location
    rel_path        TEXT NOT NULL DEFAULT '',
    file_name       TEXT NOT NULL DEFAULT '',
    language        TEXT NOT NULL DEFAULT '',
    start_line      INTEGER DEFAULT 0,
    end_line        INTEGER DEFAULT 0,

    -- Symbol metadata
    symbol_name     TEXT NOT NULL DEFAULT '',
    symbol_type     TEXT NOT NULL DEFAULT '',
    parent_symbol   TEXT DEFAULT NULL,
    analysis_level  TEXT DEFAULT 'comprehensive',

    -- Content (replaces docstore.bin + docs.pkl)
    source_text     TEXT DEFAULT '',
    docstring       TEXT DEFAULT '',
    signature       TEXT DEFAULT '',
    parameters      TEXT DEFAULT '',
    return_type     TEXT DEFAULT '',

    -- Classification
    is_architectural INTEGER DEFAULT 0,
    is_doc           INTEGER DEFAULT 0,
    is_test          INTEGER DEFAULT 0,
    chunk_type       TEXT DEFAULT NULL,

    -- Clustering (Phase 3 — pre-populated as NULL)
    macro_cluster   INTEGER DEFAULT NULL,
    micro_cluster   INTEGER DEFAULT NULL,
    is_hub          INTEGER DEFAULT 0,
    hub_assignment  TEXT DEFAULT NULL,

    -- Timestamps
    indexed_at      TEXT DEFAULT (datetime('now'))
);
"""

_SCHEMA_NODES_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_nodes_path       ON repo_nodes(rel_path);
CREATE INDEX IF NOT EXISTS idx_nodes_name       ON repo_nodes(symbol_name);
CREATE INDEX IF NOT EXISTS idx_nodes_type       ON repo_nodes(symbol_type);
CREATE INDEX IF NOT EXISTS idx_nodes_lang       ON repo_nodes(language);
CREATE INDEX IF NOT EXISTS idx_nodes_parent     ON repo_nodes(parent_symbol);
CREATE INDEX IF NOT EXISTS idx_nodes_macro      ON repo_nodes(macro_cluster);
CREATE INDEX IF NOT EXISTS idx_nodes_micro      ON repo_nodes(macro_cluster, micro_cluster);
CREATE INDEX IF NOT EXISTS idx_nodes_arch       ON repo_nodes(is_architectural) WHERE is_architectural = 1;
CREATE INDEX IF NOT EXISTS idx_nodes_test       ON repo_nodes(is_test) WHERE is_test = 1;
CREATE INDEX IF NOT EXISTS idx_nodes_hub        ON repo_nodes(is_hub) WHERE is_hub = 1;
"""

_SCHEMA_EDGES = """
CREATE TABLE IF NOT EXISTS repo_edges (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id       TEXT NOT NULL,
    target_id       TEXT NOT NULL,

    -- Classification
    rel_type        TEXT NOT NULL DEFAULT '',
    edge_class      TEXT NOT NULL DEFAULT 'structural',
    analysis_level  TEXT DEFAULT 'comprehensive',

    -- Weight (Phase 2 — default 1.0)
    weight          REAL DEFAULT 1.0,
    raw_similarity  REAL DEFAULT NULL,

    -- Context
    source_file     TEXT DEFAULT '',
    target_file     TEXT DEFAULT '',
    language        TEXT DEFAULT '',
    annotations     TEXT DEFAULT '',

    -- Provenance
    created_by      TEXT DEFAULT 'ast',

    FOREIGN KEY (source_id) REFERENCES repo_nodes(node_id),
    FOREIGN KEY (target_id) REFERENCES repo_nodes(node_id)
);
"""

# Note: We deliberately do NOT add a UNIQUE constraint on (source_id, target_id, rel_type)
# because MultiDiGraph supports parallel edges (e.g. Rust parser emits duplicate DEFINES
# edges with different annotations — cross_file=True vs False).

_SCHEMA_EDGES_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_edges_source  ON repo_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target  ON repo_edges(target_id);
CREATE INDEX IF NOT EXISTS idx_edges_type    ON repo_edges(rel_type);
CREATE INDEX IF NOT EXISTS idx_edges_class   ON repo_edges(edge_class);
CREATE INDEX IF NOT EXISTS idx_edges_weight  ON repo_edges(weight);
"""

_SCHEMA_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS repo_fts USING fts5(
    node_id UNINDEXED,
    symbol_name,
    signature,
    docstring,
    source_text,
    tokenize='porter unicode61'
);
"""

_SCHEMA_IDENT_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS repo_ident_fts USING fts5(
    node_id UNINDEXED,
    symbol_name,
    name_tokens,
    rel_path,
    tokenize='porter unicode61'
);
"""

_SCHEMA_WIKI_PAGES = """
CREATE TABLE IF NOT EXISTS wiki_pages (
    page_path  TEXT PRIMARY KEY,
    title      TEXT DEFAULT '',
    section    TEXT DEFAULT '',
    content    TEXT DEFAULT '',
    line_count INTEGER DEFAULT 0
);
"""

_SCHEMA_WIKI_PAGES_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS wiki_pages_fts USING fts5(
    page_path UNINDEXED,
    title,
    section,
    path_tokens,
    content,
    tokenize='porter unicode61'
);
"""

_SCHEMA_META = """
CREATE TABLE IF NOT EXISTS wiki_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
);
"""

# sqlite-vec table — created only when the extension is available
_SCHEMA_VEC_TEMPLATE = """
CREATE VIRTUAL TABLE IF NOT EXISTS repo_vec USING vec0(
    node_id TEXT PRIMARY KEY,
    embedding float32[{dim}]
);
"""


# ═══════════════════════════════════════════════════════════════════════════
# Architectural symbols — shared with graph_builder
# ═══════════════════════════════════════════════════════════════════════════
try:
    from .constants import (
        ARCHITECTURAL_SYMBOLS,
        DOC_SYMBOL_TYPES,
        SYNTHETIC_EDGE_CLASSES,
        is_test_path,
    )
except ImportError:
    ARCHITECTURAL_SYMBOLS = {
        'class', 'interface', 'struct', 'enum', 'trait',
        'function', 'constant', 'macro',
        'module_doc', 'file_doc',
    }
    DOC_SYMBOL_TYPES = {'module_doc', 'file_doc'}
    SYNTHETIC_EDGE_CLASSES = frozenset({
        'directory', 'lexical', 'semantic', 'doc', 'bridge',
    })

    def is_test_path(rel_path: str) -> bool:  # noqa: D103
        return False

# WAL bounds (large repositories). The WAL is kept small by committing and
# truncating it between bulk writes instead of letting one transaction grow it.
_WAL_SIZE_LIMIT_BYTES = 64 * 1024 * 1024
# populate_embeddings reads nodes in keyset pages of this many rows (rounded
# down to a multiple of the embed batch so batch boundaries stay the same).
_EMBED_PAGE_ROWS = 1024
# ...and truncates the WAL every this many committed pages (or sooner once it
# exceeds _WAL_SIZE_LIMIT_BYTES).
_EMBED_CHECKPOINT_EVERY_PAGES = 8
# Row count per committed chunk for the other bulk rewrites (FTS rebuild,
# edge rewrite, cluster assignment).
_BULK_ROWS = 5000
# Maximum candidate rows for indexed in-memory L2 vector search before falling
# back to sqlite-vec global KNN.
_SCOPED_VEC_SCAN_LIMIT = 2000
# Maximum character length per node passed to embedding APIs (prevents
# oversized nodes from failing an entire embedding batch).
_MAX_EMBED_TEXT_CHARS = int(os.getenv("DEEPWIKI_MAX_EMBED_CHARS", "24000"))

_FTS_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "what", "where", "which", "who", "why", "with",
})

_CAMEL_BOUNDARY_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_NON_ALNUM_SEP_RE = re.compile(r"[._/\-]+")


def _split_identifier_tokens(text: str, extra: str = "") -> str:
    """Split camelCase/PascalCase/snake_case identifiers and paths into FTS tokens."""
    combined = f"{text or ''} {extra or ''}".strip()
    if not combined:
        return ""
    s = _NON_ALNUM_SEP_RE.sub(" ", combined)
    s = _CAMEL_BOUNDARY_RE_1.sub(r"\1 \2", s)
    s = _CAMEL_BOUNDARY_RE_2.sub(r"\1 \2", s)
    tokens: List[str] = []
    seen: Set[str] = set()
    for tok in s.split():
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            tokens.append(tok)
    return " ".join(tokens)


def _sanitize_fts5_query(query: str) -> str:
    """Sanitize a raw query string into safe double-quoted FTS5 tokens."""
    if not query:
        return ""
    tokens = re.findall(r"\w+\*?", query, re.UNICODE)[:16]
    if not tokens:
        return ""
    parts: List[str] = []
    for tok in tokens:
        if tok.endswith("*") and len(tok) > 1:
            parts.append(f'"{tok[:-1]}"*')
        else:
            parts.append(f'"{tok}"')
    return " ".join(parts)


def _build_fts5_or_query(query: str) -> str:
    """Build a lenient FTS5 OR fallback query with stop-word filtering & camelCase split."""
    if not query:
        return ""
    raw_tokens = re.findall(r"\w+\*?", query, re.UNICODE)[:16]
    if not raw_tokens:
        return ""
    filtered = [t for t in raw_tokens if t.rstrip("*").lower() not in _FTS_STOP_WORDS]
    base_tokens = filtered if filtered else raw_tokens

    expanded: List[str] = []
    seen: Set[str] = set()
    for tok in base_tokens:
        bare = tok.rstrip("*")
        is_prefix = tok.endswith("*") and len(tok) > 1
        key = bare.lower() + ("*" if is_prefix else "")
        if key not in seen:
            seen.add(key)
            expanded.append(f'"{bare}"*' if is_prefix else f'"{bare}"')
        split_parts = _split_identifier_tokens(bare).split()
        if len(split_parts) > 1:
            for part in split_parts:
                pkey = part.lower()
                if len(part) >= 2 and pkey not in _FTS_STOP_WORDS and pkey not in seen:
                    seen.add(pkey)
                    expanded.append(f'"{part}"')
        if len(expanded) >= 24:
            break
    return " OR ".join(expanded)


def _normalize_file_glob(file_glob: str) -> str:
    """Normalize a path glob for SQLite ``GLOB`` matching on ``rel_path``."""
    g = (file_glob or "").strip().replace("\\", "/")
    if not g:
        return ""
    while g.startswith("./"):
        g = g[2:]
    g = g.lstrip("/")
    if not any(ch in g for ch in ("*", "?", "[")):
        return f"*{g}*"
    if "/" not in g and not g.startswith("*"):
        return f"*{g}"
    return g


def _path_prefix_bounds(path_prefix: str) -> Optional[Tuple[str, str]]:
    """Return ``(lo, hi)`` B-tree range bounds for a directory path prefix.

    Returns ``None`` when *path_prefix* contains glob syntax other than a
    trailing ``/*`` so callers can fall back to ``GLOB``.
    """
    if not path_prefix:
        return None
    if path_prefix.endswith("*"):
        if not path_prefix.endswith("/*"):
            return None
        prefix = path_prefix[:-2]
    else:
        prefix = path_prefix
    prefix = prefix.rstrip("/")
    if not prefix or any(ch in prefix for ch in ("*", "?", "[")):
        return None
    return (prefix + "/", prefix + "0")

# Legacy symbol types used by graph_builder (pre-constants.py centralization)
# These coexist with the *_document types in DOC_SYMBOL_TYPES from constants.py
_LEGACY_DOC_TYPES = {'module_doc', 'file_doc'}


def _is_doc_symbol(symbol_type: str) -> bool:
    """Check if symbol_type is a documentation type (handles legacy + new types)."""
    return (
        symbol_type in DOC_SYMBOL_TYPES
        or symbol_type in _LEGACY_DOC_TYPES
        or symbol_type.endswith('_document')
        or symbol_type.endswith('_section')
        or symbol_type.endswith('_chunk')
    )


class UnifiedWikiDB:
    """Single SQLite database combining graph, FTS5, vectors, and metadata.

    Wraps one ``sqlite3.Connection`` with optional ``sqlite-vec``.
    Provides typed methods for CRUD, search, graph I/O, and metadata.

    Usage::

        db = UnifiedWikiDB("/data/wiki_builder/cache/abc123.wiki.db")
        db.from_networkx(graph)          # bulk import nodes + edges
        db.upsert_embedding(node_id, embedding_vector)
        results = db.search_hybrid("authentication", embedding, k=20)
        db.close()
    """

    # ------------------------------------------------------------------
    # Construction / connection
    # ------------------------------------------------------------------

    def __init__(
        self,
        db_path: Union[str, Path],
        embedding_dim: int = 1536,
        *,
        readonly: bool = False,
    ):
        """
        Args:
            db_path: Path to the ``.wiki.db`` file. Created if missing.
            embedding_dim: Dimension for the ``repo_vec`` table (1536 for
                platform embeddings, 384 for local MiniLM fallback).
            readonly: Open in read-only mode (``file:{path}?mode=ro``).
        """
        self.db_path = Path(db_path)
        self.embedding_dim = embedding_dim
        self._readonly = readonly
        self._vec_available = False
        self._fts_extended_cache: Optional[bool] = None

        if readonly:
            uri = f"file:{self.db_path}?mode=ro"
            self.conn = sqlite3.connect(
                uri, uri=True, check_same_thread=False,
            )
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(
                str(self.db_path), check_same_thread=False,
            )

        self.conn.row_factory = sqlite3.Row  # dict-like rows
        if not readonly:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute(f"PRAGMA journal_size_limit={_WAL_SIZE_LIMIT_BYTES}")
        self.conn.execute("PRAGMA cache_size=-65536")   # 64 MB
        self.conn.execute("PRAGMA mmap_size=268435456")  # 256 MB
        self.conn.execute("PRAGMA foreign_keys=ON")

        self._load_extensions()
        if not readonly:
            self._create_schema()

        logger.info(
            "UnifiedWikiDB opened: %s (vec=%s, dim=%d, readonly=%s)",
            self.db_path, self._vec_available, self.embedding_dim, readonly,
        )

    def _load_extensions(self) -> None:
        """Try to load sqlite-vec. Non-fatal if unavailable."""
        if not _SQLITE_VEC_AVAILABLE or not _EXTENSIONS_LOADABLE:
            logger.debug(
                "sqlite-vec not loadable (installed=%s, extensions=%s)",
                _SQLITE_VEC_AVAILABLE, _EXTENSIONS_LOADABLE,
            )
            return
        try:
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)
            self._vec_available = True
            logger.debug("sqlite-vec loaded successfully")
        except Exception as exc:
            logger.warning("Failed to load sqlite-vec: %s", exc)

    def _create_schema(self) -> None:
        """Create all tables and indexes (idempotent)."""
        cur = self.conn.cursor()
        cur.executescript(_SCHEMA_NODES)
        self._migrate_schema()          # add missing columns before indexes
        cur.executescript(_SCHEMA_NODES_INDEXES)
        cur.executescript(_SCHEMA_EDGES)
        cur.executescript(_SCHEMA_EDGES_INDEXES)
        cur.executescript(_SCHEMA_FTS5)
        cur.executescript(_SCHEMA_IDENT_FTS5)
        cur.executescript(_SCHEMA_WIKI_PAGES)
        cur.executescript(_SCHEMA_WIKI_PAGES_FTS5)
        cur.executescript(_SCHEMA_META)

        if self._vec_available:
            try:
                cur.executescript(
                    _SCHEMA_VEC_TEMPLATE.format(dim=self.embedding_dim)
                )
            except Exception as exc:
                logger.warning("Failed to create repo_vec table: %s", exc)
                self._vec_available = False

        self.conn.commit()

    def _table_exists(self, table_name: str) -> bool:
        """Check whether a table or virtual table exists (safe in readonly mode)."""
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None

    def _has_extended_repo_fts(self) -> bool:
        """Return True if ``repo_fts`` uses the 7-column schema (``name_tokens``, ``rel_path``)."""
        if self._fts_extended_cache is not None:
            return self._fts_extended_cache
        try:
            cols = {
                row[1]
                for row in self.conn.execute("PRAGMA table_info(repo_fts)").fetchall()
            }
            self._fts_extended_cache = ("name_tokens" in cols and "rel_path" in cols)
        except sqlite3.OperationalError:
            self._fts_extended_cache = False
        return self._fts_extended_cache

    # ------------------------------------------------------------------
    # Schema migrations — add columns missing from older DBs
    # ------------------------------------------------------------------

    def _migrate_schema(self) -> None:
        """Apply incremental schema migrations for pre-existing DBs."""
        existing = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(repo_nodes)").fetchall()
        }

        if "is_test" not in existing:
            logger.info("Migrating repo_nodes: adding is_test column")
            self.conn.execute(
                "ALTER TABLE repo_nodes ADD COLUMN is_test INTEGER DEFAULT 0"
            )
            self._backfill_is_test()
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nodes_test "
                "ON repo_nodes(is_test) WHERE is_test = 1"
            )
            self.conn.commit()
        else:
            # Column exists but may have stale values (added before backfill).
            # Check for nodes in test paths that are still is_test=0.
            stale = self.conn.execute(
                "SELECT count(*) FROM repo_nodes "
                "WHERE is_test = 0 AND ("
                "  rel_path GLOB 'test/*' OR rel_path GLOB 'tests/*' "
                "  OR rel_path GLOB '*/test/*' OR rel_path GLOB '*/tests/*'"
                ")"
            ).fetchone()[0]
            if stale > 0:
                logger.info(
                    "Found %d nodes in test paths with stale is_test=0, re-running backfill",
                    stale,
                )
                self._backfill_is_test()
                self.conn.commit()

    def _backfill_is_test(self) -> None:
        """Set ``is_test = 1`` for all nodes whose ``rel_path`` matches test heuristics."""
        rows = self.conn.execute(
            "SELECT node_id, rel_path FROM repo_nodes"
        ).fetchall()
        if not rows:
            return
        updates = [
            (r["node_id"],)
            for r in rows
            if is_test_path(r["rel_path"] or "")
        ]
        if updates:
            self.conn.executemany(
                "UPDATE repo_nodes SET is_test = 1 WHERE node_id = ?",
                updates,
            )
            logger.info(
                "Backfilled is_test=1 for %d / %d nodes",
                len(updates), len(rows),
            )

    # ------------------------------------------------------------------
    # Context manager / cleanup
    # ------------------------------------------------------------------

    def checkpoint_wal(self) -> None:
        """Copy the WAL into the DB file and truncate it (best effort).

        Called after bulk writes so the WAL does not keep the size of the
        largest transaction on disk. Must not run while a read cursor is
        open on this connection.
        """
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        except Exception as exc:
            logger.debug("wal_checkpoint(TRUNCATE) failed for %s: %s", self.db_path, exc)

    def _wal_size_bytes(self) -> int:
        try:
            return os.path.getsize(f"{self.db_path}-wal")
        except OSError:
            return 0

    def close(self) -> None:
        if self.conn:
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception:
                pass
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    # ══════════════════════════════════════════════════════════════════
    # NODE operations
    # ══════════════════════════════════════════════════════════════════

    def upsert_node(self, node_id: str, **attrs) -> None:
        """Insert or replace a single node."""
        self._upsert_nodes_batch([{"node_id": node_id, **attrs}])

    def upsert_nodes_batch(self, nodes: List[Dict[str, Any]]) -> None:
        """Bulk upsert nodes. Each dict must contain ``node_id``."""
        self._upsert_nodes_batch(nodes)

    def _upsert_nodes_batch(self, nodes: List[Dict[str, Any]]) -> None:
        """Internal bulk upsert using INSERT OR REPLACE."""
        if not nodes:
            return

        sql = """
        INSERT OR REPLACE INTO repo_nodes (
            node_id, rel_path, file_name, language,
            start_line, end_line,
            symbol_name, symbol_type, parent_symbol, analysis_level,
            source_text, docstring, signature, parameters, return_type,
            is_architectural, is_doc, is_test, chunk_type,
            macro_cluster, micro_cluster, is_hub, hub_assignment
        ) VALUES (
            :node_id, :rel_path, :file_name, :language,
            :start_line, :end_line,
            :symbol_name, :symbol_type, :parent_symbol, :analysis_level,
            :source_text, :docstring, :signature, :parameters, :return_type,
            :is_architectural, :is_doc, :is_test, :chunk_type,
            :macro_cluster, :micro_cluster, :is_hub, :hub_assignment
        )
        """

        rows = []
        for n in nodes:
            symbol_type = n.get("symbol_type", "")
            # Normalize SymbolType enum
            if hasattr(symbol_type, "value"):
                symbol_type = symbol_type.value
            symbol_type = str(symbol_type).lower()

            is_arch = 1 if (symbol_type in ARCHITECTURAL_SYMBOLS or symbol_type in _LEGACY_DOC_TYPES or _is_doc_symbol(symbol_type)) else 0
            is_doc = 1 if _is_doc_symbol(symbol_type) else 0

            rel_path = n.get("rel_path", "")
            is_test = 1 if is_test_path(rel_path) else 0

            # parameters can be a list — serialize to JSON
            params = n.get("parameters", "")
            if isinstance(params, (list, tuple)):
                params = json.dumps(params)

            rows.append({
                "node_id":         n["node_id"],
                "rel_path":        rel_path,
                "file_name":       n.get("file_name", ""),
                "language":        n.get("language", ""),
                "start_line":      n.get("start_line", 0),
                "end_line":        n.get("end_line", 0),
                "symbol_name":     n.get("symbol_name", ""),
                "symbol_type":     symbol_type,
                "parent_symbol":   n.get("parent_symbol"),
                "analysis_level":  n.get("analysis_level", "comprehensive"),
                "source_text":     n.get("source_text", ""),
                "docstring":       n.get("docstring", ""),
                "signature":       n.get("signature", ""),
                "parameters":      params,
                "return_type":     n.get("return_type", ""),
                "is_architectural": is_arch,
                "is_doc":          is_doc,
                "is_test":         is_test,
                "chunk_type":      n.get("chunk_type"),
                "macro_cluster":   n.get("macro_cluster"),
                "micro_cluster":   n.get("micro_cluster"),
                "is_hub":          n.get("is_hub", 0),
                "hub_assignment":  n.get("hub_assignment"),
            })

        self.conn.executemany(sql, rows)

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Fetch one node by ID. Returns dict or None."""
        row = self.conn.execute(
            "SELECT * FROM repo_nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_nodes_by_ids(self, node_ids: List[str]) -> List[Dict[str, Any]]:
        """Fetch multiple nodes by ID in one query."""
        if not node_ids:
            return []
        placeholders = ",".join("?" for _ in node_ids)
        rows = self.conn.execute(
            f"SELECT * FROM repo_nodes WHERE node_id IN ({placeholders})",
            node_ids,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_rel_paths_for_ids(self, node_ids: Sequence[str]) -> Dict[str, str]:
        """Batch-fetch ``rel_path`` for *node_ids* (missing IDs omitted)."""
        if not node_ids:
            return {}
        unique_ids = list(dict.fromkeys(node_ids))
        out: Dict[str, str] = {}
        chunk_size = 500
        for i in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT node_id, rel_path FROM repo_nodes WHERE node_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for row in rows:
                out[row["node_id"]] = row["rel_path"] or ""
        return out

    def get_nodes_by_path_prefix(self, prefix: str, limit: int = 500) -> List[Dict[str, Any]]:
        """Get nodes whose ``rel_path`` starts with *prefix* (B-tree GLOB)."""
        rows = self.conn.execute(
            "SELECT * FROM repo_nodes WHERE rel_path GLOB ? LIMIT ?",
            (prefix + "*", limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_nodes_by_cluster(
        self, macro: int, micro: Optional[int] = None, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """Get all nodes in a macro (optionally micro) cluster."""
        if micro is not None:
            rows = self.conn.execute(
                "SELECT * FROM repo_nodes WHERE macro_cluster = ? AND micro_cluster = ? LIMIT ?",
                (macro, micro, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM repo_nodes WHERE macro_cluster = ? LIMIT ?",
                (macro, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_architectural_nodes(self, limit: int = 5000) -> List[Dict[str, Any]]:
        """Get all architectural-level nodes (classes, functions, etc.)."""
        rows = self.conn.execute(
            "SELECT * FROM repo_nodes WHERE is_architectural = 1 LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def node_count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM repo_nodes").fetchone()[0]

    def get_file_nodes(
        self, file_path: str, limit: int = 500
    ) -> List[Dict[str, Any]]:
        """Fetch nodes belonging to a relative file path (exact first, then suffix match)."""
        norm = (file_path or "").strip().replace("\\", "/").lstrip("/")
        if not norm:
            return []
        rows = self.conn.execute(
            "SELECT * FROM repo_nodes WHERE rel_path = ? "
            "ORDER BY start_line ASC, end_line ASC, node_id ASC LIMIT ?",
            (norm, limit),
        ).fetchall()
        if rows:
            return [dict(r) for r in rows]

        rows = self.conn.execute(
            "SELECT * FROM repo_nodes WHERE LOWER(rel_path) = LOWER(?) "
            "ORDER BY start_line ASC, end_line ASC, node_id ASC LIMIT ?",
            (norm, limit),
        ).fetchall()
        if rows:
            return [dict(r) for r in rows]

        rows = self.conn.execute(
            "SELECT * FROM repo_nodes WHERE rel_path GLOB ? "
            "ORDER BY length(rel_path) ASC, start_line ASC, end_line ASC LIMIT ?",
            (f"*/{norm}", limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def grep_nodes(
        self,
        pattern: str,
        file_glob: str = "",
        case_sensitive: bool = False,
        max_matches: int = 30,
        max_rows_scanned: int = 50_000,
    ) -> Dict[str, Any]:
        """Bounded literal/regex grep over ``repo_nodes.source_text`` without disk checkout."""
        raw = (pattern or "").strip()
        if not raw:
            return {"matches": [], "scanned_rows": 0, "truncated": False, "error": "Empty pattern"}
        if len(raw) > 200:
            raw = raw[:200]

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            compiled = re.compile(raw, flags)
        except re.error:
            compiled = re.compile(re.escape(raw), flags)

        limit = max(1, min(int(max_matches or 30), 100))
        norm_glob = _normalize_file_glob(file_glob)

        conds = ["source_text IS NOT NULL AND source_text != ''"]
        params: List[Any] = []
        if norm_glob:
            conds.append("rel_path GLOB ?")
            params.append(norm_glob)

        sql = (
            "SELECT node_id, rel_path, symbol_name, symbol_type, start_line, source_text "
            f"FROM repo_nodes WHERE {' AND '.join(conds)} ORDER BY rel_path, start_line"
        )

        matches: List[Dict[str, Any]] = []
        seen_locations: Set[Tuple[str, int, str]] = set()
        scanned = 0
        truncated = False
        cur = self.conn.execute(sql, params)
        try:
            while True:
                batch = cur.fetchmany(500)
                if not batch:
                    break
                for row in batch:
                    scanned += 1
                    if scanned > max_rows_scanned:
                        truncated = True
                        break
                    text = row["source_text"] or ""
                    if not compiled.search(text):
                        continue
                    rel_path = row["rel_path"] or ""
                    base_line = int(row["start_line"] or 1)
                    if base_line < 1:
                        base_line = 1
                    for idx, line in enumerate(text.splitlines()):
                        if compiled.search(line):
                            abs_line = base_line + idx
                            loc_key = (rel_path, abs_line, line.strip()[:120])
                            if loc_key in seen_locations:
                                continue
                            seen_locations.add(loc_key)
                            matches.append({
                                "node_id": row["node_id"],
                                "rel_path": rel_path,
                                "symbol_name": row["symbol_name"] or "",
                                "symbol_type": row["symbol_type"] or "",
                                "line_number": abs_line,
                                "line_text": line.rstrip()[:220],
                            })
                            if len(matches) >= limit:
                                truncated = True
                                break
                    if len(matches) >= limit:
                        break
                if truncated:
                    break
        finally:
            cur.close()

        return {
            "matches": matches,
            "scanned_rows": scanned,
            "truncated": truncated,
        }

    # ══════════════════════════════════════════════════════════════════
    # EDGE operations
    # ══════════════════════════════════════════════════════════════════

    def upsert_edge(self, source_id: str, target_id: str, rel_type: str, **attrs) -> None:
        """Insert a single edge."""
        self._upsert_edges_batch([{
            "source_id": source_id,
            "target_id": target_id,
            "rel_type": rel_type,
            **attrs,
        }])

    def upsert_edges_batch(self, edges: List[Dict[str, Any]]) -> None:
        """Bulk insert edges."""
        self._upsert_edges_batch(edges)

    def _upsert_edges_batch(self, edges: List[Dict[str, Any]]) -> None:
        if not edges:
            return

        sql = """
        INSERT INTO repo_edges (
            source_id, target_id, rel_type, edge_class, analysis_level,
            weight, raw_similarity,
            source_file, target_file, language, annotations, created_by
        ) VALUES (
            :source_id, :target_id, :rel_type, :edge_class, :analysis_level,
            :weight, :raw_similarity,
            :source_file, :target_file, :language, :annotations, :created_by
        )
        """

        rows = []
        for e in edges:
            annotations = e.get("annotations", "")
            if isinstance(annotations, dict):
                annotations = json.dumps(annotations)

            rows.append({
                "source_id":      e["source_id"],
                "target_id":      e["target_id"],
                "rel_type":       e.get("rel_type", ""),
                "edge_class":     e.get("edge_class", "structural"),
                "analysis_level": e.get("analysis_level", "comprehensive"),
                "weight":         e.get("weight", 1.0),
                "raw_similarity": e.get("raw_similarity"),
                "source_file":    e.get("source_file", ""),
                "target_file":    e.get("target_file", ""),
                "language":       e.get("language", ""),
                "annotations":    annotations,
                "created_by":     e.get("created_by", "ast"),
            })

        self.conn.executemany(sql, rows)

    def get_edges_from(
        self,
        node_id: str,
        rel_types: Optional[List[str]] = None,
        exclude_synthetic: bool = False,
    ) -> List[Dict[str, Any]]:
        """Get outgoing edges from a node, optionally filtered by type and edge class."""
        conditions = ["source_id = ?"]
        params: List[Any] = [node_id]
        if rel_types:
            placeholders = ",".join("?" * len(rel_types))
            conditions.append(f"rel_type IN ({placeholders})")
            params.extend(rel_types)
        if exclude_synthetic:
            synth = sorted(SYNTHETIC_EDGE_CLASSES)
            placeholders = ",".join("?" * len(synth))
            conditions.append(f"COALESCE(edge_class, 'structural') NOT IN ({placeholders})")
            params.extend(synth)
        rows = self.conn.execute(
            f"SELECT * FROM repo_edges WHERE {' AND '.join(conditions)}",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_edges_to(
        self,
        node_id: str,
        rel_types: Optional[List[str]] = None,
        exclude_synthetic: bool = False,
    ) -> List[Dict[str, Any]]:
        """Get incoming edges to a node, optionally filtered by type and edge class."""
        conditions = ["target_id = ?"]
        params: List[Any] = [node_id]
        if rel_types:
            placeholders = ",".join("?" * len(rel_types))
            conditions.append(f"rel_type IN ({placeholders})")
            params.extend(rel_types)
        if exclude_synthetic:
            synth = sorted(SYNTHETIC_EDGE_CLASSES)
            placeholders = ",".join("?" * len(synth))
            conditions.append(f"COALESCE(edge_class, 'structural') NOT IN ({placeholders})")
            params.extend(synth)
        rows = self.conn.execute(
            f"SELECT * FROM repo_edges WHERE {' AND '.join(conditions)}",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_neighbors(
        self,
        node_id: str,
        hops: int = 1,
        direction: str = "out",
        exclude_synthetic: bool = False,
    ) -> Set[str]:
        """Get neighbor node IDs within *hops* distance."""
        visited: Set[str] = set()
        frontier = {node_id}
        synth_clause = ""
        synth_params: List[Any] = []
        if exclude_synthetic:
            synth = sorted(SYNTHETIC_EDGE_CLASSES)
            placeholders = ",".join("?" * len(synth))
            synth_clause = f" AND COALESCE(edge_class, 'structural') NOT IN ({placeholders})"
            synth_params = synth

        for _ in range(hops):
            next_frontier: Set[str] = set()
            for nid in frontier:
                if direction in ("out", "both"):
                    for row in self.conn.execute(
                        f"SELECT target_id FROM repo_edges WHERE source_id = ?{synth_clause}",
                        [nid] + synth_params,
                    ):
                        next_frontier.add(row[0])
                if direction in ("in", "both"):
                    for row in self.conn.execute(
                        f"SELECT source_id FROM repo_edges WHERE target_id = ?{synth_clause}",
                        [nid] + synth_params,
                    ):
                        next_frontier.add(row[0])
            visited |= frontier
            frontier = next_frontier - visited

        visited |= frontier
        visited.discard(node_id)
        return visited

    def edge_count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM repo_edges").fetchone()[0]

    def update_edge_weights_batch(
        self, updates: List[Dict[str, Any]]
    ) -> int:
        """Batch-update edge weights. Each dict needs ``id`` and ``weight``.

        Returns number of rows actually updated.
        """
        if not updates:
            return 0

        sql = "UPDATE repo_edges SET weight = :weight WHERE id = :id"
        cur = self.conn.executemany(sql, updates)
        self.conn.commit()
        return cur.rowcount

    # ══════════════════════════════════════════════════════════════════
    # FTS5 search
    # ══════════════════════════════════════════════════════════════════

    def _populate_fts5(self) -> None:
        """Populate FTS5 tables (``repo_fts`` and ``repo_ident_fts``) from ``repo_nodes``."""
        has_ident = self._table_exists("repo_ident_fts")
        self.conn.execute("DELETE FROM repo_fts")
        if has_ident:
            self.conn.execute("DELETE FROM repo_ident_fts")
        self.conn.commit()
        lo_rowid, max_rowid = self.conn.execute(
            "SELECT min(rowid), max(rowid) FROM repo_nodes"
        ).fetchone()
        for lo in range((lo_rowid or 1) - 1, max_rowid or 0, _BULK_ROWS):
            self.conn.execute(
                """
                INSERT INTO repo_fts (node_id, symbol_name, signature, docstring, source_text)
                SELECT node_id, symbol_name, signature, docstring, source_text
                FROM repo_nodes WHERE rowid > ? AND rowid <= ? ORDER BY rowid
                """,
                (lo, lo + _BULK_ROWS),
            )
            if has_ident:
                rows = self.conn.execute(
                    "SELECT node_id, symbol_name, rel_path FROM repo_nodes "
                    "WHERE rowid > ? AND rowid <= ? ORDER BY rowid",
                    (lo, lo + _BULK_ROWS),
                ).fetchall()
                if rows:
                    ident_rows = [
                        (
                            r["node_id"],
                            r["symbol_name"] or "",
                            _split_identifier_tokens(r["symbol_name"] or "", r["rel_path"] or ""),
                            r["rel_path"] or "",
                        )
                        for r in rows
                    ]
                    self.conn.executemany(
                        "INSERT INTO repo_ident_fts (node_id, symbol_name, name_tokens, rel_path) "
                        "VALUES (?, ?, ?, ?)",
                        ident_rows,
                    )
            self.conn.commit()
        self.checkpoint_wal()
        logger.debug("FTS5 index rebuilt (%d rows, ident=%s)", self.node_count(), has_ident)

    def search_fts5(
        self,
        query: str,
        path_prefix: Optional[str] = None,
        cluster_id: Optional[int] = None,
        symbol_types: Optional[List[str]] = None,
        limit: int = 20,
        *,
        is_doc: Optional[bool] = None,
        allow_or_fallback: bool = False,
    ) -> List[Dict[str, Any]]:
        """BM25-ranked text search across ``repo_fts`` and ``repo_ident_fts``.

        Returns list of dicts with node metadata + ``fts_rank`` score.
        """
        if not query or not query.strip():
            return []

        safe_query = _sanitize_fts5_query(query)
        if not safe_query:
            return []

        extra_conditions: List[str] = []
        extra_params: list = []

        if path_prefix:
            bounds = _path_prefix_bounds(path_prefix)
            if bounds is not None:
                extra_conditions.append("m.rel_path >= ? AND m.rel_path < ?")
                extra_params.extend(bounds)
            else:
                extra_conditions.append("m.rel_path GLOB ?")
                extra_params.append(
                    path_prefix.rstrip("/") + "/*"
                    if not path_prefix.endswith("*")
                    else path_prefix
                )

        if cluster_id is not None:
            extra_conditions.append("m.macro_cluster = ?")
            extra_params.append(cluster_id)

        if symbol_types:
            placeholders = ",".join("?" * len(symbol_types))
            extra_conditions.append(f"m.symbol_type IN ({placeholders})")
            extra_params.extend(symbol_types)

        if is_doc is not None:
            extra_conditions.append("m.is_doc = ?")
            extra_params.append(1 if is_doc else 0)

        has_ident = self._table_exists("repo_ident_fts")
        has_extended = self._has_extended_repo_fts()
        # Note: SQLite FTS5 bm25() expects weights for ALL columns including UNINDEXED col 0.
        repo_bm25 = (
            "bm25(repo_fts, 0.0, 10.0, 8.0, 5.0, 3.0, 2.0, 1.0)"
            if has_extended
            else "bm25(repo_fts, 0.0, 10.0, 3.0, 2.0, 1.0)"
        )
        ident_bm25 = "bm25(repo_ident_fts, 0.0, 10.0, 8.0, 5.0)"

        def _query_table(table_name: str, bm25_expr: str, fts_expr: str, row_limit: int) -> List[Dict[str, Any]]:
            conditions = [f"{table_name} MATCH ?"] + extra_conditions
            params: list = [fts_expr] + extra_params + [row_limit]
            sql = f"""
            SELECT
                m.*,
                {bm25_expr} AS fts_rank
            FROM {table_name} f
            JOIN repo_nodes m ON f.node_id = m.node_id
            WHERE {' AND '.join(conditions)}
            ORDER BY fts_rank
            LIMIT ?
            """
            try:
                rows = self.conn.execute(sql, params).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.OperationalError as exc:
                logger.debug("%s query failed (%s), trying prefix match", table_name, exc)
                if fts_expr.endswith("*"):
                    return []
                try:
                    prefix_params = [fts_expr + "*"] + extra_params + [row_limit]
                    rows = self.conn.execute(sql, prefix_params).fetchall()
                    return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    return []

        def _run_fts(fts_expr: str, row_limit: int) -> List[Dict[str, Any]]:
            merged: Dict[str, Dict[str, Any]] = {}
            for row in _query_table("repo_fts", repo_bm25, fts_expr, row_limit):
                merged[row["node_id"]] = row
            if has_ident:
                for row in _query_table("repo_ident_fts", ident_bm25, fts_expr, row_limit):
                    nid = row["node_id"]
                    prev = merged.get(nid)
                    if prev is None or float(row.get("fts_rank") or 0.0) < float(prev.get("fts_rank") or 0.0):
                        merged[nid] = row
            ranked = sorted(merged.values(), key=lambda r: float(r.get("fts_rank") or 0.0))[:row_limit]
            return [_attach_score_norm(r) for r in ranked]

        results = _run_fts(safe_query, limit)

        if allow_or_fallback and len(results) < min(3, limit):
            or_query = _build_fts5_or_query(query)
            if or_query and or_query != safe_query:
                seen_ids = {r["node_id"] for r in results}
                for row in _run_fts(or_query, limit):
                    if row["node_id"] not in seen_ids:
                        seen_ids.add(row["node_id"])
                        results.append(row)
                        if len(results) >= limit:
                            break

        return results[:limit]

    def search_fts_with_path(
        self,
        query: str,
        path_prefix: str,
        *,
        symbol_types: Optional[List[str]] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """FTS5 search restricted to a non-empty ``path_prefix``.

        Thin wrapper around :meth:`search_fts5` that enforces the
        path-prefix invariant so callers (orphan-resolution Pass 1/2)
        cannot accidentally fall through to a global scan.
        """
        if not path_prefix:
            raise ValueError("search_fts_with_path requires a non-empty path_prefix")
        return self.search_fts5(
            query=query,
            path_prefix=path_prefix,
            symbol_types=symbol_types,
            limit=limit,
        )

    def count_fts_matches(self, query: str, *, exact_match: bool = False) -> int:
        """Return the number of FTS5 rows matching ``query``.

        Used by the orphan-cascade IDF gate to estimate how generic a
        symbol name is — generic names spray edges and are clamped to
        local-scope tiers only.
        """
        if not query or not query.strip():
            return 0
        if exact_match:
            q = '"' + query.replace('"', '""') + '"'
        else:
            q = _sanitize_fts5_query(query)
            if not q:
                return 0
        try:
            row = self.conn.execute(
                "SELECT count(*) AS c FROM repo_fts WHERE repo_fts MATCH ?", (q,)
            ).fetchone()
            return int(row["c"]) if row else 0
        except sqlite3.OperationalError as exc:
            logger.debug("count_fts_matches failed for '%s': %s", query, exc)
            return 0

    # ══════════════════════════════════════════════════════════════════
    # VECTOR search (sqlite-vec)
    # ══════════════════════════════════════════════════════════════════

    def upsert_embedding(self, node_id: str, embedding: List[float]) -> None:
        """Insert or replace a single embedding.

        Note: sqlite-vec ``vec0`` virtual tables do NOT honour the
        ``OR REPLACE`` conflict resolver when the primary key is a TEXT
        column — they raise ``UNIQUE constraint failed`` instead. We
        therefore explicitly DELETE any existing row before INSERT.
        """
        if not self._vec_available:
            return
        blob = _serialize_float32_vec(embedding)
        self.conn.execute(
            "DELETE FROM repo_vec WHERE node_id = ?", (node_id,),
        )
        self.conn.execute(
            "INSERT INTO repo_vec (node_id, embedding) VALUES (?, ?)",
            (node_id, blob),
        )

    def upsert_embeddings_batch(
        self, embeddings: List[Tuple[str, List[float]]]
    ) -> None:
        """Bulk insert embeddings as (node_id, vector) pairs.

        See :meth:`upsert_embedding` for why we DELETE-then-INSERT instead
        of relying on ``INSERT OR REPLACE`` (sqlite-vec ``vec0`` PK quirk).
        """
        if not self._vec_available or not embeddings:
            return
        node_ids = [nid for nid, _ in embeddings]
        # Chunk the DELETE to stay well below SQLite's default
        # SQLITE_MAX_VARIABLE_NUMBER (typically 32766/999) — populate
        # callers use batch_size 64 by default but external callers may
        # pass arbitrarily large lists.
        _CHUNK = 500
        for i in range(0, len(node_ids), _CHUNK):
            chunk = node_ids[i : i + _CHUNK]
            placeholders = ",".join("?" * len(chunk))
            self.conn.execute(
                f"DELETE FROM repo_vec WHERE node_id IN ({placeholders})",
                chunk,
            )
        sql = "INSERT INTO repo_vec (node_id, embedding) VALUES (?, ?)"
        rows = [(nid, _serialize_float32_vec(vec)) for nid, vec in embeddings]
        self.conn.executemany(sql, rows)

    def _embed_batch_with_bisect(
        self,
        embedding_fn: Callable[[List[str]], List[List[float]]],
        node_ids: List[str],
        texts: List[str],
    ) -> List[Tuple[str, List[float]]]:
        """Embed a batch, bisecting only on payload/input validation errors."""
        if not texts:
            return []
        try:
            vectors = embedding_fn(texts)
            return list(zip(node_ids, vectors))
        except Exception as exc:
            raise_if_budget_exceeded(exc)
            msg = str(exc).lower()
            is_input_error = isinstance(exc, ValueError) or any(
                tok in msg
                for tok in ("context length", "too long", "maximum", "token", "400", "413", "invalid input")
            )
            if not is_input_error or len(texts) == 1:
                logger.warning(
                    "populate_embeddings: batch (size=%d) failed: %s",
                    len(texts), exc,
                )
                return []
            mid = len(texts) // 2
            left = self._embed_batch_with_bisect(embedding_fn, node_ids[:mid], texts[:mid])
            right = self._embed_batch_with_bisect(embedding_fn, node_ids[mid:], texts[mid:])
            return left + right

    def populate_embeddings(
        self,
        embedding_fn: Callable[[List[str]], List[List[float]]],
        batch_size: int = 64,
    ) -> int:
        """Embed all nodes' text and populate the ``repo_vec`` table.

        Uses ``embed_documents`` (batch API) for throughput.  Nodes whose
        ``source_text`` is empty or whitespace-only are skipped. Oversized
        texts are truncated to ``_MAX_EMBED_TEXT_CHARS`` and failing batches
        are bisected so one bad row never drops healthy neighbors.
        """
        if not self._vec_available:
            logger.warning("populate_embeddings: sqlite-vec not available, skipping")
            return 0

        # SQLite trim() only strips spaces; use explicit whitespace chars
        _ws = " ' ' || char(9) || char(10) || char(13) "
        text_filter = (
            f"source_text IS NOT NULL AND length(trim(source_text, {_ws})) > 0"
        )
        n_rows = self.conn.execute(
            f"SELECT count(*) FROM repo_nodes WHERE {text_filter}"
        ).fetchone()[0]

        page_rows = max(batch_size, (_EMBED_PAGE_ROWS // batch_size) * batch_size)
        last_rowid = -(2 ** 63)
        offset = 0
        pages = 0

        total = 0
        progress_every = max(batch_size, 20_000)
        t0 = time.monotonic()
        logger.info("populate_embeddings: embedding %d nodes (batch=%d)", n_rows, batch_size)
        while True:
            rows = self.conn.execute(
                "SELECT rowid, node_id, source_text FROM repo_nodes "
                f"WHERE rowid > ? AND {text_filter} ORDER BY rowid LIMIT ?",
                (last_rowid, page_rows),
            ).fetchall()
            if not rows:
                break
            last_rowid = rows[-1]["rowid"]

            for j in range(0, len(rows), batch_size):
                i = offset + j
                if i and i % progress_every < batch_size:
                    logger.info(
                        "populate_embeddings: %d/%d nodes processed (%.0fs)",
                        i, n_rows, time.monotonic() - t0,
                    )
                batch = rows[j : j + batch_size]
                texts = [
                    (r["source_text"][:_MAX_EMBED_TEXT_CHARS]
                     if len(r["source_text"]) > _MAX_EMBED_TEXT_CHARS
                     else r["source_text"])
                    for r in batch
                ]
                node_ids = [r["node_id"] for r in batch]

                pairs = self._embed_batch_with_bisect(embedding_fn, node_ids, texts)
                if pairs:
                    self.upsert_embeddings_batch(pairs)
                    total += len(pairs)

            offset += len(rows)
            del rows
            self.conn.commit()
            pages += 1
            if (
                pages % _EMBED_CHECKPOINT_EVERY_PAGES == 0
                or self._wal_size_bytes() > _WAL_SIZE_LIMIT_BYTES
            ):
                self.checkpoint_wal()

        self.conn.commit()
        self.checkpoint_wal()
        logger.info("populate_embeddings: %d/%d nodes embedded", total, n_rows)
        return total

    def get_embedding_blobs_by_ids(self, node_ids: Sequence[str]) -> Dict[str, bytes]:
        """Fetch raw float32 embedding blobs for *node_ids* via indexed PK lookups.

        Note: sqlite-vec 0.1.9 executes ``WHERE node_id IN (...)`` as a full-table
        virtual scan, whereas ``WHERE node_id = ?`` uses the ``repo_vec_rowids``
        primary key index.
        """
        if not self._vec_available or not node_ids:
            return {}
        out: Dict[str, bytes] = {}
        for nid in dict.fromkeys(node_ids):
            try:
                row = self.conn.execute(
                    "SELECT embedding FROM repo_vec WHERE node_id = ?", (nid,),
                ).fetchone()
            except sqlite3.OperationalError as exc:
                logger.debug("get_embedding_blobs_by_ids failed for '%s': %s", nid, exc)
                continue
            if row and row["embedding"] is not None:
                out[nid] = bytes(row["embedding"])
        return out

    def _search_vec_candidates(
        self,
        embedding: List[float],
        cand_ids: List[str],
        k: int,
    ) -> List[Dict[str, Any]]:
        """Exact L2 KNN over a bounded set of candidate *cand_ids*."""
        blobs = self.get_embedding_blobs_by_ids(cand_ids)
        if not blobs:
            return []
        dim = len(embedding)
        expected_bytes = dim * 4
        valid_items = [
            (nid, blob) for nid, blob in blobs.items() if len(blob) == expected_bytes
        ]
        if not valid_items:
            return []

        if _HAS_NUMPY:
            q = np.asarray(embedding, dtype=np.float32)
            mat = np.stack(
                [np.frombuffer(b, dtype=np.float32) for _, b in valid_items]
            )
            dists = np.sqrt(np.sum((mat - q) ** 2, axis=1))
            scored = [
                (float(dists[i]), valid_items[i][0])
                for i in range(len(valid_items))
            ]
        else:
            q_vals = struct.unpack(f"{dim}f", _serialize_float32_vec(embedding))
            scored = []
            for nid, blob in valid_items:
                vec = struct.unpack(f"{dim}f", blob)
                dist_sq = sum((a - b) * (a - b) for a, b in zip(vec, q_vals))
                scored.append((math.sqrt(dist_sq), nid))

        scored.sort(key=lambda item: (item[0], item[1]))
        top = scored[:k]
        if not top:
            return []

        rows_by_id = {
            r["node_id"]: r
            for r in self.get_nodes_by_ids([nid for _, nid in top])
        }
        results: List[Dict[str, Any]] = []
        for dist, nid in top:
            row = rows_by_id.get(nid)
            if row is None:
                continue
            entry = dict(row)
            entry["vec_distance"] = dist
            results.append(entry)
        return results

    def search_vec(
        self,
        embedding: List[float],
        k: int = 10,
        path_prefix: Optional[str] = None,
        cluster_id: Optional[int] = None,
        *,
        symbol_types: Optional[List[str]] = None,
        is_doc: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """KNN vector search with optional metadata filtering.

        Returns list of dicts with node metadata + ``vec_distance``.
        """
        if not self._vec_available:
            return []

        has_filter = bool(path_prefix or cluster_id is not None or symbol_types or is_doc is not None)
        if has_filter:
            cand_conds: List[str] = []
            cand_params: list = []
            if path_prefix:
                bounds = _path_prefix_bounds(path_prefix)
                if bounds is not None:
                    cand_conds.append("rel_path >= ? AND rel_path < ?")
                    cand_params.extend(bounds)
                else:
                    cand_conds.append("rel_path GLOB ?")
                    cand_params.append(
                        path_prefix.rstrip("/") + "/*"
                        if not path_prefix.endswith("*")
                        else path_prefix
                    )
            if cluster_id is not None:
                cand_conds.append("macro_cluster = ?")
                cand_params.append(cluster_id)
            if symbol_types:
                placeholders = ",".join("?" * len(symbol_types))
                cand_conds.append(f"symbol_type IN ({placeholders})")
                cand_params.extend(symbol_types)
            if is_doc is not None:
                cand_conds.append("is_doc = ?")
                cand_params.append(1 if is_doc else 0)

            try:
                cand_rows = self.conn.execute(
                    f"SELECT node_id FROM repo_nodes WHERE {' AND '.join(cand_conds)} LIMIT ?",
                    cand_params + [_SCOPED_VEC_SCAN_LIMIT + 1],
                ).fetchall()
            except Exception as exc:
                logger.warning("Scoped vector candidate lookup failed: %s", exc)
                cand_rows = None

            if cand_rows is not None:
                if not cand_rows:
                    return []
                if len(cand_rows) <= _SCOPED_VEC_SCAN_LIMIT:
                    return self._search_vec_candidates(
                        embedding,
                        [r["node_id"] for r in cand_rows],
                        k,
                    )

        blob = _serialize_float32_vec(embedding)

        conditions: List[str] = []
        params: list = []

        if path_prefix:
            conditions.append("m.rel_path GLOB ?")
            params.append(path_prefix.rstrip("/") + "/*" if not path_prefix.endswith("*") else path_prefix)

        if cluster_id is not None:
            conditions.append("m.macro_cluster = ?")
            params.append(cluster_id)

        if symbol_types:
            placeholders = ",".join("?" * len(symbol_types))
            conditions.append(f"m.symbol_type IN ({placeholders})")
            params.extend(symbol_types)

        if is_doc is not None:
            conditions.append("m.is_doc = ?")
            params.append(1 if is_doc else 0)

        where_extra = (" AND " + " AND ".join(conditions)) if conditions else ""
        # When filtering after sqlite-vec KNN (exceeded candidate limit), over-fetch
        # so filtered-out rows don't starve the top-k result set.
        knn_k = min(max(k * 6, k), 400) if conditions else k

        sql = f"""
        SELECT
            v.node_id,
            v.distance AS vec_distance,
            m.*
        FROM repo_vec v
        JOIN repo_nodes m ON v.node_id = m.node_id
        WHERE v.embedding MATCH ? AND k = ?
        {where_extra}
        LIMIT ?
        """

        try:
            all_params = [blob, knn_k] + params + [k]
            rows = self.conn.execute(sql, all_params).fetchall()
            return [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("Vector search failed: %s", exc)
            return []

    @property
    def vec_available(self) -> bool:
        """Whether sqlite-vec is loaded and repo_vec table exists."""
        return self._vec_available

    def get_embedding_by_id(self, node_id: str) -> Optional[List[float]]:
        """Return the persisted embedding for ``node_id`` or ``None``.

        Lets the orphan-cascade reuse already-computed embeddings
        instead of re-embedding the symbol's source text every pass.
        Returns ``None`` when sqlite-vec is unavailable, the row is
        missing, or the blob is malformed.
        """
        if not self._vec_available:
            return None
        try:
            row = self.conn.execute(
                "SELECT embedding FROM repo_vec WHERE node_id = ?", (node_id,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            logger.debug("get_embedding_by_id failed for '%s': %s", node_id, exc)
            return None
        if not row:
            return None
        return _deserialize_float32_vec(row["embedding"])

    # ══════════════════════════════════════════════════════════════════
    # HYBRID search (RRF fusion)
    # ══════════════════════════════════════════════════════════════════

    def search_hybrid(
        self,
        query: str,
        embedding: Optional[List[float]] = None,
        path_prefix: Optional[str] = None,
        cluster_id: Optional[int] = None,
        fts_weight: float = 0.5,
        vec_weight: float = 0.5,
        limit: int = 20,
        fts_k: int = 30,
        vec_k: int = 30,
        *,
        symbol_types: Optional[List[str]] = None,
        is_doc: Optional[bool] = None,
        allow_or_fallback: bool = True,
    ) -> List[Dict[str, Any]]:
        """Hybrid BM25 + Vector search with balanced RRF fusion & exact-name boost.

        Falls back to FTS5-only when vectors are unavailable.
        """
        rrf_constant = 60.0

        # --- FTS5 pass ---
        fts_results = self.search_fts5(
            query,
            path_prefix=path_prefix,
            cluster_id=cluster_id,
            symbol_types=symbol_types,
            limit=fts_k,
            is_doc=is_doc,
            allow_or_fallback=allow_or_fallback,
        )
        fts_scores: Dict[str, float] = {}
        fts_nodes: Dict[str, Dict] = {}
        for rank, r in enumerate(fts_results):
            nid = r["node_id"]
            fts_scores[nid] = fts_weight / (rrf_constant + rank + 1)
            fts_nodes[nid] = r

        # --- Vector pass ---
        vec_scores: Dict[str, float] = {}
        vec_nodes: Dict[str, Dict] = {}
        if embedding and self._vec_available:
            vec_results = self.search_vec(
                embedding,
                k=vec_k,
                path_prefix=path_prefix,
                cluster_id=cluster_id,
                symbol_types=symbol_types,
                is_doc=is_doc,
            )
            for rank, r in enumerate(vec_results):
                nid = r["node_id"]
                vec_scores[nid] = vec_weight / (rrf_constant + rank + 1)
                vec_nodes[nid] = r

        # --- Fuse ---
        q_norm = re.sub(r"\s+", " ", (query or "").strip().lower())
        all_ids = set(fts_scores) | set(vec_scores)
        fused = []
        for nid in all_ids:
            score = fts_scores.get(nid, 0.0) + vec_scores.get(nid, 0.0)
            node_data = fts_nodes.get(nid) or vec_nodes.get(nid, {})
            sym_name = str(node_data.get("symbol_name") or "").strip().lower()
            rel_path = str(node_data.get("rel_path") or "").strip().lower()
            file_stem = Path(rel_path).stem.lower() if rel_path else ""
            if q_norm and (sym_name == q_norm or file_stem == q_norm):
                score += 0.005
            entry = dict(node_data)
            entry["combined_score"] = score
            fused.append(entry)

        fused.sort(key=lambda x: x["combined_score"], reverse=True)
        return fused[:limit]

    # ══════════════════════════════════════════════════════════════════
    # CLUSTER operations (Phase 3 — stubs for now)
    # ══════════════════════════════════════════════════════════════════

    def set_cluster(
        self, node_id: str, macro: int, micro: Optional[int] = None
    ) -> None:
        """Assign cluster IDs to a node."""
        self.conn.execute(
            "UPDATE repo_nodes SET macro_cluster = ?, micro_cluster = ? WHERE node_id = ?",
            (macro, micro, node_id),
        )

    def set_clusters_batch(
        self, assignments: List[Tuple[str, int, Optional[int]]]
    ) -> None:
        """Batch-assign clusters: list of (node_id, macro, micro) tuples."""
        if not assignments:
            return
        self.conn.executemany(
            "UPDATE repo_nodes SET macro_cluster = ?, micro_cluster = ? WHERE node_id = ?",
            [(macro, micro, nid) for nid, macro, micro in assignments],
        )

    def set_hub(
        self, node_id: str, is_hub: bool = True, assignment: Optional[str] = None
    ) -> None:
        """Flag a node as a hub with optional assignment."""
        self.conn.execute(
            "UPDATE repo_nodes SET is_hub = ?, hub_assignment = ? WHERE node_id = ?",
            (1 if is_hub else 0, assignment, node_id),
        )

    def get_cluster_nodes(
        self, macro: int, micro: Optional[int] = None
    ) -> List[str]:
        """Return node IDs in a cluster."""
        return [n["node_id"] for n in self.get_nodes_by_cluster(macro, micro)]

    def get_all_clusters(self) -> Dict[int, Dict[int, List[str]]]:
        """Return nested dict: macro_id → micro_id → [node_ids].

        Useful for iterating over all clusters in Phase 4 (naming).
        """
        rows = self.conn.execute(
            "SELECT node_id, macro_cluster, micro_cluster "
            "FROM repo_nodes WHERE macro_cluster IS NOT NULL"
        ).fetchall()

        result: Dict[int, Dict[int, List[str]]] = {}
        for row in rows:
            macro = row["macro_cluster"]
            micro = row["micro_cluster"] or 0
            result.setdefault(macro, {}).setdefault(micro, []).append(row["node_id"])

        return result

    # ══════════════════════════════════════════════════════════════════
    # GRAPH I/O — NetworkX conversion
    # ══════════════════════════════════════════════════════════════════

    def from_networkx(self, G: nx.MultiDiGraph) -> None:
        """Bulk-import a NetworkX MultiDiGraph into the unified DB.

        This is the primary Phase 1 ingest path: the graph builder produces
        an ``nx.MultiDiGraph``, and we mirror it into SQLite for unified
        search and persistence.

        Stale-node cleanup: after importing, any rows left in ``repo_nodes``
        whose ``node_id`` is NOT in the incoming graph are deleted.  This
        prevents phantom nodes from previous runs (the DB file is cached)
        from leaking stale cluster assignments into later phases.

        Performance: Uses ``executemany`` with batching (5000 rows) and
        deferred FTS5 population for speed.
        """
        if G is None or G.number_of_nodes() == 0:
            logger.warning("from_networkx: empty graph, nothing to import")
            return

        t0 = time.time()
        logger.info(
            "Importing NetworkX graph: %d nodes, %d edges",
            G.number_of_nodes(), G.number_of_edges(),
        )

        # --- Nodes ---
        BATCH = 5000
        node_batch: List[Dict[str, Any]] = []
        imported_ids: set = set()

        for node_id, data in G.nodes(data=True):
            node_dict = self._nx_node_to_dict(node_id, data)
            node_batch.append(node_dict)
            imported_ids.add(node_id)

            if len(node_batch) >= BATCH:
                self._upsert_nodes_batch(node_batch)
                node_batch.clear()
                self.conn.commit()  # keep the WAL at one batch

        if node_batch:
            self._upsert_nodes_batch(node_batch)

        self.conn.commit()
        t_nodes = time.time() - t0
        logger.info("Imported %d nodes in %.1fs", G.number_of_nodes(), t_nodes)

        # --- Purge stale nodes from previous runs ---
        # The DB file is cached on disk; INSERT OR REPLACE only touches
        # matching node_ids, so rows from a prior graph survive.  Delete
        # them now to avoid phantom cluster assignments in Phase 3/4.
        existing_ids = {
            row[0]
            for row in self.conn.execute(
                "SELECT node_id FROM repo_nodes"
            ).fetchall()
        }
        stale_ids = existing_ids - imported_ids
        if stale_ids:
            # Also remove stale edges referencing purged nodes
            placeholders = ",".join("?" for _ in stale_ids)
            stale_list = list(stale_ids)
            self.conn.execute(
                f"DELETE FROM repo_edges WHERE source_id IN ({placeholders})"
                f" OR target_id IN ({placeholders})",
                stale_list + stale_list,
            )
            self.conn.execute(
                f"DELETE FROM repo_nodes WHERE node_id IN ({placeholders})",
                stale_list,
            )
            # Purge stale embeddings too — repo_vec is not auto-cascaded
            # when repo_nodes rows go away, and a stale row will trigger
            # a UNIQUE constraint failure when populate_embeddings tries
            # to (re-)insert under the same node_id (vec0 PK quirk).
            if self._vec_available:
                try:
                    # Chunk to stay below SQLITE_MAX_VARIABLE_NUMBER.
                    _CHUNK = 500
                    for i in range(0, len(stale_list), _CHUNK):
                        chunk = stale_list[i : i + _CHUNK]
                        chunk_ph = ",".join("?" * len(chunk))
                        self.conn.execute(
                            f"DELETE FROM repo_vec WHERE node_id IN ({chunk_ph})",
                            chunk,
                        )
                except sqlite3.OperationalError as exc:
                    logger.debug(
                        "from_networkx: repo_vec stale purge skipped: %s", exc,
                    )
            self.conn.commit()
            logger.info(
                "Purged %d stale nodes from previous run", len(stale_ids),
            )

        # --- Edges ---
        t1 = time.time()
        edge_batch: List[Dict[str, Any]] = []

        for u, v, key, data in G.edges(data=True, keys=True):
            edge_dict = self._nx_edge_to_dict(u, v, key, data)
            edge_batch.append(edge_dict)

            if len(edge_batch) >= BATCH:
                self._upsert_edges_batch(edge_batch)
                edge_batch.clear()
                self.conn.commit()  # keep the WAL at one batch

        if edge_batch:
            self._upsert_edges_batch(edge_batch)

        self.conn.commit()
        t_edges = time.time() - t1
        logger.info("Imported %d edges in %.1fs", G.number_of_edges(), t_edges)

        # --- FTS5 rebuild (after all nodes inserted) ---
        t2 = time.time()
        self._populate_fts5()
        t_fts = time.time() - t2
        logger.info("FTS5 index rebuilt in %.1fs", t_fts)

        total = time.time() - t0
        logger.info(
            "from_networkx complete: %d nodes + %d edges in %.1fs",
            G.number_of_nodes(), G.number_of_edges(), total,
        )

    def _nx_node_to_dict(self, node_id: str, data: Dict) -> Dict[str, Any]:
        """Convert a NetworkX node to a dict suitable for ``_upsert_nodes_batch``."""
        # Rich parser nodes store source_text on the Symbol object
        symbol_obj = data.get("symbol")
        source_text = data.get("source_text", "")
        if not source_text and symbol_obj:
            source_text = getattr(symbol_obj, "source_text", "")

        docstring = data.get("docstring", "")
        if not docstring and symbol_obj:
            docstring = getattr(symbol_obj, "docstring", "") or ""

        signature = data.get("signature", "")
        if not signature and symbol_obj:
            signature = getattr(symbol_obj, "signature", "") or ""

        parameters = data.get("parameters", "")
        if not parameters and symbol_obj:
            parameters = getattr(symbol_obj, "parameters", []) or []

        return_type = data.get("return_type", "")
        if not return_type and symbol_obj:
            return_type = getattr(symbol_obj, "return_type", "") or ""

        return {
            "node_id":        str(node_id),
            "rel_path":       data.get("rel_path", ""),
            "file_name":      data.get("file_name", ""),
            "language":       data.get("language", ""),
            "start_line":     data.get("start_line", 0),
            "end_line":       data.get("end_line", 0),
            "symbol_name":    data.get("symbol_name", data.get("name", "")),
            "symbol_type":    data.get("symbol_type", data.get("type", "")),
            "parent_symbol":  data.get("parent_symbol"),
            "analysis_level": data.get("analysis_level", "comprehensive"),
            "source_text":    source_text,
            "docstring":      docstring,
            "signature":      signature,
            "parameters":     parameters,
            "return_type":    return_type,
        }

    def _nx_edge_to_dict(
        self, u: str, v: str, key: int, data: Dict
    ) -> Dict[str, Any]:
        """Convert a NetworkX edge to a dict suitable for ``_upsert_edges_batch``."""
        annotations = data.get("annotations", {})
        if isinstance(annotations, dict):
            annotations = json.dumps(annotations)

        return {
            "source_id":      str(u),
            "target_id":      str(v),
            "rel_type":       data.get("relationship_type", ""),
            "edge_class":     data.get("edge_class", "structural"),
            "analysis_level": data.get("analysis_level", "comprehensive"),
            "weight":         data.get("weight", 1.0),
            "raw_similarity": data.get("raw_similarity"),
            "source_file":    data.get("source_file", ""),
            "target_file":    data.get("target_file", ""),
            "language":       data.get("language", ""),
            "annotations":    annotations,
            "created_by":     data.get("created_by", "ast"),
        }

    def to_networkx(self) -> nx.MultiDiGraph:
        """Reconstruct a NetworkX MultiDiGraph from the DB.

        Used when graph algorithms (Louvain, expansion engine) need an
        in-memory graph. Nodes carry all metadata; edges carry all attributes.
        """
        G = nx.MultiDiGraph()
        G.graph["analysis_type"] = "multi_tier"
        G.graph["source"] = "unified_db"

        # --- Load nodes ---
        rows = self.conn.execute("SELECT * FROM repo_nodes").fetchall()
        for row in rows:
            d = dict(row)
            nid = d.pop("node_id")
            # Deserialize parameters back to list
            params = d.get("parameters", "")
            if params and isinstance(params, str):
                try:
                    d["parameters"] = json.loads(params)
                except (json.JSONDecodeError, TypeError):
                    pass
            G.add_node(nid, **d)

        # --- Load edges ---
        rows = self.conn.execute("SELECT * FROM repo_edges").fetchall()
        for row in rows:
            d = dict(row)
            src = d.pop("source_id")
            tgt = d.pop("target_id")
            d.pop("id", None)
            # Deserialize annotations
            ann = d.get("annotations", "")
            if ann and isinstance(ann, str):
                try:
                    d["annotations"] = json.loads(ann)
                except (json.JSONDecodeError, TypeError):
                    pass
            # Map rel_type back to relationship_type for compatibility
            d["relationship_type"] = d.pop("rel_type", "")
            G.add_edge(src, tgt, **d)

        logger.info(
            "to_networkx: reconstructed %d nodes, %d edges",
            G.number_of_nodes(), G.number_of_edges(),
        )
        return G

    # ══════════════════════════════════════════════════════════════════
    # WIKI PAGES + FTS5
    # ══════════════════════════════════════════════════════════════════

    def has_wiki_pages(self) -> bool:
        """Return True when ``wiki_pages`` table exists and has at least one row."""
        if not self._table_exists("wiki_pages"):
            return False
        row = self.conn.execute("SELECT 1 FROM wiki_pages LIMIT 1").fetchone()
        return row is not None

    def upsert_wiki_pages(self, pages: List[Dict[str, str]]) -> int:
        """Replace generated wiki pages and rebuild ``wiki_pages_fts`` atomically."""
        if self._readonly:
            raise RuntimeError("Cannot upsert_wiki_pages on a readonly UnifiedWikiDB")
        self.conn.executescript(_SCHEMA_WIKI_PAGES)
        self.conn.executescript(_SCHEMA_WIKI_PAGES_FTS5)
        self.conn.execute("DELETE FROM wiki_pages")
        self.conn.execute("DELETE FROM wiki_pages_fts")

        page_rows: List[Tuple[str, str, str, str, int]] = []
        fts_rows: List[Tuple[str, str, str, str, str]] = []
        seen_paths: Set[str] = set()
        for page in pages or []:
            page_path = (page.get("page_path") or "").strip().replace("\\", "/").lstrip("/")
            if not page_path or page_path in seen_paths:
                continue
            seen_paths.add(page_path)
            content = page.get("content") or ""
            title = (page.get("title") or Path(page_path).stem).strip()
            section = (page.get("section") or "").strip()
            line_count = len(content.splitlines()) if content else 0
            page_rows.append((page_path, title, section, content, line_count))
            fts_rows.append((
                page_path,
                title,
                section,
                _split_identifier_tokens(title, page_path),
                content,
            ))

        if page_rows:
            self.conn.executemany(
                "INSERT OR REPLACE INTO wiki_pages "
                "(page_path, title, section, content, line_count) VALUES (?, ?, ?, ?, ?)",
                page_rows,
            )
            self.conn.executemany(
                "INSERT INTO wiki_pages_fts "
                "(page_path, title, section, path_tokens, content) VALUES (?, ?, ?, ?, ?)",
                fts_rows,
            )
        self.conn.commit()
        return len(page_rows)

    def list_wiki_pages(self, limit: int = 500) -> List[Dict[str, Any]]:
        """List generated wiki pages with section, title, and line count."""
        if not self._table_exists("wiki_pages"):
            return []
        rows = self.conn.execute(
            "SELECT page_path, title, section, line_count FROM wiki_pages "
            "ORDER BY CASE WHEN page_path = 'README.md' THEN 0 ELSE 1 END, "
            "section ASC, page_path ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_wiki_page(
        self, page_path: str, offset: int = 0, limit: int = 200
    ) -> Optional[Dict[str, Any]]:
        """Fetch a generated wiki page with 0-based line slicing."""
        if not self._table_exists("wiki_pages"):
            return None
        norm = (page_path or "").strip().replace("\\", "/").lstrip("/")
        if norm.startswith("wiki_pages/"):
            norm = norm[len("wiki_pages/"):]
        if not norm:
            return None

        row = self.conn.execute(
            "SELECT page_path, title, section, content, line_count FROM wiki_pages "
            "WHERE page_path = ? OR LOWER(page_path) = LOWER(?) LIMIT 1",
            (norm, norm),
        ).fetchone()
        if row is None:
            row = self.conn.execute(
                "SELECT page_path, title, section, content, line_count FROM wiki_pages "
                "WHERE page_path GLOB ? OR LOWER(title) = LOWER(?) "
                "ORDER BY length(page_path) ASC LIMIT 1",
                (f"*{norm}", norm),
            ).fetchone()
        if row is None:
            return None

        content = row["content"] or ""
        lines = content.splitlines()
        total_lines = len(lines)
        start_idx = max(0, int(offset or 0))
        page_limit = max(1, min(int(limit or 200), 400))
        sliced = lines[start_idx : start_idx + page_limit]
        end_line = start_idx + len(sliced)
        return {
            "page_path": row["page_path"],
            "title": row["title"] or "",
            "section": row["section"] or "",
            "total_lines": total_lines,
            "start_line": start_idx + 1 if sliced else start_idx,
            "end_line": end_line,
            "content": "\n".join(sliced),
            "truncated": end_line < total_lines,
        }

    def search_wiki_pages(self, query: str, limit: int = 8) -> List[Dict[str, Any]]:
        """BM25-ranked FTS5 search over generated wiki pages with highlights."""
        if not query or not query.strip():
            return []
        if not self._table_exists("wiki_pages_fts"):
            return []
        safe_query = _sanitize_fts5_query(query)
        if not safe_query:
            return []

        cap = max(1, min(int(limit or 8), 25))
        sql = """
        SELECT
            p.page_path,
            p.title,
            p.section,
            p.line_count,
            bm25(wiki_pages_fts, 0.0, 8.0, 4.0, 5.0, 1.0) AS fts_rank,
            snippet(wiki_pages_fts, 4, '>>>', '<<<', '...', 36) AS snippet
        FROM wiki_pages_fts
        JOIN wiki_pages p ON wiki_pages_fts.page_path = p.page_path
        WHERE wiki_pages_fts MATCH ?
        ORDER BY fts_rank
        LIMIT ?
        """

        def _exec(expr: str) -> List[Dict[str, Any]]:
            try:
                rows = self.conn.execute(sql, (expr, cap)).fetchall()
                return [_attach_score_norm(dict(r)) for r in rows]
            except sqlite3.OperationalError:
                return []

        results = _exec(safe_query)
        if len(results) < min(3, cap):
            or_query = _build_fts5_or_query(query)
            if or_query and or_query != safe_query:
                seen = {r["page_path"] for r in results}
                for row in _exec(or_query):
                    if row["page_path"] not in seen:
                        seen.add(row["page_path"])
                        results.append(row)
                        if len(results) >= cap:
                            break
        return results[:cap]

    # ══════════════════════════════════════════════════════════════════
    # METADATA
    # ══════════════════════════════════════════════════════════════════

    def set_meta(self, key: str, value: Any) -> None:
        """Store a metadata key-value pair (JSON-encoded)."""
        self.conn.execute(
            "INSERT OR REPLACE INTO wiki_meta (key, value) VALUES (?, ?)",
            (key, json.dumps(value)),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        """Retrieve a metadata value. Returns *default* if not found."""
        if not self._table_exists("wiki_meta"):
            return default
        row = self.conn.execute(
            "SELECT value FROM wiki_meta WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except (json.JSONDecodeError, TypeError):
            return row[0]

    # ══════════════════════════════════════════════════════════════════
    # STATISTICS / debugging
    # ══════════════════════════════════════════════════════════════════

    def stats(self) -> Dict[str, Any]:
        """Return summary statistics about the DB contents."""
        n_nodes = self.node_count()
        n_edges = self.edge_count()

        # Language distribution
        langs = {}
        for row in self.conn.execute(
            "SELECT language, count(*) FROM repo_nodes GROUP BY language"
        ):
            langs[row[0]] = row[1]

        # Symbol type distribution
        types = {}
        for row in self.conn.execute(
            "SELECT symbol_type, count(*) FROM repo_nodes GROUP BY symbol_type"
        ):
            types[row[0]] = row[1]

        # Edge type distribution
        edge_types = {}
        for row in self.conn.execute(
            "SELECT rel_type, count(*) FROM repo_edges GROUP BY rel_type"
        ):
            edge_types[row[0]] = row[1]

        # Cluster counts
        macro_count = self.conn.execute(
            "SELECT count(DISTINCT macro_cluster) FROM repo_nodes "
            "WHERE macro_cluster IS NOT NULL"
        ).fetchone()[0]

        hub_count = self.conn.execute(
            "SELECT count(*) FROM repo_nodes WHERE is_hub = 1"
        ).fetchone()[0]

        # DB file size
        db_size_mb = 0
        if self.db_path.exists():
            db_size_mb = self.db_path.stat().st_size / (1024 * 1024)

        return {
            "node_count": n_nodes,
            "edge_count": n_edges,
            "languages": langs,
            "symbol_types": types,
            "edge_types": edge_types,
            "macro_clusters": macro_count,
            "hub_count": hub_count,
            "vec_available": self._vec_available,
            "embedding_dim": self.embedding_dim,
            "db_size_mb": round(db_size_mb, 2),
        }
