"""Streaming key-value / localization properties catalog stored in ``UnifiedWikiDB``.

Large ``.properties`` / i18n bundles (often 40k–90k lines, 3–12 MB) are indexed
into two dedicated SQLite tables (``kv_entries`` + ``kv_entries_fts``) instead of
being chopped into thousands of vector chunks:
- Zero vector-embedding bloat (code search stays uncrowded)
- O(1) memory streaming ingest via ``iter_properties_entries``
- Sub-millisecond bidirectional lookup (key <-> display label) via ``lookup_kv_entry``
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_SCHEMA_KV_ENTRIES = """
CREATE TABLE IF NOT EXISTS kv_entries (
    rel_path TEXT NOT NULL,
    kv_key   TEXT NOT NULL,
    kv_value TEXT NOT NULL DEFAULT '',
    line_num INTEGER DEFAULT 0,
    PRIMARY KEY (rel_path, kv_key)
);
CREATE INDEX IF NOT EXISTS idx_kv_key ON kv_entries(kv_key);
"""

_SCHEMA_KV_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS kv_entries_fts USING fts5(
    rel_path UNINDEXED,
    kv_key,
    key_tokens,
    kv_value,
    tokenize='porter unicode61'
);
"""

_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SEP_RE = re.compile(r"[._/\-:]+")
_KV_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "for", "from", "in", "is", "of", "on", "or", "the", "to", "with",
})


def _unescape_prop_value(text: str) -> str:
    if "\\" not in text:
        return text
    text = text.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")
    text = text.replace("\\:", ":").replace("\\=", "=").replace("\\\\", "\\")
    return _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


def _split_kv_key_tokens(kv_key: str) -> str:
    s = _SEP_RE.sub(" ", kv_key or "")
    s = _CAMEL_RE_1.sub(r"\1 \2", s)
    s = _CAMEL_RE_2.sub(r"\1 \2", s)
    return " ".join(s.split())


def _safe_fts_tokens(query: str) -> List[str]:
    return re.findall(r"\w+\*?", query or "", re.UNICODE)[:16]


def _quote_fts_tokens(tokens: List[str], joiner: str = " ") -> str:
    parts: List[str] = []
    for tok in tokens:
        if tok.endswith("*") and len(tok) > 1:
            parts.append(f'"{tok[:-1]}"*')
        else:
            parts.append(f'"{tok}"')
    return joiner.join(parts)


def iter_properties_entries(file_path: str) -> Iterator[Tuple[str, str, int]]:
    """Stream ``(key, value, start_line)`` entries from a ``.properties`` file in O(1) memory."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
            buf = ""
            entry_start = 1
            for lineno, raw_line in enumerate(fh, 1):
                line = raw_line.rstrip("\r\n")
                if not buf:
                    stripped = line.lstrip()
                    if not stripped or stripped.startswith(("#", "!")):
                        continue
                    entry_start = lineno

                # Count trailing backslashes to detect logical line continuation
                bs_count = 0
                idx = len(line) - 1
                while idx >= 0 and line[idx] == "\\":
                    bs_count += 1
                    idx -= 1
                continues = (bs_count % 2) == 1

                segment = line[:-1] if continues else line
                if buf:
                    buf += segment.lstrip()
                else:
                    buf = segment

                if continues:
                    continue

                parsed = _parse_logical_property_line(buf)
                buf = ""
                if parsed is not None:
                    k, v = parsed
                    yield (k, v, entry_start)

            if buf:
                parsed = _parse_logical_property_line(buf)
                if parsed is not None:
                    k, v = parsed
                    yield (k, v, entry_start)
    except OSError as exc:
        logger.warning("Failed to stream properties file %s: %s", file_path, exc)


def _parse_logical_property_line(line: str) -> Optional[Tuple[str, str]]:
    """Split a single logical ``.properties`` line on the first unescaped ``=`` or ``:``."""
    n = len(line)
    i = 0
    while i < n and line[i] in (" ", "\t", "\f"):
        i += 1
    if i >= n or line[i] in ("#", "!"):
        return None

    key_chars: List[str] = []
    sep_idx: Optional[int] = None
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            key_chars.append(line[i + 1])
            i += 2
            continue
        if ch in ("=", ":"):
            sep_idx = i + 1
            break
        if ch in (" ", "\t", "\f"):
            j = i
            while j < n and line[j] in (" ", "\t", "\f"):
                j += 1
            if j < n and line[j] in ("=", ":"):
                sep_idx = j + 1
            else:
                sep_idx = j
            break
        key_chars.append(ch)
        i += 1

    key = "".join(key_chars).strip()
    if not key:
        return None
    if sep_idx is None:
        return (key, "")
    while sep_idx < n and line[sep_idx] in (" ", "\t", "\f"):
        sep_idx += 1
    val = _unescape_prop_value(line[sep_idx:])
    return (key, val)


def _kv_tables_exist(conn: Any) -> bool:
    row1 = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kv_entries'"
    ).fetchone()
    row2 = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kv_entries_fts'"
    ).fetchone()
    return row1 is not None and row2 is not None


def upsert_kv_catalog(
    conn: Any,
    files: List[Tuple[str, str]],
    batch_size: int = 5000,
) -> int:
    """Stream ``(rel_path, abs_path)`` properties files into ``kv_entries`` + ``kv_entries_fts``."""
    if not files:
        return 0
    conn.executescript(_SCHEMA_KV_ENTRIES)
    conn.executescript(_SCHEMA_KV_FTS5)

    total_written = 0
    for rel_path, abs_path in files:
        norm_rel = (rel_path or "").strip().replace("\\", "/")
        if not norm_rel or not abs_path or not os.path.isfile(abs_path):
            continue

        conn.execute("DELETE FROM kv_entries WHERE rel_path = ?", (norm_rel,))
        conn.execute("DELETE FROM kv_entries_fts WHERE rel_path = ?", (norm_rel,))

        kv_batch: List[Tuple[str, str, str, int]] = []
        fts_batch: List[Tuple[str, str, str, str]] = []
        seen_keys: Set[str] = set()

        def _flush() -> None:
            nonlocal total_written
            if not kv_batch:
                return
            conn.executemany(
                "INSERT OR REPLACE INTO kv_entries (rel_path, kv_key, kv_value, line_num) "
                "VALUES (?, ?, ?, ?)",
                kv_batch,
            )
            conn.executemany(
                "INSERT INTO kv_entries_fts (rel_path, kv_key, key_tokens, kv_value) "
                "VALUES (?, ?, ?, ?)",
                fts_batch,
            )
            conn.commit()
            total_written += len(kv_batch)
            kv_batch.clear()
            fts_batch.clear()

        for key, value, line_num in iter_properties_entries(abs_path):
            if key in seen_keys:
                continue
            seen_keys.add(key)
            val_capped = value[:2000] if len(value) > 2000 else value
            kv_batch.append((norm_rel, key, val_capped, line_num))
            fts_batch.append((norm_rel, key, _split_kv_key_tokens(key), val_capped))
            if len(kv_batch) >= batch_size:
                _flush()

        _flush()
        logger.info("Indexed %d KV entries from %s", len(seen_keys), norm_rel)

    return total_written


def search_kv_entries(
    conn: Any,
    query: str,
    file_glob: str = "",
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """Bidirectional lookup across ``kv_entries`` and ``kv_entries_fts``."""
    if not query or not query.strip():
        return []
    if not _kv_tables_exist(conn):
        return []

    cap = max(1, min(int(limit or 20), 50))
    q_clean = query.strip()

    glob_clause = ""
    glob_params: List[Any] = []
    if file_glob and file_glob.strip():
        g = file_glob.strip().replace("\\", "/").lstrip("/")
        if "/" not in g and not g.startswith("*"):
            g = f"*{g}"
        glob_clause = " AND e.rel_path GLOB ?"
        glob_params.append(g)

    results: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()

    def _unpack_row(row: Any) -> Dict[str, Any]:
        return {
            "rel_path": row[0],
            "kv_key": row[1],
            "kv_value": row[2],
            "line_num": row[3] or 0,
        }

    # 1. Exact key match first
    exact_rows = conn.execute(
        f"SELECT e.rel_path, e.kv_key, e.kv_value, e.line_num "
        f"FROM kv_entries e WHERE LOWER(e.kv_key) = LOWER(?){glob_clause} LIMIT ?",
        [q_clean] + glob_params + [cap],
    ).fetchall()
    for row in exact_rows:
        item = _unpack_row(row)
        k = (item["rel_path"], item["kv_key"])
        if k not in seen:
            seen.add(k)
            results.append(item)

    if len(results) >= cap:
        return results[:cap]

    # 2. FTS5 search on keys + values (AND then OR fallback)
    tokens = _safe_fts_tokens(q_clean)
    if not tokens:
        return results

    def _run_fts(expr: str) -> List[Dict[str, Any]]:
        fts_glob = glob_clause.replace("e.rel_path", "f.rel_path")
        sql = f"""
        SELECT f.rel_path, f.kv_key, f.kv_value,
               COALESCE(e.line_num, 0) AS line_num,
               bm25(kv_entries_fts, 0.0, 10.0, 8.0, 4.0) AS rank
        FROM kv_entries_fts f
        LEFT JOIN kv_entries e ON e.rel_path = f.rel_path AND e.kv_key = f.kv_key
        WHERE kv_entries_fts MATCH ?{fts_glob}
        ORDER BY rank
        LIMIT ?
        """
        try:
            rows = conn.execute(sql, [expr] + glob_params + [cap]).fetchall()
            return [_unpack_row(r) for r in rows]
        except Exception:
            return []

    and_expr = _quote_fts_tokens(tokens, joiner=" ")
    for row in _run_fts(and_expr):
        k = (row["rel_path"], row["kv_key"])
        if k not in seen:
            seen.add(k)
            results.append(row)

    if len(results) < min(3, cap):
        filtered = [t for t in tokens if t.rstrip("*").lower() not in _KV_STOP_WORDS] or tokens
        or_expr = _quote_fts_tokens(filtered, joiner=" OR ")
        if or_expr and or_expr != and_expr:
            for row in _run_fts(or_expr):
                k = (row["rel_path"], row["kv_key"])
                if k not in seen:
                    seen.add(k)
                    results.append(row)
                    if len(results) >= cap:
                        break

    return results[:cap]


def create_kv_lookup_tool(
    get_ro_db_fn: Callable[[], Tuple[Any, bool]],
    emit: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """Create the ``lookup_kv_entry`` LangChain tool bound to a readonly DB getter."""
    _emit = emit or (lambda _ev: None)

    @tool(parse_docstring=True)
    def lookup_kv_entry(query: str, file_glob: str = "", k: int = 20) -> str:
        """Search indexed localization / configuration key-value catalogs bidirectionally.

        Use this to resolve UI display labels to property keys (e.g. DisplayKeys) or
        look up exact values/labels for a property key without scanning huge .properties files.

        Args:
            query: Display label text, key name, or keywords (e.g. 'Executed Bond Number' or 'Web.NewSubmission')
            file_glob: Optional path filter (e.g. '*display.properties')
            k: Maximum number of matching key-value entries to return (default 20)
        """
        _emit({
            "type": "tool_start",
            "tool": "lookup_kv_entry",
            "input": query,
            "timestamp": datetime.now().isoformat(),
        })
        db, should_close = get_ro_db_fn()
        if db is None or getattr(db, "conn", None) is None:
            return "Key-value catalog index is not available."
        try:
            hits = search_kv_entries(db.conn, query, file_glob=file_glob, limit=k)
            _emit({
                "type": "tool_end",
                "tool": "lookup_kv_entry",
                "result_count": len(hits),
                "timestamp": datetime.now().isoformat(),
            })
            if not hits:
                return f"No key-value catalog entries matched: {query}"
            lines = [f"## Key-Value Catalog Matches for `{query}` ({len(hits)} hits)\n"]
            for h in hits:
                loc = f":{h['line_num']}" if h.get("line_num") else ""
                lines.append(f"- `{h['kv_key']}` = `{h['kv_value']}` ({h['rel_path']}{loc})")
            return "\n".join(lines)
        except Exception as exc:
            logger.warning("lookup_kv_entry failed: %s", exc)
            return f"Key-value lookup failed: {exc}"
        finally:
            if should_close:
                try:
                    db.close()
                except Exception:
                    pass

    return lookup_kv_entry
