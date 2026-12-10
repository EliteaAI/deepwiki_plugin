"""Generic structured parsers for YAML, JSON, GraphQL, .properties catalogs, ZIP bundles, and binary safety."""

from __future__ import annotations

import json
import logging
import os
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..kv_catalog import iter_properties_entries
from .structured_xml_parser import RefTuple, _add_ref, parse_structured_xml_file

logger = logging.getLogger(__name__)

_LARGE_TEXT_THRESHOLD = 17_000
_SMALL_PROPS_MAX_BYTES = 128 * 1024
_SMALL_PROPS_MAX_ENTRIES = 1500
_MAX_STRUCTURED_AST_BYTES = 2 * 1024 * 1024
_MAX_STRUCTURED_CHUNKS = 32

# Strict ZIP safety bounds (mitigate zip bombs & zip-slip path traversal)
_ZIP_MAX_ENTRIES = 50
_ZIP_MAX_ENTRY_BYTES = 2 * 1024 * 1024
_ZIP_MAX_TOTAL_BYTES = 10 * 1024 * 1024

_BINARY_EXTS = frozenset({".pdf", ".doc", ".docx", ".png", ".jpg", ".jpeg", ".gif", ".zip", ".jar"})
_DOTTED_IDENT_RE = re.compile(r"\b(?:[a-z][a-z0-9_]*\.){2,}[A-Za-z_][A-Za-z0-9_]*\b")
_GQL_DEF_RE = re.compile(
    r"^\s*(?:extend\s+)?(?:type|input|interface|enum|union|scalar|schema)\s+([A-Za-z_]\w*)",
    re.MULTILINE,
)


def is_likely_binary(file_path: str) -> bool:
    """Return True if *file_path* appears to hold binary data (excluding handled ZIP containers)."""
    ext = Path(file_path).suffix.lower()
    if ext == ".gwrules":
        return False
    try:
        with open(file_path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return True
    if not head:
        return False
    if head.startswith((b"%PDF-", b"\xd0\xcf\x11\xe0", b"PK\x03\x04")) and ext in _BINARY_EXTS:
        return True
    if b"\x00" in head:
        return True
    return False


def _extract_dotted_refs_from_obj(
    obj: Any,
    refs: List[RefTuple],
    seen: Set[Tuple[str, str]],
    *,
    parent_key: str = "",
    depth: int = 0,
) -> None:
    if depth > 8 or len(refs) >= 80:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            klow = ks.lower()
            if klow in ("handlers", "handler", "class", "bean", "implementation") or (klow.startswith("x-") and "handler" in klow):
                if isinstance(v, (str, list)):
                    items = [v] if isinstance(v, str) else v
                    for item in items:
                        if isinstance(item, str) and item.strip():
                            _add_ref(refs, seen, item.strip(), "calls", f"config:{ks}")
            elif klow in ("schema-import", "extensions", "imports") or (
                klow.startswith("x-") and any(tok in klow for tok in ("schema", "extension", "import"))
            ):
                if isinstance(v, (dict, list)):
                    vals = v.values() if isinstance(v, dict) else v
                    for item in vals:
                        if isinstance(item, str) and "." in item:
                            _add_ref(refs, seen, item.strip(), "references", f"config:{ks}")
            elif klow in ("$ref", "targetNamespace".lower()) and isinstance(v, str):
                tail = v.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
                if tail and len(tail) > 2:
                    _add_ref(refs, seen, tail, "references", "config:$ref")
            _extract_dotted_refs_from_obj(v, refs, seen, parent_key=ks, depth=depth + 1)
    elif isinstance(obj, list):
        for item in obj[:100]:
            _extract_dotted_refs_from_obj(item, refs, seen, parent_key=parent_key, depth=depth + 1)
    elif isinstance(obj, str) and len(obj) < 300:
        for m in _DOTTED_IDENT_RE.finditer(obj):
            _add_ref(refs, seen, m.group(0), "references", f"config:{parent_key or 'value'}")


def _extract_refs_from_text(text: str, via: str = "config") -> List[RefTuple]:
    refs: List[RefTuple] = []
    seen: Set[Tuple[str, str]] = set()
    for m in _DOTTED_IDENT_RE.finditer(text or ""):
        _add_ref(refs, seen, m.group(0), "references", via)
        if len(refs) >= 60:
            break
    return refs


def _bounded_yaml_safe_load(
    content: str,
    *,
    max_nodes: int = 50_000,
    max_aliases: int = 500,
    max_depth: int = 32,
) -> Any:
    """Load YAML safely while bounding anchor/alias expansion and nesting depth."""
    import yaml

    class _BoundedSafeLoader(yaml.SafeLoader):
        def __init__(self, stream: Any) -> None:
            super().__init__(stream)
            self._node_count = 0
            self._alias_count = 0
            self._depth = 0

        def compose_node(self, parent: Any, index: Any) -> Any:
            if self._depth >= max_depth:
                raise ValueError("YAML nesting depth exceeds limit")
            self._node_count += 1
            if self._node_count > max_nodes:
                raise ValueError("YAML node count exceeds limit")
            if self.check_event(yaml.AliasEvent):
                self._alias_count += 1
                if self._alias_count > max_aliases:
                    raise ValueError("YAML alias expansion exceeds limit")
            self._depth += 1
            try:
                return super().compose_node(parent, index)
            finally:
                self._depth -= 1

    loader = _BoundedSafeLoader(content)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def parse_yaml_or_json(file_path: str, doc_type: str = "yaml") -> List[Dict[str, Any]]:
    """Parse YAML or JSON cleanly, splitting large specs by top-level keys."""
    section_type = f"{doc_type}_document"
    stem = Path(file_path).stem
    try:
        size = os.path.getsize(file_path)
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read(_MAX_STRUCTURED_AST_BYTES)
    except OSError:
        return []

    parsed: Any = None
    if size <= _MAX_STRUCTURED_AST_BYTES:
        try:
            if doc_type == "json":
                parsed = json.loads(content)
            else:
                parsed = _bounded_yaml_safe_load(content)
        except Exception:
            parsed = None

    refs: List[RefTuple] = []
    seen_refs: Set[Tuple[str, str]] = set()
    if parsed is not None:
        _extract_dotted_refs_from_obj(parsed, refs, seen_refs)
    else:
        refs = _extract_refs_from_text(content, via=doc_type)

    if len(content) <= _LARGE_TEXT_THRESHOLD:
        return [{
            "content": content,
            "summary": stem,
            "start_line": 1,
            "end_line": max(1, content.count("\n") + 1),
            "section_type": section_type,
            "refs": refs,
        }]

    # Large YAML/JSON: emit key-based structured sections when parsed as a dict
    if isinstance(parsed, dict) and parsed:
        chunks: List[Dict[str, Any]] = []
        for top_key, val in list(parsed.items())[:_MAX_STRUCTURED_CHUNKS]:
            try:
                serialized = json.dumps({top_key: val}, indent=2, ensure_ascii=False)
            except Exception:
                serialized = f"{top_key}: {str(val)[:6000]}"
            if len(serialized) > 10_000:
                serialized = serialized[:10_000] + "\n... [section truncated]"
            sec_refs: List[RefTuple] = []
            sec_seen: Set[Tuple[str, str]] = set()
            _extract_dotted_refs_from_obj({top_key: val}, sec_refs, sec_seen)
            chunks.append({
                "content": serialized,
                "summary": f"{stem}.{top_key}",
                "start_line": 1,
                "end_line": max(1, serialized.count("\n") + 1),
                "section_type": section_type,
                "refs": sec_refs or refs[:20],
            })
        return chunks

    # Oversized flat array/text fallback: clean bounded header + excerpt
    excerpt = content[:14_000]
    return [{
        "content": f"# Large {doc_type.upper()} ({size:,} bytes)\n\n{excerpt}\n... [truncated]",
        "summary": stem,
        "start_line": 1,
        "end_line": max(1, excerpt.count("\n") + 1),
        "section_type": section_type,
        "refs": refs[:40],
    }]


def parse_graphql(file_path: str) -> List[Dict[str, Any]]:
    """Parse GraphQL SDL or query filter files into ``schema_document`` chunks."""
    stem = Path(file_path).stem
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read(512 * 1024)
    except OSError:
        return []

    defs = _GQL_DEF_RE.findall(content)
    refs: List[RefTuple] = []
    seen: Set[Tuple[str, str]] = set()
    for d in defs[:40]:
        _add_ref(refs, seen, d, "references", "graphql:type")
    for tgt, rt, via in _extract_refs_from_text(content, via="graphql"):
        _add_ref(refs, seen, tgt, rt, via)

    summary = f"GraphQL {stem}: {', '.join(defs[:5])}" if defs else f"GraphQL {stem}"
    return [{
        "content": content[:_LARGE_TEXT_THRESHOLD],
        "summary": summary[:120],
        "start_line": 1,
        "end_line": max(1, content[:_LARGE_TEXT_THRESHOLD].count("\n") + 1),
        "section_type": "schema_document",
        "refs": refs,
    }]


def parse_properties_file(file_path: str, rel_path: str) -> Dict[str, Any]:
    """Parse ``.properties`` either as a small config chunk or a compact KV catalog summary."""
    stem = Path(file_path).stem
    try:
        file_size = os.path.getsize(file_path)
    except OSError:
        return {"chunks": [], "is_kv_catalog": False}

    # Check if small enough to keep directly as a config_document
    if file_size <= _SMALL_PROPS_MAX_BYTES:
        entry_count = 0
        for _ in iter_properties_entries(file_path):
            entry_count += 1
            if entry_count > _SMALL_PROPS_MAX_ENTRIES:
                break
        if entry_count <= _SMALL_PROPS_MAX_ENTRIES:
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
                    content = fh.read()
            except OSError:
                return {"chunks": [], "is_kv_catalog": False}
            return {
                "is_kv_catalog": False,
                "chunks": [{
                    "content": content[:_LARGE_TEXT_THRESHOLD],
                    "summary": stem,
                    "start_line": 1,
                    "end_line": max(1, content.count("\n") + 1),
                    "section_type": "config_document",
                    "refs": _extract_refs_from_text(content, via="properties"),
                }],
            }

    # Large localization / KV properties catalog -> stream stats into 1 compact node + kv_entries_fts
    prefix_counts: Counter = Counter()
    samples: List[str] = []
    total_entries = 0
    for key, val, _ln in iter_properties_entries(file_path):
        total_entries += 1
        top_prefix = key.split(".", 2)
        prefix_label = ".".join(top_prefix[:2]) if len(top_prefix) >= 2 else top_prefix[0]
        prefix_counts[prefix_label] += 1
        if len(samples) < 15:
            samples.append(f"- `{key}` = `{val[:120]}`")

    top_prefixes = ", ".join(f"`{p}` ({c:,})" for p, c in prefix_counts.most_common(15))
    summary_lines = [
        f"# Key-Value Properties Catalog: `{rel_path}`",
        f"- Total entries: **{total_entries:,}** ({file_size:,} bytes)",
        f"- Top key prefixes: {top_prefixes}" if top_prefixes else "",
        "- Use `lookup_kv_entry(query=..., file_glob=...)` for bidirectional key/label search.",
    ]
    if samples:
        summary_lines.append("\n## Sample Entries\n" + "\n".join(samples))

    summary_text = "\n".join(line for line in summary_lines if line)
    return {
        "is_kv_catalog": True,
        "chunks": [{
            "content": summary_text,
            "summary": f"{stem} ({total_entries:,} KV entries)",
            "start_line": 1,
            "end_line": len(summary_lines),
            "section_type": "config_document",
            "refs": [],
        }],
    }


def parse_zip_bundle(file_path: str, doc_type: str = "config") -> List[Dict[str, Any]]:
    """Safely inspect compressed config/rule archives (e.g. ``.gwrules``) with zip-slip/bomb bounds."""
    if not zipfile.is_zipfile(file_path):
        return []

    section_type = f"{doc_type}_document"
    stem = Path(file_path).stem
    chunks: List[Dict[str, Any]] = []
    total_read = 0

    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()[:_ZIP_MAX_ENTRIES]
            for info in infos:
                if info.is_dir():
                    continue
                member = (info.filename or "").replace("\\", "/")
                if not member or member.startswith("/") or ".." in member.split("/"):
                    logger.warning("Skipping unsafe zip member path '%s' in %s", member, file_path)
                    continue
                lower = member.lower()
                if not lower.endswith((".xml", ".json", ".yaml", ".yml", ".properties", ".txt")):
                    continue

                if total_read >= _ZIP_MAX_TOTAL_BYTES:
                    break

                with zf.open(info, "r") as zfh:
                    raw = zfh.read(_ZIP_MAX_ENTRY_BYTES + 1)
                if len(raw) > _ZIP_MAX_ENTRY_BYTES:
                    logger.warning("Truncating oversized zip member '%s' in %s", member, file_path)
                    raw = raw[:_ZIP_MAX_ENTRY_BYTES]
                total_read += len(raw)
                text = raw.decode("utf-8", errors="replace")
                if not text.strip():
                    continue

                if lower.endswith(".xml"):
                    xml_chunks = parse_structured_xml_file(
                        member, content=text, doc_type=doc_type
                    )
                    for ch in xml_chunks:
                        ch["section_type"] = section_type
                        ch["summary"] = f"{stem}/{Path(member).name}: {ch.get('summary', '')}".strip(": ")
                        chunks.append(ch)
                else:
                    excerpt = text[:6000]
                    chunks.append({
                        "content": f"### Archive Entry: `{member}`\n\n{excerpt}",
                        "summary": f"{stem}/{Path(member).name}",
                        "start_line": 1,
                        "end_line": max(1, excerpt.count("\n") + 1),
                        "section_type": section_type,
                        "refs": _extract_refs_from_text(excerpt, via="zip_bundle"),
                    })
                if len(chunks) >= _MAX_STRUCTURED_CHUNKS:
                    break
    except zipfile.BadZipFile:
        logger.debug("Invalid zip bundle %s", file_path)
        return []
    except Exception as exc:
        logger.warning("Failed parsing zip bundle %s: %s", file_path, exc)
        return []

    return chunks
