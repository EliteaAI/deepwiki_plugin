"""Generic post-merge linker connecting structured config/schema nodes and enhancements to code.

Runs in Phase 3b after all language subgraphs, documentation/config nodes, and
SQL/schema nodes have been merged into the unified MultiDiGraph. Resolves:
1. Explicit ``structured_refs`` emitted by XML/XSD/WSDL/YAML/JSON/GraphQL/ZIP
   parsers (e.g. type/class/entity/template/endpoint references).
2. Language enhancement targets (e.g. ``metadata["enhanced_target"]`` on
   enhancement classes/types) to their target schema/class/entity nodes.

All emitted edges use ``edge_class="cross_language"`` so downstream graph
persistence (`WRITER_ALLOWED_EDGE_CLASSES`), expansion, and API surface tools
preserve them uniformly.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

logger = logging.getLogger(__name__)

_MAX_AMBIGUOUS_MATCHES = 6
_MAX_TARGETS_PER_REF = 3
_FILE_SUFFIX_RE = re.compile(
    r"\.(?:xml|xsd|xsdi|wsdl|wsc|gx|pcf|eti|etx|eix|tti|ttx|tix|dti|"
    r"ya?ml|json|properties|gql|graphql|gs|gsx|gsp|gst|gr|grs|gosu|"
    r"java|py|ts|tsx|js|jsx|go|rs|cs|sql|ddl)$",
    re.IGNORECASE,
)

# Priority order when picking best targets among multiple candidates for a ref.
_CODE_PRIMARY_TYPES: Set[str] = {
    "class",
    "interface",
    "struct",
    "enum",
    "trait",
    "contract",
    "sql_table",
    "sql_view",
    "schema_document",
}
_DOC_CHUNK_RE = re.compile(r"_(?:section|chunk)$", re.IGNORECASE)


def _norm(value: str) -> str:
    return (value or "").strip().lower()


def _extract_enhanced_target(data: Dict[str, Any]) -> Optional[str]:
    target = data.get("enhanced_target")
    if isinstance(target, str) and target.strip():
        return target.strip()
    meta = data.get("metadata")
    if isinstance(meta, dict):
        t = meta.get("enhanced_target")
        if isinstance(t, str) and t.strip():
            return t.strip()
    sym = data.get("symbol")
    if sym is not None:
        sym_meta = getattr(sym, "metadata", None)
        if isinstance(sym_meta, dict):
            t = sym_meta.get("enhanced_target")
            if isinstance(t, str) and t.strip():
                return t.strip()
    return None


def _node_priority(data: Dict[str, Any]) -> Tuple[int, str]:
    ntype = str(data.get("type") or data.get("symbol_type") or "").lower()
    if ntype in _CODE_PRIMARY_TYPES:
        tier = 0
    elif _DOC_CHUNK_RE.search(ntype):
        tier = 2
    else:
        tier = 1
    rel_path = str(data.get("rel_path") or data.get("file_path") or "")
    return (tier, rel_path)


def _strip_doc_name_prefix(raw_name: str) -> List[str]:
    """Extract clean symbol/file names from structured or doc node names."""
    candidates: List[str] = []
    text = (raw_name or "").strip()
    if not text:
        return candidates
    candidates.append(text)
    # Handle names like "foo.eti [Entity Foo]" or "pkg.Class#chunk"
    head = text.split("[", 1)[0].split("#", 1)[0].strip()
    if head and head != text:
        candidates.append(head)
    # Also extract bracketed primary identifier like "[Entity OrderItem]"
    if "[" in text and "]" in text:
        bracket = text.split("[", 1)[1].rsplit("]", 1)[0].strip()
        parts = bracket.split()
        if parts:
            candidates.append(parts[-1])
    return candidates


def _build_node_indexes(
    graph: nx.MultiDiGraph,
) -> Tuple[
    Dict[str, List[str]],
    Dict[str, List[str]],
    Dict[str, List[str]],
    Dict[str, Tuple[int, str]],
]:
    by_full_name: Dict[str, List[str]] = defaultdict(list)
    by_simple_name: Dict[str, List[str]] = defaultdict(list)
    by_file_stem: Dict[str, List[str]] = defaultdict(list)
    priorities: Dict[str, Tuple[int, str]] = {}

    for node_id, data in graph.nodes(data=True):
        priorities[node_id] = _node_priority(data)
        ntype = str(data.get("type") or data.get("symbol_type") or "").lower()
        is_chunk = bool(_DOC_CHUNK_RE.search(ntype))

        raw_full = ""
        sym = data.get("symbol")
        if sym is not None:
            raw_full = str(getattr(sym, "full_name", "") or "")
        if not raw_full:
            raw_full = str(data.get("full_name") or "")
        if raw_full:
            by_full_name[_norm(raw_full)].append(node_id)

        name = str(data.get("name") or data.get("symbol_name") or "").strip()
        for cand in _strip_doc_name_prefix(name):
            norm_c = _norm(cand)
            if not norm_c:
                continue
            by_full_name[norm_c].append(node_id)
            simple = norm_c.rsplit(".", 1)[-1].rsplit("/", 1)[-1]
            if simple and (not is_chunk or simple == norm_c):
                by_simple_name[simple].append(node_id)

        rel_path = str(data.get("rel_path") or data.get("file_path") or "").strip()
        if rel_path and not is_chunk:
            stem = _norm(Path(rel_path).stem)
            if stem:
                by_file_stem[stem].append(node_id)
            dotted_rel = _norm(_FILE_SUFFIX_RE.sub("", rel_path).replace("/", "."))
            if dotted_rel:
                by_full_name[dotted_rel].append(node_id)

    return by_full_name, by_simple_name, by_file_stem, priorities


def _dedupe_ranked(
    node_ids: Iterable[str],
    source_id: str,
    priorities: Dict[str, Tuple[int, str]],
    limit: int = _MAX_TARGETS_PER_REF,
) -> List[str]:
    seen: Set[str] = set()
    uniq: List[str] = []
    for nid in node_ids:
        if nid == source_id or nid in seen:
            continue
        seen.add(nid)
        uniq.append(nid)
    uniq.sort(key=lambda nid: (priorities.get(nid, (9, "")), str(nid)))
    return uniq[:limit]


def _resolve_target_ref(
    target_ref: str,
    source_id: str,
    by_full_name: Dict[str, List[str]],
    by_simple_name: Dict[str, List[str]],
    by_file_stem: Dict[str, List[str]],
    priorities: Dict[str, Tuple[int, str]],
) -> List[str]:
    ref = _norm(target_ref)
    if not ref:
        return []

    # Strip known extensions if ref looks like a file path or qualified type name
    ref_no_ext = _FILE_SUFFIX_RE.sub("", ref)
    ref_dotted = ref_no_ext.replace("/", ".")

    # 1. Exact full_name / dotted path match
    for key in (ref, ref_dotted):
        exact = by_full_name.get(key)
        if exact:
            ranked = _dedupe_ranked(exact, source_id, priorities)
            if ranked:
                return ranked

    # 2. Simple name (last dot or slash segment), guarded against high ambiguity
    simple = ref_dotted.rsplit(".", 1)[-1]
    if simple and len(simple) >= 2:
        simple_matches = by_simple_name.get(simple)
        if simple_matches and len(simple_matches) <= _MAX_AMBIGUOUS_MATCHES:
            ranked = _dedupe_ranked(simple_matches, source_id, priorities)
            if ranked:
                return ranked

    # 3. File stem match (for config/schema files named after the entity/component)
    stem_key = _norm(Path(ref_no_ext).name)
    if stem_key and len(stem_key) >= 2:
        stem_matches = by_file_stem.get(stem_key)
        if stem_matches and len(stem_matches) <= _MAX_AMBIGUOUS_MATCHES:
            ranked = _dedupe_ranked(stem_matches, source_id, priorities)
            if ranked:
                return ranked

    return []


def link_config_and_schema_to_code(graph: Optional[nx.MultiDiGraph]) -> int:
    """Link structured config/schema nodes and enhancement targets in ``graph``.

    Populates ``cross_language`` edges with ``created_by="config_code_linker"``
    and strips temporary ``structured_refs`` attributes from graph nodes so
    downstream SQLite/embedding persistence remains lean.

    Returns the total number of edges added.
    """
    if graph is None or graph.number_of_nodes() == 0:
        return 0

    by_full_name, by_simple_name, by_file_stem, priorities = _build_node_indexes(graph)
    added = 0

    for node_id, data in list(graph.nodes(data=True)):
        raw_refs = data.pop("structured_refs", None)
        pending_refs: List[Tuple[str, str, str]] = []

        if isinstance(raw_refs, list):
            for entry in raw_refs:
                if isinstance(entry, (list, tuple)) and len(entry) == 3:
                    t_ref, rel_type, via_label = entry
                    if isinstance(t_ref, str) and t_ref.strip():
                        pending_refs.append(
                            (
                                t_ref.strip(),
                                str(rel_type or "references").strip() or "references",
                                str(via_label or "structured_ref").strip() or "structured_ref",
                            )
                        )

        enhanced_target = _extract_enhanced_target(data)
        if enhanced_target:
            pending_refs.append((enhanced_target, "enhances", "enhancement"))

        if not pending_refs:
            continue

        seen_edges: Set[Tuple[str, str]] = set()
        for target_ref, rel_type, via_label in pending_refs:
            targets = _resolve_target_ref(
                target_ref,
                node_id,
                by_full_name,
                by_simple_name,
                by_file_stem,
                priorities,
            )
            for tid in targets:
                edge_id = (tid, rel_type)
                if edge_id in seen_edges or graph.has_edge(node_id, tid, key=rel_type):
                    continue
                seen_edges.add(edge_id)
                graph.add_edge(
                    node_id,
                    tid,
                    key=rel_type,
                    relationship_type=rel_type,
                    type=rel_type,
                    edge_class="cross_language",
                    weight=0.9,
                    created_by="config_code_linker",
                    annotations={"via": [via_label], "confidence": "EXTRACTED"},
                    provenance={
                        "source": "config_code_linker",
                        "matcher": "structured_ref" if via_label != "enhancement" else "enhancement",
                        "target_ref": target_ref,
                    },
                )
                added += 1

    if added:
        logger.info("config_code_linker: added %d cross_language edge(s)", added)
    return added
