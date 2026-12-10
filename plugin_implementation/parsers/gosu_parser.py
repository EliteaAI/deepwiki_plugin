"""Structural rich parser for Gosu source, enhancements, rules, scripts, and templates.

Handles ``.gs`` (classes/interfaces/enums), ``.gsx`` (entity/class enhancements),
``.gr`` / ``.grs`` (rule actions/sets), ``.gsp`` / ``.gosu`` (scripts), and
``.gst`` (Gosu HTML/text templates) without tree-sitter, producing standardized
``ParseResult`` symbols and cross-file relationships compatible with
``EnhancedUnifiedGraphBuilder``.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .base_parser import (
    BaseParser,
    LanguageCapabilities,
    ParseResult,
    Position,
    Range,
    Relationship,
    RelationshipType,
    Scope,
    Symbol,
    SymbolType,
)

logger = logging.getLogger(__name__)

_PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z_][\w.]*)", re.MULTILINE)
_USES_RE = re.compile(r"^\s*uses\s+([A-Za-z_][\w.]*(?:\.\*)?)", re.MULTILINE)
_PARAMS_TAG_RE = re.compile(r"<%@\s*params\s*\(([^)]*)\)\s*%>")
_RULE_NAME_RE = re.compile(r'@gw\.rules\.RuleName\(\s*"([^"]+)"\s*\)')

_CONTAINER_DECL_RE = re.compile(
    r"^\s*(?:(?:public|internal|protected|private|abstract|final|static)\s+)*"
    r"(class|interface|enum|enhancement)\s+"
    r"([A-Za-z_]\w*)"
    r"(?:\s*<[^>]*>)?"
    r"(?:\s*:\s*([A-Za-z_][\w.]*(?:\s*<[^>]*>)?))?"
    r"(?:\s+extends\s+([A-Za-z_][\w.]*(?:\s*<[^>]*>)?))?"
    r"(?:\s+implements\s+([^{]+))?",
    re.MULTILINE,
)

_MEMBER_DECL_RE = re.compile(
    r"^\s*(?:(?:public|internal|protected|private|override|static|final|abstract)\s+)*"
    r"(function|property\s+(?:get|set)|construct)\s*"
    r"(?:([A-Za-z_]\w*)\s*)?"
    r"(?:<[^>]*>\s*)?"
    r"\(([^)]*)\)"
    r"(?:\s*:\s*([A-Za-z_][\w.<>\[\]?]*))?",
)

_METHOD_CALL_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\.([A-Za-z_]\w*)\s*\(")
_TYPE_IDENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]{2,})\b")


def _strip_comments_preserve_lines(source: str) -> str:
    """Replace comments with spaces while keeping newlines intact for accurate line numbers."""
    out: List[str] = []
    i = 0
    n = len(source)
    in_str: Optional[str] = None
    in_block = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_block:
            if ch == "*" and nxt == "/":
                out.append("  ")
                i += 2
                in_block = False
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            in_block = True
            continue
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_block_end_line(lines: List[str], start_idx: int) -> int:
    """Find closing brace line (0-based) starting from *start_idx*, or last line."""
    depth = 0
    opened = False
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        for ch in line:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth <= 0:
                    return idx
    return len(lines) - 1


def _extract_leading_doc(orig_lines: List[str], decl_idx: int) -> str:
    """Extract contiguous ``//`` or ``/* ... */`` comments immediately above *decl_idx*."""
    doc_lines: List[str] = []
    idx = decl_idx - 1
    while idx >= 0:
        s = orig_lines[idx].strip()
        if not s:
            if doc_lines:
                break
            idx -= 1
            continue
        if s.startswith("//"):
            doc_lines.append(s[2:].strip())
            idx -= 1
            continue
        if s.startswith("/*") or s.startswith("*") or s.endswith("*/"):
            cleaned = s.lstrip("/*").rstrip("*/").strip()
            if cleaned:
                doc_lines.append(cleaned)
            idx -= 1
            continue
        break
    doc_lines.reverse()
    return "\n".join(doc_lines[:10])


class GosuParser(BaseParser):
    """Structural multi-file parser for Gosu language files."""

    SUPPORTED_EXTENSIONS = {".gs", ".gsx", ".gsp", ".gst", ".gr", ".grs", ".gosu"}

    def __init__(self):
        super().__init__("gosu")
        self.symbol_registry: Dict[str, str] = {}        # fqn -> file_path
        self.simple_name_registry: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    def _define_capabilities(self) -> LanguageCapabilities:
        return LanguageCapabilities(
            language="gosu",
            supported_symbols={
                SymbolType.CLASS,
                SymbolType.INTERFACE,
                SymbolType.ENUM,
                SymbolType.FUNCTION,
                SymbolType.METHOD,
                SymbolType.PROPERTY,
                SymbolType.CONSTRUCTOR,
            },
            supported_relationships={
                RelationshipType.IMPORTS,
                RelationshipType.DEFINES,
                RelationshipType.INHERITANCE,
                RelationshipType.IMPLEMENTATION,
                RelationshipType.CALLS,
                RelationshipType.USES_TYPE,
                RelationshipType.REFERENCES,
            },
            supports_ast_parsing=False,
            supports_cross_file_analysis=True,
            has_classes=True,
            has_interfaces=True,
            has_namespaces=True,
            has_generics=True,
            has_annotations=True,
        )

    def _get_supported_extensions(self) -> Set[str]:
        return set(self.SUPPORTED_EXTENSIONS)

    def clear_registries(self) -> None:
        self.symbol_registry.clear()
        self.simple_name_registry.clear()

    def extract_symbols(self, ast_node: Any, file_path: str) -> List[Symbol]:
        """Required by BaseParser ABC; delegates to ``parse_file``."""
        return self.parse_file(file_path).symbols

    def extract_relationships(
        self, ast_node: Any, symbols: List[Symbol], file_path: str
    ) -> List[Relationship]:
        """Required by BaseParser ABC; delegates to ``parse_file``."""
        return self.parse_file(file_path).relationships

    def parse_file(
        self, file_path: Union[str, Path], content: Optional[str] = None
    ) -> ParseResult:
        fp = str(file_path)
        if content is None:
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
            except OSError as exc:
                return ParseResult(file_path=fp, language="gosu", symbols=[], relationships=[], errors=[str(exc)])

        ext = Path(fp).suffix.lower()
        stem = Path(fp).stem
        orig_lines = content.splitlines()
        cleaned = _strip_comments_preserve_lines(content)
        clean_lines = cleaned.splitlines()

        pkg_match = _PACKAGE_RE.search(cleaned)
        package_name = pkg_match.group(1).strip() if pkg_match else ""

        imports: List[str] = []
        import_lines: Dict[str, int] = {}
        for m in _USES_RE.finditer(cleaned):
            imp = m.group(1).strip()
            line_num = cleaned[: m.start()].count("\n") + 1
            imports.append(imp)
            import_lines[imp] = line_num

        symbols: List[Symbol] = []
        relationships: List[Relationship] = []
        primary_container: Optional[Symbol] = None

        # Parse class / interface / enum / enhancement containers
        container_spans: List[Tuple[Symbol, int, int]] = []
        for m in _CONTAINER_DECL_RE.finditer(cleaned):
            kind = m.group(1).lower()
            name = m.group(2).strip()
            enhanced_target = (m.group(3) or "").split("<", 1)[0].strip()
            super_cls = (m.group(4) or "").split("<", 1)[0].strip()
            impl_raw = (m.group(5) or "").strip()

            start_idx = cleaned[: m.start()].count("\n")
            end_idx = _find_block_end_line(clean_lines, start_idx)
            sym_type = (
                SymbolType.INTERFACE if kind == "interface"
                else SymbolType.ENUM if kind == "enum"
                else SymbolType.CLASS
            )
            fqn = f"{package_name}.{name}" if package_name else name
            src_slice = "\n".join(orig_lines[start_idx : min(end_idx + 1, start_idx + 400)])
            metadata: Dict[str, Any] = {"gosu_kind": kind}
            if kind == "enhancement" and enhanced_target:
                metadata["enhanced_target"] = enhanced_target

            sym = Symbol(
                name=name,
                symbol_type=sym_type,
                scope=Scope.GLOBAL,
                range=Range(Position(start_idx + 1, 0), Position(end_idx + 1, 0)),
                file_path=fp,
                full_name=fqn,
                docstring=_extract_leading_doc(orig_lines, start_idx),
                source_text=src_slice,
                signature=orig_lines[start_idx].strip()[:200],
                metadata=metadata,
            )
            symbols.append(sym)
            container_spans.append((sym, start_idx, end_idx))
            if primary_container is None:
                primary_container = sym

            rel_range = Range(Position(start_idx + 1, 0), Position(start_idx + 1, 1))
            if super_cls:
                relationships.append(Relationship(
                    source_symbol=name,
                    target_symbol=super_cls,
                    relationship_type=RelationshipType.INHERITANCE,
                    source_file=fp,
                    source_range=rel_range,
                ))
            if impl_raw:
                for iface in impl_raw.split(","):
                    iface_clean = iface.split("<", 1)[0].strip()
                    if iface_clean:
                        relationships.append(Relationship(
                            source_symbol=name,
                            target_symbol=iface_clean,
                            relationship_type=RelationshipType.IMPLEMENTATION,
                            source_file=fp,
                            source_range=rel_range,
                        ))
            if enhanced_target:
                relationships.append(Relationship(
                    source_symbol=name,
                    target_symbol=enhanced_target,
                    relationship_type=RelationshipType.REFERENCES,
                    source_file=fp,
                    source_range=rel_range,
                    annotations={"via": ["enhancement_target"]},
                ))

        # Parse script/rule/template top-level file symbol when no class container exists
        if not container_spans:
            rule_m = _RULE_NAME_RE.search(content)
            rule_name = rule_m.group(1).strip() if rule_m else ""
            params_m = _PARAMS_TAG_RE.search(content)
            sig = rule_name or (f"params({params_m.group(1).strip()})" if params_m else stem)
            sym_name = stem
            fqn = f"{package_name}.{sym_name}" if package_name else sym_name
            kind_label = (
                "rule" if ext in (".gr", ".grs")
                else "template" if ext == ".gst"
                else "script"
            )
            top_sym = Symbol(
                name=sym_name,
                symbol_type=SymbolType.FUNCTION,
                scope=Scope.GLOBAL,
                range=Range(Position(1, 0), Position(max(1, len(orig_lines)), 0)),
                file_path=fp,
                full_name=fqn,
                docstring=rule_name or _extract_leading_doc(orig_lines, 0),
                source_text="\n".join(orig_lines[:400]),
                signature=f"{kind_label} {sig}"[:200],
                metadata={"gosu_kind": kind_label, "rule_name": rule_name},
            )
            symbols.append(top_sym)
            primary_container = top_sym
            if params_m:
                for param_part in params_m.group(1).split(","):
                    if ":" in param_part:
                        ptype = param_part.split(":", 1)[1].strip()
                        if ptype:
                            relationships.append(Relationship(
                                source_symbol=sym_name,
                                target_symbol=ptype,
                                relationship_type=RelationshipType.USES_TYPE,
                                source_file=fp,
                                source_range=Range(Position(1, 0), Position(1, 1)),
                            ))

        # Extract methods, properties, constructors inside containers (or script functions)
        for line_idx, line in enumerate(clean_lines):
            m = _MEMBER_DECL_RE.match(line)
            if not m:
                continue
            member_kind = re.sub(r"\s+", " ", m.group(1).lower())
            raw_name = (m.group(2) or "").strip()
            params_raw = (m.group(3) or "").strip()
            ret_type = (m.group(4) or "").strip()

            parent_sym: Optional[Symbol] = None
            for c_sym, c_start, c_end in container_spans:
                if c_start < line_idx <= c_end:
                    parent_sym = c_sym
                    break

            if member_kind == "construct":
                m_name = f"{parent_sym.name}.construct" if parent_sym else "construct"
                m_type = SymbolType.CONSTRUCTOR
            elif member_kind.startswith("property"):
                m_name = raw_name or "property"
                m_type = SymbolType.PROPERTY
            else:
                m_name = raw_name or "function"
                m_type = SymbolType.METHOD if parent_sym else SymbolType.FUNCTION

            end_idx = _find_block_end_line(clean_lines, line_idx) if "{" in line else line_idx
            parent_fqn = parent_sym.full_name if parent_sym else package_name
            fqn = f"{parent_fqn}.{m_name}" if parent_fqn else m_name
            param_types = self._extract_param_types(params_raw)

            sym = Symbol(
                name=m_name,
                symbol_type=m_type,
                scope=Scope.CLASS if parent_sym else Scope.GLOBAL,
                range=Range(Position(line_idx + 1, 0), Position(end_idx + 1, 0)),
                file_path=fp,
                parent_symbol=parent_sym.name if parent_sym else None,
                full_name=fqn,
                docstring=_extract_leading_doc(orig_lines, line_idx),
                return_type=ret_type or None,
                parameter_types=param_types,
                source_text="\n".join(orig_lines[line_idx : min(end_idx + 1, line_idx + 150)]),
                signature=orig_lines[line_idx].strip()[:200],
            )
            symbols.append(sym)
            rel_range = Range(Position(line_idx + 1, 0), Position(line_idx + 1, 1))
            if parent_sym:
                relationships.append(Relationship(
                    source_symbol=parent_sym.name,
                    target_symbol=m_name,
                    relationship_type=RelationshipType.DEFINES,
                    source_file=fp,
                    source_range=rel_range,
                    annotations={"container_type": "class"},
                ))
            for pt in param_types + ([ret_type] if ret_type else []):
                clean_pt = pt.split("<", 1)[0].strip("[]?")
                if clean_pt and clean_pt[0].isupper():
                    relationships.append(Relationship(
                        source_symbol=m_name,
                        target_symbol=clean_pt,
                        relationship_type=RelationshipType.USES_TYPE,
                        source_file=fp,
                        source_range=rel_range,
                    ))

        # Emit import and static helper call relationships anchored on primary container
        if primary_container:
            for imp, imp_line in import_lines.items():
                target_short = imp.rstrip(".*").rsplit(".", 1)[-1]
                relationships.append(Relationship(
                    source_symbol=primary_container.name,
                    target_symbol=imp,
                    relationship_type=RelationshipType.IMPORTS,
                    source_file=fp,
                    source_range=Range(Position(imp_line, 0), Position(imp_line, 1)),
                ))
                if target_short and target_short[0].isupper():
                    relationships.append(Relationship(
                        source_symbol=primary_container.name,
                        target_symbol=target_short,
                        relationship_type=RelationshipType.REFERENCES,
                        source_file=fp,
                        source_range=Range(Position(imp_line, 0), Position(imp_line, 1)),
                    ))

            seen_calls: Set[str] = set()
            for idx, line in enumerate(clean_lines, 1):
                for cm in _METHOD_CALL_RE.finditer(line):
                    cls_name, method_name = cm.group(1), cm.group(2)
                    if cls_name == primary_container.name:
                        continue
                    call_target = f"{cls_name}.{method_name}"
                    if call_target not in seen_calls and len(seen_calls) < 80:
                        seen_calls.add(call_target)
                        relationships.append(Relationship(
                            source_symbol=primary_container.name,
                            target_symbol=cls_name,
                            relationship_type=RelationshipType.CALLS,
                            source_file=fp,
                            source_range=Range(Position(idx, 0), Position(idx, 1)),
                        ))

        res = ParseResult(
            file_path=fp,
            language="gosu",
            symbols=symbols,
            relationships=relationships,
            imports=imports,
            dependencies=set(imports),
        )
        return self.validate_result(res)

    @staticmethod
    def _extract_param_types(params_raw: str) -> List[str]:
        types: List[str] = []
        for part in (params_raw or "").split(","):
            if ":" in part:
                ptype = part.split(":", 1)[1].split("=", 1)[0].strip()
                if ptype:
                    types.append(ptype)
        return types

    def parse_multiple_files(
        self, file_paths: List[str], max_workers: int = 4
    ) -> Dict[str, ParseResult]:
        """Two-pass multi-file Gosu parsing with cross-file target resolution."""
        self.clear_registries()
        results: Dict[str, ParseResult] = {}

        for fp in file_paths:
            res = self.parse_file(fp)
            results[fp] = res
            for sym in res.symbols:
                if sym.symbol_type in (
                    SymbolType.CLASS, SymbolType.INTERFACE, SymbolType.ENUM, SymbolType.FUNCTION
                ):
                    if sym.full_name:
                        self.symbol_registry[sym.full_name] = fp
                    self.simple_name_registry[sym.name].append((sym.full_name or sym.name, fp))

        # Pass 2: enrich target_file on cross-file relationships using FQN + imports
        for fp, res in results.items():
            imported_fqns = {imp.rsplit(".", 1)[-1]: imp for imp in res.imports}
            for rel in res.relationships:
                if rel.target_file:
                    continue
                tgt = rel.target_symbol
                if tgt in self.symbol_registry:
                    rel.target_file = self.symbol_registry[tgt]
                    continue
                short = tgt.rsplit(".", 1)[-1]
                fqn_guess = imported_fqns.get(short)
                if fqn_guess and fqn_guess in self.symbol_registry:
                    rel.target_file = self.symbol_registry[fqn_guess]
                    continue
                candidates = self.simple_name_registry.get(short, [])
                if len(candidates) == 1:
                    rel.target_file = candidates[0][1]

        return results
