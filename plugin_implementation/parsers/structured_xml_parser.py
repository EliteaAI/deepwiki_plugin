"""Generic streaming XML / XSD / WSDL / UI / config structured parser.

Handles arbitrary XML documents (Spring/Maven configs, WSDL/XSD schemas,
declarative UI templates, entity/typelist schemas, workflows, rule/rating
definitions) with bounded O(1) memory via ``xml.etree.ElementTree.iterparse``
and homogeneous bulk-row collapse. Zero external DTD/network resolution.
"""

from __future__ import annotations

import io
import logging
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

_MAX_XML_ELEMENTS = 400_000
_MAX_CHUNKS_PER_FILE = 64
_SMALL_XML_FULL_BYTES = 14_000
_CHUNK_TARGET_CHARS = 8_000
_BULK_SAMPLE_LIMIT = 3
_BULK_THRESHOLD = 15

RefTuple = Tuple[str, str, str]  # (target_ref, relationship_type, via_label)

# Common XML attribute names across ecosystems that reference code symbols, types,
# schemas, screens, or handlers.
_ATTR_REF_RULES: Dict[str, Tuple[str, str]] = {
    "class": ("references", "xml_attr:class"),
    "type": ("uses_type", "xml_attr:type"),
    "supertype": ("inheritance", "xml_attr:supertype"),
    "extends": ("inheritance", "xml_attr:extends"),
    "implements": ("implementation", "xml_attr:implements"),
    "interface": ("implementation", "xml_attr:interface"),
    "fkentity": ("references", "xml_attr:fkentity"),
    "arrayentity": ("references", "xml_attr:arrayentity"),
    "owner": ("references", "xml_attr:owner"),
    "entity": ("references", "xml_attr:entity"),
    "typelist": ("uses_type", "xml_attr:typelist"),
    "handler": ("calls", "xml_attr:handler"),
    "def": ("references", "xml_attr:def"),
    "policylinecode": ("references", "xml_attr:policyLineCode"),
    "policylinepattern": ("references", "xml_attr:policyLinePattern"),
    "product": ("references", "xml_attr:product"),
    "coveragecode": ("references", "xml_attr:coverageCode"),
    "subtype": ("inheritance", "xml_attr:subtype"),
    "provider": ("references", "xml_attr:provider"),
    "bean": ("references", "xml_attr:bean"),
    "ref": ("references", "xml_attr:ref"),
}

_DOTTED_TYPE_RE = re.compile(
    r"\b(?:[a-z][a-z0-9_]*\.){2,}[A-Za-z_][A-Za-z0-9_]*\b"
)
_CALL_SITE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_]+(?:Helper|Controller|Utils?|Service|Handler|Scripts?|API|Popup|Page|InputSet|PanelSet|WF(?:_Ext)?|DTO))\b"
)
_DISPLAY_KEY_RE = re.compile(r'DisplayKey\.get\(\s*["\']([^"\']+)["\']')

_XML_PRIMITIVES = frozenset({
    "string", "boolean", "int", "integer", "long", "decimal", "float", "double",
    "date", "datetime", "money", "shorttext", "mediumtext", "longtext", "bit",
    "varchar", "text", "xsd:string", "xsd:boolean", "xsd:int", "xsd:integer",
    "xs:string", "xs:boolean", "xs:int", "xs:integer", "object", "void",
})


def _local_tag(tag: str) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _attr_ci(attrib: Dict[str, str], *names: str) -> str:
    if not attrib:
        return ""
    lowered = {k.split("}")[-1].lower(): v for k, v in attrib.items()}
    for name in names:
        val = lowered.get(name.lower())
        if val:
            return str(val).strip()
    return ""


def _add_ref(
    refs: List[RefTuple],
    seen: Set[Tuple[str, str]],
    target: str,
    rel_type: str = "references",
    via: str = "xml",
) -> None:
    t = (target or "").strip()
    if not t or len(t) < 2 or t.lower() in _XML_PRIMITIVES:
        return
    if t.startswith(("http://", "https://", "urn:", "true", "false")):
        return
    # Strip generic brackets e.g. entity.PolicyPeriod -> keep FQN and also tail
    t = t.split("<", 1)[0].strip()
    key = (t, rel_type)
    if key not in seen:
        seen.add(key)
        refs.append((t, rel_type, via))


def _scan_element_refs(elem: ET.Element, refs: List[RefTuple], seen: Set[Tuple[str, str]]) -> None:
    """Recursively extract semantic code/type/UI references from attributes and text."""
    for raw_k, raw_v in (elem.attrib or {}).items():
        lk = _local_tag(raw_k).lower()
        val = (raw_v or "").strip()
        if not val:
            continue
        if lk in _ATTR_REF_RULES:
            rel_t, via = _ATTR_REF_RULES[lk]
            clean_val = val.split("(", 1)[0].strip()
            _add_ref(refs, seen, clean_val, rel_t, via)
        for m in _DOTTED_TYPE_RE.finditer(val):
            _add_ref(refs, seen, m.group(0), "references", f"xml_expr:{lk}")
        for m in _CALL_SITE_RE.finditer(val):
            _add_ref(refs, seen, m.group(1), "references", f"xml_symbol:{lk}")

    tag_low = _local_tag(elem.tag).lower()
    if tag_low in (
        "type-name", "inscopevaluetype", "parametertype", "availabilityscript",
        "initializescript", "existencescript", "enter", "exit", "implementation",
    ):
        txt = (elem.text or "").strip()
        if txt:
            for m in _DOTTED_TYPE_RE.finditer(txt):
                _add_ref(refs, seen, m.group(0), "references", f"xml_tag:{_local_tag(elem.tag)}")
            for m in _CALL_SITE_RE.finditer(txt):
                _add_ref(refs, seen, m.group(1), "references", f"xml_tag:{_local_tag(elem.tag)}")
            if len(txt) < 120 and " " not in txt and "." in txt:
                _add_ref(refs, seen, txt, "references", f"xml_tag:{_local_tag(elem.tag)}")

    for txt_part in (elem.text, *(a for a in (elem.attrib or {}).values())):
        if txt_part:
            for m in _DISPLAY_KEY_RE.finditer(txt_part):
                _add_ref(refs, seen, m.group(1), "references", "display_key")


def _collect_all_refs(elem: ET.Element) -> List[RefTuple]:
    refs: List[RefTuple] = []
    seen: Set[Tuple[str, str]] = set()
    for node in elem.iter():
        _scan_element_refs(node, refs, seen)
        if len(refs) >= 80:
            break
    return refs


def _summarize_entity_or_typelist(elem: ET.Element) -> Tuple[str, str]:
    tag = _local_tag(elem.tag)
    name = _attr_ci(elem.attrib, "entity", "name", "type", "code")
    desc = _attr_ci(elem.attrib, "desc")
    super_t = _attr_ci(elem.attrib, "supertype", "subtype", "extends")
    title = f"{tag} `{name}`" if name else tag
    lines = [f"### {title}"]
    if super_t:
        lines.append(f"- Extends/Subtype: `{super_t}`")
    if desc:
        lines.append(f"- Description: {desc}")

    members: List[str] = []
    events: List[str] = []
    for child in elem:
        ct = _local_tag(child.tag)
        cname = _attr_ci(child.attrib, "name", "code", "interface")
        if ct == "events":
            for ev in child:
                ev_name = _attr_ci(ev.attrib, "name")
                if ev_name:
                    events.append(ev_name)
        elif ct == "implementsInterface":
            if cname:
                members.append(f"implements `{cname}`")
        elif ct in ("column", "typekey", "foreignkey", "array", "onetoone", "monetaryamount", "typecode"):
            cdesc = _attr_ci(child.attrib, "desc")
            ctype = _attr_ci(child.attrib, "type", "typelist", "fkentity", "arrayentity")
            spec = f"{ct} `{cname}`"
            if ctype:
                spec += f" ({ctype})"
            if cdesc:
                spec += f" — {cdesc[:120]}"
            members.append(spec)
    if events:
        lines.append(f"- Events: {', '.join(events[:20])}")
    if members:
        lines.append("- Members:\n  - " + "\n  - ".join(members[:80]))
        if len(members) > 80:
            lines.append(f"  - ... (+{len(members) - 80} more members)")
    return title, "\n".join(lines)


def _summarize_pcf_or_ui(elem: ET.Element) -> Tuple[str, str]:
    tag = _local_tag(elem.tag)
    requires: List[str] = []
    variables: List[str] = []
    bindings: List[str] = []
    display_keys: List[str] = []
    refs_ui: List[str] = []
    container_id = _attr_ci(elem.attrib, "id")

    for node in elem.iter():
        nt = _local_tag(node.tag)
        nid = _attr_ci(node.attrib, "id")
        if not container_id and nt in ("Page", "Popup", "Screen", "PanelSet", "InputSet", "DetailView", "ListViewPanel", "Wizard") and nid:
            container_id = f"{nt}:{nid}"
        if nt == "Require":
            requires.append(f"{_attr_ci(node.attrib, 'name')}: {_attr_ci(node.attrib, 'type')}")
        elif nt == "Variable":
            vname = _attr_ci(node.attrib, "name")
            vtype = _attr_ci(node.attrib, "type") or _attr_ci(node.attrib, "initialValue")
            if vname:
                variables.append(f"`{vname}` ({vtype})")
        elif nt in ("InputSetRef", "PanelRef", "ListViewInput"):
            rdef = _attr_ci(node.attrib, "def")
            if rdef:
                refs_ui.append(rdef.split("(", 1)[0])
        val = _attr_ci(node.attrib, "value", "editable", "visible", "required", "action", "requestValidationExpression")
        lbl = _attr_ci(node.attrib, "label")
        if lbl:
            m = _DISPLAY_KEY_RE.search(lbl)
            if m:
                display_keys.append(f"{m.group(1)}" + (f" -> `{_attr_ci(node.attrib, 'value')}`" if _attr_ci(node.attrib, "value") else ""))
        elif val and len(bindings) < 60:
            item_lbl = nid or nt
            bindings.append(f"{item_lbl}: `{val}`")

    title = container_id or tag
    lines = [f"### UI `{title}` ({tag})"]
    if requires:
        lines.append("- Parameters: " + ", ".join(requires[:15]))
    if variables:
        lines.append("- Controllers/Variables: " + ", ".join(variables[:20]))
    if refs_ui:
        lines.append("- Child UI Refs: " + ", ".join(dict.fromkeys(refs_ui[:25])))
    if display_keys:
        lines.append("- Labels & DisplayKeys:\n  - " + "\n  - ".join(display_keys[:40]))
    if bindings:
        lines.append("- Data/Rule Bindings:\n  - " + "\n  - ".join(bindings[:40]))
    return title, "\n".join(lines)


def _summarize_product_or_workflow(elem: ET.Element) -> Tuple[str, str]:
    tag = _local_tag(elem.tag)
    ident = _attr_ci(elem.attrib, "codeIdentifier", "subtype", "public-id", "interface", "id", "name")
    title = f"{tag} `{ident}`" if ident else tag
    lines = [f"### {title}"]
    important_attrs = [
        f"{_local_tag(k)}={v}"
        for k, v in (elem.attrib or {}).items()
        if v and _local_tag(k) not in ("public-id",)
    ]
    if important_attrs:
        lines.append("- Attributes: " + ", ".join(important_attrs[:12]))

    scripts: List[str] = []
    steps_or_children: List[str] = []
    for node in elem.iter():
        nt = _local_tag(node.tag)
        if nt in ("AvailabilityScript", "InitializeScript", "ExistenceScript", "Enter", "Exit", "Trigger"):
            txt = (node.text or "").strip()
            if txt:
                scripts.append(f"{nt}: `{txt[:160]}`")
        elif nt in ("AutoStep", "ManualStep", "Outcome", "ActivityStep", "CovTermPattern", "CoverageSelection", "PluginImplementation", "ValidatorDef"):
            sid = _attr_ci(node.attrib, "id", "codeIdentifier", "coverageCode", "class", "name", "type")
            if sid:
                steps_or_children.append(f"{nt}: `{sid}`")

    if scripts:
        lines.append("- Scripts/Actions:\n  - " + "\n  - ".join(scripts[:25]))
    if steps_or_children:
        lines.append("- Elements/Steps:\n  - " + "\n  - ".join(steps_or_children[:40]))
        if len(steps_or_children) > 40:
            lines.append(f"  - ... (+{len(steps_or_children) - 40} more)")
    return title, "\n".join(lines)


def _summarize_calc_or_rate(elem: ET.Element) -> Tuple[str, str]:
    """Compact summary for verbose CalcRoutineDefinition / RateBook / RateTableDefinition."""
    tag = _local_tag(elem.tag)
    child_text = {
        _local_tag(c.tag): (c.text or "").strip()
        for c in elem
        if (c.text or "").strip()
    }
    code = child_text.get("Code") or child_text.get("TableCode") or child_text.get("BookCode") or _attr_ci(elem.attrib, "public-id")
    name = child_text.get("Name") or child_text.get("TableName") or child_text.get("BookName") or ""
    line = child_text.get("PolicyLinePatternCode") or ""
    title = f"{tag} `{code or name or tag}`"
    lines = [f"### {title}" + (f" ({name})" if name and name != code else "")]
    if line:
        lines.append(f"- Line: `{line}`")

    step_lines: List[str] = []
    in_scope_types: Set[str] = set()
    table_codes: Set[str] = set()
    for node in elem.iter():
        nt = _local_tag(node.tag)
        if nt in ("InScopeValueType", "ParameterType") and (node.text or "").strip():
            in_scope_types.add(node.text.strip())
        elif nt in ("TableCode", "RateTableDefinition") and (node.text or "").strip():
            table_codes.add(node.text.strip())
        elif nt == "ColumnName" and (node.text or "").strip():
            table_codes.add(node.text.strip())
        elif nt == "CalcStepDefinition":
            c_map = {_local_tag(c.tag): (c.text or "").strip() for c in node if (c.text or "").strip()}
            op = c_map.get("StepType") or c_map.get("SectionComment") or ""
            in_loc = c_map.get("StoreLocation") or ""
            notes = c_map.get("Notes") or ""
            desc = " ".join(p for p in (op, in_loc, notes) if p)
            if desc:
                step_lines.append(desc[:140])

    if in_scope_types:
        lines.append("- DTO / Types: " + ", ".join(sorted(in_scope_types)[:20]))
    if table_codes:
        lines.append("- Tables/Columns: " + ", ".join(sorted(table_codes)[:25]))
    if step_lines:
        lines.append(f"- Steps ({len(step_lines)} total):\n  - " + "\n  - ".join(step_lines[:20]))
        if len(step_lines) > 20:
            lines.append(f"  - ... (+{len(step_lines) - 20} more steps)")
    return title, "\n".join(lines)


def _summarize_schema_or_wsdl(elem: ET.Element) -> Tuple[str, str]:
    tag = _local_tag(elem.tag)
    ns = _attr_ci(elem.attrib, "targetNamespace", "name")
    title = f"{tag} `{ns or Path_stem_fallback(elem)}`"
    lines = [f"### Schema `{tag}`" + (f" ({ns})" if ns else "")]

    items: List[str] = []
    for node in elem.iter():
        nt = _local_tag(node.tag)
        if nt in ("element", "complexType", "simpleType", "operation", "portType", "message", "service", "type-name"):
            name = _attr_ci(node.attrib, "name", "type") or (node.text or "").strip()
            if name:
                items.append(f"{nt} `{name}`")
    if items:
        lines.append("- Definitions:\n  - " + "\n  - ".join(list(dict.fromkeys(items))[:60]))
    return title, "\n".join(lines)


def Path_stem_fallback(elem: ET.Element) -> str:
    return _local_tag(elem.tag)


def _summarize_generic_element(elem: ET.Element) -> Tuple[str, str]:
    tag = _local_tag(elem.tag)
    ident = _attr_ci(elem.attrib, "id", "name", "code", "public-id")
    title = f"{tag} `{ident}`" if ident else tag
    attrs = [f"{_local_tag(k)}={v}" for k, v in (elem.attrib or {}).items() if v]
    lines = [f"### {title}"]
    if attrs:
        lines.append("- Attributes: " + ", ".join(attrs[:12]))
    children_vals: List[str] = []
    for child in elem:
        ct = _local_tag(child.tag)
        txt = (child.text or "").strip()
        cattr = _attr_ci(child.attrib, "id", "name", "ref", "class", "type", "public-id")
        if txt:
            children_vals.append(f"{ct}={txt[:80]}")
        elif cattr:
            children_vals.append(f"{ct}({cattr})")
        else:
            children_vals.append(ct)
    if children_vals:
        lines.append("- Fields: " + ", ".join(children_vals[:20]))
        if len(children_vals) > 20:
            lines.append(f"  ... (+{len(children_vals) - 20} more)")
    return title, "\n".join(lines)


_TAG_SUMMARIZERS: Dict[str, Callable[[ET.Element], Tuple[str, str]]] = {
    "entity": _summarize_entity_or_typelist,
    "extension": _summarize_entity_or_typelist,
    "internalentityextension": _summarize_entity_or_typelist,
    "typelist": _summarize_entity_or_typelist,
    "typelistextension": _summarize_entity_or_typelist,
    "internaltypelistextension": _summarize_entity_or_typelist,
    "datatypes": _summarize_entity_or_typelist,
    "PCF": _summarize_pcf_or_ui,
    "Page": _summarize_pcf_or_ui,
    "Popup": _summarize_pcf_or_ui,
    "Screen": _summarize_pcf_or_ui,
    "PanelSet": _summarize_pcf_or_ui,
    "InputSet": _summarize_pcf_or_ui,
    "DetailView": _summarize_pcf_or_ui,
    "ListViewPanel": _summarize_pcf_or_ui,
    "Wizard": _summarize_pcf_or_ui,
    "Workflow": _summarize_product_or_workflow,
    "FieldValidators": _summarize_product_or_workflow,
    "plugin": _summarize_product_or_workflow,
    "CoveragePattern": _summarize_product_or_workflow,
    "PolicyLinePattern": _summarize_product_or_workflow,
    "Offering": _summarize_product_or_workflow,
    "Product": _summarize_product_or_workflow,
    "RateBook": _summarize_calc_or_rate,
    "RateTableDefinition": _summarize_calc_or_rate,
    "CalcRoutineDefinition": _summarize_calc_or_rate,
    "CalcRoutineParameterSet": _summarize_calc_or_rate,
    "CalcRoutineParameter": _summarize_calc_or_rate,
    "schema": _summarize_schema_or_wsdl,
    "definitions": _summarize_schema_or_wsdl,
    "webservice-collection": _summarize_schema_or_wsdl,
    "gx-model": _summarize_schema_or_wsdl,
}


def _is_simple_data_record(elem: ET.Element) -> bool:
    """Return True if *elem* is a flat/tabular record (no deep procedural subtrees)."""
    tag = _local_tag(elem.tag)
    if tag in _TAG_SUMMARIZERS or tag.lower() in {k.lower() for k in _TAG_SUMMARIZERS}:
        return False
    # Check up to 25 descendants: bulk data rows only contain simple leaf values
    for i, node in enumerate(elem.iter()):
        if i > 30:
            return False
        if len(node) > 0 and node is not elem:
            # Nested sub-containers can still be a 1-level field list if leaf-only
            if any(len(gc) > 0 for gc in node):
                return False
    return True


def _row_brief(elem: ET.Element) -> str:
    tag = _local_tag(elem.tag)
    parts: List[str] = []
    for k, v in (elem.attrib or {}).items():
        if v and _local_tag(k) != "public-id":
            parts.append(f"{_local_tag(k)}={v[:40]}")
    for c in list(elem)[:8]:
        txt = (c.text or "").strip()
        if txt:
            parts.append(f"{_local_tag(c.tag)}={txt[:40]}")
    return f"{tag}({', '.join(parts[:6])})"


def parse_structured_xml_file(
    file_path: str,
    *,
    content: Optional[str] = None,
    doc_type: str = "xml",
) -> List[Dict[str, Any]]:
    """Parse an XML-like file safely via streaming ``iterparse`` into structured chunks.

    Returns chunk dicts compatible with ``EnhancedUnifiedGraphBuilder._parse_documentation_files``
    plus an optional ``refs`` list of ``(target_ref, rel_type, via_label)`` tuples.
    """
    section_type = f"{doc_type}_document"
    stem = Path(file_path).stem

    # Fast path for small non-container XML files: keep full readable source + extracted refs
    if content is None:
        try:
            file_size = os.path.getsize(file_path)
        except OSError:
            return []
        if file_size <= _SMALL_XML_FULL_BYTES:
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except OSError:
                return []

    if content is not None and len(content) <= _SMALL_XML_FULL_BYTES:
        refs: List[RefTuple] = []
        root_tag = stem
        summary = stem
        try:
            root = ET.fromstring(content)
            # Only return verbatim source when child count is below bulk collapse threshold.
            if len(root) < _BULK_THRESHOLD:
                root_tag = _local_tag(root.tag) or stem
                refs = _collect_all_refs(root)
                summarizer = _TAG_SUMMARIZERS.get(root_tag) or _TAG_SUMMARIZERS.get(root_tag.lower())
                if summarizer:
                    title, _ = summarizer(root)
                    summary = title
                else:
                    ident = _attr_ci(root.attrib, "id", "name", "code", "entity", "codeIdentifier", "subtype")
                    summary = f"{root_tag}: {ident}" if ident else root_tag
                return [{
                    "content": content,
                    "summary": summary,
                    "start_line": 1,
                    "end_line": max(1, content.count("\n") + 1),
                    "section_type": section_type,
                    "refs": refs,
                }]
        except ET.ParseError:
            return [{
                "content": content,
                "summary": summary,
                "start_line": 1,
                "end_line": max(1, content.count("\n") + 1),
                "section_type": section_type,
                "refs": refs,
            }]

    # Streaming path for large / container XML files (O(1) memory)
    stream: Any = None
    close_stream = False
    try:
        if content is not None:
            stream = io.BytesIO(content.encode("utf-8", errors="replace"))
        else:
            stream = open(file_path, "rb")
        close_stream = True

        depth = 0
        root_tag = stem
        root_attrib: Dict[str, str] = {}
        elem_count = 0
        blocks: List[Dict[str, Any]] = []
        bulk_counts: Counter = Counter()
        bulk_fields: Dict[str, Set[str]] = defaultdict(set)
        bulk_samples: Dict[str, List[str]] = defaultdict(list)

        context = ET.iterparse(stream, events=("start", "end"))
        for event, elem in context:
            if event == "start":
                depth += 1
                if depth == 1:
                    root_tag = _local_tag(elem.tag) or stem
                    root_attrib = dict(elem.attrib or {})
                continue

            # event == "end"
            elem_count += 1
            if elem_count > _MAX_XML_ELEMENTS:
                elem.clear()
                break

            if depth == 2:
                tag = _local_tag(elem.tag)
                summarizer = _TAG_SUMMARIZERS.get(tag) or _TAG_SUMMARIZERS.get(tag.lower())
                if summarizer is None and _is_simple_data_record(elem):
                    bulk_counts[tag] += 1
                    for k in (elem.attrib or {}):
                        lk = _local_tag(k)
                        if lk != "public-id":
                            bulk_fields[tag].add(lk)
                    for c in elem:
                        bulk_fields[tag].add(_local_tag(c.tag))
                    if len(bulk_samples[tag]) < _BULK_THRESHOLD:
                        bulk_samples[tag].append(_row_brief(elem))
                else:
                    el_refs = _collect_all_refs(elem)
                    if summarizer is not None:
                        title, body = summarizer(elem)
                    else:
                        title, body = _summarize_generic_element(elem)
                    blocks.append({
                        "title": title,
                        "body": body,
                        "refs": el_refs,
                    })
                elem.clear()
            elif depth == 1:
                elem.clear()

            depth -= 1

    except ET.ParseError as exc:
        logger.debug("XML iterparse fallback for %s (%s)", file_path, exc)
        return []
    except Exception as exc:
        logger.warning("Structured XML parsing failed for %s: %s", file_path, exc)
        return []
    finally:
        if close_stream and stream is not None:
            try:
                stream.close()
            except Exception:
                pass

    # Preserve root element header & attributes (e.g. name, entityName, schema targetNamespace)
    if root_attrib:
        root_attrs_fmt = ", ".join(
            f"{_local_tag(k)}={v}" for k, v in list(root_attrib.items())[:12] if v
        )
        root_refs: List[RefTuple] = []
        root_seen: Set[Tuple[str, str]] = set()
        for k, v in root_attrib.items():
            lk = _local_tag(k).lower()
            if lk in _ATTR_REF_RULES and isinstance(v, str) and v.strip():
                rt, via = _ATTR_REF_RULES[lk]
                root_key = (v.strip(), rt)
                if root_key not in root_seen:
                    root_seen.add(root_key)
                    root_refs.append((v.strip(), rt, via))
        ident = _attr_ci(root_attrib, "id", "name", "code", "entity", "entityName", "public-id")
        blocks.insert(0, {
            "title": f"{root_tag}: {ident or stem}",
            "body": f"## `{root_tag}` ({root_attrs_fmt})",
            "refs": root_refs,
        })

    # Materialize collapsed bulk-row tags
    for tag, cnt in bulk_counts.items():
        fields_str = ", ".join(sorted(bulk_fields[tag])[:25])
        if cnt < _BULK_THRESHOLD:
            sample_lines = "\n".join(f"- {s}" for s in bulk_samples[tag])
            blocks.append({
                "title": f"{tag} ({cnt} records)",
                "body": f"### `{tag}` ({cnt} entries)\nFields: {fields_str}\n{sample_lines}",
                "refs": [],
            })
        else:
            sample_lines = "\n".join(f"  - {s}" for s in bulk_samples[tag][:_BULK_SAMPLE_LIMIT])
            blocks.append({
                "title": f"Bulk data: {tag} x{cnt}",
                "body": (
                    f"### Bulk Table Data: `{tag}` ({cnt} rows collapsed)\n"
                    f"- Columns/Fields: {fields_str}\n"
                    f"- Sample rows:\n{sample_lines}"
                ),
                "refs": [],
            })

    if not blocks:
        ident = _attr_ci(root_attrib, "id", "name", "code", "public-id")
        return [{
            "content": f"XML `{root_tag}` ({ident or stem}) — {elem_count} elements",
            "summary": f"{root_tag} ({stem})",
            "start_line": 1,
            "end_line": 1,
            "section_type": section_type,
            "refs": [],
        }]

    # Pack blocks into bounded chunks (~_CHUNK_TARGET_CHARS each, capped at _MAX_CHUNKS_PER_FILE)
    chunks: List[Dict[str, Any]] = []
    cur_parts: List[str] = []
    cur_refs: List[RefTuple] = []
    cur_seen_refs: Set[Tuple[str, str]] = set()
    cur_len = 0
    first_title = blocks[0]["title"]

    def _flush() -> None:
        nonlocal cur_parts, cur_refs, cur_seen_refs, cur_len, first_title
        if not cur_parts or len(chunks) >= _MAX_CHUNKS_PER_FILE:
            cur_parts = []
            cur_refs = []
            cur_seen_refs = set()
            cur_len = 0
            return
        chunks.append({
            "content": "\n\n".join(cur_parts),
            "summary": first_title if len(chunks) == 0 else f"{stem}: {first_title}",
            "start_line": 1,
            "end_line": sum(p.count("\n") + 1 for p in cur_parts),
            "section_type": section_type,
            "refs": cur_refs,
        })
        cur_parts = []
        cur_refs = []
        cur_seen_refs = set()
        cur_len = 0

    for blk in blocks:
        body = blk["body"]
        if cur_parts and cur_len + len(body) > _CHUNK_TARGET_CHARS:
            _flush()
            first_title = blk["title"]
            if len(chunks) >= _MAX_CHUNKS_PER_FILE:
                break
        if not cur_parts:
            first_title = blk["title"]
        cur_parts.append(body)
        cur_len += len(body)
        for tgt, rt, via in blk.get("refs") or ():
            if (tgt, rt) not in cur_seen_refs:
                cur_seen_refs.add((tgt, rt))
                cur_refs.append((tgt, rt, via))

    _flush()
    return chunks
