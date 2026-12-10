"""Unit tests for streaming XML/XSD/WSDL, YAML/JSON/GQL/ZIP config parsers and KV catalog."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from plugin_implementation.constants import DEFAULT_EXCLUDE_PATTERNS, DOCUMENTATION_EXTENSIONS
from plugin_implementation.filter_manager import FilterManager
from plugin_implementation.kv_catalog import (
    create_kv_lookup_tool,
    search_kv_entries,
    upsert_kv_catalog,
)
from plugin_implementation.parsers.structured_config_parser import (
    is_likely_binary,
    parse_graphql,
    parse_properties_file,
    parse_yaml_or_json,
    parse_zip_bundle,
)
from plugin_implementation.parsers.structured_xml_parser import parse_structured_xml_file


class TestStructuredXmlParser(unittest.TestCase):
    def test_entity_schema_extracts_structure_and_refs(self):
        xml = """<?xml version="1.0"?>
<entity entity="OrderItem" table="orderitem" type="retireable" exportable="true">
  <column name="SkuCode" type="shorttext"/>
  <foreignkey name="OrderHeader" fkentity="OrderHeader"/>
  <typekey name="Status" typelist="OrderStatus"/>
  <index name="OrderItemIdx" unique="true">
    <indexcol name="SkuCode"/>
  </index>
</entity>
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "OrderItem.eti"
            p.write_text(xml, encoding="utf-8")
            chunks = parse_structured_xml_file(str(p), doc_type="schema")

        self.assertGreaterEqual(len(chunks), 1)
        combined = "\n".join(c["content"] for c in chunks)
        self.assertIn("OrderItem", combined)
        self.assertIn("SkuCode", combined)
        ref_targets = {r[0] for c in chunks for r in c.get("refs", [])}
        self.assertIn("OrderHeader", ref_targets)
        self.assertIn("OrderStatus", ref_targets)
        for c in chunks:
            self.assertEqual(c["section_type"], "schema_document")

    def test_bulk_rate_rows_collapse_without_losing_metadata(self):
        rows = "\n".join(
            f'  <RateTableRow code="ROW_{i}" factor="{1.0 + i * 0.01:.2f}" state="CA"/>'
            for i in range(40)
        )
        xml = f"""<?xml version="1.0"?>
<RateTableDefinition name="BaseRateTable" entityName="BaseRateFactor">
  <Parameter name="StateCode" type="String"/>
  <Factor name="Multiplier" type="Decimal"/>
{rows}
</RateTableDefinition>
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "BaseRateTable.xml"
            p.write_text(xml, encoding="utf-8")
            chunks = parse_structured_xml_file(str(p), doc_type="xml")

        self.assertGreaterEqual(len(chunks), 1)
        self.assertLessEqual(len(chunks), 4)
        combined = "\n".join(c["content"] for c in chunks)
        self.assertIn("BaseRateTable", combined)
        self.assertIn("StateCode", combined)
        # Collapsed output should not emit all 40 repetitive rows verbatim.
        self.assertNotIn("ROW_25", combined)
        self.assertTrue("collapsed" in combined.lower() or "40" in combined)

    def test_ui_template_and_xsd_refs(self):
        pcf = """<?xml version="1.0"?>
<Page id="AccountSummaryPage" canEdit="com.example.perm.AccountPerm.edit()">
  <Variable name="account" type="Account"/>
  <PanelRef def="AccountDetailsDV(account)"/>
  <ToolbarButton id="EditBtn" action="com.example.web.AccountHelper.startEdit(account)"/>
</Page>
"""
        xsd = """<?xml version="1.0"?>
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <xs:complexType name="InvoicePayload">
    <xs:sequence>
      <xs:element name="CustomerRef" type="CustomerRecord"/>
    </xs:sequence>
  </xs:complexType>
</xs:schema>
"""
        with tempfile.TemporaryDirectory() as tmp:
            p_ui = Path(tmp) / "AccountSummaryPage.pcf"
            p_ui.write_text(pcf, encoding="utf-8")
            ui_chunks = parse_structured_xml_file(str(p_ui), doc_type="html")

            p_xsd = Path(tmp) / "invoice.xsd"
            p_xsd.write_text(xsd, encoding="utf-8")
            xsd_chunks = parse_structured_xml_file(str(p_xsd), doc_type="schema")

        ui_refs = {r[0] for c in ui_chunks for r in c.get("refs", [])}
        self.assertIn("Account", ui_refs)
        self.assertTrue(any("AccountDetailsDV" in r or "AccountHelper" in r for r in ui_refs))
        self.assertEqual(ui_chunks[0]["section_type"], "html_document")

        xsd_text = "\n".join(c["content"] for c in xsd_chunks)
        self.assertIn("InvoicePayload", xsd_text)
        self.assertEqual(xsd_chunks[0]["section_type"], "schema_document")

    def test_malformed_xml_falls_back_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "broken.xml"
            p.write_text("<root><unclosed attr='x'>hello world</root>", encoding="utf-8")
            chunks = parse_structured_xml_file(str(p), doc_type="xml")

        self.assertGreaterEqual(len(chunks), 1)
        self.assertIn("hello world", chunks[0]["content"])
        self.assertEqual(chunks[0]["section_type"], "xml_document")


class TestStructuredConfigParsersAndKvCatalog(unittest.TestCase):
    def test_yaml_json_graphql_and_binary_detection(self):
        yaml_txt = """openapi: 3.0.3
info:
  title: Billing API
paths:
  /invoices:
    get:
      handler: com.example.billing.InvoiceHandler
      x-gw-apihandlers:
        - com.example.billing.DefaultHandler
"""
        gql_txt = """type Query {
  orderById(id: ID!): OrderRecord
}
type OrderRecord {
  id: ID!
  customer: CustomerProfile
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "api.yaml"
            yp.write_text(yaml_txt, encoding="utf-8")
            ychunks = parse_yaml_or_json(str(yp), doc_type="yaml")

            gp = Path(tmp) / "schema.graphql"
            gp.write_text(gql_txt, encoding="utf-8")
            gchunks = parse_graphql(str(gp))

            bp = Path(tmp) / "logo.png"
            bp.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            self.assertTrue(is_likely_binary(str(bp)))
            self.assertFalse(is_likely_binary(str(yp)))

        y_refs = {r[0] for c in ychunks for r in c.get("refs", [])}
        self.assertTrue(any("InvoiceHandler" in r for r in y_refs))
        self.assertEqual(ychunks[0]["section_type"], "yaml_document")

        g_text = "\n".join(c["content"] for c in gchunks)
        self.assertIn("OrderRecord", g_text)
        g_refs = {r[0] for c in gchunks for r in c.get("refs", [])}
        self.assertTrue(any("CustomerProfile" in r or "OrderRecord" in r for r in g_refs))
        self.assertEqual(gchunks[0]["section_type"], "schema_document")

    def test_yaml_alias_bomb_falls_back_safely(self):
        bomb_lines = ["a: &a [com.example.RefOne, com.example.RefTwo]"]
        prev = "a"
        for idx in range(12):
            cur = f"k{idx}"
            refs_list = ", ".join([f"*{prev}"] * 4)
            bomb_lines.append(f"{cur}: &{cur} [{refs_list}]")
            prev = cur
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "bomb.yaml"
            yp.write_text("\n".join(bomb_lines), encoding="utf-8")
            chunks = parse_yaml_or_json(str(yp), doc_type="yaml")

        self.assertGreaterEqual(len(chunks), 1)
        refs = {r[0] for c in chunks for r in c.get("refs", [])}
        self.assertIn("com.example.RefOne", refs)

    def test_properties_threshold_and_kv_catalog_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            small_p = Path(tmp) / "app.properties"
            small_p.write_text("service.timeout=30\nservice.name=billing\n", encoding="utf-8")
            small_res = parse_properties_file(str(small_p), "config/app.properties")
            self.assertFalse(small_res["is_kv_catalog"])
            self.assertIn("service.timeout", small_res["chunks"][0]["content"])

            large_p = Path(tmp) / "display.properties"
            lines = [f"Web.Screen.Field_{i} = Label Number {i}\n" for i in range(1700)]
            lines.append("Web.Bond.ExecutedNumber = Executed Bond Number\n")
            lines.append("Web.Legacy.Accounts = Legacy Accounts\n")
            large_p.write_text("".join(lines), encoding="utf-8")

            large_res = parse_properties_file(str(large_p), "config/locale/display.properties")
            self.assertTrue(large_res["is_kv_catalog"])
            self.assertEqual(len(large_res["chunks"]), 1)
            self.assertEqual(large_res["chunks"][0]["section_type"], "config_document")
            self.assertIn("lookup_kv_entry", large_res["chunks"][0]["content"])

            conn = sqlite3.connect(":memory:")
            written = upsert_kv_catalog(conn, [("config/locale/display.properties", str(large_p))])
            self.assertEqual(written, 1702)

            by_value = search_kv_entries(conn, "Executed Bond Number")
            self.assertTrue(by_value)
            self.assertEqual(by_value[0]["kv_key"], "Web.Bond.ExecutedNumber")

            by_key = search_kv_entries(conn, "Web.Legacy.Accounts", file_glob="*display.properties")
            self.assertTrue(by_key)
            self.assertEqual(by_key[0]["kv_value"], "Legacy Accounts")

            class _MemDB:
                def __init__(self, c):
                    self.conn = c

            tool = create_kv_lookup_tool(lambda: (_MemDB(conn), False))
            tool_out = tool.invoke({"query": "Executed Bond Number"})
            self.assertIn("Web.Bond.ExecutedNumber", tool_out)
            self.assertIn("Executed Bond Number", tool_out)
            conn.close()

    def test_zip_bundle_safety_and_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "rules.gwrules"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("../evil.txt", "should be skipped")
                zf.writestr("rules/ValidationRule.xml", "<Rule name='CheckAmount' handler='com.example.AmountCheck'/>")
                zf.writestr("notes.txt", "Bond validation bundle readme")

            chunks = parse_zip_bundle(str(zpath), doc_type="config")
            self.assertGreaterEqual(len(chunks), 1)
            combined = "\n".join(c["content"] for c in chunks)
            self.assertNotIn("should be skipped", combined)
            self.assertIn("CheckAmount", combined)
            ref_targets = {r[0] for c in chunks for r in c.get("refs", [])}
            self.assertIn("com.example.AmountCheck", ref_targets)


class TestExclusionsAndExtensions(unittest.TestCase):
    def test_generated_directories_excluded_by_default(self):
        for pat in (
            "**/generated/**",
            "**/generated_classes/**",
            "**/deploy/**",
            "**/webresources/**",
            "**/plugins/Gosu/idea-gclasses/**",
        ):
            self.assertIn(pat, DEFAULT_EXCLUDE_PATTERNS)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "modules/cfg").mkdir(parents=True)
            (Path(tmp) / "modules/cfg/Order.eti").write_text("<entity entity='Order'/>", encoding="utf-8")
            (Path(tmp) / "modules/cfg/generated").mkdir(parents=True)
            (Path(tmp) / "modules/cfg/generated/OrderGen.gs").write_text("class OrderGen {}", encoding="utf-8")
            (Path(tmp) / "modules/src").mkdir(parents=True)
            (Path(tmp) / "modules/src/Helper.gs").write_text("class Helper {}", encoding="utf-8")

            from plugin_implementation.code_graph.graph_builder import EnhancedUnifiedGraphBuilder

            fm = FilterManager()
            self.assertTrue(fm.should_process_file(str(Path(tmp) / "modules/cfg/Order.eti")))
            self.assertTrue(fm.should_process_file(str(Path(tmp) / "modules/src/Helper.gs")))

            discovered = EnhancedUnifiedGraphBuilder()._discover_files_by_language(tmp)
            all_rels = {
                os.path.relpath(fp, tmp)
                for files in discovered.values()
                for fp in files
            }
            self.assertIn("modules/cfg/Order.eti", all_rels)
            self.assertIn("modules/src/Helper.gs", all_rels)
            self.assertNotIn("modules/cfg/generated/OrderGen.gs", all_rels)

        self.assertIn(".pcf", DOCUMENTATION_EXTENSIONS)
        self.assertIn(".eti", DOCUMENTATION_EXTENSIONS)
        self.assertIn(".gwrules", DOCUMENTATION_EXTENSIONS)
        self.assertIn(".gql", DOCUMENTATION_EXTENSIONS)


if __name__ == "__main__":
    unittest.main()
