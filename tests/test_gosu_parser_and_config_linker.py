"""Unit and integration tests for GosuParser, config_code_linker, and EUGB end-to-end flow."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx

from plugin_implementation.code_graph.config_code_linker import link_config_and_schema_to_code
from plugin_implementation.code_graph.graph_builder import EnhancedUnifiedGraphBuilder
from plugin_implementation.deep_research.research_tools import create_codebase_tools
from plugin_implementation.graph_orphan_cascade_v2 import _is_doc_node
from plugin_implementation.kv_catalog import upsert_kv_catalog
from plugin_implementation.parsers.base_parser import SymbolType
from plugin_implementation.parsers.gosu_parser import GosuParser
from plugin_implementation.unified_db import UnifiedWikiDB


class TestGosuParser(unittest.TestCase):
    def test_parses_class_enhancement_rule_and_template(self):
        gs_code = """package com.example.billing
uses com.example.model.OrderItem
uses com.example.service.TaxCalculator

public class InvoiceService extends BaseService implements Billable {
  private var _taxCalc : TaxCalculator

  construct(calc : TaxCalculator) {
    _taxCalc = calc
  }

  public property get TaxRate() : BigDecimal {
    return 0.08bd
  }

  public function calculateTotal(item : OrderItem) : BigDecimal {
    return TaxCalculator.compute(item)
  }
}
"""
        gsx_code = """package com.example.ext

enhancement OrderItemEnhancement : com.example.model.OrderItem {
  function isTaxable() : boolean {
    return true
  }
}
"""
        gr_code = """package rules.Validation
@gw.rules.RuleName("CheckOrder")
internal class CheckOrderRule {
  static function doAction(item : OrderItem) : boolean {
    return item.isTaxable()
  }
}
"""
        gst_code = """<%@ params(order : com.example.model.OrderItem) %>
Order summary for ${order.SkuCode}
"""
        with tempfile.TemporaryDirectory() as tmp:
            p_gs = Path(tmp) / "InvoiceService.gs"
            p_gsx = Path(tmp) / "OrderItemEnhancement.gsx"
            p_gr = Path(tmp) / "CheckOrderRule.gr"
            p_gst = Path(tmp) / "OrderSummary.gst"
            p_gs.write_text(gs_code, encoding="utf-8")
            p_gsx.write_text(gsx_code, encoding="utf-8")
            p_gr.write_text(gr_code, encoding="utf-8")
            p_gst.write_text(gst_code, encoding="utf-8")

            parser = GosuParser()
            results = parser.parse_multiple_files([str(p_gs), str(p_gsx), str(p_gr), str(p_gst)])

        gs_res = results[str(p_gs)]
        sym_names = {s.name: s for s in gs_res.symbols}
        self.assertIn("InvoiceService", sym_names)
        self.assertIn("calculateTotal", sym_names)
        self.assertEqual(sym_names["InvoiceService"].symbol_type, SymbolType.CLASS)
        self.assertGreater(len(gs_res.relationships), 0)
        for rel in gs_res.relationships:
            self.assertIsNotNone(rel.source_range, f"Relationship missing source_range: {rel}")

        gsx_res = results[str(p_gsx)]
        enh_sym = next(s for s in gsx_res.symbols if s.name == "OrderItemEnhancement")
        self.assertEqual(enh_sym.metadata.get("enhanced_target"), "com.example.model.OrderItem")

        gr_res = results[str(p_gr)]
        self.assertTrue(any("CheckOrder" in s.name for s in gr_res.symbols))

        gst_res = results[str(p_gst)]
        self.assertTrue(any("OrderSummary" in s.name for s in gst_res.symbols))


class TestConfigCodeLinker(unittest.TestCase):
    def test_links_structured_refs_and_enhancements_with_cross_language_class(self):
        g = nx.MultiDiGraph()
        g.add_node(
            "pcf::AccountPage",
            name="AccountPage",
            symbol_type="html_document",
            rel_path="ui/AccountPage.pcf",
            structured_refs=[("com.example.AccountHelper", "calls", "xml_attr:handler")],
        )
        g.add_node(
            "gs::AccountHelper",
            name="AccountHelper",
            full_name="com.example.AccountHelper",
            symbol_type="class",
            rel_path="src/com/example/AccountHelper.gs",
        )
        g.add_node(
            "gsx::AccountEnhancement",
            name="AccountEnhancement",
            symbol_type="class",
            rel_path="src/com/example/AccountEnhancement.gsx",
            metadata={"enhanced_target": "AccountEntity"},
        )
        g.add_node(
            "eti::AccountEntity",
            name="AccountEntity",
            symbol_type="schema_document",
            rel_path="metadata/AccountEntity.eti",
        )

        added = link_config_and_schema_to_code(g)
        self.assertEqual(added, 2)
        self.assertNotIn("structured_refs", g.nodes["pcf::AccountPage"])
        self.assertTrue(g.has_edge("pcf::AccountPage", "gs::AccountHelper"))
        self.assertTrue(g.has_edge("gsx::AccountEnhancement", "eti::AccountEntity"))

        edge_data = list(g.get_edge_data("pcf::AccountPage", "gs::AccountHelper").values())[0]
        self.assertEqual(edge_data["edge_class"], "cross_language")
        self.assertEqual(edge_data["created_by"], "config_code_linker")


class TestEndToEndRepoGraphAndDbIntegration(unittest.TestCase):
    def test_analyze_repository_builds_graph_links_kv_and_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config/metadata").mkdir(parents=True)
            (root / "config/locale").mkdir(parents=True)
            (root / "config/web").mkdir(parents=True)
            (root / "modules/src/com/acme").mkdir(parents=True)
            (root / "modules/src/generated").mkdir(parents=True)

            (root / "config/metadata/PolicyNote.eti").write_text(
                '<entity entity="PolicyNote"><column name="Body" type="text"/></entity>',
                encoding="utf-8",
            )
            (root / "config/web/PolicyNotePage.pcf").write_text(
                '<Page id="PolicyNotePage"><Variable name="helper" type="com.acme.NoteHelper"/></Page>',
                encoding="utf-8",
            )
            (root / "modules/src/com/acme/NoteHelper.gs").write_text(
                "package com.acme\npublic class NoteHelper {\n  function saveNote() : void {}\n}\n",
                encoding="utf-8",
            )
            (root / "modules/src/com/acme/PolicyNoteExt.gsx").write_text(
                "package com.acme\nenhancement PolicyNoteExt : PolicyNote {\n  function wordCount() : int { return 1 }\n}\n",
                encoding="utf-8",
            )
            (root / "modules/src/generated/GenIgnored.gs").write_text(
                "package generated\nclass GenIgnored {}\n",
                encoding="utf-8",
            )
            props = [f"Web.Key_{i} = Value {i}\n" for i in range(1600)]
            props.append("Web.PolicyNote.Title = Policy Note Summary\n")
            (root / "config/locale/display.properties").write_text("".join(props), encoding="utf-8")

            builder = EnhancedUnifiedGraphBuilder()
            analysis = builder.analyze_repository(str(root))
            g = analysis.unified_graph
            self.assertIsNotNone(g)
            self.assertGreater(g.number_of_nodes(), 0)

            rel_paths = {d.get("rel_path", "") for _, d in g.nodes(data=True)}
            self.assertIn("config/metadata/PolicyNote.eti", rel_paths)
            self.assertIn("modules/src/com/acme/NoteHelper.gs", rel_paths)
            self.assertFalse(any("generated/" in rp for rp in rel_paths))

            # Verify cross_language links from config_code_linker exist.
            cross_edges = [
                (u, v, d)
                for u, v, d in g.edges(data=True)
                if d.get("created_by") == "config_code_linker"
            ]
            self.assertGreaterEqual(len(cross_edges), 2)
            for _u, _v, ed in cross_edges:
                self.assertEqual(ed.get("edge_class"), "cross_language")

            # Verify KV catalog + UnifiedWikiDB + progressive research tool roundtrip.
            self.assertEqual(len(analysis.kv_catalog_files), 1)
            db_path = root / "test.wiki.db"
            db = UnifiedWikiDB(str(db_path))
            try:
                db.from_networkx(g)
                written = upsert_kv_catalog(db.conn, analysis.kv_catalog_files)
                self.assertEqual(written, 1601)
            finally:
                db.close()

            with patch.dict(os.environ, {"DEEPWIKI_PROGRESSIVE_TOOLS": "1"}):
                tools = create_codebase_tools(
                    retriever_stack=None,
                    graph_manager=None,
                    code_graph=g,
                    unified_db_path=str(db_path),
                )
            tool_map = {t.name: t for t in tools}
            self.assertIn("lookup_kv_entry", tool_map)
            kv_res = tool_map["lookup_kv_entry"].invoke({"query": "Policy Note Summary"})
            self.assertIn("Web.PolicyNote.Title", kv_res)

            # Verify orphan cascade doc helper treats schema/config/html document nodes as docs.
            dg = nx.MultiDiGraph()
            dg.add_node("n1", symbol_type="schema_document")
            dg.add_node("n2", symbol_type="config_document")
            dg.add_node("n3", symbol_type="html_document")
            self.assertTrue(_is_doc_node(dg, "n1"))
            self.assertTrue(_is_doc_node(dg, "n2"))
            self.assertTrue(_is_doc_node(dg, "n3"))


if __name__ == "__main__":
    unittest.main()
