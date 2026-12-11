"""Tests for optional comma-separated included_extensions filter (descriptor, FilterManager, EUGB, plumbing)."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from plugin_implementation.code_graph.graph_builder import EnhancedUnifiedGraphBuilder
from plugin_implementation.filesystem_indexer import FilesystemRepositoryIndexer
from plugin_implementation.filter_manager import FilterManager, parse_included_extensions
from plugin_implementation.hybrid_wiki_toolkit_wrapper import HybridWikiToolkitWrapper


def _load_descriptor_module():
    plugin_root = Path(__file__).resolve().parent.parent
    desc_path = plugin_root / "methods" / "descriptor.py"
    fake_pylon = types.ModuleType("pylon")
    fake_core = types.ModuleType("pylon.core")
    fake_tools = types.ModuleType("pylon.core.tools")
    fake_tools.log = MagicMock()
    fake_web = types.ModuleType("pylon.core.tools.web")
    fake_web.method = lambda *a, **kw: (lambda fn: fn)
    fake_tools.web = fake_web
    fake_core.tools = fake_tools
    fake_pylon.core = fake_core

    with patch.dict(
        sys.modules,
        {
            "pylon": fake_pylon,
            "pylon.core": fake_core,
            "pylon.core.tools": fake_tools,
            "pylon.core.tools.web": fake_web,
        },
    ):
        spec = importlib.util.spec_from_file_location("_test_descriptor", desc_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod


class TestParseIncludedExtensions(unittest.TestCase):
    def test_empty_and_none_inputs(self):
        self.assertIsNone(parse_included_extensions(None))
        self.assertIsNone(parse_included_extensions(""))
        self.assertIsNone(parse_included_extensions("   , ;  "))
        self.assertIsNone(parse_included_extensions([]))
        self.assertIsNone(parse_included_extensions(["", "  "]))

    def test_normalizes_separators_wildcards_case_and_deduplicates(self):
        parsed = parse_included_extensions(" .GS , *.pcf; wsdl\n.gs .WSDL ")
        self.assertEqual(parsed, [".gs", ".pcf", ".wsdl"])

        from_list = parse_included_extensions(["py", "*.Swagger.YAML", ".py"])
        self.assertEqual(from_list, [".py", ".swagger.yaml"])

    def test_rejects_unsafe_or_empty_tokens(self):
        parsed = parse_included_extensions("../evil,foo/bar,a\\b,.,*.,.gs")
        self.assertEqual(parsed, [".gs"])


class TestFilterManagerExplicitExtensions(unittest.TestCase):
    def test_blank_api_filter_falls_back_to_default_extensions(self):
        fm = FilterManager(api_filters={"allowed_extensions": ""})
        self.assertFalse(fm.has_explicit_allowed_extensions())
        self.assertFalse(fm.has_user_filters())
        self.assertIsNotNone(fm.allowed_extensions)
        self.assertTrue(fm.should_process_file("src/app.py"))

    def test_explicit_extensions_and_multi_dot_matching(self):
        parsed = parse_included_extensions(".py, .swagger.yaml")
        fm = FilterManager(api_filters={"allowed_extensions": parsed})
        self.assertTrue(fm.has_explicit_allowed_extensions())
        self.assertTrue(fm.has_user_filters())
        self.assertEqual(fm.allowed_extensions, {".py", ".swagger.yaml"})
        self.assertTrue(fm.should_process_file("src/main.py"))
        self.assertTrue(fm.should_process_file("api/billing.swagger.yaml"))
        self.assertFalse(fm.should_process_file("config/values.yaml"))
        self.assertFalse(fm.should_process_file("src/Main.java"))


class TestDescriptorSchema(unittest.TestCase):
    def test_wikis_descriptor_exposes_included_extensions_string_field(self):
        mod = _load_descriptor_module()
        inst = mod.Method()
        inst.descriptor = types.SimpleNamespace(config={"service_location_url": "http://127.0.0.1:8080"})
        desc = inst.provider_descriptor()
        wikis_tk = next(t for t in desc["provided_toolkits"] if t["name"] == "Wikis")
        cfg = wikis_tk["toolkit_config"]

        self.assertIn("included_extensions", cfg["fields_order"])
        param = cfg["parameters"]["included_extensions"]
        self.assertEqual(param["type"], "String")
        self.assertFalse(param["required"])
        self.assertEqual(param["default"], "")
        self.assertNotIn("json_schema_extra", param)


class TestEndToEndExtensionAllowlistIndexing(unittest.TestCase):
    def test_restricts_indexing_to_custom_and_standard_text_extensions_and_skips_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            cache_dir = Path(tmp) / "cache"
            root.mkdir()
            (root / "src").mkdir()
            (root / "certs").mkdir()

            (root / "src" / "main.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
            (root / "src" / "Main.java").write_text("public class Main {}\n", encoding="utf-8")
            (root / "service.wsdl").write_text(
                "<definitions name='OrderService'><portType name='OrderPort'/></definitions>",
                encoding="utf-8",
            )
            (root / "custom.custom").write_text("custom rule body alpha = 1\n", encoding="utf-8")
            (root / "certs" / "client.pfx").write_bytes(b"\x30\x82\x00\x10\x00\x00CERTDATA")

            indexer = FilesystemRepositoryIndexer(
                cache_dir=str(cache_dir),
                api_filters={"allowed_extensions": parse_included_extensions(".wsdl,.custom,.pfx")},
            )
            all_files = indexer._discover_files(str(root))
            self.assertEqual(set(all_files), {"service.wsdl", "custom.custom", "certs/client.pfx"})

            analysis = indexer.graph_builder.analyze_repository(
                str(root),
                allowed_files=set(all_files),
                allow_unknown_extensions=indexer.filter_manager.has_explicit_allowed_extensions(),
            )
            g = analysis.unified_graph
            self.assertIsNotNone(g)
            rel_paths = {d.get("rel_path", "") for _, d in g.nodes(data=True)}
            self.assertIn("service.wsdl", rel_paths)
            self.assertIn("custom.custom", rel_paths)
            self.assertNotIn("src/main.py", rel_paths)
            self.assertNotIn("src/Main.java", rel_paths)
            # Binary .pfx must be safely skipped instead of polluting text chunks
            self.assertNotIn("certs/client.pfx", rel_paths)

    def test_unset_extension_filter_indexes_default_code_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "app.py").write_text("def run():\n    return True\n", encoding="utf-8")
            (root / "notes.custom").write_text("unregistered extension\n", encoding="utf-8")

            builder = EnhancedUnifiedGraphBuilder()
            analysis = builder.analyze_repository(str(root), allow_unknown_extensions=False)
            rel_paths = {d.get("rel_path", "") for _, d in analysis.unified_graph.nodes(data=True)}
            self.assertIn("app.py", rel_paths)
            self.assertNotIn("notes.custom", rel_paths)


class TestPlumbingForwarding(unittest.TestCase):
    def test_wrapper_builds_api_filters_only_when_included_extensions_non_empty(self):
        w1 = HybridWikiToolkitWrapper(github_repository="org/repo", included_extensions=" .gs , .pcf ")
        self.assertEqual(w1.api_filters, {"allowed_extensions": [".gs", ".pcf"]})

        w2 = HybridWikiToolkitWrapper(github_repository="org/repo", included_extensions="  ")
        self.assertIsNone(w2.api_filters)

        with patch("plugin_implementation.hybrid_wiki_toolkit_wrapper.FilesystemRepositoryIndexer") as mock_idx:
            mock_inst = MagicMock()
            mock_inst.index_repository.return_value = {"documents": {"total": 0}}
            mock_idx.return_value = mock_inst
            w1._initialize_filesystem_indexer()
            self.assertEqual(
                mock_idx.call_args.kwargs["api_filters"],
                {"allowed_extensions": [".gs", ".pcf"]},
            )

    def test_invoke_tool_operations_and_workers_wire_included_extensions(self):
        plugin_root = Path(__file__).resolve().parent.parent
        for rel in (
            "methods/invoke.py",
            "methods/tool_operations.py",
            "plugin_implementation/wiki_job_worker.py",
            "plugin_implementation/wiki_subprocess_worker.py",
        ):
            src = (plugin_root / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            self.assertIsNotNone(tree)
            self.assertIn("included_extensions", src, f"{rel} missing included_extensions forwarding")


if __name__ == "__main__":
    unittest.main()
