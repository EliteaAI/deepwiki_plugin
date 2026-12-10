"""Tests for PR 1 UnifiedWikiDB upgrades, wiki_pages_fts indexing/backfill, grep/get_code/search_docs, and JQL fixes."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import networkx as nx
import pytest

from plugin_implementation.code_graph.graph_query_service import GraphQueryService
from plugin_implementation.code_graph.storage_query_service import StorageQueryService
from plugin_implementation.deep_research.research_tools import create_codebase_tools
from plugin_implementation.unified_db import UnifiedWikiDB, _split_identifier_tokens
from plugin_implementation.wiki_pages_indexer import (
    ensure_wiki_pages_indexed,
    extract_wiki_pages_from_artifacts,
    index_wiki_pages_into_db,
)


def _tool(tools, name: str):
    return next(t for t in tools if t.name == name)


def _seed_sample_db(db_path: Path) -> UnifiedWikiDB:
    db = UnifiedWikiDB(str(db_path), embedding_dim=4)
    db.upsert_nodes_batch([
        {
            "node_id": "py::AuthService",
            "rel_path": "src/auth/AuthService.py",
            "file_name": "AuthService.py",
            "language": "python",
            "start_line": 10,
            "end_line": 30,
            "symbol_name": "AuthService",
            "symbol_type": "class",
            "docstring": "Handles JWT session verification.",
            "source_text": (
                "class AuthService:\n"
                "    def authenticateUser(self, token: str):\n"
                "        return validate_token(token)\n"
                "    def refresh(self):\n"
                "        return True"
            ),
        },
        {
            "node_id": "py::TokenValidator",
            "rel_path": "src/auth/validator.py",
            "file_name": "validator.py",
            "language": "python",
            "start_line": 1,
            "end_line": 15,
            "symbol_name": "TokenValidator",
            "symbol_type": "class",
            "source_text": "class TokenValidator:\n    def validate(self): pass",
        },
        {
            "node_id": "py::LegacyClient",
            "rel_path": "src/legacy/client.py",
            "file_name": "client.py",
            "language": "python",
            "start_line": 1,
            "end_line": 10,
            "symbol_name": "LegacyClient",
            "symbol_type": "class",
            "source_text": "class LegacyClient:\n    pass",
        },
        {
            "node_id": "doc::readme",
            "rel_path": "README.md",
            "file_name": "README.md",
            "language": "markdown",
            "start_line": 1,
            "end_line": 6,
            "symbol_name": "Authentication Guide",
            "symbol_type": "markdown_document",
            "source_text": "[File: README.md]\n# Authentication Guide\nConfigure JWT secret keys here.",
        },
        {
            "node_id": "doc::cfg",
            "rel_path": "config/auth.yaml",
            "file_name": "auth.yaml",
            "language": "yaml",
            "start_line": 1,
            "end_line": 4,
            "symbol_name": "auth",
            "symbol_type": "yaml_document",
            "source_text": "[File: config/auth.yaml]\njwt:\n  issuer: sompo-pc\n  ttl: 3600",
        },
    ])
    db.upsert_edges_batch([
        {
            "source_id": "py::AuthService",
            "target_id": "py::TokenValidator",
            "rel_type": "calls",
            "edge_class": "structural",
        },
        {
            "source_id": "py::AuthService",
            "target_id": "py::LegacyClient",
            "rel_type": "similar",
            "edge_class": "semantic",
        },
        {
            "source_id": "py::TokenValidator",
            "target_id": "doc::readme",
            "rel_type": "references",
            "edge_class": "doc",
        },
    ])
    db.conn.commit()
    db._populate_fts5()
    return db


def test_camelcase_token_splitting_and_fts5_weighted_search(tmp_path):
    assert "Auth" in _split_identifier_tokens("AuthService", "src/auth/AuthService.py")
    assert "Service" in _split_identifier_tokens("AuthService", "src/auth/AuthService.py")

    db = _seed_sample_db(tmp_path / "repo.wiki.db")
    try:
        hits = db.search_fts5("service", allow_or_fallback=True)
        assert [h["node_id"] for h in hits[:1]] == ["py::AuthService"]

        or_hits = db.search_fts5(
            "AuthService nonexistentword", allow_or_fallback=True
        )
        assert any(h["node_id"] == "py::AuthService" for h in or_hits)

        strict_and = db.search_fts5(
            "AuthService nonexistentword", allow_or_fallback=False
        )
        assert strict_and == []
    finally:
        db.close()


def test_rrf_balanced_weights_and_exact_name_boost(tmp_path):
    db = UnifiedWikiDB(str(tmp_path / "rrf.wiki.db"), embedding_dim=4)
    try:
        nodes = [
            {
                "node_id": f"c::{i}",
                "rel_path": f"pkg/mod_{i}.py",
                "file_name": f"mod_{i}.py",
                "language": "python",
                "symbol_name": f"Helper{i}",
                "symbol_type": "class",
                "source_text": f"class Helper{i}: pass",
            }
            for i in range(30)
        ]
        nodes.append({
            "node_id": "c::exact",
            "rel_path": "pkg/AuthManager.py",
            "file_name": "AuthManager.py",
            "language": "python",
            "symbol_name": "AuthManager",
            "symbol_type": "class",
            "source_text": "class AuthManager: pass",
        })
        db.upsert_nodes_batch(nodes)
        db.conn.commit()
        db._populate_fts5()

        if db.vec_available:
            vecs = [(f"c::{i}", [1.0, 0.0, 0.0, 0.0]) for i in range(30)]
            vecs.append(("c::exact", [0.0, 1.0, 0.0, 0.0]))
            db.upsert_embeddings_batch(vecs)
            db.conn.commit()

        results = db.search_hybrid(
            "AuthManager",
            embedding=[1.0, 0.0, 0.0, 0.0] if db.vec_available else None,
            limit=5,
        )
        assert results[0]["node_id"] == "c::exact"
    finally:
        db.close()


def test_legacy_5col_repo_fts_compatibility(tmp_path):
    db_path = tmp_path / "legacy.wiki.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE repo_nodes (
            node_id TEXT PRIMARY KEY, rel_path TEXT, file_name TEXT, language TEXT,
            start_line INTEGER, end_line INTEGER, symbol_name TEXT, symbol_type TEXT,
            parent_symbol TEXT, analysis_level TEXT, source_text TEXT, docstring TEXT,
            signature TEXT, parameters TEXT, return_type TEXT,
            is_architectural INTEGER DEFAULT 1, is_doc INTEGER DEFAULT 0,
            is_test INTEGER DEFAULT 0, chunk_type TEXT, macro_cluster INTEGER,
            micro_cluster INTEGER, is_hub INTEGER DEFAULT 0, hub_assignment TEXT,
            indexed_at TEXT
        )
    """)
    conn.execute(
        "INSERT INTO repo_nodes (node_id, rel_path, symbol_name, symbol_type, source_text) "
        "VALUES ('n1', 'a.py', 'LegacyThing', 'class', 'class LegacyThing: pass')"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE repo_fts USING fts5("
        "node_id UNINDEXED, symbol_name, signature, docstring, source_text, tokenize='porter unicode61')"
    )
    conn.execute(
        "INSERT INTO repo_fts (node_id, symbol_name, signature, docstring, source_text) "
        "VALUES ('n1', 'LegacyThing', '', '', 'class LegacyThing: pass')"
    )
    conn.execute("CREATE TABLE wiki_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.commit()
    conn.close()

    ro = UnifiedWikiDB(str(db_path), readonly=True)
    try:
        assert not ro._has_extended_repo_fts()
        hits = ro.search_fts5("LegacyThing")
        assert len(hits) == 1
        assert hits[0]["node_id"] == "n1"
        assert ro.has_wiki_pages() is False
        assert ro.list_wiki_pages() == []
        assert ro.get_wiki_page("README.md") is None
        assert ro.search_wiki_pages("Legacy") == []
    finally:
        ro.close()


def test_populate_embeddings_truncates_and_bisects_failing_batch(tmp_path):
    db = UnifiedWikiDB(str(tmp_path / "emb.wiki.db"), embedding_dim=4)
    try:
        if not db.vec_available:
            pytest.skip("sqlite-vec unavailable")
        db.upsert_nodes_batch([
            {"node_id": "ok1", "rel_path": "a.py", "symbol_name": "A", "symbol_type": "class", "source_text": "good 1"},
            {"node_id": "bad", "rel_path": "b.py", "symbol_name": "B", "symbol_type": "class", "source_text": "POISON_TEXT"},
            {"node_id": "long", "rel_path": "c.py", "symbol_name": "C", "symbol_type": "class", "source_text": "x" * 30_000},
        ])
        db.conn.commit()

        seen_lengths = []

        def flaky_embed(texts):
            seen_lengths.extend(len(t) for t in texts)
            if any("POISON_TEXT" in t for t in texts):
                raise ValueError("bad row")
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        stored = db.populate_embeddings(flaky_embed, batch_size=4)
        assert stored == 2
        assert max(seen_lengths) <= 24_000
    finally:
        db.close()


def test_wiki_pages_fts_indexer_and_lazy_backfill(tmp_path):
    db_path = tmp_path / "wiki.wiki.db"
    db = _seed_sample_db(db_path)
    db.close()

    artifacts = [
        {
            "name": "org--repo--main/wiki_pages/README.md",
            "type": "text/markdown",
            "data": "# Repo Overview\nSurety bond cancellation overview.\nLine 3\nLine 4",
        },
        {
            "name": "org--repo--main/wiki_pages/surety/cancellation.md",
            "type": "text/markdown",
            "data": "# Surety Auto Cancellation\nWorkflow cancels policies via SuretyAutoCancelWF.\nDetails line.",
        },
    ]
    extracted = extract_wiki_pages_from_artifacts(artifacts, wiki_id="org--repo--main")
    assert [p["page_path"] for p in extracted] == ["README.md", "surety/cancellation.md"]

    written = index_wiki_pages_into_db(str(db_path), artifacts, wiki_id="org--repo--main")
    assert written == 2

    ro = UnifiedWikiDB(str(db_path), readonly=True)
    try:
        assert ro.has_wiki_pages() is True
        toc = ro.list_wiki_pages()
        assert len(toc) == 2
        hits = ro.search_wiki_pages("SuretyAutoCancelWF")
        assert hits and hits[0]["page_path"] == "surety/cancellation.md"
        page = ro.get_wiki_page("cancellation.md", offset=1, limit=2)
        assert page is not None
        assert page["start_line"] == 2
        assert "SuretyAutoCancelWF" in page["content"]
    finally:
        ro.close()

    # Verify lazy backfill on an older DB without wiki_pages table
    old_db_path = tmp_path / "old.wiki.db"
    old_db = _seed_sample_db(old_db_path)
    old_db.close()

    class FakeClient:
        def list_artifacts(self, bucket, prefix=""):
            return [{"name": "org--repo--main/wiki_pages/auth/jwt.md"}]

        def download_artifact(self, bucket, name):
            return b"# JWT Setup\nSigned tokens validated here."

    with patch(
        "plugin_implementation.artifacts_platform_client.create_platform_client_from_llm_settings",
        return_value=FakeClient(),
    ):
        count = ensure_wiki_pages_indexed(
            str(old_db_path), "org--repo--main", llm_settings={"api_base": "http://x", "api_key": "k"}
        )
        assert count == 1
        # Second call skips immediately
        assert ensure_wiki_pages_indexed(str(old_db_path), "org--repo--main", llm_settings={}) == 0


def test_progressive_tools_grep_get_code_search_docs_and_synthetic_edge_filter(tmp_path):
    db = _seed_sample_db(tmp_path / "tools.wiki.db")
    try:
        svc = StorageQueryService(db)
        tools = create_codebase_tools(
            retriever_stack=None,
            graph_manager=None,
            code_graph=None,
            unified_db_path=str(tmp_path / "tools.wiki.db"),
            query_service=svc,
            progressive=True,
        )

        # get_relationships_tool excludes semantic/doc synthetic edges
        rel_out = _tool(tools, "get_relationships_tool").invoke({"symbol_name": "AuthService"})
        assert "TokenValidator" in rel_out
        assert "LegacyClient" not in rel_out

        # search_docs returns doc/config nodes without EmbeddingsFilter
        docs_out = _tool(tools, "search_docs").invoke({"query": "issuer", "k": 5})
        assert "config/auth.yaml" in docs_out
        assert "AuthService.py" not in docs_out

        # get_code with file_path only and offset/limit
        file_out = _tool(tools, "get_code").invoke(
            {"file_path": "src/auth/AuthService.py", "offset": 1, "limit": 2}
        )
        assert "authenticateUser" in file_out
        assert "validate_token" in file_out

        # grep_indexed_code with file_glob and invalid regex safety
        grep_out = _tool(tools, "grep_indexed_code").invoke(
            {"pattern": "validate_token", "file_glob": "*.py"}
        )
        assert "src/auth/AuthService.py:" in grep_out
        bad_regex = _tool(tools, "grep_indexed_code").invoke({"pattern": "[unclosed"})
        assert "No indexed matches found" in bad_regex

        # StorageQueryService JQL fixes: name glob, file glob, related without base clause, OR
        assert len(svc.query("name:AuthS*")) == 1
        assert len(svc.query("name:Auth*")) == 3
        assert len(svc.query("type:class file:src/auth/*")) == 2
        rel_jql = svc.query('related:"AuthService" dir:outgoing')
        assert {r.symbol_name for r in rel_jql} == {"TokenValidator"}
        or_jql = svc.query("name:TokenValidator OR name:LegacyClient")
        assert {r.symbol_name for r in or_jql} == {"TokenValidator", "LegacyClient"}
    finally:
        db.close()


def test_graph_query_service_synthetic_filter_and_jql_fixes():
    g = nx.MultiDiGraph()
    g.add_node("py::Base", symbol_name="Base", symbol_type="class", rel_path="a.py")
    g.add_node("py::Child", symbol_name="Child", symbol_type="class", rel_path="b.py")
    g.add_node("py::Lex", symbol_name="Lex", symbol_type="class", rel_path="c.py")
    g.add_edge("py::Child", "py::Base", relationship_type="inheritance", edge_class="structural")
    g.add_edge("py::Lex", "py::Base", relationship_type="lexical_match", edge_class="lexical")

    gqs = GraphQueryService(g)
    rels = gqs.get_relationships("py::Base", direction="incoming")
    assert [r.source_name for r in rels] == ["Child"]

    # has_rel alias inherits -> inheritance works inside related:
    hits = gqs.query('related:"Child" dir:outgoing has_rel:inherits')
    assert [h.symbol_name for h in hits] == ["Base"]
