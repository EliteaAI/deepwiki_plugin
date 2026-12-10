"""Index generated markdown wiki pages into ``UnifiedWikiDB`` (``wiki_pages_fts``).

Supports two paths:
1. Build-time (``index_wiki_pages_into_db``): called in wiki generation workers right
   after exporting markdown artifacts and before uploading ``.wiki.db`` to the
   platform bucket, so newly built wikis carry searchable ``wiki_pages_fts`` inside
   the single database file.
2. Lazy query-time backfill (``ensure_wiki_pages_indexed``): called when opening an
   older ``.wiki.db`` in ``ask`` or ``deep_research``; if ``wiki_pages`` is absent or
   empty and backfill hasn't been checked yet, fetches ``README.md`` and
   ``wiki_pages/**/*.md`` from the platform artifact bucket once (fail-open).
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_META_BACKFILL_KEY = "wiki_pages_backfill_checked"


def _extract_title(content: str, page_path: str) -> str:
    """Extract the first Markdown H1 heading, falling back to a humanized filename."""
    match = _H1_RE.search(content or "")
    if match:
        title = match.group(1).strip()
        if title:
            return title
    stem = Path(page_path).stem
    if stem.upper() == "README":
        return "Overview (README)"
    return stem.replace("-", " ").replace("_", " ").strip() or page_path


def _normalize_wiki_page_path(raw_name: str, wiki_id: str = "") -> Optional[str]:
    """Normalize an artifact name to a relative wiki page path, or ``None`` if not a wiki page."""
    if not raw_name:
        return None
    name = raw_name.strip().replace("\\", "/").lstrip("/")
    if not name.lower().endswith(".md"):
        return None

    if wiki_id:
        prefix = wiki_id.strip().replace("\\", "/").strip("/") + "/"
        if name.startswith(prefix):
            name = name[len(prefix):]

    # Artifact names from ArtifactExporter may carry "{wiki_id}/wiki_pages/..."
    if "/wiki_pages/" in name:
        name = name.split("/wiki_pages/", 1)[1]
    elif name.startswith("wiki_pages/"):
        name = name[len("wiki_pages/"):]
    elif name.endswith("/README.md") or name == "README.md":
        name = "README.md"
    else:
        # Unknown non-wiki markdown artifact unless under wiki_pages/
        return None

    name = name.lstrip("/")
    return name or None


def _section_from_page_path(page_path: str) -> str:
    """Derive a human-readable section name from a normalized page path."""
    parent = Path(page_path).parent.as_posix()
    if not parent or parent == ".":
        return "Overview" if page_path.upper() == "README.md" else "General"
    return parent.replace("-", " ").replace("_", " ").strip()


def extract_wiki_pages_from_artifacts(
    artifacts: Iterable[Dict[str, Any]],
    wiki_id: str = "",
) -> List[Dict[str, str]]:
    """Extract ``{page_path, title, section, content}`` dicts from worker artifacts."""
    pages: List[Dict[str, str]] = []
    for art in artifacts or ():
        if not isinstance(art, dict):
            continue
        raw_name = str(art.get("name") or "")
        page_path = _normalize_wiki_page_path(raw_name, wiki_id=wiki_id)
        if not page_path:
            continue
        data = art.get("data")
        if data is None:
            continue
        if isinstance(data, bytes):
            content = data.decode("utf-8", errors="replace")
        else:
            content = str(data)
        if not content.strip():
            continue
        pages.append({
            "page_path": page_path,
            "title": _extract_title(content, page_path),
            "section": _section_from_page_path(page_path),
            "content": content,
        })
    return pages


def index_wiki_pages_into_db(
    db_path: str,
    artifacts: Iterable[Dict[str, Any]],
    wiki_id: str = "",
) -> int:
    """Index generated markdown pages into ``db_path``'s ``wiki_pages_fts`` table.

    Returns number of pages written (0 on missing DB or non-fatal errors).
    """
    if not db_path or not os.path.isfile(db_path):
        return 0
    pages = extract_wiki_pages_from_artifacts(artifacts, wiki_id=wiki_id)
    if not pages:
        return 0

    from .unified_db import UnifiedWikiDB

    db = None
    try:
        db = UnifiedWikiDB(db_path, readonly=False)
        written = db.upsert_wiki_pages(pages)
        db.set_meta(_META_BACKFILL_KEY, "1")
        logger.info("Indexed %d wiki pages into %s", written, db_path)
        return written
    except Exception as exc:
        logger.warning("Failed to index wiki pages into %s: %s", db_path, exc)
        return 0
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


def ensure_wiki_pages_indexed(
    db_path: str,
    wiki_id: str,
    llm_settings: Optional[Dict[str, Any]] = None,
    *,
    max_pages: int = 250,
    max_total_bytes: int = 20 * 1024 * 1024,
) -> int:
    """Lazily backfill ``wiki_pages_fts`` from the platform artifact bucket when missing.

    Fast-paths (<1 ms) when ``wiki_pages`` is already populated or when
    ``wiki_pages_backfill_checked`` is set in ``wiki_meta``. Fail-open on all
    network/client errors so queries never fail if bucket access is unavailable.
    """
    if not db_path or not os.path.isfile(db_path) or not wiki_id:
        return 0

    from .unified_db import UnifiedWikiDB

    ro_db = None
    try:
        ro_db = UnifiedWikiDB(db_path, readonly=True)
        if ro_db.has_wiki_pages():
            return 0
        if ro_db.get_meta(_META_BACKFILL_KEY) == "1":
            return 0
    except Exception as exc:
        logger.debug("Wiki page backfill pre-check skipped for %s: %s", db_path, exc)
        return 0
    finally:
        if ro_db is not None:
            try:
                ro_db.close()
            except Exception:
                pass

    try:
        from .artifacts_platform_client import (
            create_platform_client_from_env,
            create_platform_client_from_llm_settings,
            get_artifact_bucket,
        )

        client = (
            create_platform_client_from_llm_settings(llm_settings)
            if llm_settings
            else None
        ) or create_platform_client_from_env()
        if client is None:
            return 0

        bucket = get_artifact_bucket()
        items = client.list_artifacts(bucket, prefix=f"{wiki_id}/")
        candidates: List[str] = []
        for item in items or ():
            name = str(item.get("name") or "")
            if _normalize_wiki_page_path(name, wiki_id=wiki_id):
                candidates.append(name)

        if not candidates:
            return 0

        pages: List[Dict[str, str]] = []
        total_bytes = 0
        for name in sorted(candidates)[:max_pages]:
            try:
                raw = client.download_artifact(bucket, name)
            except Exception as dl_exc:
                logger.debug("Wiki page backfill download failed for %s: %s", name, dl_exc)
                continue
            if not raw:
                continue
            total_bytes += len(raw)
            if total_bytes > max_total_bytes:
                logger.info(
                    "Wiki page backfill reached byte limit (%d bytes) for %s",
                    max_total_bytes, wiki_id,
                )
                break
            page_path = _normalize_wiki_page_path(name, wiki_id=wiki_id)
            if not page_path:
                continue
            content = raw.decode("utf-8", errors="replace")
            if not content.strip():
                continue
            pages.append({
                "page_path": page_path,
                "title": _extract_title(content, page_path),
                "section": _section_from_page_path(page_path),
                "content": content,
            })

        rw_db = UnifiedWikiDB(db_path, readonly=False)
        try:
            written = rw_db.upsert_wiki_pages(pages) if pages else 0
            rw_db.set_meta(_META_BACKFILL_KEY, "1")
            logger.info(
                "Lazily backfilled %d wiki pages into %s for wiki_id=%s",
                written, db_path, wiki_id,
            )
            return written
        finally:
            rw_db.close()
    except Exception as exc:
        logger.debug("Wiki page backfill skipped for %s: %s", wiki_id, exc)
        return 0


def maybe_backfill_wiki_pages(
    db_path: str,
    repo_identifier_override: Any,
    canonical_repo_identifier: str,
    llm_settings: Optional[Dict[str, Any]],
) -> int:
    """Resolve normalized wiki_id and lazily backfill wiki pages fail-open."""
    try:
        from .registry_manager import normalize_wiki_id

        raw_id = (
            repo_identifier_override.strip()
            if isinstance(repo_identifier_override, str) and repo_identifier_override.strip()
            else canonical_repo_identifier
        )
        wiki_id = normalize_wiki_id(raw_id) if raw_id else ""
        if not wiki_id:
            return 0
        return ensure_wiki_pages_indexed(db_path, wiki_id, llm_settings)
    except Exception as exc:
        logger.debug("maybe_backfill_wiki_pages skipped: %s", exc)
        return 0

