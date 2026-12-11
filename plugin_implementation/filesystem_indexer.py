"""
Filesystem Repository Indexer

Direct filesystem-based indexer that replaces GitHub API approach.
Uses local repository clones and Enhanced Unified Graph Builder for optimal performance.
Supports multi-provider repositories: GitHub, GitLab, Bitbucket, Azure DevOps.
"""

import logging
import os
import shutil
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import networkx as nx
from langchain_core.documents import Document

from .local_repository_manager import LocalRepositoryManager
from .filter_manager import FilterManager
from .vectorstore import VectorStoreManager
from .graph_manager import GraphManager
from .repo_providers import GitCloneConfig
from .utils.resource_monitor import resource_monitor
from .unified_db import UnifiedWikiDB, UNIFIED_DB_ENABLED
from .graph_topology import run_phase2
from .graph_clustering import run_phase3
from .budget_errors import raise_if_budget_exceeded

# Legacy multi-component artifacts (FAISS / BM25 / .code_graph.gz) are no
# longer written — UnifiedWikiDB is the single source of truth. Kept as a
# module-level constant so existing tests that import it continue to work.
LEGACY_INDEXES_ENABLED = False

logger = logging.getLogger(__name__)

# Optional thinking emitter (safe no-op if task context not present)
try:  # pragma: no cover - environment dependent
    from tools import this  # type: ignore
except Exception:  # pragma: no cover
    this = None  # type: ignore

# Import Enhanced Unified Graph Builder
try:
    from .code_graph.graph_builder import EnhancedUnifiedGraphBuilder
except ImportError:
    logger.error("Enhanced Unified Graph Builder not available")
    EnhancedUnifiedGraphBuilder = None


def _drop_git_objects(repo_path: str) -> None:
    """Free the clone's git object store once commit/branch/remote are read.

    Nothing after ``get_repository_info`` reads git objects, but the pack is
    the largest part of ``.git`` on big repositories. HEAD, refs and config
    stay, so ``get_repository_info`` still works when a later run reuses this
    clone path, and ``.git`` still marks the repository root. Best effort.
    """
    git_dir = os.path.join(repo_path, ".git")
    if not os.path.isdir(git_dir):
        return
    try:
        objects_dir = os.path.join(git_dir, "objects")
        if os.path.isdir(objects_dir):
            shutil.rmtree(objects_dir)
            os.mkdir(objects_dir)
        index_file = os.path.join(git_dir, "index")
        if os.path.isfile(index_file):
            os.remove(index_file)
        logger.info("Removed git object store from clone: %s", git_dir)
    except OSError as exc:
        logger.warning("Could not remove git object store from %s: %s", git_dir, exc)


class FilesystemRepositoryIndexer:
    """Filesystem-based repository indexer using local clones and EUGB.
    
    Supports multi-provider repositories: GitHub, GitLab, Bitbucket, Azure DevOps.
    """
    
    def __init__(self,
                 cache_dir: Optional[str] = None,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 model_cache_dir: Optional[str] = None,
                 repo_config_path: Optional[str] = None,
                 api_filters: Optional[Dict[str, Any]] = None,
                 max_workers: int = 8,
                 cleanup_repos_on_exit: bool = True,
                 # New multi-provider support
                 clone_config: Optional[GitCloneConfig] = None,
                 # Legacy GitHub credentials (fallback)
                 github_access_token: Optional[str] = None,
                 github_username: Optional[str] = None,
                 embeddings: Optional[Any] = None):
        """
        Initialize filesystem-based indexer with multi-provider support
        
        Args:
            cache_dir: Directory for caching vector stores and graphs
            model_name: Model for embeddings
            model_cache_dir: Directory for caching HuggingFace models
            repo_config_path: Path to repo.json configuration
            api_filters: Additional filters from API level
            max_workers: Number of parallel workers for processing
            cleanup_repos_on_exit: Whether to cleanup repository clones on exit
            clone_config: Pre-built clone configuration (multi-provider)
            github_access_token: GitHub access token for private repositories (legacy)
            github_username: GitHub username (legacy)
            embeddings: Embeddings instance
        """
        self.max_workers = max_workers
        self.cleanup_repos_on_exit = cleanup_repos_on_exit
        self.clone_config = clone_config

        # Initialize repository manager with multi-provider support
        self.repo_manager = LocalRepositoryManager(
            cache_dir=os.path.join(cache_dir or "/tmp/wiki_builder", "repositories"),
            cleanup_on_exit=cleanup_repos_on_exit,
            # Pass clone_config for multi-provider support
            clone_config=clone_config,
            # Legacy GitHub credentials (fallback if clone_config not available)
            github_access_token=github_access_token,
            github_username=github_username
        )

        # Initialize filter manager
        self.filter_manager = FilterManager(
            repo_config_path=repo_config_path,
            api_filters=api_filters
        )

        # Initialize Enhanced Unified Graph Builder
        if EnhancedUnifiedGraphBuilder is None:
            raise ImportError("Enhanced Unified Graph Builder is required for filesystem indexing")
        self.graph_builder = EnhancedUnifiedGraphBuilder(max_workers=max_workers)

        # Initialize vector store and graph managers
        self.vectorstore_manager = VectorStoreManager(
            cache_dir=cache_dir,
            model_name=model_name,
            model_cache_dir=model_cache_dir,
            embeddings=embeddings
        )
        self.graph_manager = GraphManager(cache_dir=cache_dir)

        # State containers
        self.text_documents = []
        self.code_documents = []
        self.all_documents = []
        self.relationship_graph = None
        self._parser_cross_language_relationships = []
        self.vectorstore = None
        self.last_index_stats = None
        # Set when the document stream was reduced by _retain_documents:
        # aggregates of the full stream (count, stats, sources, files).
        self._doc_summary = None
        self._kv_catalog_files = []
        self._doc_type_counts = {
            'text': 0,
            'code': 0,
        }

        # Current repository info
        self.current_repo_path = None
        self.current_repo_info = None

        # Convenience cached values (filled after indexing)
        self._last_commit_hash = None
        self._repo_root = None

        
    def index_repository(self,
                        repository_url: str,
                        branch: Optional[str] = "main",
                        force_rebuild: bool = False,
                        force_reclone: bool = False,
                        max_files: Optional[int] = None) -> Dict[str, Any]:
        """
        Index repository using filesystem approach
        
        Args:
            repository_url: Repository URL or owner/repo format
            branch: Branch to clone and index
            force_rebuild: Whether to force rebuild even if cache exists
            force_reclone: Whether to force reclone repository
            max_files: Maximum number of files to process
            
        Returns:
            Dictionary with indexing results and statistics
        """
        start_time = datetime.now()
        
        try:
            if this and getattr(this, 'module', None):  # thinking step
                this.module.invocation_thinking(f"I am on phase indexing\nStarting filesystem indexing for {repository_url}@{branch}\nReasoning: Need fresh / cached analysis artifacts (graph + vector store) to enable downstream wiki generation.\nNext: Attempt cache load; else perform file discovery & graph analysis.")
            # Step 1: Get local repository path
            logger.info(f"Getting local repository path for {repository_url} (branch: {branch})")
            repo_path = self.repo_manager.get_repository_local_path(
                repository_url, 
                branch, 
                force_reclone=force_reclone
            )
            
            self.current_repo_path = repo_path
            self.current_repo_info = self.repo_manager.get_repository_info(repo_path)
            self._repo_root = repo_path
            if self.current_repo_info:
                self._last_commit_hash = self.current_repo_info.get('commit_hash')
            if self._last_commit_hash:
                _drop_git_objects(repo_path)
            
            # Use actual branch from cloned repo (handles cases like 'master' vs 'main').
            # Never let a falsy branch/None leak into the identifier (#7273) —
            # fall back to the HEAD label used by the no-branch clone path.
            actual_branch = (self.current_repo_info.get('branch') if self.current_repo_info else None) or branch or "HEAD"

            # Create repository identifier for caching (includes commit hash for isolation)
            repo_name = self.repo_manager._normalize_repository_name(repository_url)
            commit_short = self._last_commit_hash[:8] if self._last_commit_hash else "unknown"
            repo_identifier = f"{repo_name}:{actual_branch}:{commit_short}"
            
            logger.info(f"Repository cloned to: {repo_path} (branch: {actual_branch}, commit: {commit_short})")
            
            # Step 2: Check cache if not forcing rebuild (graph + vector)
            if not force_rebuild:
                cached_result = self._try_load_from_cache(repo_identifier, repo_path)
                if cached_result:
                    if this and getattr(this, 'module', None):
                        this.module.invocation_thinking("I am on phase indexing\nIndex loaded from cache (graph + vector store)\nReasoning: Reusing previously computed artifacts saves time & cost.\nNext: Return stats to caller for immediate generation phase.")
                    cached_result['indexing_time'] = (datetime.now() - start_time).total_seconds()
                    cached_result['repository_path'] = repo_path
                    cached_result['actual_branch'] = actual_branch  # Propagate actual branch from clone
                    return cached_result
            
            # Step 3: Build index from filesystem
            logger.info("Building index from filesystem...")
            result = self._build_filesystem_index(repo_identifier, repo_path, max_files, force_rebuild=force_rebuild)
            result['indexing_time'] = (datetime.now() - start_time).total_seconds()
            result['repository_path'] = repo_path
            result['actual_branch'] = actual_branch  # Propagate actual branch from clone
            
            return result

        except Exception as e:
            logger.error(f"Failed to index repository {repository_url}: {e}")
            if this and getattr(this, 'module', None):
                try:
                    this.module.invocation_thinking(
                        f"I am on phase indexing\nIndexing failed for {repository_url}@{branch}: {e}"
                    )
                except Exception:
                    pass
            # Re-raise the original exception - don't wrap with redundant context.
            # The original error message from local_repository_manager is already clear.
            raise
    
    def _try_load_from_cache(self, repo_identifier: str, repo_path: str) -> Optional[Dict[str, Any]]:
        """Try to load complete index from cache (graph + vectorstore + docs)."""
        self._doc_summary = None
        self._kv_catalog_files = []
        try:
            commit_hash = self._last_commit_hash
            
            # 1. Graph cache (using commit hash for stable lookup)
            if not self.graph_manager.graph_exists(repo_path, commit_hash=commit_hash):
                logger.debug(f"[cache-miss] graph not found for {repo_path} @ {commit_hash[:8] if commit_hash else 'unknown'}")
                return None
            self.relationship_graph = self.graph_manager.load_graph(repo_path, commit_hash=commit_hash)
            if not self.relationship_graph:
                logger.debug(f"[cache-miss] failed to load graph object for {repo_path}")
                return None

            # 2. Vector store + documents cache (using commit hash)
            self.vectorstore, self.all_documents = self.vectorstore_manager.load_or_build(
                [], repo_path, force_rebuild=False, commit_hash=commit_hash
            )
            if not self.vectorstore or not self.all_documents:
                logger.debug(f"[cache-miss] vector store or documents missing for {repo_path}")
                return None

            # 3. Separate docs
            text_docs = [doc for doc in self.all_documents if doc.metadata.get('chunk_type') == 'text']
            code_docs = [doc for doc in self.all_documents if doc.metadata.get('chunk_type') in ['symbol', 'code']]
            self._set_document_splits(text_docs, code_docs)

            # 4. Register caches for Ask tool lookup with commit-aware identifier
            cache_key = self.vectorstore_manager._generate_repo_hash(repo_path, [], commit_hash)
            self.vectorstore_manager.register_cache(repo_identifier, cache_key)
            self.graph_manager.register_graph_cache(repo_identifier, 
                                                     self.graph_manager._generate_cache_key(repo_path, "combined", commit_hash))

            logger.info(f"[cache-hit] Loaded graph + vectorstore for {repo_identifier} from {repo_path}")
            return self._generate_index_stats(repo_identifier, from_cache=True)
        except Exception as e:
            raise_if_budget_exceeded(e)
            logger.debug(f"[cache-error] {e}")
            return None
    
    def _build_filesystem_index(self, 
                               repo_identifier: str,
                               repo_path: str,
                               max_files: Optional[int],
                               force_rebuild: bool = False) -> Dict[str, Any]:
        """Build index from filesystem using Enhanced Unified Graph Builder"""
        logger.info(f"Building filesystem index for {repo_path}")
        self._doc_summary = None
        self._kv_catalog_files = []
        if this and getattr(this, 'module', None):
            this.module.invocation_thinking("I am on phase indexing\nDiscovering & filtering repository files...\nReasoning: Apply inclusion/exclusion rules to bound analysis scope.\nNext: Run unified graph analysis on accepted files.")
        
        # Step 1: Filter files using filter manager
        logger.info("Discovering and filtering files...")
        with resource_monitor("index.discover_files", logger):
            all_files = self._discover_files(repo_path)
        
        limited = bool(max_files and len(all_files) > max_files)
        if limited:
            logger.info(f"Limiting to {max_files} files (found {len(all_files)})")
            all_files = all_files[:max_files]
        
        if not all_files:
            logger.warning("No files discovered for indexing")
            return self._generate_empty_stats(repo_identifier)
        
        logger.info(f"Processing {len(all_files)} files with Enhanced Unified Graph Builder")
        if this and getattr(this, 'module', None):
            this.module.invocation_thinking(f"I am on phase indexing\nRunning graph analysis on {len(all_files)} files...\nReasoning: Produce symbol-level documents + relationships for vectorization & retrieval.\nNext: Persist analysis outputs then build/load vector store.")
        
        # Step 2: Run Enhanced Unified Graph Builder analysis
        try:
            # Stream documents by default for memory efficiency
            # Set DEEPWIKI_DISABLE_STREAM_DOCS=1 to materialize all documents at once
            stream_documents = os.getenv("DEEPWIKI_DISABLE_STREAM_DOCS") != "1"
            # Configured filters and max_files narrow what the graph builder
            # parses (it walks the repo itself). Without them the builder's own
            # walk is kept as is, so unfiltered indexing does not change.
            allowed_files = None
            explicit_exts = self.filter_manager.has_explicit_allowed_extensions()
            if explicit_exts and self.filter_manager.allowed_extensions is not None:
                logger.info(
                    "Indexing restricted to configured extensions: %s",
                    sorted(self.filter_manager.allowed_extensions),
                )
            if limited or self.filter_manager.has_user_filters():
                allowed_files = set(all_files)
            with resource_monitor("index.graph_analysis", logger):
                analysis = self.graph_builder.analyze_repository(
                    repo_path,
                    stream_documents=stream_documents,
                    allowed_files=allowed_files,
                    allow_unknown_extensions=explicit_exts,
                )
            
            # Extract results
            documents_iter = getattr(analysis, 'documents_iter', None)
            self.all_documents = analysis.documents
            self.relationship_graph = analysis.unified_graph
            # Parser-resolved cross-language relationships (REST/gRPC/FFI
            # endpoints with both endpoints in the graph). Consumed by
            # ``run_cross_language_linker`` as L0 evidence in Phase 1c.
            self._parser_cross_language_relationships = list(
                getattr(analysis, 'cross_language_relationships', []) or []
            )
            self._kv_catalog_files = list(
                getattr(analysis, 'kv_catalog_files', []) or []
            )
            
            # Apply post-processing to add repository metadata
            self._add_repository_metadata()
            
            # Separate documents by type (only when materialized)
            if self.all_documents:
                text_docs = [doc for doc in self.all_documents 
                            if doc.metadata.get('chunk_type') == 'text']
                code_docs = [doc for doc in self.all_documents 
                            if doc.metadata.get('chunk_type') in ['symbol', 'code']]
                self._set_document_splits(text_docs, code_docs)
            else:
                self._set_document_splits([], [])
            
            if documents_iter and not self.all_documents:
                logger.info("EUGB analysis complete: documents streaming enabled")
            else:
                logger.info(
                    f"EUGB analysis complete: {len(self.all_documents)} documents, "
                    f"{self._get_text_count()} text, {self._get_code_count()} code"
                )
            if this and getattr(this, 'module', None):
                this.module.invocation_thinking(
                    (
                        "I am on phase indexing\n"
                        + (
                            "Graph analysis produced streaming docs\n"
                            if documents_iter and not self.all_documents
                            else f"Graph analysis produced {len(self.all_documents)} docs "
                                 f"(text {self._get_text_count()}, code {self._get_code_count()})\n"
                        )
                        + "Reasoning: Balanced text/code representation enables blended semantic search.\n"
                        + "Next: Vectorize & cache graph + documents."
                    )
                )
            
        except Exception as e:
            logger.error(f"Enhanced Unified Graph Builder analysis failed: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            # Re-raise - graph analysis failure is fatal, cannot generate wiki without code analysis
            raise RuntimeError(f"Graph analysis failed: {e}") from e
        
        if not self.all_documents and not documents_iter:
            logger.warning("No documents created from repository analysis")
            # This is fatal - cannot generate wiki without any documents
            raise RuntimeError(
                "No documents found in repository. The repository may be empty, "
                "all files may be filtered out, or the branch may not exist."
            )
        
        # Step 3: Build or load vector store (allow cache reuse)
        # Legacy FAISS/BM25/docstore artifacts are not built — UnifiedWikiDB
        # is the single retrieval store.
        _skip_legacy_vectorstore = True
        if _skip_legacy_vectorstore:
            logger.info("Skipping legacy vectorstore build (UnifiedWikiDB only)")
            # Materialize streaming iterator so self.all_documents is populated
            # (needed for stats and unified DB write).
            if documents_iter and not self.all_documents and os.getenv("DEEPWIKI_KEEP_DOC_SPLITS") != "1":
                # Consume the stream once and keep only what later readers use
                # (see _retain_documents) instead of every Document.
                logger.info("Consuming document stream without vectorstore...")
                self._retain_documents(documents_iter)
                logger.info("Consumed %d documents, kept %d for repository analysis "
                            "(no FAISS/BM25 indexes created)",
                            self.get_document_count(), len(self.all_documents))
            elif documents_iter and not self.all_documents:
                logger.info("Materializing document stream without vectorstore...")
                self.all_documents = list(documents_iter)
                self._add_repository_metadata()
                text_docs = [doc for doc in self.all_documents
                            if doc.metadata.get('chunk_type') == 'text']
                code_docs = [doc for doc in self.all_documents
                            if doc.metadata.get('chunk_type') in ['symbol', 'code']]
                self._set_document_splits(text_docs, code_docs)
                logger.info("Materialized %d documents (no FAISS/BM25 indexes created)",
                            len(self.all_documents))
        else:
            logger.info("Building / loading vector store (cache enabled)...")
            if this and getattr(this, 'module', None):
                this.module.invocation_thinking("I am on phase indexing\nBuilding / loading vector store...\nReasoning: Create dense embeddings for retrieval-driven page generation.\n>Next: Cache graph; compute index stats.")
            
            try:
                with resource_monitor("index.vectorstore_build", logger):
                    if documents_iter:
                        self.vectorstore, self.all_documents = self.vectorstore_manager.load_or_build_from_iterable(
                            documents_iter,
                            repo_path,
                            force_rebuild=force_rebuild,
                            commit_hash=self._last_commit_hash
                        )

                        # Ensure repository metadata and source paths are set after streaming build
                        self._add_repository_metadata()

                        # Rebuild document splits from streamed metadata
                        text_docs = [doc for doc in self.all_documents
                                    if doc.metadata.get('chunk_type') == 'text']
                        code_docs = [doc for doc in self.all_documents
                                    if doc.metadata.get('chunk_type') in ['symbol', 'code']]
                        self._set_document_splits(text_docs, code_docs)
                    else:
                        self.vectorstore, self.all_documents = self.vectorstore_manager.load_or_build(
                            self.all_documents,
                            repo_path,
                            force_rebuild=force_rebuild,
                            commit_hash=self._last_commit_hash
                        )

                        # Ensure repository metadata and source paths are set after build
                        self._add_repository_metadata()
            except Exception as e:
                raise_if_budget_exceeded(e)
                logger.error(f"Failed to build vector store: {e}")
                import traceback
                logger.error(f"Full traceback: {traceback.format_exc()}")
                
                # Don't fail entire indexing - return results with graph but no vectorstore
                logger.warning(
                    "Vector store building failed. Graph and documents are available, "
                    "but semantic search will not be functional. This may be due to empty "
                    "documents or embedding model issues."
                )

                # Note: legacy .code_graph.gz writes are no longer produced; the
                # unified .wiki.db is written below in Step 4b on the success path.

                # Return partial results
                index_stats = self._generate_index_stats(repo_identifier, from_cache=False)
                index_stats['vectorstore_error'] = str(e)
                index_stats['warning'] = 'Vectorstore building failed - graph available but semantic search disabled'
                if self._last_commit_hash and 'repository_info' in index_stats:
                    index_stats['repository_info']['commit_hash'] = self._last_commit_hash
                return index_stats
        
        # Step 4: Legacy .code_graph.gz writes are no longer produced — the
        # unified .wiki.db is the single source of truth.
        if self.relationship_graph:
            logger.debug("Skipping legacy graph cache save (UnifiedWikiDB only)")
        
        # Step 4b: Write Unified SQLite DB (feature-flagged dual-write)
        if UNIFIED_DB_ENABLED and self.relationship_graph:
            udb_cache_key = self._write_unified_db(repo_path, repo_identifier)

            # Register .wiki.db in cache_index — same pattern as FAISS, graph, BM25, FTS5.
            if udb_cache_key:
                try:
                    from .repo_resolution import (
                        load_cache_index, save_cache_index_atomic,
                        ensure_refs, split_repo_identifier, repo_branch_key,
                    )
                    cache_dir = self.graph_manager.cache_dir or "/tmp/wiki_builder/cached_graphs"
                    idx = load_cache_index(cache_dir)
                    if "unified_db" not in idx:
                        idx["unified_db"] = {}
                    idx["unified_db"][repo_identifier] = udb_cache_key

                    # Canonical pointer (same bookkeeping as vectorstore/graph)
                    try:
                        repo, branch, commit = split_repo_identifier(repo_identifier)
                        if repo and branch and commit:
                            refs = ensure_refs(idx)
                            refs[repo_branch_key(repo, branch)] = repo_identifier
                    except Exception:
                        pass

                    save_cache_index_atomic(cache_dir, idx)
                    logger.info("Registered unified_db key '%s' in cache_index for %s",
                                udb_cache_key, repo_identifier)
                except Exception as exc:
                    logger.warning("Failed to register unified_db in cache_index: %s", exc)
        
        # Step 5: Register vectorstore cache for Ask tool lookup
        # Skip when legacy indexes are disabled — UnifiedRetriever handles retrieval.
        if not _skip_legacy_vectorstore:
            cache_key = self.vectorstore_manager._generate_repo_hash(repo_path, [], self._last_commit_hash)
            self.vectorstore_manager.register_cache(repo_identifier, cache_key)
            self.vectorstore_manager.register_docstore_cache(repo_identifier, cache_key)
        else:
            logger.info("Skipping legacy vectorstore cache registration (unified DB mode)")
        
        logger.info("Filesystem index building complete")
        if this and getattr(this, 'module', None):
            this.module.invocation_thinking("I am on phase indexing\nFilesystem index build complete\nReasoning: All prerequisite assets (graph, vectors, docs) ready.\nNext: Hand off to generation agent for analysis + drafting.")
        index_stats = self._generate_index_stats(repo_identifier, from_cache=False)
        self.last_index_stats = index_stats
        # Ensure commit hash bubbled up for upstream components
        if self._last_commit_hash and 'repository_info' in index_stats:
            index_stats['repository_info']['commit_hash'] = self._last_commit_hash
        return index_stats
    
    def _discover_files(self, repo_path: str) -> List[str]:
        """Discover files in repository using filter manager"""
        all_files = []
        
        for root, dirs, files in os.walk(repo_path):
            # Apply directory filters
            dirs_to_remove = []
            for dir_name in dirs:
                dir_path = os.path.relpath(os.path.join(root, dir_name), repo_path)
                if not self.filter_manager.should_process_directory(dir_path):
                    dirs_to_remove.append(dir_name)
            
            # Remove excluded directories from traversal
            for dir_name in dirs_to_remove:
                dirs.remove(dir_name)
            
            # Apply file filters
            for file_name in files:
                file_path = os.path.relpath(os.path.join(root, file_name), repo_path)
                file_size = None
                if self.filter_manager.max_file_size_configured:
                    try:
                        file_size = os.path.getsize(os.path.join(root, file_name))
                    except OSError:
                        file_size = None
                if self.filter_manager.should_process_file(file_path, file_size):
                    all_files.append(file_path)
        
        logger.info(f"Discovered {len(all_files)} files after filtering")
        return all_files
    
    def _add_repository_metadata(self) -> None:
        """Add repository metadata to all documents"""
        if not self.current_repo_info:
            return
        
        repo_metadata = self._repository_metadata()
        for doc in self.all_documents:
            self._apply_repository_metadata(doc, repo_metadata)

    def _repository_metadata(self) -> Dict[str, Any]:
        return {
            'repository_path': self.current_repo_path,
            'commit_hash': self.current_repo_info.get('commit_hash'),
            'branch': self.current_repo_info.get('branch'),
            'remote_url': self.current_repo_info.get('remote_url')
        }

    @staticmethod
    def _apply_repository_metadata(doc: Document, repo_metadata: Dict[str, Any]) -> None:
        doc.metadata.update(repo_metadata)
        # Provide 'source' key for compatibility with GitHubIndexer-dependent code paths
        # Use rel_path (relative) for source to avoid absolute paths in citations
        if 'source' not in doc.metadata:
            doc.metadata['source'] = doc.metadata.get('rel_path') or doc.metadata.get('file_path')

    # Extensions matched (as substrings of the lower-cased source) by
    # wiki_graph_optimized._extract_representative_code_samples.
    _SAMPLE_CONFIG_EXTS = ('yaml', 'json', 'toml', 'ini', 'proto', 'tf', 'gradle', 'wsdl', 'xsd')

    def _retain_documents(self, documents) -> None:
        """Consume a document stream, keeping only what later readers use.

        Holding every Document for the whole job cost ~1.5 KB per node. The
        readers after indexing are the repository-analysis step
        (wiki_graph_optimized: every README chunk, the first 3 ``.py``, first
        2 config and first 2 ``.md`` documents, the document count and the
        source list) and the index stats (per-document counts). The selected
        documents are kept in stream order and the rest is aggregated here,
        so each reader gets the same input as from the full list.
        """
        repo_metadata = self._repository_metadata() if self.current_repo_info else None
        kept: List[Document] = []
        n_py = n_cfg = n_md = 0
        total = text_count = code_count = 0
        file_types: Dict[str, int] = {}
        languages: set = set()
        code_languages: set = set()
        symbols_by_type: Dict[str, int] = {}
        files_with_symbols: set = set()
        files: set = set()
        sources: Dict[str, None] = {}  # ordered set

        for doc in documents:
            if repo_metadata is not None:
                self._apply_repository_metadata(doc, repo_metadata)
            meta = doc.metadata
            total += 1

            # Same aggregation as _generate_index_stats / export_index_summary.
            if 'file_extension' in meta:
                ext = meta['file_extension']
                file_types[ext] = file_types.get(ext, 0) + 1
            if meta.get('language'):
                languages.add(meta['language'])
            if meta.get('symbol_type'):
                symbol_type = meta['symbol_type']
                symbols_by_type[symbol_type] = symbols_by_type.get(symbol_type, 0) + 1
                files_with_symbols.add(meta.get('file_path', ''))
            if meta.get('file_path'):
                files.add(meta.get('file_path'))
            chunk_type = meta.get('chunk_type')
            if chunk_type == 'text':
                text_count += 1
            elif chunk_type in ['symbol', 'code']:
                code_count += 1
                if meta.get('language'):
                    code_languages.add(meta['language'])

            # Same selection as the repository-analysis fallbacks.
            source = meta.get('source', '')
            if source:
                sources[source] = None
            source = source or ''
            keep = 'readme' in source.lower()
            if source.endswith('.py') and n_py < 3:
                n_py += 1
                keep = True
            if n_cfg < 2 and any(ext in source.lower() for ext in self._SAMPLE_CONFIG_EXTS):
                n_cfg += 1
                keep = True
            if source.endswith('.md') and n_md < 2:
                n_md += 1
                keep = True
            if keep:
                kept.append(doc)

        self.all_documents = kept
        self._doc_type_counts = {'text': text_count, 'code': code_count}
        self.text_documents = None
        self.code_documents = None
        self._doc_summary = {
            'total': total,
            'file_types': file_types,
            'languages': languages,
            'code_languages': code_languages,
            'symbols_by_type': symbols_by_type,
            'files_with_symbols': files_with_symbols,
            'files': files,
            'sources': list(sources),
        }

    def get_document_count(self) -> int:
        """Number of documents produced by indexing (not only those retained)."""
        if self._doc_summary is not None:
            return self._doc_summary['total']
        return len(self.all_documents) if self.all_documents else 0

    def get_document_sources(self) -> List[str]:
        """``source`` of every indexed document, in order, without duplicates."""
        if self._doc_summary is not None:
            return list(self._doc_summary['sources'])
        return list(dict.fromkeys(
            doc.metadata.get('source', '') for doc in self.all_documents if doc.metadata.get('source')
        ))

    def _write_unified_db(self, repo_path: str, repo_identifier: str) -> Optional[str]:
        """Write unified SQLite DB from current graph + metadata.

        Feature-flagged via DEEPWIKI_UNIFIED_DB=1. Called as Step 4b in
        _build_filesystem_index, after graph save. Non-fatal: failures
        are logged but don't block the indexing pipeline.

        Returns:
            The cache_key (md5 hash) used for the DB filename, or None on failure.
            File is written as ``{cache_key}.wiki.db`` — same naming convention
            as FAISS (``.faiss``), graph (``.code_graph.gz``), BM25 (``.bm25.sqlite``), etc.
        """
        try:
            cache_dir = self.graph_manager.cache_dir or "/tmp/wiki_builder/cached_graphs"
            # Use the same md5(repo_path + commit_hash) key as FAISS / docstore / BM25.
            cache_key = self.vectorstore_manager._generate_repo_hash(
                repo_path, [], self._last_commit_hash
            )
            db_filename = f"{cache_key}.wiki.db"
            db_path = os.path.join(cache_dir, db_filename)

            logger.info("Writing unified DB: %s (%d nodes, %d edges)",
                        db_path,
                        self.relationship_graph.number_of_nodes(),
                        self.relationship_graph.number_of_edges())

            with resource_monitor("index.unified_db_write", logger):
                # Extract embedding functions from the vectorstore manager.
                # The embeddings model is always provided as platform config
                # (e.g. OpenAI text-embedding-ada-002 @ 1536 dims).
                _emb_obj = getattr(self.vectorstore_manager, 'embeddings', None)
                _embed_query_fn = None   # (str) -> List[float]
                _embed_batch_fn = None   # (List[str]) -> List[List[float]]
                if _emb_obj:
                    if hasattr(_emb_obj, 'embed_query'):
                        _embed_query_fn = _emb_obj.embed_query
                    if hasattr(_emb_obj, 'embed_documents'):
                        _embed_batch_fn = _emb_obj.embed_documents

                with UnifiedWikiDB(db_path) as udb:
                    # ── Phase 1c — Cross-language linking & API-surface
                    # extraction & test-link enrichment.
                    # Runs BEFORE ``from_networkx`` so the new edges and
                    # ``api_surface`` node attributes are persisted via
                    # the same bulk path. All three passes are
                    # flag-gated and side-effect-free w.r.t. the DB.
                    try:
                        from .feature_flags import get_feature_flags

                        _flags = get_feature_flags()
                        # A long Phase 1c run with no progress output looks
                        # identical to a hang (see the K8s "opened then
                        # nothing for hours" stall this phase was logged
                        # against) — log which sub-phases are enabled so
                        # the log line itself tells you what's running.
                        logger.info(
                            "Phase 1c: starting enrichment (api_surface=%s, "
                            "cross_language=%s, test_linker=%s, markdown=%s)",
                            _flags.api_surface_extraction,
                            _flags.cross_language_linking,
                            _flags.test_linker,
                            _flags.markdown_structure,
                        )
                        surfaces_by_node: dict = {}
                        if _flags.api_surface_extraction:
                            from .code_graph.api_surface_extractor import (
                                extract_api_surfaces_for_graph,
                            )

                            surfaces_by_node = extract_api_surfaces_for_graph(
                                self.relationship_graph,
                                repo_root=repo_path,
                            )
                            logger.info(
                                "Phase 1c: extracted API surfaces for %d nodes",
                                len(surfaces_by_node),
                            )

                        if surfaces_by_node and _flags.api_surface_extraction:
                            from .code_graph.api_surface_extractor import (
                                materialize_contract_nodes,
                            )

                            n_contracts = materialize_contract_nodes(
                                self.relationship_graph,
                                surfaces_by_node,
                            )
                            logger.info(
                                "Phase 1c: materialized %d contract nodes",
                                n_contracts,
                            )

                        if _flags.cross_language_linking:
                            from .code_graph.cross_language_linker import (
                                run_cross_language_linker,
                            )

                            cl_edges = run_cross_language_linker(
                                self.relationship_graph,
                                cross_language_relationships=(
                                    self._parser_cross_language_relationships or None
                                ),
                                surfaces_by_node=surfaces_by_node or None,
                                flags=_flags,
                            )
                            for src, tgt, attrs in cl_edges:
                                if not (
                                    self.relationship_graph.has_node(src)
                                    and self.relationship_graph.has_node(tgt)
                                ):
                                    continue
                                self.relationship_graph.add_edge(src, tgt, **attrs)
                            logger.info(
                                "Phase 1c: cross-language linker added %d edges "
                                "(parser L0 inputs: %d)",
                                len(cl_edges),
                                len(self._parser_cross_language_relationships),
                            )

                        if _flags.test_linker:
                            from .code_graph.test_linker import run_test_linker

                            tl_edges = run_test_linker(
                                self.relationship_graph, flags=_flags,
                            )
                            for src, tgt, attrs in tl_edges:
                                if not (
                                    self.relationship_graph.has_node(src)
                                    and self.relationship_graph.has_node(tgt)
                                ):
                                    continue
                                self.relationship_graph.add_edge(src, tgt, **attrs)
                            logger.info(
                                "Phase 1c: test linker added %d edges",
                                len(tl_edges),
                            )

                        if _flags.markdown_structure:
                            from .markdown_structure import (
                                wire_markdown_structure,
                            )

                            md_stats = wire_markdown_structure(
                                self.relationship_graph, flags=_flags,
                            )
                            logger.info(
                                "Phase 1c: markdown structure added %d contains "
                                "+ %d references edges (%d documents synthesized)",
                                md_stats["contains_edges"],
                                md_stats["references_edges"],
                                md_stats["documents_synthesized"],
                            )
                    except Exception as exc:
                        logger.warning("Phase 1c enrichment failed (non-fatal): %s", exc)

                    udb.from_networkx(self.relationship_graph)

                    kv_files = getattr(self, "_kv_catalog_files", None)
                    if kv_files:
                        try:
                            from .kv_catalog import upsert_kv_catalog
                            kv_count = upsert_kv_catalog(udb.conn, kv_files)
                            if kv_count:
                                logger.info(
                                    "Unified DB: %d KV catalog entries indexed",
                                    kv_count,
                                )
                        except Exception as kv_exc:
                            logger.warning(
                                "Unified DB KV catalog write failed (non-fatal): %s",
                                kv_exc,
                            )

                    # Phase 1b — Populate vector embeddings (repo_vec table).
                    # This enables hybrid FTS5+Vec search and semantic edge
                    # injection in Phase 2.  Embedding dim = 1536 (platform
                    # default, see constants.DEFAULT_EMBEDDING_DIM).
                    if _embed_batch_fn:
                        try:
                            n_embedded = udb.populate_embeddings(
                                embedding_fn=_embed_batch_fn,
                                batch_size=int(os.getenv('WIKI_EMBED_BATCH_SIZE', '64')),
                            )
                            logger.info("Unified DB: %d node embeddings stored", n_embedded)
                        except Exception as exc:
                            raise_if_budget_exceeded(exc)
                            logger.warning("Embedding population failed (non-fatal): %s", exc)
                    else:
                        logger.info("No embeddings model available — repo_vec will be empty")

                    # Phase 2 — edge weighting, hub detection, orphan resolution
                    # Pass embed_query_fn so semantic edges are generated for
                    # orphan nodes (docs ↔ code, event handlers ↔ emitters).
                    phase2_stats = None
                    try:
                        phase2_stats = run_phase2(
                            db=udb,
                            G=self.relationship_graph,
                            embedding_fn=_embed_query_fn,
                        )
                        logger.info(
                            "Phase 2 complete: %d edges weighted, %d hubs, %d/%d orphans resolved, %d→%d components bridged",
                            phase2_stats["weighting"]["edges_weighted"],
                            phase2_stats["hubs"]["count"],
                            phase2_stats["orphan_resolution"]["orphans_resolved"],
                            phase2_stats["orphan_resolution"]["orphan_count"],
                            phase2_stats.get("component_bridging", {}).get("components_before", 0),
                            phase2_stats.get("component_bridging", {}).get("components_after", 0),
                        )
                    except Exception as exc:
                        raise_if_budget_exceeded(exc)
                        logger.warning("Phase 2 graph topology failed (non-fatal): %s", exc)

                    # Phase 3 — mathematical pre-clustering (Louvain)
                    try:
                        phase2_hubs = set()
                        if phase2_stats:
                            phase2_hubs = set(phase2_stats.get("hubs", {}).get("node_ids", []))
                        phase3_stats = run_phase3(
                            db=udb,
                            G=self.relationship_graph,
                            hubs=phase2_hubs,
                        )
                        logger.info(
                            "Phase 3 complete: %d sections, %d pages, %d hubs reintegrated",
                            phase3_stats["macro"]["cluster_count"],
                            phase3_stats["micro"]["total_pages"],
                            phase3_stats["hubs"]["total"],
                        )
                    except Exception as exc:
                        logger.warning("Phase 3 clustering failed (non-fatal): %s", exc)

                    # Store build metadata
                    udb.set_meta("repo_identifier", repo_identifier)
                    udb.set_meta("commit_hash", self._last_commit_hash)
                    udb.set_meta("repo_path", repo_path)
                    udb.set_meta("node_count", self.relationship_graph.number_of_nodes())
                    udb.set_meta("edge_count", self.relationship_graph.number_of_edges())
                    udb.set_meta("doc_count", self.get_document_count())

                    stats = udb.stats()
                    logger.info(
                        "Unified DB written: %d nodes, %d edges, %.1f MB — %s",
                        stats["node_count"], stats["edge_count"],
                        stats["db_size_mb"], db_path,
                    )
            return cache_key
        except Exception as exc:
            raise_if_budget_exceeded(exc)
            # Non-fatal — unified DB is a dual-write bonus, not a hard requirement
            logger.warning("Failed to write unified DB: %s", exc)
            return None


    def _set_document_splits(self, text_docs: List[Document], code_docs: List[Document]) -> None:
        """Store document counts and optionally drop lists to save RAM.
        
        By default, we only store counts (not full lists) to reduce memory usage.
        Set DEEPWIKI_KEEP_DOC_SPLITS=1 to preserve full document lists.
        """
        self._doc_type_counts = {
            'text': len(text_docs),
            'code': len(code_docs),
        }
        
        # Only keep full lists if explicitly requested (saves significant RAM)
        if os.getenv("DEEPWIKI_KEEP_DOC_SPLITS") == "1":
            self.text_documents = text_docs
            self.code_documents = code_docs
        else:
            self.text_documents = None
            self.code_documents = None

    def _get_text_count(self) -> int:
        if isinstance(self.text_documents, list):
            return len(self.text_documents)
        return self._doc_type_counts.get('text', 0)

    def _get_code_count(self) -> int:
        if isinstance(self.code_documents, list):
            return len(self.code_documents)
        return self._doc_type_counts.get('code', 0)

    def _iter_text_documents(self):
        if isinstance(self.text_documents, list):
            return iter(self.text_documents)
        return (doc for doc in self.all_documents if doc.metadata.get('chunk_type') == 'text')

    def _iter_code_documents(self):
        if isinstance(self.code_documents, list):
            return iter(self.code_documents)
        return (
            doc for doc in self.all_documents
            if doc.metadata.get('chunk_type') in ['symbol', 'code']
        )
    
    def _generate_index_stats(self, repo_identifier: str, from_cache: bool = False) -> Dict[str, Any]:
        """Generate comprehensive indexing statistics"""
        # Document analysis
        file_types = {}
        languages = set()
        symbols_by_type = {}
        files_with_symbols = set()
        summary = self._doc_summary
        if summary is not None:
            file_types = summary['file_types']
            languages = summary['languages']
            symbols_by_type = summary['symbols_by_type']
            files_with_symbols = summary['files_with_symbols']

        for doc in (self.all_documents if summary is None else ()):
            # File type analysis
            if 'file_extension' in doc.metadata:
                ext = doc.metadata['file_extension']
                file_types[ext] = file_types.get(ext, 0) + 1
            
            # Language analysis
            if doc.metadata.get('language'):
                languages.add(doc.metadata['language'])
            
            # Symbol analysis
            if doc.metadata.get('symbol_type'):
                symbol_type = doc.metadata['symbol_type']
                symbols_by_type[symbol_type] = symbols_by_type.get(symbol_type, 0) + 1
                files_with_symbols.add(doc.metadata.get('file_path', ''))
        
        # Graph analysis
        graph_analysis = {}
        if self.relationship_graph:
            graph_analysis = self.graph_manager.analyze_graph(self.relationship_graph)
        
        stats = {
            'repository_identifier': repo_identifier,
            'loaded_from_cache': from_cache,
            'documents': {
                'total': self.get_document_count(),
                'text_documents': self._get_text_count(),
                'code_documents': self._get_code_count(),
                'file_types': file_types
            },
            'code_analysis': {
                'languages': list(languages),
                'symbols_by_type': symbols_by_type,
                'files_with_symbols': len(files_with_symbols),
                'total_symbols': sum(symbols_by_type.values())
            },
            'relationship_graph': {
                'nodes': self.relationship_graph.number_of_nodes() if self.relationship_graph else 0,
                'edges': self.relationship_graph.number_of_edges() if self.relationship_graph else 0,
                **graph_analysis
            },
            'vector_store': {
                'has_vectorstore': self.vectorstore is not None,
                'embedding_dimensions': getattr(self.vectorstore, 'embedding_dimension', None) if self.vectorstore else None
            },
            'repository_info': self.current_repo_info or {},
            'filter_stats': self.filter_manager.get_filter_summary()
        }
        # Persist convenience values
        if self._last_commit_hash:
            stats['repository_info']['commit_hash'] = self._last_commit_hash
        
        return stats
    
    def _generate_empty_stats(self, repo_identifier: str) -> Dict[str, Any]:
        """Generate stats for empty repository"""
        return {
            'repository_identifier': repo_identifier,
            'loaded_from_cache': False,
            'documents': {
                'total': 0,
                'text_documents': 0,
                'code_documents': 0,
                'file_types': {}
            },
            'code_analysis': {
                'languages': [],
                'symbols_by_type': {},
                'files_with_symbols': 0,
                'total_symbols': 0
            },
            'relationship_graph': {
                'nodes': 0,
                'edges': 0
            },
            'vector_store': {
                'has_vectorstore': False,
                'embedding_dimensions': None
            },
            'repository_info': self.current_repo_info or {},
            'filter_stats': self.filter_manager.get_filter_summary()
        }
    
    def export_index_summary(self) -> Dict[str, Any]:
        """Export comprehensive index summary"""
        if not self.get_document_count():
            return {"error": "No documents indexed"}
        
        # Document summary
        doc_summary = {
            'total_documents': self.get_document_count(),
            'text_documents': self._get_text_count(),
            'code_documents': self._get_code_count()
        }
        
        # File summary
        if self._doc_summary is not None:
            files = self._doc_summary['files']
        else:
            files = set(doc.metadata.get('file_path') for doc in self.all_documents if doc.metadata.get('file_path'))
        file_summary = {
            'total_files': len(files),
            'files': list(files)
        }
        
        # Language summary
        if self._doc_summary is not None:
            languages = self._doc_summary['code_languages']
        else:
            languages = set()
            for doc in self._iter_code_documents():
                if doc.metadata.get('language'):
                    languages.add(doc.metadata['language'])
        
        # Graph summary
        graph_summary = {}
        if self.relationship_graph:
            graph_summary = {
                'nodes': self.relationship_graph.number_of_nodes(),
                'edges': self.relationship_graph.number_of_edges(),
                'node_types': list(set(data.get('type', 'unknown') 
                                     for _, data in self.relationship_graph.nodes(data=True))),
                'edge_types': list(set(data.get('type', 'unknown') 
                                     for _, _, data in self.relationship_graph.edges(data=True)))
            }
        
        return {
            'documents': doc_summary,
            'files': file_summary,
            'languages': list(languages),
            'relationship_graph': graph_summary,
            'has_vectorstore': self.vectorstore is not None,
            'repository_info': self.current_repo_info
        }
    
    def clear_cache(self):
        """Clear all caches"""
        self.vectorstore_manager.clear_cache()
        self.graph_manager.clear_cache()
        logger.info("Cleared all index caches")

    # --- Indexer Protocol Convenience Accessors ---
    def get_commit_hash(self) -> Optional[str]:
        """Return last indexed commit hash if available"""
        if self._last_commit_hash:
            return self._last_commit_hash
        if self.current_repo_info:
            return self.current_repo_info.get('commit_hash')
        return None

    def get_repo_root(self) -> Optional[str]:
        """Return local repository root path"""
        return self._repo_root or (self.current_repo_info or {}).get('local_path')
    
    def cleanup_repositories(self):
        """Clean up repository clones"""
        self.repo_manager.cleanup_all()
        logger.info("Cleaned up repository clones")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup"""
        if self.cleanup_repos_on_exit:
            self.cleanup_repositories()

    # ------------------------------------------------------------------
    # Protocol Interface Methods (parity with GitHubIndexer)
    # These provide a consistent duck-typed surface expected by
    # OptimizedWikiGenerationAgent and wrapper logic.
    # ------------------------------------------------------------------
    def get_all_documents(self) -> List[Document]:
        """Return all indexed documents (may be empty if not indexed yet)."""
        return self.all_documents

    def get_relationship_graph(self) -> Optional[nx.DiGraph]:
        """Return the relationship graph if available."""
        return self.relationship_graph

    def get_vectorstore(self):
        """Return underlying vectorstore instance (FAISS or similar)."""
        return self.vectorstore

    def search_documents(self, query: str, k: int = 20, include_scores: bool = False):
        """Search documents using similarity (delegates to VectorStoreManager)."""
        if not self.vectorstore:
            logger.warning("search_documents called before vectorstore is ready")
            return []
        if include_scores:
            return self.vectorstore_manager.search_with_score(query, k=k)
        return self.vectorstore_manager.search_combined(query, k=k)

    def search_by_type(self, query: str, doc_type: str = 'all', k: int = 20):
        """Search subset of documents by type (text, code, or all)."""
        if not self.vectorstore:
            return []
        if doc_type == 'text':
            return self.vectorstore_manager.search_text(query, k=k)
        if doc_type == 'code':
            return self.vectorstore_manager.search_code(query, k=k)
        return self.vectorstore_manager.search_combined(query, k=k)

    def find_related_symbols(self, symbol_name: str, hops: int = 2) -> List[str]:
        """Find symbols related to a given symbol via graph traversal (duck-typed)."""
        if not self.relationship_graph or not symbol_name:
            return []
        matching_nodes = []
        for node_id in self.relationship_graph.nodes():
            # Enhanced graph builder nodes often end with ::<symbol_name>
            if node_id.endswith(f"::{symbol_name}") or symbol_name in node_id:
                matching_nodes.append(node_id)
        neighbors = set()
        for node in matching_nodes:
            neighbors.update(self.graph_manager.get_node_neighbors(self.relationship_graph, node, hops=hops))
        return list(neighbors)

    def get_symbol_document(self, symbol_key: str) -> Optional[Document]:
        """Return document matching a symbol key. Accept flexible key patterns."""
        if not symbol_key:
            return None
        for doc in self._iter_code_documents():
            sym = doc.metadata.get('symbol_name') or doc.metadata.get('symbol')
            if not sym:
                continue
            file_path = doc.metadata.get('file_path') or doc.metadata.get('source')
            # Accept direct match or composed file_path::symbol_name
            if symbol_key == sym or symbol_key.endswith(f"::{sym}") or \
               (file_path and symbol_key in {f"{file_path}::{sym}", f"{sym}::{file_path}"}):
                return doc
        return None

    def get_file_documents(self, file_path: str) -> List[Document]:
        """Return all documents associated with a given file path."""
        if not file_path:
            return []
        return [doc for doc in self.all_documents if (doc.metadata.get('file_path') == file_path or doc.metadata.get('source') == file_path)]

    def get_documents_by_language(self, language: str) -> List[Document]:
        """Return code documents for a specific programming language."""
        if not language:
            return []
        return [doc for doc in self._iter_code_documents() if doc.metadata.get('language') == language]
