/**
 * Utilities for classifying and resolving markdown links rendered inside DeepWiki pages.
 *
 * Wiki artifacts follow either:
 *   - Folder structure (v2): {wiki_id}/wiki_pages/{section}/{page}.md or {wiki_id}/wiki_pages/README.md
 *   - Legacy flat structure: {section}_{page}_{YYYYMMDD}_{HHMMSS}.md or {page}_{YYYYMMDD}_{HHMMSS}.md
 */

function safeDecodeURIComponent(value) {
  if (typeof value !== 'string' || !value.includes('%')) {
    return value;
  }
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

/**
 * Normalize heading text into the DOM id format used by WikiPage headings and the right-hand TOC.
 */
export function normalizeHeadingId(text) {
  return String(text ?? '')
    .trim()
    .toLowerCase()
    .replace(/[^\w\s-]/g, '')
    .replace(/\s+/g, '-');
}

/**
 * Classify a markdown href into: noop | blocked | external | anchor | wiki.
 */
export function classifyWikiHref(rawHref) {
  if (typeof rawHref !== 'string') {
    return { kind: 'noop' };
  }
  const href = rawHref.trim();
  if (!href) {
    return { kind: 'noop' };
  }

  if (href.startsWith('//')) {
    return { kind: 'external', href, openInNewTab: true };
  }

  const schemeMatch = href.match(/^([a-zA-Z][a-zA-Z0-9+.-]*):/);
  if (schemeMatch) {
    const scheme = schemeMatch[1].toLowerCase();
    if (scheme === 'http' || scheme === 'https') {
      return { kind: 'external', href, openInNewTab: true };
    }
    if (scheme === 'mailto') {
      return { kind: 'external', href, openInNewTab: false };
    }
    return { kind: 'blocked', href };
  }

  if (href.startsWith('#')) {
    return {
      kind: 'anchor',
      hash: safeDecodeURIComponent(href.slice(1)),
    };
  }

  const hashIdx = href.indexOf('#');
  const beforeHash = hashIdx >= 0 ? href.slice(0, hashIdx) : href;
  const rawHash = hashIdx >= 0 ? href.slice(hashIdx + 1) : '';
  const queryIdx = beforeHash.indexOf('?');
  const rawPath = (queryIdx >= 0 ? beforeHash.slice(0, queryIdx) : beforeHash).trim();

  if (!rawPath) {
    return {
      kind: 'anchor',
      hash: safeDecodeURIComponent(rawHash),
    };
  }

  return {
    kind: 'wiki',
    rawPath,
    hash: safeDecodeURIComponent(rawHash),
  };
}

/**
 * Normalize a relative or root-relative target path against baseDir.
 */
export function resolveRelativePosixPath(baseDir, rawTarget) {
  if (typeof rawTarget !== 'string') return '';
  let target = rawTarget.replace(/\\/g, '/').trim();
  if (!target) return '';

  const isRootRelative = target.startsWith('/');
  if (isRootRelative) {
    target = target.replace(/^\/+/, '');
  }
  if (target.startsWith('wiki_pages/')) {
    target = target.slice('wiki_pages/'.length);
  }

  const seed = isRootRelative || !baseDir
    ? []
    : baseDir.replace(/\\/g, '/').split('/').filter(Boolean);

  const stack = [...seed];
  for (const rawSeg of target.split('/')) {
    const seg = safeDecodeURIComponent(rawSeg).trim();
    if (!seg || seg === '.') {
      continue;
    }
    if (seg === '..') {
      if (stack.length > 0) {
        stack.pop();
      }
      continue;
    }
    stack.push(seg);
  }

  return stack.join('/');
}

/**
 * Derive the path of a wiki page relative to wiki_pages/ (e.g., "README.md" or "section/page.md").
 */
export function getPageRelativePath(page, sectionId = null) {
  if (!page) return '';

  if (typeof page.filename === 'string' && page.filename.trim()) {
    const normalized = page.filename.replace(/\\/g, '/').trim().replace(/^\/+/, '');
    const marker = '/wiki_pages/';
    const markerIdx = normalized.indexOf(marker);
    if (markerIdx >= 0) {
      return normalized.slice(markerIdx + marker.length).replace(/^\/+/, '');
    }
    if (normalized.startsWith('wiki_pages/')) {
      return normalized.slice('wiki_pages/'.length).replace(/^\/+/, '');
    }
    if (sectionId && page.id) {
      return `${sectionId}/${page.id}.md`;
    }
    if (page.isStandalone && page.id) {
      return `${page.id}.md`;
    }
    return normalized;
  }

  if (page.id) {
    return sectionId ? `${sectionId}/${page.id}.md` : `${page.id}.md`;
  }
  return '';
}

function addLookupEntry(byPath, byFilename, byLeaf, entry) {
  const { relPath, filename, page } = entry;
  if (relPath) {
    const lowerRel = relPath.toLowerCase();
    if (!byPath.has(lowerRel)) byPath.set(lowerRel, entry);

    const noExt = lowerRel.replace(/\.md$/i, '');
    if (!byPath.has(noExt)) byPath.set(noExt, entry);

    // Support flat artifacts without timestamp suffix
    const legacyStem = relPath.replace(/_\d{8}_\d{6}\.md$/i, '.md').toLowerCase();
    if (legacyStem !== lowerRel && !byPath.has(legacyStem)) {
      byPath.set(legacyStem, entry);
      const legacyNoExt = legacyStem.replace(/\.md$/i, '');
      if (!byPath.has(legacyNoExt)) byPath.set(legacyNoExt, entry);
    }

    const leaf = noExt.split('/').pop();
    if (leaf) {
      if (!byLeaf.has(leaf)) byLeaf.set(leaf, []);
      byLeaf.get(leaf).push(entry);
    }
  }

  if (typeof filename === 'string' && filename.trim()) {
    const lowerFile = filename.replace(/\\/g, '/').trim().replace(/^\/+/, '').toLowerCase();
    if (!byFilename.has(lowerFile)) byFilename.set(lowerFile, entry);
  }

  if (page?.id && !relPath) {
    const leaf = String(page.id).toLowerCase();
    if (!byLeaf.has(leaf)) byLeaf.set(leaf, []);
    byLeaf.get(leaf).push(entry);
  }
}

/**
 * Build lookup indices over all pages in the currently loaded wiki version.
 */
export function buildWikiPageIndex({ wikiStructure, artifactsList } = {}) {
  const entries = [];
  const byPath = new Map();
  const byFilename = new Map();
  const byLeaf = new Map();

  const sections = wikiStructure?.sections;
  if (Array.isArray(sections) && sections.length > 0) {
    for (const section of sections) {
      if (!section) continue;
      if (section.isStandalone) {
        const entry = {
          page: section,
          sectionId: null,
          relPath: getPageRelativePath(section, null),
          filename: section.filename || '',
        };
        entries.push(entry);
        addLookupEntry(byPath, byFilename, byLeaf, entry);
      } else if (Array.isArray(section.subsections)) {
        for (const sub of section.subsections) {
          if (!sub) continue;
          const entry = {
            page: sub,
            sectionId: section.id || null,
            relPath: getPageRelativePath(sub, section.id || null),
            filename: sub.filename || '',
          };
          entries.push(entry);
          addLookupEntry(byPath, byFilename, byLeaf, entry);
        }
      }
    }
  } else if (Array.isArray(artifactsList) && artifactsList.length > 0) {
    for (const item of artifactsList) {
      if (!item) continue;
      const entry = {
        page: item,
        sectionId: null,
        relPath: getPageRelativePath(item, null),
        filename: item.filename || '',
      };
      entries.push(entry);
      addLookupEntry(byPath, byFilename, byLeaf, entry);
    }
  }

  return { entries, byPath, byFilename, byLeaf };
}

function findEntryByPath(byPath, candidatePath) {
  if (!candidatePath) return null;
  const lower = candidatePath.toLowerCase();
  return byPath.get(lower) || byPath.get(lower.replace(/\.md$/i, '')) || null;
}

/**
 * Resolve an internal markdown link href against the currently loaded wiki pages.
 *
 * Returns `{ page, sectionId, relPath, hash }` or `null` if no page matches.
 */
export function resolveWikiPageLink(href, { wikiStructure, artifactsList, currentPage } = {}) {
  const classified = classifyWikiHref(href);
  if (classified.kind !== 'wiki') {
    return null;
  }

  const { entries, byPath, byFilename, byLeaf } = buildWikiPageIndex({
    wikiStructure,
    artifactsList,
  });
  if (entries.length === 0) {
    return null;
  }

  // Locate current page's relative directory so relative links ("./sibling.md", "../README.md") work
  let currentRelPath = '';
  if (currentPage) {
    const currentFilename = typeof currentPage.filename === 'string'
      ? currentPage.filename.replace(/\\/g, '/').trim().replace(/^\/+/, '').toLowerCase()
      : '';
    const matchedCurrent = (currentFilename && byFilename.get(currentFilename))
      || entries.find(e => currentPage.id && e.page?.id === currentPage.id);
    currentRelPath = matchedCurrent ? matchedCurrent.relPath : getPageRelativePath(currentPage, null);
  }
  const slashIdx = currentRelPath.lastIndexOf('/');
  const currentDir = slashIdx >= 0 ? currentRelPath.slice(0, slashIdx) : '';

  const resolvedRelPath = resolveRelativePosixPath(currentDir, classified.rawPath);
  const rootRelPath = resolveRelativePosixPath('', classified.rawPath);
  if (!resolvedRelPath && !rootRelPath) {
    return null;
  }

  // 1. Exact path relative to current page's directory
  let match = findEntryByPath(byPath, resolvedRelPath);

  // 2. Path relative to wiki_pages/ root (handles links written without leading "../")
  if (!match && rootRelPath && rootRelPath !== resolvedRelPath) {
    match = findEntryByPath(byPath, rootRelPath);
  }

  // 3. Exact full artifact filename match
  if (!match) {
    const normalizedRaw = safeDecodeURIComponent(classified.rawPath)
      .replace(/\\/g, '/')
      .trim()
      .replace(/^\/+/, '')
      .toLowerCase();
    match = byFilename.get(normalizedRaw) || null;
  }

  // 4. Unambiguous leaf-slug match (only when unique across the entire wiki version)
  if (!match) {
    const leaf = (resolvedRelPath || rootRelPath)
      .toLowerCase()
      .replace(/\.md$/i, '')
      .split('/')
      .pop();
    const candidates = leaf ? byLeaf.get(leaf) : null;
    if (candidates && candidates.length === 1) {
      match = candidates[0];
    }
  }

  if (!match) {
    return null;
  }

  return {
    page: match.page,
    sectionId: match.sectionId,
    relPath: match.relPath,
    hash: classified.hash || '',
  };
}
