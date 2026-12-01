import assert from 'node:assert/strict';
import test from 'node:test';

import {
  classifyWikiHref,
  normalizeHeadingId,
  resolveWikiPageLink,
} from './wikiLinks.js';

const WIKI_ID = 'org--policycenter--main';

const SAMPLE_WIKI_STRUCTURE = {
  sections: [
    {
      id: 'README',
      title: 'Readme',
      filename: `${WIKI_ID}/wiki_pages/README.md`,
      isStandalone: true,
    },
    {
      id: 'policy-product-configuration',
      title: 'Policy Product Configuration',
      subsections: [
        {
          id: 'configure-insurance-products-and-product-offerings',
          title: 'Configure Insurance Products And Product Offerings',
          filename: `${WIKI_ID}/wiki_pages/policy-product-configuration/configure-insurance-products-and-product-offerings.md`,
        },
        {
          id: 'overview',
          title: 'Overview',
          filename: `${WIKI_ID}/wiki_pages/policy-product-configuration/overview.md`,
        },
      ],
    },
    {
      id: 'development-tools',
      title: 'Development Tools',
      subsections: [
        {
          id: 'cli-tooling',
          title: 'Cli Tooling',
          filename: `${WIKI_ID}/wiki_pages/development-tools/cli-tooling.md`,
        },
        {
          id: 'overview',
          title: 'Overview',
          filename: `${WIKI_ID}/wiki_pages/development-tools/overview.md`,
        },
      ],
    },
  ],
};

const README_PAGE = SAMPLE_WIKI_STRUCTURE.sections[0];
const OFFERINGS_PAGE = SAMPLE_WIKI_STRUCTURE.sections[1].subsections[0];
const CLI_PAGE = SAMPLE_WIKI_STRUCTURE.sections[2].subsections[0];

test('classifies external, anchor, blocked, and internal wiki hrefs accurately', () => {
  assert.deepEqual(classifyWikiHref('https://example.com/docs'), {
    kind: 'external',
    href: 'https://example.com/docs',
    openInNewTab: true,
  });
  assert.deepEqual(classifyWikiHref('http://localhost:8080'), {
    kind: 'external',
    href: 'http://localhost:8080',
    openInNewTab: true,
  });
  assert.deepEqual(classifyWikiHref('mailto:team@example.com'), {
    kind: 'external',
    href: 'mailto:team@example.com',
    openInNewTab: false,
  });
  assert.deepEqual(classifyWikiHref('//cdn.example.com/x'), {
    kind: 'external',
    href: '//cdn.example.com/x',
    openInNewTab: true,
  });
  assert.equal(classifyWikiHref('javascript:alert(1)').kind, 'blocked');
  assert.equal(classifyWikiHref('data:text/html,<script>').kind, 'blocked');
  assert.deepEqual(classifyWikiHref('#how-it-works'), {
    kind: 'anchor',
    hash: 'how-it-works',
  });
  assert.deepEqual(classifyWikiHref('section/page.md#details'), {
    kind: 'wiki',
    rawPath: 'section/page.md',
    hash: 'details',
  });
  assert.equal(classifyWikiHref('').kind, 'noop');
});

test('resolves README relative links into loaded wiki structure and section', () => {
  const result = resolveWikiPageLink(
    'policy-product-configuration/configure-insurance-products-and-product-offerings.md',
    {
      wikiStructure: SAMPLE_WIKI_STRUCTURE,
      currentPage: README_PAGE,
    },
  );

  assert.ok(result);
  assert.equal(result.sectionId, 'policy-product-configuration');
  assert.equal(result.page.filename, OFFERINGS_PAGE.filename);
  assert.equal(result.hash, '');
});

test('resolves relative sibling, parent, and root-relative links across sections', () => {
  const sibling = resolveWikiPageLink('./overview.md', {
    wikiStructure: SAMPLE_WIKI_STRUCTURE,
    currentPage: OFFERINGS_PAGE,
  });
  assert.equal(sibling?.sectionId, 'policy-product-configuration');
  assert.equal(
    sibling?.page.filename,
    `${WIKI_ID}/wiki_pages/policy-product-configuration/overview.md`,
  );

  const backToReadme = resolveWikiPageLink('../README.md', {
    wikiStructure: SAMPLE_WIKI_STRUCTURE,
    currentPage: CLI_PAGE,
  });
  assert.equal(backToReadme?.sectionId, null);
  assert.equal(backToReadme?.page.filename, README_PAGE.filename);

  const crossSectionParent = resolveWikiPageLink(
    '../development-tools/cli-tooling.md#flags',
    {
      wikiStructure: SAMPLE_WIKI_STRUCTURE,
      currentPage: OFFERINGS_PAGE,
    },
  );
  assert.equal(crossSectionParent?.sectionId, 'development-tools');
  assert.equal(crossSectionParent?.page.filename, CLI_PAGE.filename);
  assert.equal(crossSectionParent?.hash, 'flags');

  const rootStyleFromSubpage = resolveWikiPageLink('development-tools/cli-tooling.md', {
    wikiStructure: SAMPLE_WIKI_STRUCTURE,
    currentPage: OFFERINGS_PAGE,
  });
  assert.equal(rootStyleFromSubpage?.page.filename, CLI_PAGE.filename);
});

test('handles leading slash, wiki_pages prefix, URL encoding, backslashes, and missing .md', () => {
  for (const href of [
    './policy-product-configuration/configure-insurance-products-and-product-offerings.md',
    '/policy-product-configuration/configure-insurance-products-and-product-offerings.md',
    'wiki_pages/policy-product-configuration/configure-insurance-products-and-product-offerings.md',
    'policy-product-configuration\\configure-insurance-products-and-product-offerings.md',
    'policy-product-configuration/configure-insurance-products-and-product-offerings',
    'policy-product-configuration/configure%2Dinsurance%2Dproducts%2Dand%2Dproduct%2Dofferings.md',
  ]) {
    const res = resolveWikiPageLink(href, {
      wikiStructure: SAMPLE_WIKI_STRUCTURE,
      currentPage: README_PAGE,
    });
    assert.equal(res?.page.filename, OFFERINGS_PAGE.filename, `Failed for ${href}`);
  }
});

test('resolves legacy flat artifacts and flat artifactsList fallback', () => {
  const legacyStructure = {
    sections: [
      {
        id: 'section-a',
        title: 'Section A',
        subsections: [
          {
            id: 'intro_guide',
            title: 'Intro Guide',
            filename: 'section-a_intro_guide_20261126_113431.md',
          },
        ],
      },
    ],
  };

  const legacyMatch = resolveWikiPageLink('section-a/intro_guide.md', {
    wikiStructure: legacyStructure,
    currentPage: null,
  });
  assert.equal(legacyMatch?.sectionId, 'section-a');
  assert.equal(legacyMatch?.page.filename, 'section-a_intro_guide_20261126_113431.md');

  const flatList = [
    {
      id: 'README',
      title: 'Readme',
      filename: `${WIKI_ID}/wiki_pages/README.md`,
    },
    {
      id: 'architecture',
      title: 'Architecture',
      filename: 'architecture_20261126_113431.md',
    },
  ];
  const flatMatch = resolveWikiPageLink('architecture.md', {
    wikiStructure: null,
    artifactsList: flatList,
    currentPage: flatList[0],
  });
  assert.equal(flatMatch?.page.filename, 'architecture_20261126_113431.md');
});

test('uses unique leaf fallback safely and rejects ambiguous or missing links', () => {
  // Unique basename resolves when path omits section directory
  const uniqueLeaf = resolveWikiPageLink('cli-tooling.md', {
    wikiStructure: SAMPLE_WIKI_STRUCTURE,
    currentPage: README_PAGE,
  });
  assert.equal(uniqueLeaf?.page.filename, CLI_PAGE.filename);

  // Ambiguous basename ("overview.md" exists in two sections) from README must NOT guess
  const ambiguous = resolveWikiPageLink('overview.md', {
    wikiStructure: SAMPLE_WIKI_STRUCTURE,
    currentPage: README_PAGE,
  });
  assert.equal(ambiguous, null);

  // Non-wiki repo source file / missing page returns null instead of navigating to 404
  assert.equal(
    resolveWikiPageLink('src/config/product.xml', {
      wikiStructure: SAMPLE_WIKI_STRUCTURE,
      currentPage: README_PAGE,
    }),
    null,
  );
});

test('normalizes heading IDs consistently with heading and TOC rendering', () => {
  assert.equal(
    normalizeHeadingId('How the offering configuration is structured'),
    'how-the-offering-configuration-is-structured',
  );
  assert.equal(normalizeHeadingId('Policy & Product Configuration/'), 'policy-product-configuration');
});
