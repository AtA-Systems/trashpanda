import type {Config} from '@docusaurus/types';
import type {Options, ThemeConfig} from '@docusaurus/preset-classic';
import {deployment} from './site';
import repoLinks from './repoLinks';

const {url, baseUrl, repository} = deployment;
const logo = 'img/trashpanda/logo.svg';

export default {
  title: 'Trashpanda research',
  tagline: 'Testing performant modular architecture',
  favicon: logo,
  url, baseUrl,
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  markdown: {format: 'detect', mermaid: true, hooks: {onBrokenMarkdownLinks: 'throw'}},
  presets: [['classic', {
    blog: false,
    docs: {
      path: '../docs',
      sidebarPath: './sidebars.ts',
      editUrl: ({docPath}) => `${repository}/edit/main/docs/${docPath}`,
      beforeDefaultRemarkPlugins: [repoLinks],
    },
    theme: {customCss: './src/css/custom.css'},
  } satisfies Options]],
  themes: [
    '@docusaurus/theme-mermaid',
    ['@easyops-cn/docusaurus-search-local', {
      hashed: true,
      docsDir: '../docs',
      indexBlog: false,
      highlightSearchTermsOnTargetPage: true,
      explicitSearchResultPath: true,
      searchResultLimits: 8,
      searchResultContextMaxLength: 80,
      searchBarShortcutKeymap: 'mod+k',
      // Keep old implementation and setup guides out of local search.
      ignoreFiles: [
        /^docs$/,
        /^docs\/(?:bench|cognitive-core|comparisons|containers|experiments|getting-started(?:-cognition|-federation)?|implementation|models|small-gpu|testing|vision|workstation)(?:\/.*)?$/,
        /^docs\/roadmap(?:\/.*)?$/,
        /^docs\/research\/publications$/,
      ],
    }],
  ],
  themeConfig: {
    colorMode: {respectPrefersColorScheme: true},
    navbar: {
      title: 'Trashpanda',
      logo: {alt: 'Trashpanda', src: logo},
      items: [
        {to: '/docs/start-here', label: 'Start here', position: 'left'},
        {to: '/docs/research/architecture', label: 'Architecture', position: 'left'},
        {to: '/docs/research/roadmap', label: 'Roadmap', position: 'left'},
        {to: '/docs/research/experiments', label: 'Experiments', position: 'left'},
        {to: '/docs/research/reproduce', label: 'Verify', position: 'left'},
        {to: '/docs/research/contribute', label: 'Contribute', position: 'left'},
        {type: 'search', position: 'right'},
        {href: repository, label: 'Source', position: 'right'},
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {title: 'Research', items: [
          {label: 'Start here', to: '/docs/start-here'},
          {label: 'Architecture', to: '/docs/research/architecture'},
          {label: 'Roadmap', to: '/docs/research/roadmap'},
          {label: 'Related literature', to: '/docs/literature'},
          {label: 'Open questions', to: '/docs/research/record/Cognition-Questions'},
        ]},
        {title: 'Read the record', items: [
          {label: 'Limits & failures', to: '/docs/research/findings'},
          {label: 'Experiments', to: '/docs/research/experiments'},
          {label: 'Research journal', to: '/docs/research/journal'},
          {label: 'Verify independently', to: '/docs/research/reproduce'},
        ]},
        {title: 'Participate', items: [
          {label: 'Contribute', to: '/docs/research/contribute'},
          {label: 'Discussions', href: `${repository}/discussions`},
          {label: 'Publishing conventions', to: '/docs/research/publishing'},
          {label: 'Source repository', href: repository},
        ]},
      ],
      copyright: 'Trashpanda research',
    },
  } satisfies ThemeConfig,
} satisfies Config;
