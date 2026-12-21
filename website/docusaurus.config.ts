import type {Config} from '@docusaurus/types';
import type {Options, ThemeConfig} from '@docusaurus/preset-classic';
import {deployment} from './site';
import repoLinks from './repoLinks';

const {url, baseUrl, repository} = deployment;
const logo = 'img/trashpanda/logo.svg';

export default {
  title: 'Trashpanda',
  tagline: 'Research into modular cognition on desktop computers',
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
    ['@easyops-cn/docusaurus-search-local', {hashed: true, docsDir: '../docs', indexBlog: false}],
  ],
  themeConfig: {
    colorMode: {respectPrefersColorScheme: true},
    navbar: {
      title: 'Trashpanda',
      logo: {alt: '', src: logo},
      items: [
        {to: '/docs/research/understand', label: 'Understand', position: 'left'},
        {to: '/docs/', activeBaseRegex: '/docs/?$', label: 'Research', position: 'left'},
        {to: '/docs/research/experiments', label: 'Experiments', position: 'left'},
        {to: '/docs/research/publications', label: 'Publications', position: 'left'},
        {to: '/docs/research/journal', label: 'Journal', position: 'left'},
        {to: '/docs/research/contribute', label: 'Contribute', position: 'left'},
        {href: repository, label: 'GitHub', position: 'right'},
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {title: 'Trashpanda', items: [
          {label: 'Start here', to: '/docs/start-here'},
          {label: 'Research brief', to: '/docs/'},
          {label: 'Research roadmap', to: '/docs/research/roadmap'},
          {label: 'Project history', to: '/docs/research/history'},
        ]},
        {title: 'Check the evidence', items: [
          {label: 'Findings', to: '/docs/research/findings'},
          {label: 'Experiments', to: '/docs/research/experiments'},
          {label: 'Reproduction guide', to: '/docs/research/reproduce'},
          {label: 'Publications', to: '/docs/research/publications'},
        ]},
        {title: 'Technical reference', items: [
          {label: 'Architecture', to: '/docs/research/architecture'},
          {label: 'Getting started', to: '/docs/getting-started'},
          {label: 'Implementation roadmap', to: '/docs/roadmap/'},
          {label: 'Wiki', href: `${repository}/wiki`},
        ]},
        {title: 'Participate', items: [
          {label: 'Contribute', to: '/docs/research/contribute'},
          {label: 'Discussions', href: `${repository}/discussions`},
          {label: 'Contributor guide', href: `${repository}/blob/main/CONTRIBUTING.md`},
          {label: 'Code license', href: `${repository}/blob/main/LICENSE`},
        ]},
      ],
    },
  } satisfies ThemeConfig,
} satisfies Config;
