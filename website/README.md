# Trashpanda research website

Docusaurus renders the research record from [`../docs/`](../docs/). Edit the
research pages there rather than creating website copies. This directory owns
the site shell: homepage, navigation, sidebar, footer, local search and
documentation styling.

## Information architecture

- [`docusaurus.config.ts`](docusaurus.config.ts) defines the research-first site
  identity, primary navigation and local-search treatment.
- [`sidebars.ts`](sidebars.ts) lists Start here,
  architecture,
  [`research/roadmap.md`](../docs/research/roadmap.md), the
  milestones, limits and failures, experiment and journal indexes, open
  questions, related literature, independent verification, contribution help
  and publishing conventions.
- [`src/pages/index.tsx`](src/pages/index.tsx) is the research homepage. It
  leads with the performant modular-architecture question and treats
  bilingual reading as one test case.
- [`src/css/custom.css`](src/css/custom.css) styles the docs, search, sidebar,
  navbar and footer. [`src/pages/index.module.css`](src/pages/index.module.css)
  contains the homepage layout. Both themes, keyboard focus, reduced motion and
  narrow screens are supported.

Rocky’s visual assets live in
[`static/img/trashpanda/`](static/img/trashpanda/). Read its [`ART.md`](static/img/trashpanda/ART.md)
before changing or publishing artwork; provenance and pending release decisions are
recorded there.

## Local preview

From the repository root, use the Node version pinned in `website/.node-version`:

```sh
cd website
fnm install
fnm use
npm ci
npm start
```

Restart after configuration changes. For a production preview, stop the dev
server and run:

```sh
npm run typecheck
npm run build
npm run serve
```

The build checks links and anchors and generates the local search index. No
search account or Python environment is required. At `/trashpanda/`, check
search, navigation, keyboard focus, reduced motion, narrow screens and contrast
in both themes. Follow research links through to evidence and repository files.

## Publishing

Keep `PUBLISH_PAGES` disabled for previews. After release approval, select
**Settings → Pages → GitHub Actions**, set the repository Actions variable
`PUBLISH_PAGES` to `true`, then push to `main` or run **Website** manually on
`main`. The configured target is `https://ata-systems.github.io/trashpanda/`.

For another host, update `deployment` in `site.ts` (origin, base path with
leading and trailing slashes, and repository), rebuild and serve `build/` at
that path. Leave Pages publishing disabled on other hosts.
