# Trashpanda research website

Docusaurus renders [the research record](../docs/) directly. Edit Markdown there,
not a website copy. Keep relative `.md` links and GitHub-compatible Mermaid
fences. For links outside `docs/`, `repoLinks.ts` checks the local target and
links to the corresponding GitHub file or directory on `main`. Check that the
published revision will contain those targets before release.

## Navigation and design

- `docusaurus.config.ts` defines the site identity, navbar and footer. Research
  opens `docs/README.md`; the other navbar links lead to individual guides.
- List research pages explicitly by document ID in `sidebars.ts`. Only the
  implementation and technical roadmap directories generate sidebar entries.
  Keep existing technical URLs usable when changing navigation.
- `src/pages/` contains the illustrated homepage. `src/css/custom.css` sets
  typography and theme colors. Keep measurements and technical pages readable
  in both themes. The navbar and favicon use `static/img/trashpanda/logo.svg`.
  Record artwork provenance, permissions and required credits before release.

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
