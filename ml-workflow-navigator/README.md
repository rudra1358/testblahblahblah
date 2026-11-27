# ML Workflow Navigator

An interactive, decision-driven playbook for real-world machine-learning projects — from the business problem to deployment, monitoring and the feedback loop.

Open it when you receive a new ML project. Start at **“New ML project received”**, answer the decision questions, and the flowchart leads you to the right technique. For every concept it explains **what** it is, **why** it exists, **how** it works, **when** to use or avoid it, the **maths**, a **realistic example**, **runnable Python**, and **what to do next**.

## Features

| Feature | Where |
|---|---|
| Interactive flowchart of 12 stages (621 nodes, 44 decision nodes with 172 branches) with zoom, pan, minimap, reset view, expand/collapse, highlight of the selected path | **Workflow** |
| Topic panel with a consistent 13-part structure, KaTeX formulas, highlighted & copyable code, related concepts, "used by" links and next steps | click any node |
| Search across every concept and 275 glossary terms (`Ctrl+K` or `/`) | top bar |
| Back / forward through visited topics (`Alt+←` / `Alt+→`), shareable URLs (`#/workflow/ridge-regression`) | panel toolbar |
| Algorithm library with filters (task, scaling need) | **Algorithm Library** |
| Side-by-side comparison of 2–4 algorithms | **Comparison** |
| Maths hub: each concept with its key formula and the algorithms that use it | **Mathematics** |
| “Build your ML project step by step”: questionnaire → conditional workflow that explains *why* each step applies | **Project Builder** |
| Sequential learning mode with “mark as understood” | **Learn** |
| Practical project checklist + progress tracking per stage | **Checklist** |
| Searchable glossary | **Glossary** |
| Beginner mode (essential topics, maths collapsed) / Advanced mode (all topics, maths, advanced notes) | top bar |
| Dark-first design with light mode; works on desktop, laptop and tablet | top bar |

Progress, theme, mode and checklist ticks are stored in your browser (`localStorage`); nothing is sent anywhere. No paid APIs or services are used.

## Run it locally

Requirements: **Node.js 18+** (tested with Node 22). Works on Windows (PowerShell), macOS and Linux.

```bash
cd ml-workflow-navigator
npm install
npm run dev          # open http://localhost:5173
```

Production build (static files in `dist/`, can be hosted on GitHub Pages / Netlify / any static host):

```bash
npm run build
npm run preview      # serves dist/ at http://localhost:4173
```

## Deploy to Cloudflare Pages (free)

The site is fully static (`dist/`), so it runs on Cloudflare Pages' free plan. `wrangler.toml` and `public/_headers` (caching + security headers) are already set up.

**Option A — from your laptop (simplest):**

```bash
cd ml-workflow-navigator
npx wrangler login        # opens the browser once to sign in to Cloudflare
npm run deploy            # builds and uploads; prints https://ml-workflow-navigator.pages.dev
```

**Option B — automatic on every push to `main` (GitHub Actions):**
`.github/workflows/deploy-cloudflare.yml` builds, validates and deploys. Add two repository secrets (GitHub → Settings → Secrets and variables → Actions):
`CLOUDFLARE_API_TOKEN` (Cloudflare dashboard → My Profile → API Tokens → Create token → permission *Account · Cloudflare Pages · Edit*) and `CLOUDFLARE_ACCOUNT_ID` (shown in the dashboard sidebar).

**Option C — Cloudflare dashboard:** Workers & Pages → Create → Pages → Connect to Git → pick the repo, root directory `ml-workflow-navigator`, build command `npm run build`, output directory `dist`.

## Project structure

```
ml-workflow-navigator/
├─ index.html
├─ src/
│  ├─ main.jsx                     # entry: providers + global CSS
│  ├─ App.jsx                      # layout + view switching (secondary views are lazy-loaded)
│  ├─ state/AppState.jsx           # selection, back/forward history, expanded nodes, mode, theme, progress
│  ├─ data/
│  │  ├─ flow/structure.js         # ★ THE FLOWCHART: stages, groups, decisions, branches, topics (no prose)
│  │  ├─ flow/graph.js             # flattens the tree → lookup tables (nodes, jumps, refs, order)
│  │  ├─ content/s<N>-*.js         # ★ THE EXPLANATIONS, one entry per node id, split per stage (lazy-loaded)
│  │  ├─ content/SCHEMA.md         # content contract (fields per node kind)
│  │  ├─ glossary.js
│  │  └─ checklist.js
│  ├─ lib/
│  │  ├─ layout.js                 # deterministic tree layout (no overlapping nodes)
│  │  ├─ contentLoader.js          # per-stage lazy loading + React hooks
│  │  ├─ search.js                 # client-side search
│  │  ├─ recommend.js              # Project Builder rule engine
│  │  └─ storage.js                # safe localStorage
│  ├─ components/                  # FlowView, FlowNode, BranchEdge, TopicPanel, SearchBox, CodeBlock, Tex, …
│  └─ views/                       # Library, Math, Builder, Compare, Learn, Checklist, Glossary
└─ scripts/
   ├─ validate-content.mjs         # schema, broken links, KaTeX, Python syntax (+ execution)
   ├─ coverage-report.mjs          # writes COVERAGE.md
   └─ list-partition.mjs / list-all-ids.mjs
```

### How data flows

1. `structure.js` defines the workflow as a tree. A decision is `D(id, question, [B(label, target, reason)])`; a branch target is either a child node (drawn under the decision) or a string id (a *jump* to another part of the workflow, drawn when the decision is selected).
2. `graph.js` flattens it into `GRAPH.nodes`, `GRAPH.jumps`, `GRAPH.refsTo` (shortcut nodes such as “Random Forest Regressor” point to the one canonical “Random Forest” topic, so content is never duplicated).
3. `layout.js` computes positions for the *visible* nodes (respecting expand/collapse and Beginner/Advanced mode). `FlowView.jsx` turns them into React Flow nodes and edges and applies highlight classes.
4. When a node is clicked, `AppState.select(id)` records history and opens `TopicPanel`, which calls `useTopic(id)`. That lazy-loads only that stage's content file.

## Adding content

1. Add the node in `src/data/flow/structure.js` (e.g. `A('my-algo', 'My Algorithm')` inside the right group, or a new branch `B(...)` on a decision).
2. Add its explanation to a `src/data/content/s<stage>-*.js` file following `src/data/content/SCHEMA.md`.
3. Check it:

```bash
npm run validate                 # schema, unknown ids, KaTeX formulas, Python syntax
PYTHON=path/to/python npm run validate -- --run-code   # also executes the Python examples (needs scikit-learn etc.)
npm run coverage                 # regenerate COVERAGE.md
npm run test:builder             # checks all 233,280 Project Builder answer combinations
```

## Notes on scope

The library covers the established, practically relevant classical ML ecosystem (preprocessing, ~95 algorithms, maths, evaluation, explainability, deployment, MLOps). It does not claim to contain every algorithm ever published. Deep learning is referenced where it is the right tool (images, audio, transformer text representations), but is not taught here.
