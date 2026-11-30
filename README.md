# interview-flashcard

Flashcards to help refresh interview knowledge. Questions live as markdown in this repo; the app is a
static site on GitHub Pages with spaced repetition and review history synced across devices through
a secret GitHub Gist.

## Quick start

```bash
npm install
npm run dev      # http://localhost:5173, reloads when content/ changes
npm test
npm run build    # type-check + build to dist/ (fails on invalid content)
```

## Writing cards

One file per domain under `content/cards/` (subfolders are fine). Each `##` heading starts a card:

```markdown
---
domain: System Design          # optional; defaults to the file path
tags: [system-design]          # optional; applied to every card in this file
---

## How does consistent hashing minimize key movement? {#consistent-hashing}
<!-- tags: distributed, google | difficulty: medium -->

Optional extra question details (code, diagrams…).

### Answer
The answer, in any markdown.
```

- `{#id}` is the card's stable identity — review history is keyed on it, so you can reword the
  question or move the card to another file freely. If you omit it, an id is derived from the
  question text; run **`npm run ids`** to write the missing ids into the files.
- The `<!-- … -->` line is optional. `difficulty` is `easy`, `medium` or `hard`.
- Text before the first `##` is ignored, so files can start with a title or notes.
- `## ` lines inside fenced code blocks are not treated as cards.

## Tags

Every tag must be defined in [`content/tags.yml`](content/tags.yml) — the build fails on unknown
tags:

```yaml
distributed:
  label: Distributed Systems
  category: topic        # groups tags in the filter UI (topic, company, priority, …)
  color: "#7c5cff"
  description: Tooltip text
  parent: system-design  # filtering by system-design also matches these cards
  weight: 1.5            # due cards with this tag are shown sooner
```

## Studying

Reveal the answer (Space), then grade yourself (keys 1–4). Scheduling is **SuperMemo SM-2**
([`src/lib/scheduler.ts`](src/lib/scheduler.ts)); each button records an SM-2 quality:

| Button | Quality | Effect |
| --- | --- | --- |
| Again | 1 | Forgotten: restart at 1 day, repeat in 10 min this session |
| Hard | 3 | Pass, ease −0.14, repeat in 10 min this session |
| Good | 4 | Pass, ease unchanged |
| Easy | 5 | Pass, ease +0.10 |

Successful reviews go 1 day → 6 days → previous interval × ease. Same-session repeats and early
reviews (*Practice anyway*) don't move the schedule, except that a failure still counts as forgetting.
Every parameter is in [`content/scheduler.yml`](content/scheduler.yml). Schedules are recomputed
from the full history, so a change there applies retroactively and identically on every device.

The picker shows due cards first (most overdue first), then new cards up to the daily limit. Cards
edited since your last review are flagged **updated**.

## Sync between phone and laptop

History is stored in the browser and, optionally, in a secret Gist:

1. Create a token at <https://github.com/settings/tokens/new?scopes=gist> with **only the `gist`
   scope** (it cannot access your repos).
2. Open **Settings** in the app on each device and paste the token. It's stored only in that
   browser.

The app finds or creates a secret gist named `interview-flashcard-history.json`, syncs on start,
when you return to the tab, and a few seconds after each review. History is an append-only log, so
merging two devices never conflicts. You can also export/import the history as JSON.

## Deploying

Pushing to `main` runs [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml): tests,
build (validating content), then deploy to Pages. One-time setup: **Settings → Pages → Build and
deployment → Source: GitHub Actions**.

## Layout

```
content/tags.yml              tag definitions
content/scheduler.yml         SM-2 parameters
content/cards/*.md            cards (many per file)
scripts/content.ts            markdown → cards parser + validation (build time)
scripts/vite-plugin-content.ts  exposes content as `virtual:content`
scripts/add-ids.ts            `npm run ids`
src/lib/scheduler.ts          SM-2 spaced repetition
src/lib/picker.ts             filters + next-card selection
src/lib/storage.ts            localStorage, log merge, history file format
src/lib/sync.ts, useSync.ts   Gist sync
src/components/               Flashcard, FilterBar, StatsView, SettingsView, TagChip
```
