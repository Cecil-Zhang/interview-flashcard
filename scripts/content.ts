/**
 * Content pipeline: content/tags.yml + content/cards/**\/*.md  ->  { cards, tags }
 *
 * Card file format (many cards per file):
 *
 *   ---
 *   domain: System Design        # optional, defaults to the file path
 *   tags: [system-design]        # optional, applied to every card in the file
 *   ---
 *
 *   ## Question text {#stable-id}
 *   <!-- tags: distributed, google | difficulty: medium -->
 *
 *   Optional extra question details.
 *
 *   ### Answer
 *   Answer markdown...
 *
 * Used by the Vite plugin (build/dev) and by scripts/add-ids.ts.
 */
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'
import { fileURLToPath } from 'node:url'
import matter from 'gray-matter'
import yaml from 'js-yaml'
import MarkdownIt from 'markdown-it'
import hljs from 'highlight.js'
import katexModule from '@vscode/markdown-it-katex'
import type { Card, Content, Difficulty, SchedulerConfig, Tag } from '../src/lib/types.ts'
import { DEFAULT_SCHEDULER } from '../src/lib/scheduler.ts'

export const CONTENT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../content')
export const CARDS_DIR = path.join(CONTENT_DIR, 'cards')
export const TAGS_FILE = path.join(CONTENT_DIR, 'tags.yml')
export const SCHEDULER_FILE = path.join(CONTENT_DIR, 'scheduler.yml')

const HEADING_RE = /^##\s+(.+?)(?:\s+\{#([A-Za-z0-9_-]+)\})?\s*$/
const ANSWER_RE = /^###\s+Answer\s*$/i
const META_RE = /^<!--\s*(.*?)\s*-->$/
const FENCE_RE = /^\s*(```|~~~)/
const DIFFICULTIES: Difficulty[] = ['easy', 'medium', 'hard']

const md: MarkdownIt = new MarkdownIt({
  html: true,
  linkify: true,
  highlight(code, lang) {
    const language = lang && hljs.getLanguage(lang) ? lang : undefined
    const html = language
      ? hljs.highlight(code, { language, ignoreIllegals: true }).value
      : md.utils.escapeHtml(code)
    return `<pre class="hljs"><code>${html}</code></pre>`
  },
})
// LaTeX: $inline$, $$display$$ and ```math fences, rendered to HTML at build time.
// The package is CommonJS with `exports.default`; unwrap it under Node ESM.
const katex = ((katexModule as unknown as { default?: typeof katexModule }).default ?? katexModule) as typeof katexModule
md.use(katex, { enableFencedBlocks: true, throwOnError: true })
// The plugin logs bad LaTeX and renders an error span instead of throwing; surface it as a build error.
const KATEX_ERROR_RE = /class="katex-block katex-error"[^>]*>([^<]*)|class="katex-error"[^>]*>([^<]*)/

function renderChecked(html: string, where: string): string {
  const m = html.match(KATEX_ERROR_RE)
  if (m) throw new ContentError(`${where}: invalid LaTeX — ${decodeEntities(m[1] ?? m[2])}`)
  return html
}

function decodeEntities(s: string): string {
  return s.replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')
}

export class ContentError extends Error {}

// ---------- Raw parsing (no tag validation, no HTML) ----------

export interface RawCard {
  title: string
  /** Explicit id from {#id}, if present. */
  explicitId?: string
  /** 0-based line index of the heading in the file (including frontmatter). */
  line: number
  question: string
  answer: string
  meta: Record<string, string>
}

export interface RawFile {
  file: string
  domain: string
  defaultTags: string[]
  cards: RawCard[]
}

/** Split a markdown file into cards. `file` is only used for messages and domain defaults. */
export function parseCardFile(source: string, file: string): RawFile {
  const parsed = matter(source)
  const fm = parsed.data as { domain?: string; tags?: string[] | string }
  // Line offset of the body inside the original file, so line numbers point at the real file.
  const bodyOffset = source.split('\n').length - parsed.content.split('\n').length

  const lines = parsed.content.split('\n')
  const cards: RawCard[] = []
  let current: (RawCard & { body: string[] }) | null = null
  let inFence = false

  const flush = () => {
    if (!current) return
    const body = current.body
    // Optional meta comment: first non-blank line of the card body.
    const firstIdx = body.findIndex((l) => l.trim() !== '')
    if (firstIdx >= 0) {
      const m = body[firstIdx].trim().match(META_RE)
      if (m && /^\s*\w+\s*:/.test(m[1])) {
        current.meta = parseMeta(m[1])
        body.splice(firstIdx, 1)
      }
    }
    const ansIdx = findOutsideFence(body, (l) => ANSWER_RE.test(l))
    if (ansIdx < 0) {
      throw new ContentError(
        `${file}:${current.line + 1}: card "${current.title}" is missing a "### Answer" section`,
      )
    }
    current.question = body.slice(0, ansIdx).join('\n').trim()
    current.answer = body.slice(ansIdx + 1).join('\n').trim()
    const { body: _unused, ...card } = current
    cards.push(card)
    current = null
  }

  lines.forEach((line, i) => {
    if (FENCE_RE.test(line)) inFence = !inFence
    const h = !inFence && line.match(HEADING_RE)
    if (h) {
      flush()
      current = {
        title: h[1].trim(),
        explicitId: h[2],
        line: i + bodyOffset,
        question: '',
        answer: '',
        meta: {},
        body: [],
      }
    } else if (current) {
      current.body.push(line)
    }
    // Text before the first "##" (e.g. a "# Title" or intro notes) is ignored.
  })
  flush()

  return {
    file,
    domain: fm.domain?.trim() || defaultDomain(file),
    defaultTags: toList(fm.tags),
    cards,
  }
}

function findOutsideFence(lines: string[], pred: (l: string) => boolean): number {
  let inFence = false
  for (let i = 0; i < lines.length; i++) {
    if (FENCE_RE.test(lines[i])) inFence = !inFence
    else if (!inFence && pred(lines[i])) return i
  }
  return -1
}

/** "tags: a, b | difficulty: medium" -> { tags: "a, b", difficulty: "medium" } */
function parseMeta(s: string): Record<string, string> {
  const out: Record<string, string> = {}
  for (const part of s.split('|')) {
    const idx = part.indexOf(':')
    if (idx < 0) continue
    out[part.slice(0, idx).trim().toLowerCase()] = part.slice(idx + 1).trim()
  }
  return out
}

function toList(v: unknown): string[] {
  if (Array.isArray(v)) return v.map(String).map((s) => s.trim()).filter(Boolean)
  if (typeof v === 'string') return v.split(',').map((s) => s.trim()).filter(Boolean)
  return []
}

function defaultDomain(file: string): string {
  return file
    .replace(/\.md$/, '')
    .split('/')
    .map((seg) => seg.replace(/[-_]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()))
    .join(' / ')
}

// ---------- Ids ----------

export function slugify(text: string, max = 60): string {
  let s = text
    .toLowerCase()
    .replace(/`/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
  if (s.length > max) {
    s = s.slice(0, max)
    const cut = s.lastIndexOf('-')
    if (cut > max / 2) s = s.slice(0, cut)
  }
  return s || 'card'
}

/**
 * Assign ids to every card. Explicit ids are kept as-is; missing ones are derived from the
 * question text (deduplicated in file order). `npm run ids` writes these same derived ids
 * back into the files, so history recorded before the id was written is preserved.
 */
export function assignIds(files: RawFile[]): { ids: string[][]; generated: Array<{ file: string; card: RawCard; id: string }> } {
  const used = new Set<string>()
  for (const f of files) {
    for (const c of f.cards) {
      if (!c.explicitId) continue
      if (used.has(c.explicitId)) {
        throw new ContentError(`${f.file}:${c.line + 1}: duplicate card id "${c.explicitId}"`)
      }
      used.add(c.explicitId)
    }
  }
  const generated: Array<{ file: string; card: RawCard; id: string }> = []
  const ids = files.map((f) =>
    f.cards.map((c) => {
      if (c.explicitId) return c.explicitId
      const base = slugify(c.title)
      let id = base
      for (let n = 2; used.has(id); n++) id = `${base}-${n}`
      used.add(id)
      generated.push({ file: f.file, card: c, id })
      return id
    }),
  )
  return { ids, generated }
}

// ---------- Tags ----------

export function parseTags(source: string): Record<string, Tag> {
  const raw = (yaml.load(source) ?? {}) as Record<string, Partial<Tag> | null>
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new ContentError('tags.yml must be a mapping of tag key -> properties')
  }
  const tags: Record<string, Tag> = {}
  for (const [key, props] of Object.entries(raw)) {
    const p = props ?? {}
    tags[key] = {
      ...p,
      key,
      label: p.label ?? key,
      category: p.category ?? 'topic',
    } as Tag
    if (p.weight !== undefined && (typeof p.weight !== 'number' || p.weight <= 0)) {
      throw new ContentError(`tags.yml: tag "${key}" has invalid weight (must be a positive number)`)
    }
  }
  for (const t of Object.values(tags)) {
    if (t.parent && !tags[t.parent]) {
      throw new ContentError(`tags.yml: tag "${t.key}" has unknown parent "${t.parent}"`)
    }
  }
  // Detect parent cycles.
  for (const t of Object.values(tags)) {
    const seen = new Set<string>()
    for (let cur: Tag | undefined = t; cur; cur = cur.parent ? tags[cur.parent] : undefined) {
      if (seen.has(cur.key)) throw new ContentError(`tags.yml: parent cycle involving "${t.key}"`)
      seen.add(cur.key)
    }
  }
  return tags
}

// ---------- Scheduler config ----------

export function parseSchedulerConfig(source: string): SchedulerConfig {
  const raw = (yaml.load(source) ?? {}) as Partial<SchedulerConfig>
  if (typeof raw !== 'object' || Array.isArray(raw)) throw new ContentError('scheduler.yml must be a mapping')
  const d = DEFAULT_SCHEDULER
  const cfg: SchedulerConfig = {
    ...d,
    ...raw,
    quality: { ...d.quality, ...raw.quality },
    easeFormula: { ...d.easeFormula, ...raw.easeFormula },
  }
  const fail = (msg: string): never => {
    throw new ContentError(`scheduler.yml: ${msg}`)
  }
  const num = (v: unknown, name: string, min = -Infinity, max = Infinity) => {
    if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) {
      fail(`${name} must be a number${min > -Infinity ? ` between ${min} and ${max}` : ''}`)
    }
  }
  for (const [k, v] of Object.entries(cfg.quality)) num(v, `quality.${k}`, 0, 5)
  num(cfg.passQuality, 'passQuality', 0, 5)
  num(cfg.drillBelowQuality, 'drillBelowQuality', 0, 6)
  num(cfg.drillDelayMinutes, 'drillDelayMinutes', 0, 24 * 60)
  num(cfg.startEase, 'startEase', 1, 10)
  num(cfg.minEase, 'minEase', 1, 10)
  if (cfg.minEase > cfg.startEase) fail('minEase must not exceed startEase')
  if (!Array.isArray(cfg.firstIntervals) || cfg.firstIntervals.length !== 2) fail('firstIntervals must be [first, second]')
  cfg.firstIntervals.forEach((v, i) => num(v, `firstIntervals[${i}]`, 0, 3650))
  for (const k of ['a', 'b', 'c'] as const) num(cfg.easeFormula[k], `easeFormula.${k}`)
  if (typeof cfg.failChangesEase !== 'boolean') fail('failChangesEase must be true or false')
  const known = new Set(Object.keys(d))
  for (const k of Object.keys(raw)) if (!known.has(k)) fail(`unknown setting "${k}"`)
  return cfg
}

// ---------- Full build ----------

export function buildContentFromSources(
  tagsSource: string,
  files: Array<{ file: string; source: string }>,
  warn: (msg: string) => void = console.warn,
  schedulerSource = '',
): Content {
  const tags = parseTags(tagsSource)
  const scheduler = parseSchedulerConfig(schedulerSource)
  const rawFiles = files.map((f) => parseCardFile(f.source, f.file))
  const { ids, generated } = assignIds(rawFiles)

  for (const g of generated) {
    warn(`${g.file}:${g.card.line + 1}: card has no {#id}; using "${g.id}". Run \`npm run ids\` to pin it.`)
  }

  const cards: Card[] = []
  rawFiles.forEach((f, fi) => {
    f.cards.forEach((c, ci) => {
      const where = `${f.file}:${c.line + 1}`
      const cardTags = [...new Set([...f.defaultTags, ...toList(c.meta.tags)])]
      for (const t of cardTags) {
        if (!tags[t]) throw new ContentError(`${where}: unknown tag "${t}" (define it in content/tags.yml)`)
      }
      const difficulty = c.meta.difficulty?.toLowerCase() as Difficulty | undefined
      if (difficulty && !DIFFICULTIES.includes(difficulty)) {
        throw new ContentError(`${where}: difficulty must be one of ${DIFFICULTIES.join(', ')}`)
      }
      cards.push({
        id: ids[fi][ci],
        file: f.file,
        domain: f.domain,
        titleHtml: renderChecked(md.renderInline(c.title), where),
        questionHtml: c.question ? renderChecked(md.render(c.question), where) : '',
        answerHtml: renderChecked(md.render(c.answer), where),
        tags: cardTags,
        difficulty,
        hash: crypto.createHash('sha1').update(`${c.title}\n${c.question}\n${c.answer}`).digest('hex').slice(0, 8),
      })
    })
  })
  return { cards, tags, scheduler }
}

export function listCardFiles(dir = CARDS_DIR): string[] {
  if (!fs.existsSync(dir)) return []
  return (fs.readdirSync(dir, { recursive: true }) as string[])
    .filter((f) => f.endsWith('.md'))
    .map((f) => f.split(path.sep).join('/'))
    .sort()
}

export function loadContent(warn?: (msg: string) => void): Content {
  const readOpt = (f: string) => (fs.existsSync(f) ? fs.readFileSync(f, 'utf8') : '')
  const tagsSource = readOpt(TAGS_FILE)
  const files = listCardFiles().map((file) => ({
    file,
    source: fs.readFileSync(path.join(CARDS_DIR, file), 'utf8'),
  }))
  return buildContentFromSources(tagsSource, files, warn, readOpt(SCHEDULER_FILE))
}
