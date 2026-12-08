/**
 * Full-text search over cards. Every query term must appear somewhere in the card
 * (question, answer, tags, domain or id); results are ranked by where the terms hit.
 */
import type { Card, Tag } from './types'

export interface SearchDoc {
  card: Card
  title: string
  question: string
  answer: string
  /** Domain, tag keys and labels, card id. */
  meta: string
  /** Normalized copies of the fields above, for matching. */
  norm: Record<Field, string>
}

type Field = 'title' | 'meta' | 'question' | 'answer'

export interface Segment {
  text: string
  hit: boolean
}

export interface SearchResult {
  card: Card
  score: number
  /** Short excerpt around the first hit in the question/answer (else the start of the answer). */
  snippet: Segment[]
}

const WEIGHTS: Record<Field, number> = { title: 10, meta: 6, question: 4, answer: 1 }
const FIELDS = Object.keys(WEIGHTS) as Field[]

/** Lowercase and strip accents. */
function fold(s: string): string {
  return s.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase()
}

/** Folded copy with the same length as the input, so match positions map back to the original. */
function foldSameLength(s: string): string {
  const f = fold(s)
  return f.length === s.length ? f : s.toLowerCase()
}

/** Lowercase, strip accents, collapse whitespace. */
export function normalize(s: string): string {
  return fold(s).replace(/\s+/g, ' ').trim()
}

export function queryTerms(query: string): string[] {
  return [...new Set(normalize(query).split(' ').map((t) => t.replace(/^#/, '')).filter(Boolean))]
}

/** Browser HTML → plain text, with math as TeX source. */
export function htmlToText(html: string): string {
  if (!html) return ''
  const doc = new DOMParser().parseFromString(html, 'text/html')
  // Replace each rendered formula with its TeX source (KaTeX keeps it in a MathML annotation).
  doc.querySelectorAll('.katex').forEach((el) => {
    el.replaceWith(` ${el.querySelector('annotation')?.textContent?.trim() ?? ''} `)
  })
  // Block elements would otherwise glue words together ("…loss</p><p>Adam" → "lossAdam").
  doc.querySelectorAll('p, li, pre, tr, h1, h2, h3, h4, h5, h6, br, td, th').forEach((el) => el.append(' '))
  return (doc.body.textContent ?? '').replace(/\s+/g, ' ').trim()
}

export function buildIndex(
  cards: Card[],
  tags: Record<string, Tag>,
  toText: (html: string) => string = htmlToText,
): SearchDoc[] {
  return cards.map((card) => {
    const doc = {
      title: toText(card.titleHtml),
      question: toText(card.questionHtml),
      answer: toText(card.answerHtml),
      meta: [card.domain, card.id, ...card.tags.flatMap((t) => [t, tags[t]?.label ?? ''])].join(' '),
    }
    const norm = Object.fromEntries(FIELDS.map((f) => [f, normalize(doc[f])])) as Record<Field, string>
    return { card, ...doc, norm }
  })
}

export function search(index: SearchDoc[], query: string, limit = 100): SearchResult[] {
  const terms = queryTerms(query)
  if (!terms.length) return []
  const results: SearchResult[] = []

  for (const doc of index) {
    const fields = doc.norm
    let score = 0
    let all = true
    for (const term of terms) {
      let best = 0
      for (const field of FIELDS) {
        const text = fields[field]
        const at = text.indexOf(term)
        if (at < 0) continue
        const wordStart = at === 0 || !/[a-z0-9]/.test(text[at - 1])
        best = Math.max(best, WEIGHTS[field] * (wordStart ? 1.5 : 1))
      }
      if (!best) {
        all = false
        break
      }
      score += best
    }
    if (!all) continue
    // Whole query as a phrase in the title ranks highest.
    if (terms.length > 1 && fields.title.includes(terms.join(' '))) score += 20

    // Excerpt from wherever the terms hit; if only the title/tags matched, preview the start of the answer.
    const source = terms.some((t) => fields.question.includes(t)) ? doc.question : doc.answer
    results.push({ card: doc.card, score, snippet: snippet(source, terms) })
  }

  return results
    .sort((a, b) => b.score - a.score || a.card.id.localeCompare(b.card.id))
    .slice(0, limit)
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Split text into highlighted / plain segments for every occurrence of any term (case- and accent-insensitive). */
export function highlight(text: string, terms: string[]): Segment[] {
  if (!terms.length || !text) return text ? [{ text, hit: false }] : []
  // Match on a folded copy but cut the original string, so highlights keep the original casing.
  const haystack = foldSameLength(text)
  const re = new RegExp(terms.map(escapeRegExp).sort((a, b) => b.length - a.length).join('|'), 'g')
  const out: Segment[] = []
  let last = 0
  for (const m of haystack.matchAll(re)) {
    const i = m.index!
    if (i > last) out.push({ text: text.slice(last, i), hit: false })
    out.push({ text: text.slice(i, i + m[0].length), hit: true })
    last = i + m[0].length
  }
  if (last < text.length) out.push({ text: text.slice(last), hit: false })
  return out
}

/** ~140-char excerpt centred on the first hit, with highlights. */
export function snippet(text: string, terms: string[], radius = 60): Segment[] {
  const lower = foldSameLength(text)
  const first = Math.min(...terms.map((t) => lower.indexOf(t)).filter((i) => i >= 0))
  const at = Number.isFinite(first) ? first : 0
  let start = Math.max(0, at - radius)
  let end = Math.min(text.length, at + radius * 1.4)
  // Don't cut words in half.
  if (start > 0) start = text.indexOf(' ', start) + 1 || start
  if (end < text.length) end = text.lastIndexOf(' ', end) > at ? text.lastIndexOf(' ', end) : end
  const excerpt = (start > 0 ? '…' : '') + text.slice(start, end).trim() + (end < text.length ? '…' : '')
  return highlight(excerpt, terms)
}
