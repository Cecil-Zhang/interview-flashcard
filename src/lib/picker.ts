/**
 * Chooses the next card:
 *   1. Due cards — by default most overdue (relative to their interval) first, boosted by tag
 *      weight; with the 'oldest' due order, first come first served (earliest due date first).
 *   2. New cards — up to the daily new-card limit. Higher tag weight first, then shuffled
 *      across all files with a seed that changes daily (same order on every device that day).
 *   3. Nothing left — null (the UI offers "practice anyway", which picks the weakest cards).
 *
 * The study mode can restrict this to one pool: 'due' (reviews only) or 'new' (learn new
 * cards only — plus same-day repeats of cards first seen today, so "Again" still comes back).
 */
import type { Card, CardState, ReviewEntry, Tag } from './types'

const DAY = 24 * 60 * 60 * 1000

export interface Filters {
  domains: string[]
  tags: string[]
  difficulties: string[]
}

export const EMPTY_FILTERS: Filters = { domains: [], tags: [], difficulties: [] }

/** Map tag -> itself + all descendants, so filtering by a parent matches children too. */
export function tagDescendants(tags: Record<string, Tag>): Map<string, Set<string>> {
  const out = new Map<string, Set<string>>()
  for (const key of Object.keys(tags)) out.set(key, new Set([key]))
  for (const t of Object.values(tags)) {
    for (let p = t.parent; p; p = tags[p]?.parent) out.get(p)?.add(t.key)
  }
  return out
}

export function filterCards(cards: Card[], filters: Filters, tags: Record<string, Tag>): Card[] {
  const desc = tagDescendants(tags)
  const wanted = new Set(filters.tags.flatMap((t) => [...(desc.get(t) ?? [t])]))
  return cards.filter(
    (c) =>
      (!filters.domains.length || filters.domains.includes(c.domain)) &&
      (!filters.difficulties.length || (c.difficulty && filters.difficulties.includes(c.difficulty))) &&
      (!wanted.size || c.tags.some((t) => wanted.has(t))),
  )
}

function tagWeight(card: Card, tags: Record<string, Tag>): number {
  return Math.max(1, ...card.tags.map((t) => tags[t]?.weight ?? 1))
}

/** Deterministic 32-bit hash (FNV-1a + murmur3 finalizer for good mixing) used to shuffle with a seed. */
function hash(str: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  h ^= h >>> 16
  h = Math.imul(h, 0x85ebca6b)
  h ^= h >>> 13
  h = Math.imul(h, 0xc2b2ae35)
  h ^= h >>> 16
  return h >>> 0
}

/** Order new cards: higher tag weight first, then a shuffle seeded by the calendar day. */
export function orderNewCards(cards: Card[], tags: Record<string, Tag>, now: number): Card[] {
  const d = new Date(now)
  const seed = `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`
  return cards
    .map((c) => ({ c, w: tagWeight(c, tags), r: hash(`${seed}:${c.id}`) }))
    .sort((a, b) => b.w - a.w || a.r - b.r)
    .map((x) => x.c)
}

export function startOfDay(now: number): number {
  const d = new Date(now)
  d.setHours(0, 0, 0, 0)
  return d.getTime()
}

/** Ids of cards whose first-ever review was today (they count against the daily new-card limit). */
export function firstSeenToday(log: ReviewEntry[], now: number): Set<string> {
  const today = startOfDay(now)
  const firstSeen = new Map<string, number>()
  for (const e of log) firstSeen.set(e.c, Math.min(firstSeen.get(e.c) ?? Infinity, e.t))
  const out = new Set<string>()
  for (const [id, t] of firstSeen) if (t >= today) out.add(id)
  return out
}

/** Number of distinct cards first seen today (counts against the daily new-card limit). */
export function newCardsToday(log: ReviewEntry[], now: number): number {
  return firstSeenToday(log, now).size
}

export type StudyMode = 'mixed' | 'due' | 'new'
/** 'priority': most overdue relative to interval × tag weight. 'oldest': earliest due date first. */
export type DueOrder = 'priority' | 'oldest'

export interface Queue {
  due: Card[]
  fresh: Card[]
  /** Due cards first seen today: "Again"/"Hard" repeats while learning new cards. A subset of `due`. */
  learning: Card[]
}

export function buildQueue(
  cards: Card[],
  states: Map<string, CardState>,
  tags: Record<string, Tag>,
  log: ReviewEntry[],
  newPerDay: number,
  now: number,
  dueOrder: DueOrder = 'priority',
): Queue {
  const due = cards
    .filter((c) => {
      const s = states.get(c.id)
      return s && s.due <= now
    })
    .map((c) => {
      const s = states.get(c.id)!
      if (dueOrder === 'oldest') return { c, score: now - s.due }
      const overdue = (now - s.due) / Math.max(s.interval * DAY, DAY)
      return { c, score: (1 + overdue) * tagWeight(c, tags) }
    })
    .sort((a, b) => b.score - a.score)
    .map((x) => x.c)

  const seenToday = firstSeenToday(log, now)
  const learning = due.filter((c) => seenToday.has(c.id))
  const remainingNew = Math.max(0, newPerDay - seenToday.size)
  const fresh = orderNewCards(
    cards.filter((c) => !states.has(c.id)),
    tags,
    now,
  ).slice(0, remainingNew)
  return { due, fresh, learning }
}

export function pickNext(queue: Queue, avoidId?: string, mode: StudyMode = 'mixed'): Card | null {
  const pool =
    mode === 'due'
      ? queue.due
      : mode === 'new'
        ? queue.learning.length ? queue.learning : queue.fresh
        : queue.due.length ? queue.due : queue.fresh
  if (!pool.length) {
    return null
  }
  // Don't show the same card twice in a row if there's an alternative.
  return pool.find((c) => c.id !== avoidId) ?? pool[0]
}

/** Practice mode: weakest cards first (low ease, many lapses, recent "Again"), soonest due. */
export function pickPractice(cards: Card[], states: Map<string, CardState>, avoidId?: string): Card | null {
  const ranked = cards
    .map((c) => {
      const s = states.get(c.id)
      const weakness = s ? (3 - s.ease) + s.lapses * 0.5 + (s.lastGrade === 1 ? 1 : 0) : 0.5
      return { c, weakness, due: s?.due ?? 0 }
    })
    .sort((a, b) => b.weakness - a.weakness || a.due - b.due)
    .map((x) => x.c)
  return ranked.find((c) => c.id !== avoidId) ?? ranked[0] ?? null
}
