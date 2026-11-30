/**
 * Chooses the next card:
 *   1. Due cards — most overdue (relative to their interval) first, boosted by tag weight.
 *   2. New cards — up to the daily new-card limit, in file order.
 *   3. Nothing left — null (the UI offers "practice anyway", which picks the weakest cards).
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

export function startOfDay(now: number): number {
  const d = new Date(now)
  d.setHours(0, 0, 0, 0)
  return d.getTime()
}

/** Number of distinct cards first seen today (counts against the daily new-card limit). */
export function newCardsToday(log: ReviewEntry[], now: number): number {
  const today = startOfDay(now)
  const firstSeen = new Map<string, number>()
  for (const e of log) firstSeen.set(e.c, Math.min(firstSeen.get(e.c) ?? Infinity, e.t))
  let n = 0
  for (const t of firstSeen.values()) if (t >= today) n++
  return n
}

export interface Queue {
  due: Card[]
  fresh: Card[]
}

export function buildQueue(
  cards: Card[],
  states: Map<string, CardState>,
  tags: Record<string, Tag>,
  log: ReviewEntry[],
  newPerDay: number,
  now: number,
): Queue {
  const due = cards
    .filter((c) => {
      const s = states.get(c.id)
      return s && s.due <= now
    })
    .map((c) => {
      const s = states.get(c.id)!
      const overdue = (now - s.due) / Math.max(s.interval * DAY, DAY)
      return { c, score: (1 + overdue) * tagWeight(c, tags) }
    })
    .sort((a, b) => b.score - a.score)
    .map((x) => x.c)

  const remainingNew = Math.max(0, newPerDay - newCardsToday(log, now))
  const fresh = cards.filter((c) => !states.has(c.id)).slice(0, remainingNew)
  return { due, fresh }
}

export function pickNext(queue: Queue, avoidId?: string): Card | null {
  const pool = queue.due.length ? queue.due : queue.fresh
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
