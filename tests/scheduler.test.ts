import { describe, expect, it } from 'vitest'
import { DEFAULT_SCHEDULER, computeStates, previewIntervals, review } from '../src/lib/scheduler'
import { buildQueue, filterCards, newCardsToday } from '../src/lib/picker'
import { mergeLogs, parseHistory, serializeHistory } from '../src/lib/storage'
import type { Card, ReviewEntry, StatusEntry, Tag } from '../src/lib/types'

const DAY = 86_400_000
const T0 = new Date('2026-01-10T09:00:00').getTime()

describe('scheduler (SM-2)', () => {
  const MIN = 60_000

  it('follows the SM-2 interval sequence 1d, 6d, round(I × EF)', () => {
    let s = review(undefined, 3, T0) // Good = q4: EF unchanged
    expect([s.reps, s.interval, s.ease, s.drill]).toEqual([1, 1, 2.5, false])
    s = review(s, 3, T0 + DAY)
    expect(s.interval).toBe(6)
    s = review(s, 4, T0 + 7 * DAY) // Easy = q5: I = round(6 × 2.5), then EF + 0.1
    expect(s.interval).toBe(15)
    expect(s.ease).toBeCloseTo(2.6)
    s = review(s, 3, T0 + 22 * DAY)
    expect(s.interval).toBe(39) // round(15 × 2.6)
  })

  it('Hard (q3) lowers EF by 0.14 and repeats in-session without changing the schedule', () => {
    let s = review(undefined, 2, T0)
    expect(s.ease).toBeCloseTo(2.36)
    expect(s.interval).toBe(1)
    expect(s.drill).toBe(true)
    expect(s.due).toBe(T0 + 10 * MIN)
    const scheduled = s.scheduledDue
    s = review(s, 2, T0 + 10 * MIN) // still hard: keep drilling
    expect([s.drill, s.reps, s.ease, s.scheduledDue]).toEqual([true, 1, s.ease, scheduled])
    expect(s.ease).toBeCloseTo(2.36)
    s = review(s, 3, T0 + 20 * MIN) // good: drilling done, back to the schedule
    expect([s.drill, s.due, s.reps]).toEqual([false, scheduled, 1])
  })

  it('Again (q1) restarts repetitions, keeps EF, and counts a lapse', () => {
    let s = review(undefined, 3, T0)
    s = review(s, 3, T0 + DAY)
    s = review(s, 1, T0 + 7 * DAY)
    expect([s.reps, s.interval, s.lapses, s.ease, s.drill]).toEqual([0, 1, 1, 2.5, true])
    expect(s.due).toBe(T0 + 7 * DAY + 10 * MIN)
  })

  it('early passing reviews (practice) do not change the schedule', () => {
    let s = review(undefined, 3, T0)
    s = review(s, 3, T0 + DAY)
    const before = { ...s }
    s = review(s, 4, T0 + 2 * DAY)
    expect([s.reps, s.interval, s.ease, s.scheduledDue]).toEqual([before.reps, before.interval, before.ease, before.scheduledDue])
  })

  it('respects config: firstIntervals, quality mapping, failChangesEase', () => {
    const cfg = { ...DEFAULT_SCHEDULER, firstIntervals: [2, 5] as [number, number], failChangesEase: true }
    let s = review(undefined, 3, T0, cfg)
    expect(s.interval).toBe(2)
    s = review(s, 1, T0 + 2 * DAY, cfg)
    expect(s.ease).toBeCloseTo(2.5 - 0.54)
    const lenient = { ...DEFAULT_SCHEDULER, quality: { ...DEFAULT_SCHEDULER.quality, hard: 4 } }
    expect(review(undefined, 2, T0, lenient).drill).toBe(false)
  })

  it('previews drill + scheduled interval on the buttons', () => {
    expect(previewIntervals(undefined, T0)).toEqual({ 1: '10m · 1d', 2: '10m · 1d', 3: '1d', 4: '1d' })
  })

  it('replays logs regardless of order', () => {
    const log: ReviewEntry[] = [
      { c: 'a', t: T0 + DAY, g: 3 },
      { c: 'a', t: T0, g: 3 },
    ]
    expect(computeStates(log).get('a')!.interval).toBe(6)
  })
})

describe('storage', () => {
  it('merges logs from two devices without duplicates', () => {
    const a: ReviewEntry[] = [{ c: 'x', t: 1, g: 3 }, { c: 'y', t: 2, g: 1 }]
    const b: ReviewEntry[] = [{ c: 'y', t: 2, g: 1 }, { c: 'z', t: 3, g: 4 }]
    expect(mergeLogs(a, b).map((e) => e.c)).toEqual(['x', 'y', 'z'])
  })

  it('round-trips the history file', () => {
    const log: ReviewEntry[] = [{ c: 'x', t: 1, g: 3, h: 'abc' }]
    const status: StatusEntry[] = [{ c: 'x', t: 2, s: 'snooze', u: 9 }, { c: 'y', t: 3, s: 'suspend' }]
    expect(parseHistory(serializeHistory({ log, status }))).toEqual({ log, status })
    expect(parseHistory(serializeHistory({ log: [], status: [] }))).toEqual({ log: [], status: [] })
  })

  it('reads history files written before suspend/snooze existed', () => {
    expect(parseHistory('{"version":1,"log":[\n{"c":"x","t":1,"g":3}\n]}')).toEqual({ log: [{ c: 'x', t: 1, g: 3 }], status: [] })
  })
})

describe('picker', () => {
  const tags: Record<string, Tag> = {
    parent: { key: 'parent', label: 'P', category: 'topic' },
    kid: { key: 'kid', label: 'K', category: 'topic', parent: 'parent' },
  }
  const card = (id: string, t: string[] = []): Card => ({
    id, file: 'f.md', domain: 'D', titleHtml: id, questionHtml: '', answerHtml: '', tags: t, hash: 'h',
  })

  it('filtering by a parent tag matches child-tagged cards', () => {
    const cards = [card('a', ['kid']), card('b')]
    expect(filterCards(cards, { domains: [], tags: ['parent'], difficulties: [] }, tags).map((c) => c.id)).toEqual(['a'])
  })

  it('puts due cards first and respects the daily new-card limit', () => {
    const cards = [card('old'), card('n1'), card('n2'), card('n3')]
    const log: ReviewEntry[] = [{ c: 'old', t: T0 - 2 * DAY, g: 3 }, { c: 'n1', t: T0 - 1000, g: 3 }]
    const q = buildQueue(cards, computeStates(log), tags, log, 2, T0)
    expect(q.due.map((c) => c.id)).toEqual(['old'])
    expect(newCardsToday(log, T0)).toBe(1)
    expect(q.fresh).toHaveLength(1) // limit 2, one new card already seen today
    expect(['n2', 'n3']).toContain(q.fresh[0].id)
  })
})
