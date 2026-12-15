import { describe, expect, it } from 'vitest'
import { computeStatuses, isValidStatusEntry, statusEntry } from '../src/lib/status'
import { mergeLogs } from '../src/lib/storage'
import type { StatusEntry } from '../src/lib/types'

const DAY = 24 * 60 * 60 * 1000
const T0 = Date.UTC(2026, 11, 15, 12)

describe('card status', () => {
  it('latest entry per card wins', () => {
    const log: StatusEntry[] = [
      { c: 'a', t: 1, s: 'suspend' },
      { c: 'a', t: 2, s: 'active' },
      { c: 'b', t: 1, s: 'snooze' },
      { c: 'b', t: 3, s: 'suspend' },
    ]
    const m = computeStatuses(log, T0)
    expect(m.has('a')).toBe(false)
    expect(m.get('b')).toEqual({ kind: 'suspended', since: 3 })
  })

  it('uses timestamps, not array order', () => {
    const log: StatusEntry[] = [{ c: 'a', t: 5, s: 'suspend' }, { c: 'a', t: 2, s: 'active' }]
    expect(computeStatuses(log, T0).get('a')?.kind).toBe('suspended')
  })

  it('timed snoozes expire; indefinite ones do not', () => {
    const log: StatusEntry[] = [
      { c: 'week', t: T0, s: 'snooze', u: T0 + 7 * DAY },
      { c: 'forever', t: T0, s: 'snooze' },
    ]
    expect([...computeStatuses(log, T0 + DAY).keys()].sort()).toEqual(['forever', 'week'])
    expect([...computeStatuses(log, T0 + 8 * DAY).keys()]).toEqual(['forever'])
  })

  it('statusEntry round-trips through computeStatuses (used for Undo)', () => {
    for (const s of [undefined, { kind: 'suspended', since: 1 }, { kind: 'snoozed', since: 1, until: T0 + DAY }, { kind: 'snoozed', since: 1 }] as const) {
      const got = computeStatuses([statusEntry('x', 1, s)], T0).get('x')
      expect(got).toEqual(s)
    }
  })

  it('merges across devices like the review log', () => {
    const phone: StatusEntry[] = [{ c: 'a', t: 1, s: 'suspend' }]
    const laptop: StatusEntry[] = [{ c: 'a', t: 1, s: 'suspend' }, { c: 'a', t: 4, s: 'active' }, { c: 'b', t: 2, s: 'snooze' }]
    const merged = mergeLogs(phone, laptop)
    expect(merged).toHaveLength(3)
    const m = computeStatuses(merged, T0)
    expect([...m.keys()]).toEqual(['b'])
  })

  it('validates entries', () => {
    expect(isValidStatusEntry({ c: 'a', t: 1, s: 'snooze', u: 5 })).toBe(true)
    expect(isValidStatusEntry({ c: 'a', t: 1, s: 'hide' })).toBe(false)
    expect(isValidStatusEntry({ c: 'a', t: 1, s: 'snooze', u: 'soon' })).toBe(false)
  })
})
