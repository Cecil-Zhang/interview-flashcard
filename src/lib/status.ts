/**
 * Suspended and snoozed cards. Both are hidden from Study (due, new and practice) but stay
 * searchable; neither touches the review log, so scheduling is unaffected.
 */
import type { CardStatus, StatusEntry } from './types'

const DAY = 24 * 60 * 60 * 1000

export const SNOOZE_OPTIONS = [
  { label: 'For 1 Week', days: 7 },
  { label: 'For 1 Month', days: 30 },
  { label: 'Until I Turn It Back On', days: undefined },
] as const

/** Current status of every hidden card. Cards not in the map are active; expired snoozes count as active. */
export function computeStatuses(entries: StatusEntry[], now: number): Map<string, CardStatus> {
  const latest = new Map<string, StatusEntry>()
  for (const e of entries) {
    const cur = latest.get(e.c)
    if (!cur || e.t >= cur.t) latest.set(e.c, e)
  }
  const out = new Map<string, CardStatus>()
  for (const e of latest.values()) {
    if (e.s === 'suspend') out.set(e.c, { kind: 'suspended', since: e.t })
    else if (e.s === 'snooze' && (e.u === undefined || e.u > now)) out.set(e.c, { kind: 'snoozed', since: e.t, until: e.u })
  }
  return out
}

/** The entry that sets a card to `status` (or back to active) at time `t`. */
export function statusEntry(c: string, t: number, status: CardStatus | undefined): StatusEntry {
  if (!status) return { c, t, s: 'active' }
  if (status.kind === 'suspended') return { c, t, s: 'suspend' }
  return status.until === undefined ? { c, t, s: 'snooze' } : { c, t, s: 'snooze', u: status.until }
}

export function snoozeUntil(now: number, days: number | undefined): number | undefined {
  return days === undefined ? undefined : now + days * DAY
}

export function isValidStatusEntry(e: unknown): e is StatusEntry {
  const r = e as StatusEntry
  return (
    !!r &&
    typeof r.c === 'string' &&
    typeof r.t === 'number' &&
    ['suspend', 'snooze', 'active'].includes(r.s) &&
    (r.u === undefined || typeof r.u === 'number')
  )
}

function shortDate(ms: number): string {
  return new Date(ms).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

/** "Suspended", "Snoozed until Dec 22", "Snoozed". */
export function statusLabel(s: CardStatus): string {
  if (s.kind === 'suspended') return 'Suspended'
  return s.until === undefined ? 'Snoozed' : `Snoozed until ${shortDate(s.until)}`
}
