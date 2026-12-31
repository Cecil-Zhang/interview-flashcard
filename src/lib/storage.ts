/**
 * Local persistence (per browser). The review log is the source of truth; it is merged
 * with the Gist copy by src/lib/sync.ts.
 */
import type { DueOrder, Filters, StudyMode } from './picker'
import { EMPTY_FILTERS } from './picker'
import type { ReviewEntry, StatusEntry } from './types'
import { isValidStatusEntry } from './status'

const LOG_KEY = 'fc.log'
const SETTINGS_KEY = 'fc.settings'
const STATUS_KEY = 'fc.status'

export interface Settings {
  gistToken?: string
  gistId?: string
  newPerDay: number
  filters: Filters
  /** Study only due reviews, only new cards, or both (due first). Local to this device. */
  studyMode: StudyMode
  /** How due cards are ordered. */
  dueOrder: DueOrder
}

export const DEFAULT_SETTINGS: Settings = { newPerDay: 20, filters: EMPTY_FILTERS, studyMode: 'mixed', dueOrder: 'priority' }

function read<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

function write(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Storage full or unavailable (private mode): the app still works for this session.
  }
}

export const loadLog = (): ReviewEntry[] => read<ReviewEntry[]>(LOG_KEY, [])
export const saveLog = (log: ReviewEntry[]): void => write(LOG_KEY, log)

export const loadStatus = (): StatusEntry[] => read<StatusEntry[]>(STATUS_KEY, [])
export const saveStatus = (s: StatusEntry[]): void => write(STATUS_KEY, s)

export const loadSettings = (): Settings => ({ ...DEFAULT_SETTINGS, ...read<Partial<Settings>>(SETTINGS_KEY, {}) })
export const saveSettings = (s: Settings): void => write(SETTINGS_KEY, s)

/** Union of two logs (reviews or status changes), deduplicated by (card, timestamp), sorted by time. */
export function mergeLogs<T extends { c: string; t: number }>(a: T[], b: T[]): T[] {
  const byKey = new Map<string, T>()
  for (const e of [...a, ...b]) byKey.set(`${e.c}@${e.t}`, e)
  return [...byKey.values()].sort((x, y) => x.t - y.t)
}

export function isValidEntry(e: unknown): e is ReviewEntry {
  const r = e as ReviewEntry
  return !!r && typeof r.c === 'string' && typeof r.t === 'number' && [1, 2, 3, 4].includes(r.g)
}

/** Everything that is synced: reviews plus suspend/snooze changes. */
export interface History {
  log: ReviewEntry[]
  status: StatusEntry[]
}

export interface HistoryFile extends History {
  version: 1
}

const lines = (xs: unknown[]) => (xs.length ? `\n${xs.map((e) => JSON.stringify(e)).join(',\n')}\n` : '')

export function serializeHistory({ log, status }: History): string {
  // One entry per line keeps the file readable and diffs small.
  return `{"version":1,"log":[${lines(log)}],"status":[${lines(status)}]}\n`
}

/** Also accepts older files without `status`, and a bare array of reviews. */
export function parseHistory(text: string): History {
  const data = JSON.parse(text) as Partial<HistoryFile> | ReviewEntry[]
  const log = Array.isArray(data) ? data : data.log
  if (!Array.isArray(log)) throw new Error('Not a flashcard history file')
  const status = !Array.isArray(data) && Array.isArray(data.status) ? data.status : []
  return { log: log.filter(isValidEntry), status: status.filter(isValidStatusEntry) }
}
