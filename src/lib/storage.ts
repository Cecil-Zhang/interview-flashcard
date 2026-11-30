/**
 * Local persistence (per browser). The review log is the source of truth; it is merged
 * with the Gist copy by src/lib/sync.ts.
 */
import type { Filters } from './picker'
import { EMPTY_FILTERS } from './picker'
import type { ReviewEntry } from './types'

const LOG_KEY = 'fc.log'
const SETTINGS_KEY = 'fc.settings'

export interface Settings {
  gistToken?: string
  gistId?: string
  newPerDay: number
  filters: Filters
}

export const DEFAULT_SETTINGS: Settings = { newPerDay: 20, filters: EMPTY_FILTERS }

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

export const loadSettings = (): Settings => ({ ...DEFAULT_SETTINGS, ...read<Partial<Settings>>(SETTINGS_KEY, {}) })
export const saveSettings = (s: Settings): void => write(SETTINGS_KEY, s)

/** Union of two logs, deduplicated by (card, timestamp), sorted by time. */
export function mergeLogs(a: ReviewEntry[], b: ReviewEntry[]): ReviewEntry[] {
  const byKey = new Map<string, ReviewEntry>()
  for (const e of [...a, ...b]) byKey.set(`${e.c}@${e.t}`, e)
  return [...byKey.values()].sort((x, y) => x.t - y.t)
}

export function isValidEntry(e: unknown): e is ReviewEntry {
  const r = e as ReviewEntry
  return !!r && typeof r.c === 'string' && typeof r.t === 'number' && [1, 2, 3, 4].includes(r.g)
}

export interface HistoryFile {
  version: 1
  log: ReviewEntry[]
}

export function serializeHistory(log: ReviewEntry[]): string {
  // One entry per line keeps the file readable and diffs small.
  return `{"version":1,"log":[\n${log.map((e) => JSON.stringify(e)).join(',\n')}\n]}\n`
}

export function parseHistory(text: string): ReviewEntry[] {
  const data = JSON.parse(text) as Partial<HistoryFile> | ReviewEntry[]
  const log = Array.isArray(data) ? data : data.log
  if (!Array.isArray(log)) throw new Error('Not a flashcard history file')
  return log.filter(isValidEntry)
}
