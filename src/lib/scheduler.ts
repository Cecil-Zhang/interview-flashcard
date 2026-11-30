/**
 * Spaced repetition: SuperMemo SM-2 (Woźniak, 1987), with the 4 buttons mapped to SM-2 quality.
 *
 *   1. Each card starts with EF = startEase (2.5).
 *   2. Scheduled review graded q:
 *        q >= passQuality → n += 1; I(1) = 1d, I(2) = 6d, I(n) = round(I(n-1) × EF)
 *        q <  passQuality → forgotten: n = 0, I = I(1)  (EF unchanged unless failChangesEase)
 *      then EF' = EF + (0.1 − (5−q)(0.08 + (5−q)·0.02)), floored at minEase.
 *   3. q < drillBelowQuality (default 4) → repeat in the same session until graded ≥ 4.
 *      These repeats (and any other review before the card is due, e.g. practice mode)
 *      don't change the schedule — except a failure, which still counts as forgetting.
 *
 * Card state is never stored — it is recomputed by replaying the review log with the
 * current config, so editing content/scheduler.yml re-schedules the whole history and all
 * devices agree.
 */
import type { CardState, Grade, ReviewEntry, SchedulerConfig } from './types'

const DAY = 24 * 60 * 60 * 1000
const MIN = 60 * 1000

export const GRADE_LABELS: Record<Grade, string> = { 1: 'Again', 2: 'Hard', 3: 'Good', 4: 'Easy' }
const GRADE_KEYS: Record<Grade, keyof SchedulerConfig['quality']> = { 1: 'again', 2: 'hard', 3: 'good', 4: 'easy' }

export const DEFAULT_SCHEDULER: SchedulerConfig = {
  quality: { again: 1, hard: 3, good: 4, easy: 5 },
  passQuality: 3,
  drillBelowQuality: 4,
  drillDelayMinutes: 10,
  startEase: 2.5,
  minEase: 1.3,
  firstIntervals: [1, 6],
  easeFormula: { a: 0.1, b: 0.08, c: 0.02 },
  failChangesEase: false,
}

export function nextEase(ease: number, q: number, cfg: SchedulerConfig): number {
  const { a, b, c } = cfg.easeFormula
  const d = 5 - q
  return Math.max(cfg.minEase, ease + (a - d * (b + d * c)))
}

export function review(
  prev: CardState | undefined,
  grade: Grade,
  now: number,
  cfg: SchedulerConfig = DEFAULT_SCHEDULER,
  hash?: string,
): CardState {
  const q = cfg.quality[GRADE_KEYS[grade]]
  const s: CardState = prev
    ? { ...prev }
    : {
        reps: 0,
        lapses: 0,
        interval: 0,
        ease: cfg.startEase,
        scheduledDue: now,
        drill: false,
        due: now,
        lastReview: now,
        lastGrade: grade,
        reviewCount: 0,
      }

  const passed = q >= cfg.passQuality
  const isScheduled = !prev || now >= prev.scheduledDue

  if (!passed) {
    // Forgotten — whether on schedule, while drilling, or in practice mode.
    if (s.reps > 0) s.lapses += 1
    s.reps = 0
    s.interval = cfg.firstIntervals[0]
    if (cfg.failChangesEase) s.ease = nextEase(s.ease, q, cfg)
    s.scheduledDue = now + s.interval * DAY
  } else if (isScheduled) {
    s.reps += 1
    s.interval =
      s.reps === 1 ? cfg.firstIntervals[0] : s.reps === 2 ? cfg.firstIntervals[1] : Math.round(s.interval * s.ease)
    s.ease = nextEase(s.ease, q, cfg)
    s.scheduledDue = now + s.interval * DAY
  }
  // else: a same-session repeat or early review that passed — schedule unchanged.

  s.drill = q < cfg.drillBelowQuality
  s.due = s.drill ? Math.min(now + cfg.drillDelayMinutes * MIN, s.scheduledDue) : s.scheduledDue
  s.lastReview = now
  s.lastGrade = grade
  s.lastHash = hash
  s.reviewCount += 1
  return s
}

/** Replay the full log into per-card states. */
export function computeStates(log: ReviewEntry[], cfg: SchedulerConfig = DEFAULT_SCHEDULER): Map<string, CardState> {
  const states = new Map<string, CardState>()
  const sorted = [...log].sort((a, b) => a.t - b.t)
  for (const e of sorted) states.set(e.c, review(states.get(e.c), e.g, e.t, cfg, e.h))
  return states
}

/**
 * Label for each grade button: the next scheduled interval, prefixed by the same-session
 * repeat time when that grade triggers one (e.g. "10m · 6d").
 */
export function previewIntervals(
  prev: CardState | undefined,
  now: number,
  cfg: SchedulerConfig = DEFAULT_SCHEDULER,
): Record<Grade, string> {
  const out = {} as Record<Grade, string>
  for (const g of [1, 2, 3, 4] as Grade[]) {
    const s = review(prev, g, now, cfg)
    const sched = formatDuration(s.scheduledDue - now)
    out[g] = s.drill && s.due < s.scheduledDue ? `${formatDuration(s.due - now)} · ${sched}` : sched
  }
  return out
}

export function formatDuration(ms: number): string {
  if (ms < 60 * MIN) return `${Math.max(1, Math.round(ms / MIN))}m`
  if (ms < DAY) return `${Math.round(ms / (60 * MIN))}h`
  const d = ms / DAY
  if (d < 30) return `${Math.round(d)}d`
  if (d < 365) return `${Math.round(d / 30)}mo`
  return `${(d / 365).toFixed(1)}y`
}
