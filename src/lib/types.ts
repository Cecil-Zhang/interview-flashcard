// ---------- Content (produced at build time from content/) ----------

export interface Tag {
  key: string
  label: string
  /** Free-form grouping, e.g. "topic", "company", "level". */
  category: string
  color?: string
  description?: string
  /** Key of a parent tag. Filtering by a parent also matches its descendants. */
  parent?: string
  /** Priority multiplier for the picker (default 1). */
  weight?: number
}

export type Difficulty = 'easy' | 'medium' | 'hard'

export interface Card {
  id: string
  /** Source file relative to content/cards, e.g. "system-design.md". */
  file: string
  /** Domain name from the file (frontmatter `domain`, else derived from the file path). */
  domain: string
  /** Question heading, rendered as inline HTML. */
  titleHtml: string
  /** Optional extra question body (between heading and "### Answer"). */
  questionHtml: string
  answerHtml: string
  tags: string[]
  difficulty?: Difficulty
  /** Short hash of the card's markdown, used to flag cards edited since last review. */
  hash: string
}

export interface Content {
  cards: Card[]
  tags: Record<string, Tag>
  scheduler: SchedulerConfig
}

/** SM-2 parameters, from content/scheduler.yml. See that file for documentation. */
export interface SchedulerConfig {
  /** SM-2 quality (0-5) recorded for each button. */
  quality: Record<'again' | 'hard' | 'good' | 'easy', number>
  /** Quality below this counts as forgotten: repetitions restart. */
  passQuality: number
  /** Quality below this is repeated later in the same session (SM-2 step 7). */
  drillBelowQuality: number
  drillDelayMinutes: number
  startEase: number
  minEase: number
  /** Intervals (days) for the 1st and 2nd successful repetition; after that interval × EF. */
  firstIntervals: [number, number]
  /** EF' = EF + (a - (5 - q) * (b + (5 - q) * c)) */
  easeFormula: { a: number; b: number; c: number }
  /** Original SM-2 leaves EF unchanged when an item is forgotten. */
  failChangesEase: boolean
}

// ---------- Review history (stored locally and synced to a Gist) ----------

/** 1 = Again, 2 = Hard, 3 = Good, 4 = Easy */
export type Grade = 1 | 2 | 3 | 4

/** One review event. Short keys keep the synced file small. */
export interface ReviewEntry {
  /** card id */
  c: string
  /** timestamp (ms since epoch) */
  t: number
  /** grade */
  g: Grade
  /** card hash at review time */
  h?: string
}

/** Scheduling state for one card, derived by replaying its review log. */
export interface CardState {
  /** SM-2 repetition number n: consecutive successful scheduled reviews. */
  reps: number
  lapses: number
  /** Current SM-2 interval in days. */
  interval: number
  ease: number
  /** When the next scheduled (interval-based) review is due (ms). */
  scheduledDue: number
  /** True while the card must be repeated in the current session (graded below drillBelowQuality). */
  drill: boolean
  /** When the picker should show the card next (ms): the drill time, else scheduledDue. */
  due: number
  lastReview: number
  lastGrade: Grade
  lastHash?: string
  reviewCount: number
}

// ---------- Suspend / snooze (stored and synced next to the review log) ----------

/**
 * One visibility change for a card. Kept separate from reviews so hiding a card never
 * affects its SM-2 schedule. The latest entry per card wins.
 */
export interface StatusEntry {
  /** card id */
  c: string
  /** timestamp (ms since epoch) */
  t: number
  /** suspend: not useful, hidden until restored. snooze: not learned yet, hidden until `u`. active: back in study. */
  s: 'suspend' | 'snooze' | 'active'
  /** Snooze end (ms). Absent: snoozed until turned back on. */
  u?: number
}

export type CardStatus =
  | { kind: 'suspended'; since: number }
  | { kind: 'snoozed'; since: number; until?: number }
