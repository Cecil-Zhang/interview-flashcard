import type { Card, CardState, CardStatus, ReviewEntry, Tag } from '../lib/types'
import { startOfDay } from '../lib/picker'

interface Props {
  cards: Card[]
  tags: Record<string, Tag>
  states: Map<string, CardState>
  log: ReviewEntry[]
  statuses: Map<string, CardStatus>
  now: number
}

const DAY = 24 * 60 * 60 * 1000

function streak(log: ReviewEntry[], now: number): number {
  const days = new Set(log.map((e) => startOfDay(e.t)))
  let d = startOfDay(now)
  if (!days.has(d)) d = startOfDay(d - DAY / 2) // today not done yet doesn't break the streak
  let n = 0
  while (days.has(d)) {
    n++
    d = startOfDay(d - DAY / 2) // DST-safe step back one calendar day
  }
  return n
}

function rateColor(rate: number): string {
  return rate >= 0.8 ? 'var(--green)' : rate >= 0.6 ? 'var(--orange)' : 'var(--red)'
}

export function StatsView({ cards, tags, states, log, statuses, now }: Props) {
  const known = new Set(cards.map((c) => c.id))
  const seen = cards.filter((c) => states.has(c.id))
  const dueNow = seen.filter((c) => states.get(c.id)!.due <= now).length
  const dueTomorrow = Math.max(0, seen.filter((c) => states.get(c.id)!.due <= startOfDay(now) + 2 * DAY).length - dueNow)
  const today = log.filter((e) => e.t >= startOfDay(now)).length
  const mature = seen.filter((c) => states.get(c.id)!.interval >= 21).length

  // Per-tag recall rate: share of reviews not graded "Again".
  const cardTags = new Map(cards.map((c) => [c.id, c.tags]))
  const perTag = new Map<string, { total: number; ok: number }>()
  for (const e of log) {
    for (const t of cardTags.get(e.c) ?? []) {
      const s = perTag.get(t) ?? { total: 0, ok: 0 }
      s.total++
      if (e.g > 1) s.ok++
      perTag.set(t, s)
    }
  }
  const tagRows = [...perTag].map(([t, s]) => ({ t, ...s, rate: s.ok / s.total })).sort((a, b) => a.rate - b.rate)

  const weakest = seen
    .map((c) => ({ c, s: states.get(c.id)! }))
    .filter((x) => x.s.lapses > 0 || x.s.lastGrade === 1)
    .sort((a, b) => b.s.lapses - a.s.lapses || a.s.ease - b.s.ease)
    .slice(0, 10)

  const hiddenKnown = [...statuses].filter(([id]) => known.has(id))
  const snoozed = hiddenKnown.filter(([, s]) => s.kind === 'snoozed').length
  const suspended = hiddenKnown.length - snoozed

  const orphaned = new Set(log.filter((e) => !known.has(e.c)).map((e) => e.c)).size

  return (
    <>
      <div className="tiles">
        <Tile label="Due now" value={dueNow} color="var(--green)" />
        <Tile label="Due by tomorrow" value={dueTomorrow} color="var(--teal)" />
        <Tile label="Reviewed today" value={today} color="var(--blue)" />
        <Tile label="Day streak" value={streak(log, now)} color="var(--orange)" />
        <Tile label="Cards seen" value={seen.length} sub={`of ${cards.length}`} color="var(--indigo)" />
        <Tile label="Mature (≥ 21 days)" value={mature} color="var(--purple)" />
      </div>
      {snoozed + suspended > 0 && (
        <p className="section-footer stats-hidden">
          Hidden from Study: {snoozed} snoozed, {suspended} suspended. Manage them in Settings → Hidden Cards.
        </p>
      )}

      <section className="group">
        <h3 className="section-header">Recall by tag</h3>
        <div className="list">
          {tagRows.length ? (
            tagRows.map((r) => (
              <div className="row row-stacked" key={r.t}>
                <div className="row-main">
                  <span className="row-title">
                    <span className="dot" style={{ '--dot': tags[r.t]?.color ?? 'var(--gray)' } as React.CSSProperties} />
                    {tags[r.t]?.label ?? r.t}
                  </span>
                  <span className="row-value">
                    {Math.round(r.rate * 100)}% <small>· {r.total}</small>
                  </span>
                </div>
                <div className="meter">
                  <div style={{ width: `${r.rate * 100}%`, background: rateColor(r.rate) }} />
                </div>
              </div>
            ))
          ) : (
            <div className="row row-empty">No reviews yet</div>
          )}
        </div>
        <p className="section-footer">Share of reviews not graded “Again”, weakest first.</p>
      </section>

      <section className="group">
        <h3 className="section-header">Struggling cards</h3>
        <div className="list">
          {weakest.length ? (
            weakest.map(({ c, s }) => (
              <div className="row row-stacked" key={c.id}>
                <span className="row-title" dangerouslySetInnerHTML={{ __html: c.titleHtml }} />
                <span className="row-subtitle">
                  {c.domain} · {s.lapses} lapse{s.lapses === 1 ? '' : 's'}
                </span>
              </div>
            ))
          ) : (
            <div className="row row-empty">Nothing here yet</div>
          )}
        </div>
        {orphaned > 0 && (
          <p className="section-footer">
            {orphaned} card id{orphaned === 1 ? '' : 's'} in your history no longer exist in the content (renamed or removed).
          </p>
        )}
      </section>
    </>
  )
}

function Tile({ label, value, sub, color }: { label: string; value: number; sub?: string; color: string }) {
  return (
    <div className="tile" style={{ '--tile': color } as React.CSSProperties}>
      <div className="tile-value">
        {value}
        {sub && <small> {sub}</small>}
      </div>
      <div className="tile-label">{label}</div>
    </div>
  )
}
