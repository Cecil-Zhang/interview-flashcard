import type { Card, CardState, ReviewEntry, Tag } from '../lib/types'
import { startOfDay } from '../lib/picker'

interface Props {
  cards: Card[]
  tags: Record<string, Tag>
  states: Map<string, CardState>
  log: ReviewEntry[]
  now: number
}

const DAY = 24 * 60 * 60 * 1000

function streak(log: ReviewEntry[], now: number): number {
  const days = new Set(log.map((e) => startOfDay(e.t)))
  let d = startOfDay(now)
  if (!days.has(d)) d -= DAY // today not done yet doesn't break the streak
  let n = 0
  while (days.has(d)) {
    n++
    d = startOfDay(d - DAY / 2) // DST-safe step back one calendar day
  }
  return n
}

export function StatsView({ cards, tags, states, log, now }: Props) {
  const known = new Set(cards.map((c) => c.id))
  const seen = cards.filter((c) => states.has(c.id))
  const dueNow = seen.filter((c) => states.get(c.id)!.due <= now).length
  const dueTomorrow = seen.filter((c) => states.get(c.id)!.due <= startOfDay(now) + 2 * DAY).length - dueNow
  const today = log.filter((e) => e.t >= startOfDay(now))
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
  const tagRows = [...perTag]
    .map(([t, s]) => ({ t, ...s, rate: s.ok / s.total }))
    .sort((a, b) => a.rate - b.rate)

  const weakest = seen
    .map((c) => ({ c, s: states.get(c.id)! }))
    .filter((x) => x.s.lapses > 0 || x.s.lastGrade === 1)
    .sort((a, b) => b.s.lapses - a.s.lapses || a.s.ease - b.s.ease)
    .slice(0, 10)

  const orphaned = new Set(log.filter((e) => !known.has(e.c)).map((e) => e.c)).size

  return (
    <section className="stats">
      <div className="tiles">
        <Tile label="Due now" value={dueNow} />
        <Tile label="Due by tomorrow" value={Math.max(0, dueTomorrow)} />
        <Tile label="Reviewed today" value={today.length} />
        <Tile label="Day streak" value={streak(log, now)} />
        <Tile label="Cards seen" value={`${seen.length}/${cards.length}`} />
        <Tile label="Mature (≥21d)" value={mature} />
      </div>

      <h3>Recall by tag</h3>
      {tagRows.length ? (
        <table>
          <thead>
            <tr>
              <th>Tag</th>
              <th>Reviews</th>
              <th>Recalled</th>
            </tr>
          </thead>
          <tbody>
            {tagRows.map((r) => (
              <tr key={r.t}>
                <td>{tags[r.t]?.label ?? r.t}</td>
                <td>{r.total}</td>
                <td>{Math.round(r.rate * 100)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="hint">No reviews yet.</p>
      )}

      <h3>Struggling cards</h3>
      {weakest.length ? (
        <ul className="weak">
          {weakest.map(({ c, s }) => (
            <li key={c.id}>
              <span dangerouslySetInnerHTML={{ __html: c.titleHtml }} />{' '}
              <small className="hint">
                {s.lapses} lapse{s.lapses === 1 ? '' : 's'} · {c.domain}
              </small>
            </li>
          ))}
        </ul>
      ) : (
        <p className="hint">Nothing here yet.</p>
      )}

      {orphaned > 0 && (
        <p className="hint">
          {orphaned} card id{orphaned === 1 ? '' : 's'} in your history no longer exist in the content (renamed or removed).
        </p>
      )}
    </section>
  )
}

function Tile({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="tile">
      <div className="tile-value">{value}</div>
      <div className="tile-label">{label}</div>
    </div>
  )
}
