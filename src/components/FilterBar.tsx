import type { Filters } from '../lib/picker'
import type { Card, Tag } from '../lib/types'
import { TagChip } from './TagChip'

interface Props {
  cards: Card[]
  tags: Record<string, Tag>
  filters: Filters
  matching: number
  onChange: (f: Filters) => void
}

const toggle = (list: string[], v: string) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v])

export function FilterBar({ cards, tags, filters, matching, onChange }: Props) {
  const domains = [...new Set(cards.map((c) => c.domain))]
  const used = new Set(cards.flatMap((c) => c.tags))
  // Show a parent tag if any descendant is used, so hierarchy filters are reachable.
  for (const t of [...used]) for (let p = tags[t]?.parent; p; p = tags[p]?.parent) used.add(p)
  const byCategory = new Map<string, Tag[]>()
  for (const t of Object.values(tags)) {
    if (!used.has(t.key)) continue
    byCategory.set(t.category, [...(byCategory.get(t.category) ?? []), t])
  }
  const active = filters.domains.length + filters.tags.length + filters.difficulties.length

  return (
    <details className="filters">
      <summary>
        Filters{active ? ` (${active})` : ''} · {matching} card{matching === 1 ? '' : 's'}
      </summary>
      <div className="filter-group">
        <h4>Domain</h4>
        <div className="chips">
          {domains.map((d) => (
            <button
              key={d}
              type="button"
              className={`chip chip-button${filters.domains.includes(d) ? ' chip-active' : ''}`}
              aria-pressed={filters.domains.includes(d)}
              onClick={() => onChange({ ...filters, domains: toggle(filters.domains, d) })}
            >
              {d}
            </button>
          ))}
        </div>
      </div>
      {[...byCategory].map(([category, list]) => (
        <div className="filter-group" key={category}>
          <h4>{category}</h4>
          <div className="chips">
            {list.map((t) => (
              <TagChip
                key={t.key}
                tagKey={t.key}
                tag={t}
                active={filters.tags.includes(t.key)}
                onClick={() => onChange({ ...filters, tags: toggle(filters.tags, t.key) })}
              />
            ))}
          </div>
        </div>
      ))}
      <div className="filter-group">
        <h4>Difficulty</h4>
        <div className="chips">
          {['easy', 'medium', 'hard'].map((d) => (
            <button
              key={d}
              type="button"
              className={`chip chip-button${filters.difficulties.includes(d) ? ' chip-active' : ''}`}
              aria-pressed={filters.difficulties.includes(d)}
              onClick={() => onChange({ ...filters, difficulties: toggle(filters.difficulties, d) })}
            >
              {d}
            </button>
          ))}
        </div>
      </div>
      {active > 0 && (
        <button type="button" className="link" onClick={() => onChange({ domains: [], tags: [], difficulties: [] })}>
          Clear filters
        </button>
      )}
    </details>
  )
}
