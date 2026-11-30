import type { Filters } from '../lib/picker'
import { EMPTY_FILTERS } from '../lib/picker'
import type { Card, Tag } from '../lib/types'
import { Sheet } from './Sheet'
import { ChoicePill, TagChip } from './TagChip'

interface Props {
  open: boolean
  onClose: () => void
  cards: Card[]
  tags: Record<string, Tag>
  filters: Filters
  matching: number
  onChange: (f: Filters) => void
}

const toggle = (list: string[], v: string) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v])

export const DIFFICULTY_COLORS: Record<string, string> = {
  easy: 'var(--green)',
  medium: 'var(--orange)',
  hard: 'var(--red)',
}

export function countActive(f: Filters): number {
  return f.domains.length + f.tags.length + f.difficulties.length
}

export function FilterSheet({ open, onClose, cards, tags, filters, matching, onChange }: Props) {
  const domains = [...new Set(cards.map((c) => c.domain))]
  const used = new Set(cards.flatMap((c) => c.tags))
  // Show a parent tag if any descendant is used, so hierarchy filters are reachable.
  for (const t of [...used]) for (let p = tags[t]?.parent; p; p = tags[p]?.parent) used.add(p)
  const byCategory = new Map<string, Tag[]>()
  for (const t of Object.values(tags)) {
    if (!used.has(t.key)) continue
    byCategory.set(t.category, [...(byCategory.get(t.category) ?? []), t])
  }
  const active = countActive(filters)

  return (
    <Sheet
      open={open}
      title="Filters"
      onClose={onClose}
      leading={
        <button type="button" className="text-button" disabled={!active} onClick={() => onChange(EMPTY_FILTERS)}>
          Reset
        </button>
      }
    >
      <p className="sheet-summary">
        {matching} of {cards.length} cards match
      </p>

      <section className="filter-section">
        <h3 className="section-header">Domain</h3>
        <div className="pills">
          {domains.map((d) => (
            <ChoicePill
              key={d}
              label={d}
              active={filters.domains.includes(d)}
              onClick={() => onChange({ ...filters, domains: toggle(filters.domains, d) })}
            />
          ))}
        </div>
      </section>

      {[...byCategory].map(([category, list]) => (
        <section className="filter-section" key={category}>
          <h3 className="section-header">{category}</h3>
          <div className="pills">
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
        </section>
      ))}

      <section className="filter-section">
        <h3 className="section-header">Difficulty</h3>
        <div className="pills">
          {['easy', 'medium', 'hard'].map((d) => (
            <ChoicePill
              key={d}
              label={d[0].toUpperCase() + d.slice(1)}
              dot={DIFFICULTY_COLORS[d]}
              active={filters.difficulties.includes(d)}
              onClick={() => onChange({ ...filters, difficulties: toggle(filters.difficulties, d) })}
            />
          ))}
        </div>
      </section>
    </Sheet>
  )
}
