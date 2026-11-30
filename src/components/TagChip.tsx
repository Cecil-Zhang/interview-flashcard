import type { Tag } from '../lib/types'
import { CheckIcon } from './Icons'

interface Props {
  tag: Tag | undefined
  tagKey: string
  active?: boolean
  onClick?: () => void
}

/** Quiet pill with a color dot; selectable when `onClick` is given. */
export function TagChip({ tag, tagKey, active, onClick }: Props) {
  const style = { '--dot': tag?.color ?? 'var(--gray)' } as React.CSSProperties
  const label = tag?.label ?? tagKey
  if (!onClick) {
    return (
      <span className="pill" style={style} title={tag?.description}>
        <span className="dot" />
        {label}
      </span>
    )
  }
  return (
    <button
      type="button"
      className={`pill pill-select${active ? ' is-active' : ''}`}
      style={style}
      onClick={onClick}
      title={tag?.description}
      aria-pressed={active}
    >
      {active ? <CheckIcon className="pill-check" /> : <span className="dot" />}
      {label}
    </button>
  )
}

/** Same look for non-tag choices (domains, difficulty). */
export function ChoicePill({ label, active, onClick, dot }: { label: string; active: boolean; onClick: () => void; dot?: string }) {
  return (
    <button
      type="button"
      className={`pill pill-select${active ? ' is-active' : ''}`}
      style={dot ? ({ '--dot': dot } as React.CSSProperties) : undefined}
      onClick={onClick}
      aria-pressed={active}
    >
      {active ? <CheckIcon className="pill-check" /> : dot ? <span className="dot" /> : null}
      {label}
    </button>
  )
}
