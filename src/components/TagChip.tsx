import type { Tag } from '../lib/types'

interface Props {
  tag: Tag | undefined
  tagKey: string
  active?: boolean
  onClick?: () => void
}

export function TagChip({ tag, tagKey, active, onClick }: Props) {
  const color = tag?.color ?? 'var(--accent)'
  const className = `chip${active ? ' chip-active' : ''}${onClick ? ' chip-button' : ''}`
  const style = { '--chip': color } as React.CSSProperties
  const label = tag?.label ?? tagKey
  return onClick ? (
    <button type="button" className={className} style={style} onClick={onClick} title={tag?.description} aria-pressed={active}>
      {label}
    </button>
  ) : (
    <span className={className} style={style} title={tag?.description}>
      {label}
    </span>
  )
}
