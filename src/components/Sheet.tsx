import { useEffect, type ReactNode } from 'react'

interface Props {
  open: boolean
  title: string
  onClose: () => void
  /** Optional left-hand header action (e.g. "Reset"). */
  leading?: ReactNode
  children: ReactNode
}

/** Bottom sheet on phones, centered dialog on wide screens. */
export function Sheet({ open, title, onClose, leading, children }: Props) {
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
    }
  }, [open, onClose])

  if (!open) return null
  return (
    <div className="sheet-backdrop" onClick={onClose}>
      <div className="sheet" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => e.stopPropagation()}>
        <div className="sheet-grabber" />
        <header className="sheet-header">
          <div className="sheet-leading">{leading}</div>
          <h2>{title}</h2>
          <button type="button" className="text-button strong" onClick={onClose}>
            Done
          </button>
        </header>
        <div className="sheet-body">{children}</div>
      </div>
    </div>
  )
}
