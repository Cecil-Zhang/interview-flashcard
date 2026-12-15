import { useEffect } from 'react'

export interface ToastData {
  id: number
  text: string
  onUndo?: () => void
}

/** Short confirmation above the action bar, with an optional Undo. */
export function Toast({ toast, onDismiss }: { toast: ToastData | null; onDismiss: () => void }) {
  useEffect(() => {
    if (!toast) return
    const id = window.setTimeout(onDismiss, 5000)
    return () => window.clearTimeout(id)
  }, [toast, onDismiss])

  if (!toast) return null
  return (
    <div className="toast" role="status" key={toast.id}>
      <span>{toast.text}</span>
      {toast.onUndo && (
        <button
          type="button"
          className="toast-undo"
          onClick={() => {
            toast.onUndo!()
            onDismiss()
          }}
        >
          Undo
        </button>
      )}
    </div>
  )
}
