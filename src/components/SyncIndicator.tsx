import type { SyncStatus } from '../lib/useSync'
import { CloudAlertIcon, CloudCheckIcon, CloudOffIcon, SyncIcon } from './Icons'

export function syncText(status: SyncStatus): string {
  switch (status.kind) {
    case 'off':
      return 'Not syncing'
    case 'syncing':
      return 'Syncing…'
    case 'ok':
      return `Synced ${new Date(status.at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`
    case 'error':
      return `Sync failed: ${status.message}`
  }
}

/** Round icon button showing sync state; tapping opens Settings. */
export function SyncIndicator({ status, onClick }: { status: SyncStatus; onClick: () => void }) {
  const Icon =
    status.kind === 'ok' ? CloudCheckIcon : status.kind === 'syncing' ? SyncIcon : status.kind === 'error' ? CloudAlertIcon : CloudOffIcon
  return (
    <button
      type="button"
      className={`icon-button sync-${status.kind}`}
      onClick={onClick}
      title={syncText(status)}
      aria-label={syncText(status)}
    >
      <Icon className={status.kind === 'syncing' ? 'spin' : undefined} />
    </button>
  )
}
