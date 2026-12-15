import { useCallback, useEffect, useRef, useState } from 'react'
import type { History, Settings } from './storage'
import { sync } from './sync'

export type SyncStatus =
  | { kind: 'off' }
  | { kind: 'syncing' }
  | { kind: 'ok'; at: number; pulled: number; pushed: number }
  | { kind: 'error'; message: string }

const PUSH_DEBOUNCE_MS = 3000

/**
 * Syncs the history (reviews + suspend/snooze changes) with the Gist: on start, when the tab
 * becomes visible again, a few seconds after each change, and on demand.
 * `onMerged` receives the merged history; merge it into local state (entries may have been added meanwhile).
 */
export function useSync(
  history: History,
  onMerged: (merged: History) => void,
  settings: Settings,
  updateSettings: (patch: Partial<Settings>) => void,
) {
  const [status, setStatus] = useState<SyncStatus>({ kind: settings.gistToken ? 'syncing' : 'off' })
  const historyRef = useRef(history)
  historyRef.current = history
  const settingsRef = useRef(settings)
  settingsRef.current = settings
  const inFlight = useRef(false)
  const again = useRef(false)
  const timer = useRef<number | undefined>(undefined)

  const syncNow = useCallback(async () => {
    const { gistToken, gistId } = settingsRef.current
    if (!gistToken) {
      setStatus({ kind: 'off' })
      return
    }
    if (inFlight.current) {
      again.current = true
      return
    }
    inFlight.current = true
    setStatus({ kind: 'syncing' })
    try {
      const sent = historyRef.current
      const res = await sync(gistToken, gistId, sent)
      if (res.gistId !== gistId) updateSettings({ gistId: res.gistId })
      onMerged({ log: res.log, status: res.status })
      // Changes made while the request was in flight still need pushing.
      const cur = historyRef.current
      if (cur.log.length > sent.log.length || cur.status.length > sent.status.length) again.current = true
      setStatus({ kind: 'ok', at: Date.now(), pulled: res.pulled, pushed: res.pushed })
    } catch (e) {
      setStatus({ kind: 'error', message: e instanceof Error ? e.message : String(e) })
    } finally {
      inFlight.current = false
      if (again.current) {
        again.current = false
        window.clearTimeout(timer.current)
        timer.current = window.setTimeout(syncNow, PUSH_DEBOUNCE_MS)
      }
    }
  }, [onMerged, updateSettings])

  const scheduleSync = useCallback(() => {
    if (!settingsRef.current.gistToken) return
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(syncNow, PUSH_DEBOUNCE_MS)
  }, [syncNow])

  // Initial sync and whenever the token changes.
  useEffect(() => {
    void syncNow()
  }, [settings.gistToken, syncNow])

  // Pull when returning to the tab (e.g. switching from phone to laptop); flush when leaving.
  useEffect(() => {
    const onVis = () => void syncNow()
    document.addEventListener('visibilitychange', onVis)
    return () => document.removeEventListener('visibilitychange', onVis)
  }, [syncNow])

  return { status, syncNow, scheduleSync }
}
