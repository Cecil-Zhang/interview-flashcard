import { useCallback, useEffect, useRef, useState } from 'react'
import type { ReviewEntry } from './types'
import type { Settings } from './storage'
import { mergeLogs } from './storage'
import { sync } from './sync'

export type SyncStatus =
  | { kind: 'off' }
  | { kind: 'syncing' }
  | { kind: 'ok'; at: number; pulled: number; pushed: number }
  | { kind: 'error'; message: string }

const PUSH_DEBOUNCE_MS = 3000

/**
 * Syncs the review log with the Gist: on start, when the tab becomes visible again,
 * a few seconds after each review, and on demand.
 */
export function useSync(
  log: ReviewEntry[],
  setLog: (fn: (cur: ReviewEntry[]) => ReviewEntry[]) => void,
  settings: Settings,
  updateSettings: (patch: Partial<Settings>) => void,
) {
  const [status, setStatus] = useState<SyncStatus>({ kind: settings.gistToken ? 'syncing' : 'off' })
  const logRef = useRef(log)
  logRef.current = log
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
      const sent = logRef.current
      const res = await sync(gistToken, gistId, sent)
      if (res.gistId !== gistId) updateSettings({ gistId: res.gistId })
      setLog((cur) => mergeLogs(cur, res.log))
      // Reviews made while the request was in flight still need pushing.
      if (logRef.current.length > sent.length) again.current = true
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
  }, [setLog, updateSettings])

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
