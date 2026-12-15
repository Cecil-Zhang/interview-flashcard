/**
 * Cross-device sync via a secret GitHub Gist.
 *
 * The user creates a personal access token with only the `gist` scope and pastes it into
 * Settings on each device. The token lives in that browser's localStorage only.
 * Sync = pull remote history, merge (append-only union of reviews and of status changes),
 * push if remote was missing entries.
 */
import type { History } from './storage'
import { mergeLogs, parseHistory, serializeHistory } from './storage'

const API = 'https://api.github.com'
const FILE_NAME = 'interview-flashcard-history.json'
const DESCRIPTION = 'interview-flashcard review history (managed by the app)'

export class SyncError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message)
  }
}

async function gh<T>(token: string, url: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(url.startsWith('http') ? url : API + url, {
    ...init,
    headers: {
      Accept: 'application/vnd.github+json',
      Authorization: `Bearer ${token}`,
      'X-GitHub-Api-Version': '2022-11-28',
      ...(init.body ? { 'Content-Type': 'application/json' } : {}),
    },
  })
  if (res.status === 401) throw new SyncError('GitHub rejected the token (401). Check it has the "gist" scope.')
  if (!res.ok) throw new SyncError(`GitHub API ${res.status}: ${await res.text().catch(() => '')}`, res.status)
  return res.json() as Promise<T>
}

interface GistFile {
  content?: string
  truncated?: boolean
  raw_url?: string
}
interface Gist {
  id: string
  description: string | null
  files: Record<string, GistFile>
}

/** Find the app's gist for this token's account, or create it. */
export async function findOrCreateGist(token: string): Promise<string> {
  for (let page = 1; page <= 10; page++) {
    const gists = await gh<Gist[]>(token, `/gists?per_page=100&page=${page}`)
    const hit = gists.find((g) => FILE_NAME in g.files)
    if (hit) return hit.id
    if (gists.length < 100) break
  }
  const created = await gh<Gist>(token, '/gists', {
    method: 'POST',
    body: JSON.stringify({
      description: DESCRIPTION,
      public: false,
      files: { [FILE_NAME]: { content: serializeHistory({ log: [], status: [] }) } },
    }),
  })
  return created.id
}

const EMPTY: History = { log: [], status: [] }

async function pull(token: string, gistId: string): Promise<History> {
  const gist = await gh<Gist>(token, `/gists/${gistId}`)
  const file = gist.files[FILE_NAME]
  if (!file) return EMPTY
  let text = file.content ?? ''
  if (file.truncated && file.raw_url) {
    const res = await fetch(file.raw_url)
    if (!res.ok) throw new SyncError(`Could not download history (${res.status})`)
    text = await res.text()
  }
  return text.trim() ? parseHistory(text) : EMPTY
}

async function push(token: string, gistId: string, history: History): Promise<void> {
  await gh(token, `/gists/${gistId}`, {
    method: 'PATCH',
    body: JSON.stringify({ files: { [FILE_NAME]: { content: serializeHistory(history) } } }),
  })
}

export interface SyncResult extends History {
  gistId: string
  pulled: number
  pushed: number
}

const size = (h: History) => h.log.length + h.status.length

export async function sync(token: string, gistId: string | undefined, local: History): Promise<SyncResult> {
  let id = gistId ?? (await findOrCreateGist(token))
  let remote: History
  try {
    remote = await pull(token, id)
  } catch (e) {
    // The remembered gist was deleted (or belongs to another account): find/create again.
    if (!(e instanceof SyncError && e.status === 404 && gistId)) throw e
    id = await findOrCreateGist(token)
    remote = await pull(token, id)
  }
  const merged: History = { log: mergeLogs(local.log, remote.log), status: mergeLogs(local.status, remote.status) }
  const pulled = size(merged) - size(local)
  const pushed = size(merged) - size(remote)
  if (pushed > 0) await push(token, id, merged)
  return { ...merged, gistId: id, pulled, pushed }
}
