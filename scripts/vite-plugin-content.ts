/**
 * Exposes the parsed content as `import content from 'virtual:content'`.
 * - Build: invalid content (unknown tag, missing "### Answer", duplicate id...) fails the build.
 * - Dev: edits/additions under content/ trigger a full page reload; errors show in the overlay.
 */
import path from 'node:path'
import type { Plugin } from 'vite'
import { CONTENT_DIR, loadContent } from './content.ts'

const VIRTUAL_ID = 'virtual:content'
const RESOLVED_ID = '\0' + VIRTUAL_ID

export function contentPlugin(): Plugin {
  return {
    name: 'flashcard-content',
    resolveId(id) {
      if (id === VIRTUAL_ID) return RESOLVED_ID
    },
    load(id) {
      if (id !== RESOLVED_ID) return
      const content = loadContent((msg) => this.warn(msg))
      return `export default ${JSON.stringify(content)}`
    },
    configureServer(server) {
      server.watcher.add(CONTENT_DIR)
      const onChange = (file: string) => {
        if (!path.resolve(file).startsWith(CONTENT_DIR)) return
        const mod = server.moduleGraph.getModuleById(RESOLVED_ID)
        if (mod) server.moduleGraph.invalidateModule(mod)
        server.ws.send({ type: 'full-reload' })
      }
      server.watcher.on('add', onChange)
      server.watcher.on('change', onChange)
      server.watcher.on('unlink', onChange)
    },
  }
}
