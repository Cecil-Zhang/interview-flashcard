/**
 * `npm run ids` — writes a stable {#id} onto every card heading that lacks one.
 * Uses the same derivation as the build, so existing review history keeps matching.
 */
import fs from 'node:fs'
import path from 'node:path'
import { CARDS_DIR, assignIds, listCardFiles, parseCardFile } from './content.ts'

const files = listCardFiles().map((file) => {
  const source = fs.readFileSync(path.join(CARDS_DIR, file), 'utf8')
  return { file, source, raw: parseCardFile(source, file) }
})
const { generated } = assignIds(files.map((f) => f.raw))

let total = 0
for (const f of files) {
  const mine = generated.filter((g) => g.file === f.file)
  if (!mine.length) continue
  const lines = f.source.split('\n')
  for (const g of mine) {
    lines[g.card.line] = `${lines[g.card.line].replace(/\s+$/, '')} {#${g.id}}`
    console.log(`${f.file}:${g.card.line + 1}  {#${g.id}}`)
  }
  fs.writeFileSync(path.join(CARDS_DIR, f.file), lines.join('\n'))
  total += mine.length
}
console.log(total ? `Added ${total} id(s).` : 'All cards already have ids.')
