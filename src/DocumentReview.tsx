import { useState } from 'react'
import { request, sessionPath } from './scans'

type Page = { text: string; angle: number; kind: string; engine: string; uncertain: string[]; review: boolean; original?: string; warnings?: string[] }
type Result = { token: string; pages: Page[] }

export function DocumentReview({ id }: { id: string }) {
  const [mode, setMode] = useState('auto')
  const [result, setResult] = useState<Result>()
  const [draft, setDraft] = useState<string[]>([])
  const [editing, setEditing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const path = sessionPath(id)
  async function read(save = false) {
    setBusy(true)
    setError('')
    try {
      const response = await request(path + '/ocr?mode=' + mode, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: save ? JSON.stringify({ token: result?.token, pages: draft }) : undefined,
      }, 600000)
      const next: Result = await response.json()
      setResult(next)
      setDraft(next.pages.map(page => page.text))
      setEditing(false)
    } catch (e) { setError((e as Error).message) }
    finally { setBusy(false) }
  }
  return <div className="document-review">
    <div className="reading-actions">
      <select aria-label="Okuma yöntemi" value={mode} disabled={busy || editing}
        onChange={e => { setMode(e.target.value); setResult(undefined); setError('') }}>
        <option value="auto">Otomatik algıla</option>
        <option value="vision">El yazısı ve kod</option>
        <option value="print">Basılı metin</option>
      </select>
      {!editing && <button className="primary" disabled={busy} onClick={() => read()}>
        {busy ? 'Okunuyor…' : 'Metni tanı ve incele'}</button>}
    </div>
    {busy && <p role="status">El yazısı ve kodların yerel modelle okunması birkaç dakika sürebilir.</p>}
    {error && <p role="alert">{error}</p>}
    {result?.pages.map((page, i) => {
      const weak = new Set(page.uncertain)
      return <div key={i}>
        <p>Sayfa {i+1} · {page.kind} · {page.engine} · {page.angle}° döndürüldü</p>
        {page.warnings?.map(message => <p role="alert" key={message}>{message}</p>)}
        {page.original && page.original !== page.text && <details>
          <summary>{page.engine === 'Ollama' ? 'Otomatik düzeltmeler uygulandı' : 'Metin düzenlendi'} · İlk okumayı göster</summary>
          <pre>{page.original}</pre>
        </details>}
        {page.review && <p>Sarı işaretli kelimeleri ve kod işaretlerini kontrol et. Başka hatalar da olabilir.</p>}
        {editing ? <textarea aria-label={'Sayfa ' + (i+1)} spellCheck={false} disabled={busy} value={draft[i]}
          onChange={e => setDraft(draft.map((t, j) => i === j ? e.target.value : t))}/> :
          <pre>{page.text.split(/(\s+)/).map((word, j) => weak.has(word) ? <mark key={j}>{word}</mark> : word)}</pre>}
      </div>
    })}
    {result && !busy && <div className="reading-actions">
      {editing ? <>
        <button className="primary" onClick={() => read(true)}>Kaydet ve çıktıları güncelle</button>
        <button className="filter" onClick={() => { setDraft(result.pages.map(p => p.text)); setEditing(false) }}>Vazgeç</button>
      </> : <>
        <button className="filter" onClick={() => setEditing(true)}>Metni düzelt</button>
        {['pdf', 'docx', 'text'].map((kind, i) => <a key={kind} className="upload-button"
          href={path + '/' + kind + '?v=' + result.token}>{['PDF', 'Word', 'TXT'][i]} indir</a>)}
      </>}
    </div>}
  </div>
}
