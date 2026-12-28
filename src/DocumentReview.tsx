import { useEffect, useState } from 'react'
import { FileImage, FileText, Download } from 'lucide-react'
import { request, sessionPath } from './scans'
import { PageCrop } from './PageCrop'

type Page = { text: string; angle: number; kind: string; engine: string; uncertain: string[]; review: boolean
  language?: string; style?: string }
type Result = { token: string; pages: Page[] }

type Props = { id: string; count: number; uploading: boolean }

export function DocumentReview({ id, count, uploading, revision }: Props & { revision: number }) {
  const [imageOnly, setImageOnly] = useState(true)
  const [dirty, setDirty] = useState(false)
  const [saved, setSaved] = useState(0)
  const version = Math.max(saved, revision)
  return <div className="document-review">
    {count > 0 && <PageCrop id={id} count={count} revision={version} onSaved={setSaved} onDirty={setDirty}/>}
    <fieldset className="export-choices">
      <legend>Belgeyi nasıl kaydetmek istiyorsun?</legend>
      <div>
        {[
          { title: 'Siyah-beyaz PDF', description: 'Sayfaları önizlemedeki gibi siyah-beyaz kaydet.', Icon: FileImage },
          { title: 'Yapay zekâ ile metne dönüştür*', description: 'Metni incele, istersen düzenle ve PDF veya Word olarak indir.', Icon: FileText },
        ].map(({ title, description, Icon }, index) =>
          <label key={title} className={'mode-card' + (imageOnly === (index === 0) ? ' selected' : '')}>
            <Icon size={21} aria-hidden="true"/>
            <span className="mode-text"><b>{title}</b><small>{description}</small></span>
            <input type="radio" name="document-format" checked={imageOnly === (index === 0)}
              aria-describedby={index === 1 ? 'ai-note' : undefined}
              onChange={() => setImageOnly(index === 0)}/>
          </label>)}
      </div>
    </fieldset>
    <p id="ai-note" className="ai-note">* Yapay zekâ ile metin tanıma %100 doğru sonuç vermeyebilir. İndirmeden önce metni orijinal belgeyle karşılaştır.</p>
    {!count ? <p>Başlamak için telefonla bir sayfa çek veya görsel yükle.</p> :
      <div hidden={dirty} key={count + '-' + version}>
        <div hidden={!imageOnly}><ImageExport id={id} uploading={uploading}/></div>
        <div hidden={imageOnly}><TextExport id={id} uploading={uploading}/></div>
      </div>}
  </div>
}

function ImageExport({ id, uploading }: Omit<Props, 'count'>) {
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  async function download() {
    setBusy(true)
    setMessage('')
    try {
      const response = await request(sessionPath(id) + '/image-pdf', {}, 180000)
      const url = URL.createObjectURL(await response.blob())
      const link = document.createElement('a')
      link.href = url
      link.download = 'belge-' + id.slice(0, 8) + '.pdf'
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 60000)
      const original = response.headers.get('X-Uncropped-Pages')
      if (original) setMessage('Kenarlar algılanamadığı için şu sayfalar tam görüntü olarak kaydedildi: ' + original)
    } catch (e) { setMessage((e as Error).message) }
    finally { setBusy(false) }
  }
  return <>
    <button className="primary" disabled={busy || uploading} onClick={download}>
      <Download size={17}/>{busy ? 'PDF hazırlanıyor…' : 'Görüntü PDF’ini indir'}
    </button>
    {message && <p role="status">{message}</p>}
  </>
}

function TextExport({ id, uploading }: Omit<Props, 'count'>) {
  const [mode, setMode] = useState('vision')
  const [result, setResult] = useState<Result>()
  const [draft, setDraft] = useState<string[]>([])
  const [editing, setEditing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const path = sessionPath(id)
  const [restoring, setRestoring] = useState(true)
  useEffect(() => {
    let active = true
    request(path + '/ocr').then(r => r.json()).then((saved: (Result & { mode: string }) | null) => {
      if (!active || !saved) return
      setMode(saved.mode)
      setResult(saved)
      setDraft(saved.pages.map(page => page.text))
    }).catch(e => { if (active) setError(e.message) })
      .finally(() => { if (active) setRestoring(false) })
    return () => { active = false }
  }, [path])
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
  if (restoring) return <p role="status">Kayıtlı metin kontrol ediliyor…</p>
  return <div>
    <div className="reading-actions">
      <select aria-label="Okuma yöntemi" value={mode} disabled={busy || editing || uploading}
        onChange={e => { setMode(e.target.value); setResult(undefined); setError('') }}>
        <option value="auto">Otomatik algıla</option>
        <option value="vision">Yapay zekâ · El yazısı ve kod</option>
        <option value="print">Basılı metin</option>
      </select>
      {!editing && <button className="primary" disabled={busy || uploading} onClick={() => read()}>
        {busy ? 'Okunuyor…' : 'Metni tanı ve incele'}</button>}
    </div>
    {busy && <p role="status">El yazısı ve kodların yerel modelle okunması birkaç dakika sürebilir.</p>}
    {error && <p role="alert">{error}</p>}
    {result?.pages.map((page, i) => {
      const weak = new Set(page.uncertain)
      return <div key={i}>
        <p>Sayfa {i+1} · {page.kind}{page.language && ' · ' + page.language}{page.style && ' · ' + page.style} · {page.engine} · {page.angle}° döndürüldü</p>
        {page.review && weak.size > 0 && <p>Sarı işaretli kelimeleri kontrol et.</p>}
        {editing ? <textarea aria-label={'Sayfa ' + (i+1)} spellCheck={false} disabled={busy} value={draft[i]}
          onChange={e => setDraft(draft.map((t, j) => i === j ? e.target.value : t))}/> :
          <pre>{page.text.split(/(\s+)/).map((word, j) => weak.has(word) ? <mark key={j}>{word}</mark> : word)}</pre>}
      </div>
    })}
    {result && !busy && <div className="reading-actions">
      {editing ? <>
        <button className="primary" disabled={uploading} onClick={() => read(true)}>Kaydet ve çıktıları güncelle</button>
        <button className="filter" onClick={() => { setDraft(result.pages.map(p => p.text)); setEditing(false) }}>Vazgeç</button>
      </> : <>
        <button className="filter" onClick={() => setEditing(true)}>Metni düzenle</button>
        {['pdf', 'docx', 'text'].map((kind, i) => <a key={kind} className="upload-button"
          href={path + '/' + kind + '?v=' + result.token}>{['PDF', 'Word (DOCX)', 'TXT'][i]} indir</a>)}
      </>}
    </div>}
  </div>
}
