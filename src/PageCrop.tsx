import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, RotateCcw, RotateCw, Check } from 'lucide-react'
import { request, sessionPath } from './scans'

type Point = [number, number]
type Crop = { corners: Point[] | null; turns: number | null }
type Info = { automatic: Point[]; detected: boolean; autoTurns: number; saved: Crop | null; revision: number }
type Props = {
  id: string; count: number; revision: number
  onSaved: (revision: number) => void; onDirty: (dirty: boolean) => void
}
const automatic: Crop = { corners: null, turns: null }
const full: Point[] = [[0,0],[1,0],[1,1],[0,1]]
const clamp = (n: number) => Math.min(1, Math.max(0, n))
const directions: Record<string, Point> = { ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,-1], ArrowDown: [0,1] }
const json = (method: string, body: string) => ({ method, headers: { 'Content-Type': 'application/json' }, body })

export function PageCrop({ id, count, revision, onSaved, onDirty }: Props) {
  const [selected, select] = useState<number>()
  const page = selected ?? count
  const path = sessionPath(id) + '/pages/' + page
  const [loaded, setInfo] = useState<Info & { path: string }>()
  const info = loaded?.path === path ? loaded : undefined
  const [draft, setDraft] = useState<Crop>()
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [preview, setPreview] = useState('')
  const [previewError, setPreviewError] = useState('')
  const [ready, setReady] = useState(false)
  const [notice, setNotice] = useState('')
  const crop = draft ?? info?.saved ?? automatic
  const body = JSON.stringify({ ...crop, revision: info?.revision })
  const dirty = !!draft
  const stale = dirty && info && revision > info.revision

  useEffect(() => {
    if (dirty || (info && info.revision >= revision)) return
    let active = true
    setNotice('')
    setError('')
    request(path + '/crop').then(r => r.json()).then(data => {
      if (active) setInfo({ ...data, path })
    }).catch(e => { if (active) setError(e.message) })
    return () => { active = false }
  }, [path, revision, retry, dirty, info])

  useEffect(() => {
    setReady(false)
    setPreviewError('')
    if (!info) return
    let active = true
    let url = ''
    const timer = window.setTimeout(async () => {
      try {
        const response = await request(path + '/preview', json('POST', body))
        const blob = await response.blob()
        if (!active) return
        url = URL.createObjectURL(blob)
        setPreview(url)
        setReady(true)
      } catch (e) { if (active) setPreviewError((e as Error).message) }
    }, 220)
    return () => {
      active = false
      window.clearTimeout(timer)
      if (url) URL.revokeObjectURL(url)
    }
  }, [path, body, info, retry])

  const again = <button className="filter" onClick={() => setRetry(n => n+1)}>Tekrar dene</button>
  if (!info) return <p role="status">{error || 'Sayfa kenarları algılanıyor…'} {error && again}</p>
  const points = crop.corners ?? info.automatic
  const turns = crop.turns ?? info.autoTurns
  function edit(next?: Crop) {
    if (saving) return
    setNotice('')
    select(page)
    setError('')
    const changed = next && JSON.stringify(next) !== JSON.stringify(info?.saved ?? automatic)
    setDraft(changed ? next : undefined)
    onDirty(!!changed)
  }
  function move(index: number, x: number, y: number) {
    const corners = points.slice()
    corners[index] = [clamp(x),clamp(y)]
    if (corners.every(([ax,ay], i) => {
      const [bx,by] = corners[(i+1)%4], [cx,cy] = corners[(i+2)%4]
      return (bx-ax)*(cy-ay) > (by-ay)*(cx-ax)
    })) edit({ corners, turns })
  }
  async function save() {
    setSaving(true)
    try {
      const result = await request(path + '/crop', json('PUT', body))
      const savedRevision = (await result.json()).revision
      setInfo(current => current && { ...current, saved: crop, revision: savedRevision })
      onSaved(savedRevision)
      setNotice(page + '. sayfanın ayarları kaydedildi.')
      setDraft(undefined)
      onDirty(false)
    } catch (e) { setError((e as Error).message) }
    finally { setSaving(false) }
  }
  return <section className="page-crop" aria-label="Sayfa düzenleme">
    <div className="crop-row">
      <strong>Kenarları kontrol et</strong>
      <div className="crop-row">
        {count > 1 && <button className="filter" aria-label="Önceki sayfa" disabled={dirty || page === 1} onClick={() => select(page-1)}><ChevronLeft size={16}/></button>}
        <span>Sayfa {page} / {count}</span>
        {count > 1 && <button className="filter" aria-label="Sonraki sayfa" disabled={dirty || page === count} onClick={() => select(page+1)}><ChevronRight size={16}/></button>}
      </div>
    </div>
    <p>{!info.detected && !crop.corners && 'Kenarlar bulunamadı. '}Köşeleri sürükle veya ok tuşlarıyla ayarla.</p>
    <div className="crop-grid">
      <div className="crop-pane">
        <div className="crop-photo">
          <img src={path} alt="Orijinal sayfa" draggable={false}/>
          <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
            <path fillRule="evenodd" fill="#08141199" d={'M0 0H1V1H0Z M'+points.join(' L')+'Z'}/>
            <polygon points={points.join(' ')} fill="none" stroke="#bdff60" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
          </svg>
          {points.map(([x,y],i) => <button key={i} className="crop-dot" disabled={saving}
            aria-label={['Sol üst','Sağ üst','Sağ alt','Sol alt'][i]+' köşe'}
            style={{ left: x*100+'%', top: y*100+'%' }}
            onPointerDown={e => e.currentTarget.setPointerCapture(e.pointerId)}
            onPointerMove={e => {
              if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
              const box = e.currentTarget.parentElement!.getBoundingClientRect()
              move(i, (e.clientX-box.left)/box.width, (e.clientY-box.top)/box.height)
            }}
            onKeyDown={e => {
              const delta = directions[e.key]
              if (!delta) return
              e.preventDefault()
              const step = e.shiftKey ? .02 : .002
              move(i, x+delta[0]*step, y+delta[1]*step)
            }}/>)}
        </div>
      </div>
      <div className="crop-pane" aria-live="polite">
        {ready ? <img src={preview} alt="Siyah-beyaz çıktı önizlemesi"/> :
          previewError ? <p>{previewError} {again}</p> : 'Önizleme hazırlanıyor…'}
      </div>
    </div>
    <div className="crop-row">
      <button className="filter" disabled={saving} onClick={() => edit(automatic)}>Otomatiğe dön</button>
      <button className="filter" disabled={saving} onClick={() => edit({corners: full, turns})}>Tüm fotoğraf</button>
      <button className="filter" disabled={saving} onClick={() => edit({...crop, turns:(turns+3)%4})}><RotateCcw size={16}/>Sola 90°</button>
      <button className="filter" disabled={saving} onClick={() => edit({...crop, turns:(turns+1)%4})}><RotateCw size={16}/>Sağa 90°</button>
    </div>
    {dirty && <>
      <p role="status">{stale ? 'Başka bir cihazda değişiklik yapıldı. Güncel sayfayı almak için vazgeç.' :
        'Devam etmek için değişiklikleri uygula veya vazgeç. Uygularsan önceki metin ve düzenlemeler sıfırlanır.'}</p>
      <div className="crop-row">
        <button className="primary" disabled={saving || !ready || stale} onClick={save}><Check size={16}/>{saving ? 'Kaydediliyor…' : 'Uygula'}</button>
        <button className="filter" disabled={saving} onClick={() => edit()}>Vazgeç</button>
      </div>
    </>}
    {notice && !dirty && <p role="status">{notice}</p>}
    {error && <p role="alert">{error}</p>}
  </section>
}
