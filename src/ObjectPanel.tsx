import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Box, Download, Pencil, RotateCw, ScanLine, Sparkles } from 'lucide-react'
import { request, sectorName, sessionPath, states, type Detection, type Session, type View } from './scans'
import { chooseViews, type Choice } from './selection'
import { MaskEditor } from './MaskEditor'
import { MultiView, useReconstruction } from './MultiView'

import AiModel from './AiModel'
const ModelPreview = lazy(() => import('./ModelPreview'))

export function Outline({ detection }: { detection: Detection }) {
  if (!detection.outline) return null
  const path = [detection.outline, ...detection.holes ?? []].map(ring => 'M' + ring.join('L') + 'Z').join(' ')
  return <svg className={'outline ' + detection.state} viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
    <path d={path} fillRule="evenodd" vectorEffect="non-scaling-stroke"/>
  </svg>
}

export function Coverage({ session }: { session: Session }) {
  if (!session.sectors.length) return <p className="scan-note">Telefonun yön bilgisi yok. Kamera konumları fotoğraflardan tahmin edilir.</p>
  return <div className="coverage">
    <div className="progress-head"><span>KAMERA YÖNÜ</span><b>{session.sectors.length}/24</b></div>
    <div className="coverage-grid">
      {Array.from({ length: 24 }, (_, i) => <span key={i} className={session.sectors.includes(String(i)) ? 'covered' : ''}
        title={sectorName(i)}/>)}
    </div>
    <small>Yönler ilk çekime göre tahmin edilir. STL için tüm açıları doldurman gerekmez.</small>
  </div>
}

const slots = ['Üstten', 'Yandan', 'Önden']
const directions = ['Ön uç aşağı baksın', 'Ön uç sağa baksın', 'İsteğe bağlı · taban altta']

function Thumbnail({ id, view, rotation = 0 }: { id: string; view: View; rotation?: number }) {
  const [width, height] = view.size
  const scale = Math.max(width, height)
  return <div className="thumb">
    <div style={{ width: 100 * width / scale + '%', height: 100 * height / scale + '%', transform: 'rotate(' + rotation * 90 + 'deg)' }}>
      <img loading="lazy" src={sessionPath(id) + '/views/' + view.number + '/image'} alt={'Kare ' + view.number}/>
      <Outline detection={view}/>
    </div>
  </div>
}

type Model = { key: string; data?: ArrayBuffer; error?: string }

function useModel(id: string, body: string, revisions: string, remember: boolean, wait: boolean) {
  const [model, setModel] = useState<Model | null>(null)
  const [attempt, setAttempt] = useState(0)
  const key = body + ':' + revisions + ':' + attempt

  useEffect(() => {
    if (!body || wait || model?.key === key) return
    let active = true
    const timer = window.setTimeout(async () => {
      try {
        const response = await request(sessionPath(id) + '/stl?remember=' + remember, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body,
        })
        const data = await response.arrayBuffer()
        if (active) setModel({ key, data })
      } catch (error) {
        if (active) setModel({ key, error: (error as Error).message })
      }
    }, 300)
    return () => { active = false; window.clearTimeout(timer) }
  }, [id, body, key, remember, wait, model?.key])

  function download() {
    if (!model?.data || model.key !== key) return
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([model.data], { type: 'model/stl' }))
    link.download = 'obje-' + id.slice(0, 8) + '.stl'
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(link.href), 10000)
  }
  return {
    data: model?.data, error: model?.key === key && model.error,
    ready: !wait && model?.key === key && !!model.data,
    retry: () => setAttempt(n => n + 1), download,
  }
}

function savedChoice(last: Session['selection']): Choice | null {
  if (!last || last.automatic) return null
  return { numbers: [last.top, last.side, last.front ?? 0], rotations: last.rotations }
}

export function ObjectPanel({ session, uploading }: { session: Session; uploading: boolean }) {
  const { id, captures, revision = 0, selection: last } = session
  const [views, setViews] = useState<View[]>([])
  const [multi, setMulti] = useState(true)
  const [ai, setAi] = useState(() => new URLSearchParams(location.search).get('model') === 'ai')
  const [fixed, setFixed] = useState(() => savedChoice(last))
  const [slot, setSlot] = useState(0)
  const [length, setLength] = useState(String(last?.length_mm ?? 100))
  const [changed, setChanged] = useState(false)
  const [editing, setEditing] = useState<{ view: View; index: number; choice: Choice } | null>(null)
  const [retry, setRetry] = useState(0)
  const [loadError, setLoadError] = useState(false)
  const [pendingOnly, setPendingOnly] = useState(false)
  const panel = useRef<HTMLElement>(null)
  const knownRevision = views.reduce((n, view) => n + (view.revision ?? 0), 0)
  const waiting = captures > views.length || revision > knownRevision
  const version = captures + '-' + Math.max(revision, knownRevision)
  const task = useReconstruction(id, version, multi && captures >= 4 && !uploading)
  const running = task.job?.state === 'running' || task.sending

  // Follow a correction made on the phone until the local user takes control.
  useEffect(() => {
    if (!last || changed || editing) return
    setFixed(savedChoice(last))
    setLength(String(last.length_mm))
  }, [last, changed, editing])

  useEffect(() => {
    if (!waiting) return
    let active = true
    let timer = 0
    const after = revision > knownRevision ? 0 : views.length
    request(sessionPath(id) + '/views?after=' + after).then(r => r.json()).then((rows: View[]) => {
      if (!active) return
      setViews(old => [...old.slice(0, after), ...rows])
      setLoadError(false)
    }).catch(() => {
      if (!active) return
      setLoadError(true)
      timer = window.setTimeout(() => setRetry(value => value + 1), 2500)
    })
    return () => { active = false; window.clearTimeout(timer) }
  }, [id, views.length, knownRevision, revision, waiting, retry])

  const choice = useMemo(() => chooseViews(views, fixed), [views, fixed])
  const { numbers: selected, rotations } = choice
  const validLength = Number(length) > 0 && Number(length) <= 5000
  const body = selected[0] && selected[1] && validLength ? JSON.stringify({
    top: selected[0], side: selected[1], front: selected[2] || null,
    rotations, length_mm: Number(length), automatic: !fixed,
  }) : ''
  const revisions = selected.map(n => views[n - 1]?.revision ?? 0).join(',')
  const model = useModel(id, body, revisions, changed, multi || uploading || waiting)

  function select(index: number, number: number, previous = choice) {
    const numbers = previous.numbers.slice()
    const turns = previous.rotations.slice()
    const other = numbers.indexOf(number)
    if (other === index) return
    if (number && other >= 0) {
      numbers[other] = numbers[index]
      turns[other] = 0
    }
    numbers[index] = number
    turns[index] = 0
    setFixed({ numbers, rotations: turns })
    setChanged(true)
    setSlot(index)
  }

  function edit(view: View) {
    const index = selected.indexOf(view.number)
    setEditing({ view, index: index >= 0 ? index : slot, choice })
  }

  function apply(view: View, index: number) {
    if (!editing) return
    setViews(old => old.map(v => v.number === view.number ? view : v))
    if (multi) {
      if (!ai && task.job?.state === 'ready') void task.command('POST')
    } else if (view.state === 'ok') {
      if (editing.choice.numbers[index] === view.number) setFixed(editing.choice)
      else select(index, view.number, editing.choice)
    } else if (editing.choice.numbers.includes(view.number)) {
      setFixed(null)
    }
    if (!multi) setChanged(true)
    setEditing(null)
    setPendingOnly(false)
    requestAnimationFrame(() => panel.current?.scrollIntoView({ block: 'start' }))
  }

  const usable = views.filter(view => view.state === 'ok')
  const segmented = views.filter(view => view.segmenter === 'birefnet' && !view.corrected).length
  const pending = views.filter(view => view.state !== 'ok' || (multi && !ai && task.job?.omitted?.includes(view.number)))
  const message = loadError ? 'Fotoğraflar yüklenemedi. Yeniden bağlanılıyor…'
    : uploading || waiting ? 'Fotoğraflar inceleniyor…'
    : !validLength ? '0’dan büyük, en fazla 5000 mm uzunluk gir.'
    : !body ? (usable.length === 1 ? 'Farklı bir açı daha gerekli. Üstten ve yandan çekim yap.' :
      captures ? 'Sınırları düzelt veya farklı açılardan yeniden çek.' : 'Üstten ve yandan birer fotoğraf çek. Model burada oluşacak.')
    : model.error || (!model.ready ? 'Model hazırlanıyor…' : '')

  return <section className="object-panel" ref={panel}>
    <div className="model-title">
      <Box size={21}/><h2>3D önizleme</h2>
      <div className="model-modes">
        <button aria-pressed={multi && !ai} onClick={() => { setAi(false); setMulti(true) }}>Tüm kareler ({captures})</button>
        <button aria-pressed={ai} onClick={() => { setAi(true); setMulti(true) }}>Dış sınır</button>
        <button aria-pressed={!multi} onClick={() => { setAi(false); setMulti(false) }}>Hızlı taslak</button>
      </div>
    </div>
    {multi && !ai && (task.job?.state === 'error' || (task.job?.weakAreaPercent ?? 0) > 80) &&
      <button className="primary" onClick={() => setAi(true)}><Sparkles size={16}/>Dış sınır modelini göster</button>}
    {ai ? <AiModel key={id + version} id={id} version={version} blocked={running || uploading || waiting}
      length={length} onLength={value => { setLength(value); setChanged(true) }}/> :
    multi ? <MultiView task={task} length={length} onLength={value => { setLength(value); setChanged(true) }}
      count={captures} waiting={uploading || waiting}/> : <>
    <div className="quick-status">
      <span>2–3 görünüşten yaklaşık şekil</span>
      {fixed ? <button className="filter" onClick={() => { setFixed(null); setChanged(true) }}><Sparkles size={15}/>Otomatik seç</button>
        : <span className="auto-label"><Sparkles size={14}/>Otomatik seçim</span>}
    </div>
    <p className="scan-note">{fixed ? 'Seçtiğin görünüşler sabit. Otomatik seçim, çizdiğin sınırları korur.' :
      'Sistem uygun kareleri seçer ve modeli hazırlar. Hatalı bir bölge görürsen ilgili fotoğrafta Düzelt’e bas.'}</p>
    <div className="model-stage">
      {model.data && body && !model.error && <Suspense fallback={<div className="model-message">Önizleme açılıyor…</div>}>
        <ModelPreview data={model.data}/>
      </Suspense>}
      {message && <div className={'model-message' + (model.data && body && !model.error ? ' updating' : '')} role="status">
        <ScanLine size={24}/>{message}
        {model.error && <button className="filter" onClick={model.retry}>Tekrar dene</button>}
      </div>}
    </div>
    <div className="model-actions">
      <label>Ön ve arka uç arası
        <input type="number" min={.1} max={5000} step="any" value={length}
          onChange={e => { setLength(e.target.value); setChanged(true) }}/>mm
      </label>
      <button className="primary" onClick={model.download} disabled={!model.ready}><Download size={16}/>STL indir</button>
    </div>
    <p className="scan-note">Ölçek için gerçek uzunluğu gir. Model, aşağıdaki siluetlerden oluşan yaklaşık bir şekildir. Gizli yüzey ayrıntıları ölçülmez.</p>
    <div className="slots">
      {slots.map((name, i) => {
        const view = views[selected[i] - 1]
        return <div className={'slot ' + (i === slot ? 'active' : '')} key={name}>
          <button className="pick" onClick={() => setSlot(i)} aria-pressed={slot === i}>
            <b>{name}</b>
            {view ? <Thumbnail id={id} view={view} rotation={rotations[i]}/> : <span className="thumb">+</span>}
          </button>
          <small>{directions[i]}</small>
          <div className="slot-actions">
            <select aria-label={name + ' fotoğraf'} value={selected[i]} onChange={e => select(i, Number(e.target.value))}>
              {(!view || i === 2) && <option value={0}>{i === 2 ? 'Yok' : 'Kare seç'}</option>}
              {usable.map(v => <option key={v.number} value={v.number}>#{v.number}</option>)}
            </select>
            <button title="90° döndür" aria-label={name + ' görünüşü döndür'} disabled={!view}
              onClick={() => {
                setFixed({ numbers: selected, rotations: rotations.map((r, j) => j === i ? (r + 1) % 4 : r) })
                setChanged(true)
              }}><RotateCw size={15}/></button>
          </div>
          <button className="edit-mask" disabled={!view} onClick={() => edit(view)} aria-label={name + ' sınırını düzelt'}>
            <Pencil size={14}/>{view?.corrected ? 'Düzenlendi' : 'Düzelt'}
          </button>
        </div>
      })}
    </div>
    </>}
    {captures > 0 && <>
      <div className="gallery-title">
        <h3>Çekimler</h3>
        <button className="filter" disabled={!pending.length && !pendingOnly} aria-pressed={pendingOnly} onClick={() => setPendingOnly(!pendingOnly)}>
          {pendingOnly ? 'Tümünü göster' : 'Kontrol et (' + pending.length + ')'}
        </button>
      </div>
      {segmented > 0 && <p className="scan-note">BiRefNet Lite · {segmented} karede nesne sınırları bu bilgisayarda ayrıldı. Gölge veya zemin çizgisi yeşil alanın içinde kalırsa Düzelt’e dokun.</p>}
      <p className="scan-note">{multi ? running ? 'Hesaplama bitince sınırları düzeltebilirsin. Yeni fotoğraf eklemek işlemi durdurur.' :
        ai ? 'Yeşil sınırları kontrol et. Düzeltmeleri bitirince dış sınır modelini yeniden oluştur.' :
        'Yeşil çizgiyi kontrol et. Düzeltme kaydedilince hazır model yenilenir.' :
        pendingOnly ? 'Turuncu karelerin sınırını elle düzelt veya yeniden çek.' :
        'Bir görünüşe, ardından kullanacağın kareye dokun. Şu an “' + slots[slot] + '” seçili.'}</p>
      <div className="gallery">
        {(pendingOnly ? pending : views).map(view => {
          const label = view.state === 'duplicate' ? '#' + view.similar + ' ile benzer' :
            view.state !== 'ok' ? states[view.state] : slots[selected.indexOf(view.number)] ??
              (view.sector === null ? 'Kullanılabilir' : sectorName(Number(view.sector)))
          return <div key={view.number} className="gallery-item">
            <button className={multi ? '' : selected.includes(view.number) ? 'assigned' : ''}
              disabled={multi ? running : view.state !== 'ok'} onClick={() => multi ? edit(view) : select(slot, view.number)}>
              <Thumbnail id={id} view={view}/>
              <span>#{view.number} · {!multi ? label : ai ? (view.state === 'ok' ? 'Hazır' : states[view.state]) : task.job?.depth?.includes(view.number) ? 'Derinlik'
                : task.job?.outlines?.includes(view.number) ? 'Yalnızca sınır' : task.job?.omitted?.includes(view.number) ?
                  'Eşleşmedi' : view.state === 'ok' ? 'Hazır' : states[view.state]}</span>
            </button>
            <button className="edit-mask" disabled={running} onClick={() => edit(view)} aria-label={'Kare ' + view.number + ' sınırını düzelt'}>
              <Pencil size={13}/>{view.corrected ? 'Düzenlendi' : 'Düzelt'}
            </button>
          </div>
        })}
      </div>
      <Coverage session={session}/>
    </>}
    {editing && <MaskEditor id={id} view={editing.view} roles={multi ? [] : slots} index={editing.index} onClose={() => setEditing(null)} onSave={apply}/>}
  </section>
}
