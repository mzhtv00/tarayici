import { useEffect, useState } from 'react'
import { ScanLine, FileText, Box, Camera, ArrowUpRight, AlertCircle, ChevronRight, Upload, X, QrCode } from 'lucide-react'
import { QRCodeSVG } from 'qrcode.react'
import { API, capture, compact, newer, request, sessionPath, type Kind, type Session } from './scans'
import { ObjectPanel } from './ObjectPanel'
import { DocumentReview } from './DocumentReview'
import { CapturePage } from './CapturePage'

function newId() {
  if (crypto.randomUUID) return crypto.randomUUID()
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 15) | 64
  bytes[8] = (bytes[8] & 63) | 128
  const hex = Array.from(bytes, x => x.toString(16).padStart(2, '0')).join('')
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-')
}

const loopback = ['localhost', '127.0.0.1', '0.0.0.0', '[::1]']
const originKey = 'tarayici-phone-origin'

function webOrigin(value: string) {
  try {
    const url = new URL(value)
    return ['http:', 'https:'].includes(url.protocol) ? url.origin : ''
  } catch { return '' }
}

function savedOrigin() {
  try { return webOrigin(localStorage.getItem(originKey) ?? '') } catch { return '' }
}

function App() {
  const [session, setSession] = useState<Session | null>(null)
  const [kind, setKind] = useState<Kind>('document')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [files, setFiles] = useState<File[]>([])
  const [uploaded, setUploaded] = useState(0)
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [phoneOrigin, setPhoneOrigin] = useState(savedOrigin)
  const [address, setAddress] = useState('')
  const [addressError, setAddressError] = useState('')
  useEffect(() => {
    let active = true
    let timer = 0
    // The page can load before the API is up. Ask until it answers once.
    const load = async () => {
      try {
        const health = await (await request(API + '/health', {}, 6000)).json()
        const origin = webOrigin(health.phoneOrigin ?? '')
        if (active && origin) setPhoneOrigin(origin)
      } catch {
        if (active) timer = window.setTimeout(load, 2000)
      }
    }
    void load()
    return () => { active = false; window.clearTimeout(timer) }
  }, [])
  const id = session?.id

  useEffect(() => {
    let active = true
    let timer = 0
    const check = async () => {
      try {
        const response = await request(id ? sessionPath(id) : API + '/health', {}, 6000)
        const data = await response.json()
        if (!active) return
        if (id) setSession(newer(data))
        setApiOnline(true)
      } catch {
        if (active) setApiOnline(false)
      } finally {
        if (active) timer = window.setTimeout(check, document.hidden ? 8000 : id ? 1100 : 4000)
      }
    }
    void check()
    return () => { active = false; window.clearTimeout(timer) }
  }, [id])

  useEffect(() => {
    const previous = location.hash.slice(1)
    if (!/^[0-9a-f-]{36}$/i.test(previous)) return
    let active = true
    setBusy(true)
    request(sessionPath(previous)).then(r => r.json()).then((s: Session) => {
      if (active) { setKind(s.kind); setSession(s) }
    }).catch(e => { if (active) setError(e.message) })
      .finally(() => { if (active) setBusy(false) })
    return () => { active = false }
  }, [])

  async function start() {
    setBusy(true)
    setError('')
    try {
      const r = await request(API + '/sessions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: newId(), kind }),
      })
      const s: Session = await r.json()
      setSession(s)
      setFiles([])
      history.replaceState(null, '', '/#' + s.id)
    } catch (e) { setError((e as Error).message) }
    finally { setBusy(false) }
  }

  async function upload() {
    if (!files.length || !session) return
    setBusy(true)
    setUploaded(0)
    setError('')
    const failed = new Map<number, string>()
    let cursor = 0
    const worker = async () => {
      while (cursor < files.length) {
        const i = cursor++
        const file = files[i]
        try {
          const photo = session.kind === 'object' ? await compact(file) : file
          setSession(newer(await capture(session.id, photo)))
          setUploaded(count => count + 1)
        } catch (e) {
          failed.set(i, file.name + ' · ' + (e as Error).message)
          if (session.kind === 'document') break
        }
      }
    }
    await Promise.all(Array.from({ length: session.kind === 'object' ? 3 : 1 }, worker))
    setFiles(files.filter((_, i) => failed.has(i) || i >= cursor))
    if (failed.size) setError(Array.from(failed.values())[0])
    setBusy(false)
  }

  function saveAddress() {
    const text = address.trim()
    const typed = webOrigin(/^https?:\/\//i.test(text) ? text : 'http://' + text)
    if (!typed || loopback.includes(new URL(typed).hostname)) {
      setAddressError('Bilgisayarın ağ adresini yaz. Örnek 192.168.1.20')
      return
    }
    const url = new URL(typed)
    // An IP without a port means this same server, reached over the network.
    if (url.protocol === 'http:' && !url.port && !/:\d+\/?$/.test(text)) url.port = location.port
    try { localStorage.setItem(originKey, url.origin) } catch { /* Private mode: keep it for this page. */ }
    setAddressError('')
    setPhoneOrigin(url.origin)
  }

  const origin = !loopback.includes(location.hostname) ? location.origin
    : import.meta.env.VITE_PUBLIC_APP_URL || phoneOrigin || location.origin
  const phoneUrl = session ? origin + '/capture/' + session.id : ''
  const localOnly = loopback.includes(new URL(origin, location.href).hostname)

  return <main className="shell">
    <header className="topbar">
      <a className="brand" href="/"><span className="brand-mark"><ScanLine size={17}/></span> tarayıcı<span className="brand-period">.</span></a>
      <div className="top-status"><span className={'status-dot ' + (apiOnline ? 'online' : apiOnline === false ? 'offline' : '')}/>
        {apiOnline ? 'Sunucu bağlı' : apiOnline === false ? 'Bağlantı bekleniyor' : 'Bağlanıyor'}
      </div>
    </header>
    {!session && <section className="hero">
      <div className="eyebrow"><span/> DİJİTAL TARAMA STÜDYOSU</div>
      <h1>Tara ve<br/><em>Dönüştür.</em></h1>
        <p className="hero-copy">Belgedeki metni çıkar veya objenin fotoğraflarından bir STL modeli oluştur.</p>
    </section>}
    {session && <h1 className="scan-title">{session.kind === 'object' ? '3D obje taraması' : 'Belge taraması'}</h1>}
    {error && <div role="alert" className="error-banner"><AlertCircle size={17}/>{error}<button onClick={() => setError('')} aria-label="Kapat"><X size={15}/></button></div>}
    <section className="workspace">
      <div className="mode-column">
        <div className="section-label">01 <span>NE TARAMAK İSTİYORSUN?</span></div>
        <button className={'mode-card ' + (kind === 'document' ? 'selected' : '')} onClick={() => setKind('document')}>
          <span className="mode-icon doc"><FileText size={20}/></span>
          <span className="mode-text"><b>Belge tara</b><small>Görüntü PDF’i veya düzenlenebilir metin</small></span><span className="radio"/>
        </button>
        <button className={'mode-card ' + (kind === 'object' ? 'selected' : '')} onClick={() => setKind('object')}>
          <span className="mode-icon obj"><Box size={20}/></span>
          <span className="mode-text"><b>3D obje tara</b><small>Çok açılı derinlik taraması ve STL</small></span><span className="radio"/>
        </button>
        <div className="hint"><span className="hint-line"/><span>{kind === 'object' ? 'Işığı ve odağı sabit tut. Nesnenin çevresinde farklı yüksekliklerden, birbirine yakın açılarla çek.' : 'Belgeyi düz bir zemine koyup köşelerin tamamını göster.'}</span></div>
        <button className="primary" disabled={busy || (!session && apiOnline === false)} onClick={start}>
          <ScanLine size={17}/>{session ? 'Yeni oturum başlat' : 'Tarama oturumu başlat'}<ArrowUpRight size={16}/>
        </button>
      </div>
      <div className="capture-column">
        <div className="section-label">02 <span>TELEFONUNU BAĞLA</span></div>
        <div className={'phone-panel ' + (session ? 'active' : '')}>
          {session && localOnly ? <>
            <QrCode size={38} aria-hidden="true"/>
            <b className="qr-title">Bu adres yalnızca bu cihazda çalışır</b>
            <p className="qr-sub">QR kod için bilgisayarın Wi-Fi IP adresini yaz. Windows’ta PowerShell’de ipconfig komutu gösterir.</p>
            <form className="address-form" onSubmit={e => { e.preventDefault(); saveAddress() }}>
              <input aria-label="Bilgisayarın Wi-Fi IP adresi" aria-describedby="address-error" placeholder="192.168.1.20"
                value={address} onChange={e => { setAddress(e.target.value); setAddressError('') }}/>
              <button className="filter">QR göster</button>
            </form>
            <p id="address-error" className="qr-sub" aria-live="polite">{addressError}</p>
            <a className="session-code" href={'/capture/' + session.id} target="_blank" rel="noreferrer">Bu cihazda kamerayı aç ↗</a>
          </> : session ? <>
            <div className="qr-wrap"><QRCodeSVG value={phoneUrl} size={168} level="M" marginSize={4}/></div>
            <b className="qr-title">Kameranı bağla</b>
            <p className="qr-sub">{phoneUrl.startsWith('https:') ? 'Telefon kameranla okut' : 'Aynı Wi-Fi ağına bağlanıp kodu okut. Fotoğraf çekebilir veya yükleyebilirsin. Canlı tarama için HTTPS gerekir.'}</p>
            <span className="qr-sub">{origin}</span>
            <a className="session-code" href={'/capture/' + session.id} target="_blank" rel="noreferrer">Bu cihazda kamerayı aç ↗</a>
          </> : <>
            <div className="qr-placeholder"><QrCode size={42} strokeWidth={1.2}/></div>
            <b className="qr-title">Telefonla devam et</b>
            <span className="qr-sub">Oturum başlatınca QR kod burada görünür</span>
          </>}
        </div>
      </div>
    </section>
    {session && <section className="result-panel">
      <div>
        <div className="section-label">03 <span>{session.kind === 'object' ? 'OBJE FOTOĞRAFLARI' : 'BELGE SAYFALARI'}</span></div>
        <p aria-live="polite">{session.kind === 'object' ? session.captures + ' fotoğraf · ' + (session.captures - session.usable) + ' ön kontrol uyarısı' : session.captures + ' sayfa'}</p>
      </div>
      {session.kind === 'document' &&
        <DocumentReview key={session.id} id={session.id} count={session.captures} uploading={busy} revision={session.revision ?? 0}/>}
      <label className="upload-button"><Upload size={16}/> Görsel seç
        <input type="file" accept="image/jpeg,image/png,image/webp" multiple disabled={busy}
          onChange={e => { setFiles(Array.from(e.target.files ?? [])); e.target.value = '' }}/>
      </label>
      {files.length > 0 && <div className="file-row">
        <span>{busy ? uploaded + ' / ' + files.length + ' yüklendi' : files.length + ' görsel seçildi'}</span>
        <button className="small-action" disabled={busy} onClick={upload}>{busy ? 'Yükleniyor…' : 'Yükle'}</button>
      </div>}
    </section>}
    {session?.kind === 'object' && <ObjectPanel key={session.id} session={session} uploading={busy}/>}
    <footer><span>Tarayıcı <span className="brand-period">●</span> 2026</span><span>Görüntüler sunucunda işlenir</span></footer>
    {session && <a className="mobile-link" href={'/capture/' + session.id}><Camera size={17}/> Telefon sayfasını bu cihazda aç <ChevronRight size={16}/></a>}
  </main>
}

export default function Route() {
  return window.location.pathname.startsWith('/capture/') ? <CapturePage/> : <App/>
}
