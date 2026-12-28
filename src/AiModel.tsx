import { lazy, Suspense, useEffect, useState } from 'react'
import { Download, Sparkles } from 'lucide-react'
import { request, sessionPath } from './scans'

const ModelPreview = lazy(() => import('./ModelPreview'))
type Estimate = { kind: 'hull'; inspected: number; profiles: number; side: number; top: number | null
  cavity?: { view: number; heightFraction: number; widthFraction: number } | null }

export default function AiModel({ id, version, blocked, length, onLength }: {
  id: string; version: string; blocked: boolean; length: string; onLength: (value: string) => void
}) {
  const base = sessionPath(id) + '/ai-model'
  const query = '?key=' + version
  const [result, setResult] = useState<{ info: Estimate; data: ArrayBuffer }>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(true)
  const [generate, setGenerate] = useState(0)
  useEffect(() => {
    let current = true
    async function load() {
      setBusy(true)
      setError('')
      try {
        const response = await request(base + query, { method: generate ? 'POST' : 'GET' }, 480000)
        const info: Estimate | null = await response.json()
        if (!info || !current) return
        const data = await (await request(base + '/stl' + query, {}, 120000)).arrayBuffer()
        if (current) setResult({ info, data })
      } catch (e) {
        if (current) setError(e instanceof Error ? e.message : 'Model alınamadı.')
      } finally {
        if (current) setBusy(false)
      }
    }
    void load()
    return () => { current = false }
  }, [base, query, generate])
  const info = result?.info
  return <>
    <p className="scan-note">Yapay zekâ nesne sınırlarını belirlemeye yardım eder. Siluetler dış şekli verir. Dairesel açıklık ve iç taban birlikte görünüyorsa iç derinlik perspektiften tahmin edilir. Diğer boşluklar kapalı görünebilir.</p>
    {busy && <p role="status">{generate ? 'Görünüşler inceleniyor ve model oluşturuluyor…' : 'Kayıtlı model aranıyor…'}</p>}
    {error && <p role="alert">{error}</p>}
    {!busy && !result && <button className="primary" disabled={blocked} onClick={() => setGenerate(n => n + 1)}>
      <Sparkles size={16}/>{blocked ? 'İşlem sürüyor…' : 'Dış sınır modelini oluştur'}
    </button>}
    {result && info && <>
      <div className="model-stage"><Suspense fallback="Model açılıyor…"><ModelPreview data={result.data}/></Suspense></div>
      <p className="scan-note">{info.inspected} kare incelendi · {info.profiles} profilden oluşturuldu · Yan #{info.side}
        {info.top && ' · Enine görünüş #' + info.top}</p>
      {info.cavity && <p className="scan-note">#{info.cavity.view} numaralı karedeki açıklık ve tabana göre iç derinlik, yüksekliğin yaklaşık %{Math.round(info.cavity.heightFraction * 100)}’i.
        {Number(length) > 0 && Number(length) <= 5000 && ' Seçilen ölçekte yaklaşık ' + (info.cavity.widthFraction * Number(length)).toLocaleString('tr-TR', { maximumFractionDigits: 1 }) + ' mm.'} Tek görüntüden hesaplandığı için kesin ölçü değildir.</p>}
      <div className="model-actions">
        <label>Model genişliği<input type="number" min={.1} max={5000} step="any" value={length} onChange={e => onLength(e.target.value)}/>mm</label>
        {Number(length) > 0 && Number(length) <= 5000 ?
          <a className="primary" href={base + '/stl' + query + '&length_mm=' + Number(length)} download><Download size={16}/>STL indir</a>
          : <span>0’dan büyük, en fazla 5000 mm gir.</span>}
      </div>
    </>}
  </>
}
