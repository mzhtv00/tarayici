import { request } from './scans'

export type Target = {
  token: string
  number: number
  face: number
  uv: [number, number]
  radius: number
  busy?: boolean
  shots: number
}

export async function retake(path: string, target: Target, photo: Blob) {
  const form = new FormData()
  form.append('file', photo, 'region.jpg')
  await request(path + '/target/' + target.token, { method: 'POST', body: form }, 60000)
}

export function Region({ path, target }: { path: string; target: Target }) {
  return <div className="region-guide">
    <div className="region-ref">
      <img src={path.replace(/\/reconstruction$/, '') + '/views/' + target.number + '/image'} alt="Seçilen bölgenin referans fotoğrafı"/>
      <i style={{ left: target.uv[0] * 100 + '%', top: target.uv[1] * 100 + '%' }}/>
    </div>
    <div><strong>{target.busy ? 'Bölge eşleştiriliyor…' : target.shots ? target.shots + ' çekim uygulandı' : 'Bölge seçildi'}</strong>
      <p>Halkadaki alanı ve çevresini kadraja al. Örnekteki açıdan biraz yana geçip çek. Her çekimde açıyı değiştir.</p>
    </div>
  </div>
}
