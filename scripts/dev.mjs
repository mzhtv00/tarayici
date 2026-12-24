import { spawn } from 'node:child_process'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { networkInterfaces } from 'node:os'
import net from 'node:net'
import path from 'node:path'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const backend = path.join(root, 'backend')
const viteBin = path.join(root, 'node_modules', 'vite', 'bin', 'vite.js')
const healthUrl = 'http://127.0.0.1:8000/api/health'
const preferredInterface = name => /wi-?fi|wireless|wlan/i.test(name) ? 0 : /ethernet/i.test(name) ? 1 : /vmware|virtual|hyper-v|wsl|vpn|loopback/i.test(name) ? 3 : 2
const candidates = Object.entries(networkInterfaces()).flatMap(([name, addresses]) => (addresses ?? [])
  .filter(entry => entry.family === 'IPv4' && !entry.internal && !entry.address.startsWith('169.254.'))
  .map(entry => ({ address: entry.address, rank: preferredInterface(name) })))
  .sort((a, b) => a.rank - b.rank)
const lanAddress = candidates[0]?.address

async function availablePort(port) {
  return new Promise(resolve => {
    const server = net.createServer()
    server.once('error', () => resolve(false))
    server.listen(port, '0.0.0.0', () => server.close(() => resolve(true)))
  })
}
let api = null
let web = null
let stopping = false

async function apiIsUp() {
  try { return (await fetch(healthUrl, { signal: AbortSignal.timeout(700) })).ok }
  catch { return false }
}

function stop() {
  if (stopping) return
  stopping = true
  api?.kill()
  web?.kill()
}

process.once('SIGINT', stop)
process.once('SIGTERM', stop)

if (await apiIsUp()) {
  console.log('[api] Existing backend detected at http://127.0.0.1:8000')
} else {
  const python = process.env.PYTHON || 'python'
  console.log('[api] Starting FastAPI on http://127.0.0.1:8000')
  api = spawn(python, ['-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8000'], { cwd: backend, stdio: 'inherit' })
  api.on('error', error => console.error(`[api] Could not start Python: ${error.message}`))
  for (let attempt = 0; attempt < 30; attempt++) {
    if (await apiIsUp()) break
    if (api.exitCode !== null) break
    await delay(500)
  }
  if (await apiIsUp()) console.log('[api] Backend is ready')
  else console.error('[api] Backend did not become ready. Check Python and backend/requirements.txt.')
}

let port = Number(process.env.SCAN_PORT || 5173)
if (process.env.SCAN_PORT && !(await availablePort(port))) throw new Error(`Configured Vite port ${port} is already in use`)
while (!process.env.SCAN_PORT && port < 5190 && !(await availablePort(port))) port++
if (!process.env.SCAN_PORT && port === 5190) throw new Error('No available Vite port between 5173 and 5189')
const publicOrigin = process.env.SCAN_PUBLIC_URL?.replace(/\/$/, '') || (lanAddress ? `http://${lanAddress}:${port}` : `http://localhost:${port}`)
console.log(`[web] Starting Vite on port ${port}`)
console.log(`[web] Phone QR address: ${publicOrigin}${process.env.SCAN_PUBLIC_URL ? '' : ' (HTTP; live camera needs HTTPS)'}`)
web = spawn(process.execPath, [viteBin, '--host', '0.0.0.0', '--port', String(port), '--strictPort'], {
  cwd: root, stdio: 'inherit', env: { ...process.env, VITE_PUBLIC_APP_URL: publicOrigin },
})
web.on('error', error => { console.error(`[web] Could not start Vite: ${error.message}`); stop() })
web.on('exit', () => stop())
api?.on('exit', code => { if (!stopping && code !== 0) console.error(`[api] Backend stopped with exit code ${code}`) })
