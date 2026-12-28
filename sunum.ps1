param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    docker desktop start
    if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop baslatilamadi.' }
    $compose = @('compose', '-f', 'docker-compose.yml')
    if (!$Cpu) { $compose += @('-f', 'docker-compose.gpu.yml') }
    docker @compose up -d --no-build --pull never
    if ($LASTEXITCODE -ne 0) { throw 'Yerel imaj bulunamadi veya servis acilamadi. README dosyasindaki Docker kurulumunu kontrol et.' }
    if (Get-Command ollama -ErrorAction SilentlyContinue) {
        try { Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 | Out-Null }
        catch { Start-Process -FilePath ollama -ArgumentList serve -WindowStyle Hidden }
    }
    $url = 'http://127.0.0.1:8080'
    $ok = $false
    for ($i = 0; $i -lt 30; $i++) {
        try { $ok = (Invoke-RestMethod "$url/api/health" -TimeoutSec 2).ok } catch { $ok = $false }
        if ($ok) { break }
        Start-Sleep -Seconds 1
    }
    if (!$ok) { throw 'API yanit vermedi. docker compose logs --tail 30 backend' }
    Write-Host "Uygulama hazir: $url"
    $checkModel = @'
import os, json, time, urllib.request
model = os.getenv('OCR_MODEL', 'qwen3.5:4b')
url = os.environ['OCR_OLLAMA_URL'] + '/api/tags'
for attempt in range(5):
    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            models = json.load(response)['models']
        print('OCR:', model)
        raise SystemExit(0 if any(m['name'] == model for m in models) else 1)
    except (OSError, ValueError, KeyError):
        print('Ollama bekleniyor...', flush=True)
        time.sleep(1)
raise SystemExit(1)
'@
    $checkModel | docker @compose exec -T backend python -
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Yapay zeka servisini veya modeli kontrol et. Goruntu PDF ve basili metin secenekleri kullanilabilir.' }
    if (!$Cpu) { docker @compose exec -T backend nvidia-smi --query-gpu=name --format=csv }
    Write-Host 'Canli telefon kamerasi icin uygulamayi HTTPS adresinden ac. Yerel adresi telefonda okutma.'
}
finally { Pop-Location }
