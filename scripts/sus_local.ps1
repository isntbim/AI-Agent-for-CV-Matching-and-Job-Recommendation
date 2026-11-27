# SUS survey on this Windows PC: Ollama (GPU) + API (uvicorn) + web UI (Next.js) + a public Cloudflare quick tunnel.
#   pwsh scripts/sus_local.ps1          start everything, print the public link
#   pwsh scripts/sus_local.ps1 -Stop    stop what this script started
# API and UI listen on 127.0.0.1 only; the tunnel exposes the UI (and the /api/* it proxies). No password (user choice
# 2026-11-27): anyone with the link can use it. Logs and PIDs: output/sus_local/.
param([switch]$Stop, [switch]$SkipBuild)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Run = Join-Path $Root "output/sus_local"
New-Item -ItemType Directory -Force $Run | Out-Null
$PidFile = Join-Path $Run "pids.txt"

if ($Stop) {
    if (Test-Path $PidFile) {
        Get-Content $PidFile | ForEach-Object { taskkill /PID $_ /T /F 2>$null | Out-Null }
        Remove-Item $PidFile
    }
    "stopped (Ollama left running)"; return
}

function Wait-Url($url, $what, $seconds) {
    $t = 0
    while ($t -lt $seconds) {
        try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 3 | Out-Null; "$what is up"; return } catch { Start-Sleep 3; $t += 3 }
    }
    throw "$what did not come up within $seconds s (see $Run)"
}

# 1. Ollama: one slot so qwen-v4 and the embedder stay co-resident on the 12 GB GPU
try { Invoke-WebRequest http://127.0.0.1:11434/api/version -UseBasicParsing -TimeoutSec 2 | Out-Null; "Ollama already running" }
catch {
    $env:OLLAMA_NUM_PARALLEL = "1"; $env:OLLAMA_HOST = "127.0.0.1:11434"
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden -RedirectStandardError (Join-Path $Run "ollama.log") | Out-Null
    Wait-Url http://127.0.0.1:11434/api/version "Ollama" 60
}

# 2. API: the Azure DSNs come from docker/.env (values never printed); Ollama is local, so no Runpod key
foreach ($line in Get-Content (Join-Path $Root "docker/.env")) {
    if ($line -match '^(VECTOR_DSN|HISTORY_DSN)=(.+)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
$env:OLLAMA_URL = "http://127.0.0.1:11434"; Remove-Item env:OLLAMA_API_KEY -ErrorAction SilentlyContinue
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_OFFLINE = "1"
$api = Start-Process (Join-Path $Root ".venv/Scripts/python.exe") -ArgumentList "-m", "uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $Run "api.log") -RedirectStandardError (Join-Path $Run "api.err") -PassThru
$api.Id | Out-File $PidFile
Wait-Url http://127.0.0.1:8000/api/health "API" 300

# 3. Web UI: production build (dev mode is slow for several users)
$fe = Join-Path $Root "frontend"
$env:API_INTERNAL_URL = "http://127.0.0.1:8000"
# the browser must call /api on the same origin (the tunnel), not 127.0.0.1:8000 = the visitor's own PC.
# An empty env var cannot be set from PowerShell, so it goes in .env.production.local (read only by next build).
"NEXT_PUBLIC_API_URL=" | Out-File -Encoding ascii (Join-Path $fe ".env.production.local")
if (-not $SkipBuild) { Push-Location $fe; npm run build *> (Join-Path $Run "frontend_build.log"); if ($LASTEXITCODE) { Pop-Location; throw "frontend build failed (see frontend_build.log)" }; Pop-Location }
$web = Start-Process "cmd.exe" -ArgumentList "/c", "npx next start -p 3000 -H 127.0.0.1" -WorkingDirectory $fe -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $Run "frontend.log") -RedirectStandardError (Join-Path $Run "frontend.err") -PassThru
$web.Id | Out-File $PidFile -Append
Wait-Url http://127.0.0.1:3000 "Web UI" 120

# 4. Public link: Cloudflare quick tunnel (no account; a new random URL on every start)
$cf = Start-Process "C:\Program Files (x86)\cloudflared\cloudflared.exe" -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:3000" `
    -WindowStyle Hidden -RedirectStandardError (Join-Path $Run "tunnel.log") -PassThru
$cf.Id | Out-File $PidFile -Append
$t = 0
while ($t -lt 60) {
    $m = Select-String -Path (Join-Path $Run "tunnel.log") -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($m) { "PUBLIC LINK: " + $m.Matches[0].Value; return }
    Start-Sleep 2; $t += 2
}
throw "no tunnel URL after 60 s (see tunnel.log)"
