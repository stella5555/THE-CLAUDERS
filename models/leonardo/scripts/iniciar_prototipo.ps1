# Levanta el prototipo completo: IA local (Ollama), app (Streamlit) y tunel publico (Cloudflare).
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\iniciar_prototipo.ps1
$raiz = Split-Path $PSScriptRoot -Parent
$herr = "D:\Hackaton_herramientas"
$log = Join-Path $raiz "data"

$env:OLLAMA_MODELS = "$herr\ollama\models"
$env:OLLAMA_HOST = "127.0.0.1:11434"
Start-Process -WindowStyle Hidden -FilePath "$herr\ollama\ollama.exe" -ArgumentList "serve" `
  -RedirectStandardError "$log\ollama.log" -RedirectStandardOutput "$log\ollama.out.log"

Start-Process -WindowStyle Hidden -WorkingDirectory $raiz -FilePath "python" -ArgumentList "-m streamlit run src/app_simple.py" `
  -RedirectStandardError "$log\streamlit.err.log" -RedirectStandardOutput "$log\streamlit.log"

Start-Process -WindowStyle Hidden -FilePath "$herr\cloudflared.exe" -ArgumentList "tunnel --no-autoupdate --url http://127.0.0.1:8501" `
  -RedirectStandardError "$log\tunel.log" -RedirectStandardOutput "$log\tunel.out.log"

Write-Host "Esperando el link del tunel..."
for ($i = 0; $i -lt 60; $i++) {
  Start-Sleep 1
  $url = Select-String -Path "$log\tunel.log" -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($url) { break }
}
if ($url) { Write-Host "Prototipo en linea: $($url.Matches[0].Value)" } else { Write-Host "No aparecio el link; revisa data\tunel.log" }
Write-Host "Para apagar todo: Stop-Process -Name ollama,cloudflared,python"
