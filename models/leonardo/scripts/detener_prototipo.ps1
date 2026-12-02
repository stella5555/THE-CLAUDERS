# Detiene el prototipo: tunel (cloudflared), app (Streamlit) e IA local (Ollama).
# Solo cierra esos procesos: no toca otros programas de Python.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\detener_prototipo.ps1
$n = 0
Get-Process cloudflared, ollama -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force; $n++ }
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match "streamlit" } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force; $n++ }
if ($n) { Write-Host "Prototipo detenido ($n procesos cerrados)." } else { Write-Host "El prototipo no estaba corriendo." }
