# Guarda la API key de xAI (Grok) solo en esta laptop. Nunca la subas al repositorio.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\guardar_grok_key.ps1
$dir = Join-Path $HOME ".millennium"
New-Item -ItemType Directory -Force $dir | Out-Null
$s = Read-Host "Pega tu API key de xAI (no se mostrara)" -AsSecureString
$k = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)).Trim()
if ($k.Length -lt 20) { Write-Host "La key parece incompleta. No se guardo nada."; exit 1 }
Set-Content -Path (Join-Path $dir "grok_key") -Value $k -NoNewline -Encoding ascii
$k = $null
Write-Host "API key de Grok guardada en $dir (largo verificado)."
