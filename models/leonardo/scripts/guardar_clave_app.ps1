# Define la contrasena del prototipo. Solo se guarda su hash SHA-256 (nunca la clave en texto).
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\guardar_clave_app.ps1
$dir = Join-Path $HOME ".millennium"
New-Item -ItemType Directory -Force $dir | Out-Null
$s = Read-Host "Contrasena para el equipo (min. 10 caracteres)" -AsSecureString
$p = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))
if ($p.Length -lt 10) { Write-Host "Muy corta. No se guardo nada."; exit 1 }
$sha = [Security.Cryptography.SHA256]::Create()
$hash = -join ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($p)) | ForEach-Object { $_.ToString("x2") })
Set-Content -Path (Join-Path $dir "app_clave.sha256") -Value $hash -NoNewline -Encoding ascii
$p = $null
Write-Host "Contrasena guardada (solo el hash). Compartela con tu equipo por un canal privado."
