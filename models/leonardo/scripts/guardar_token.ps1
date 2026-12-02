# Guarda el token de la API de Millennium fuera del proyecto (no va a git).
$dir = Join-Path $HOME ".millennium"
New-Item -ItemType Directory -Force $dir | Out-Null
$sec = Read-Host "Pega el token de Millennium y presiona Enter (no se mostrara)" -AsSecureString
$plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
$plain = $plain.Trim()
if ($plain.Length -lt 10) { Write-Host "Token vacio o muy corto. Vuelve a ejecutar." -ForegroundColor Red; exit 1 }
Set-Content -Path (Join-Path $dir "token") -Value $plain -NoNewline -Encoding ascii
Write-Host "Token guardado en $dir\token  (largo: $($plain.Length) caracteres). Ya puedes cerrar esta pestana." -ForegroundColor Green
