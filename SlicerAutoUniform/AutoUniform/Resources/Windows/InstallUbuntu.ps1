$ErrorActionPreference = 'Stop'
Write-Host 'Rosales: installing Ubuntu 24.04 support.'
Write-Host 'Windows may request administrator approval. This script does not restart your computer.'
try {
    $installer = Start-Process -FilePath "$env:WINDIR\System32\wsl.exe" -ArgumentList @('--install','--distribution','Ubuntu-24.04') -Verb RunAs -Wait -PassThru
    Write-Host "Installer exit code: $($installer.ExitCode)"
    Write-Host 'If Windows requested a restart, restart when ready. Then open Ubuntu to create your Linux account.'
    Write-Host 'Return to Rosales and click Check computer.'
} catch { Write-Host $_.Exception.Message }
Read-Host 'Press Enter to close this window'
