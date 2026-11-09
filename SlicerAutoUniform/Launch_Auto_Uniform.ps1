param([string]$SlicerPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
try {
    $module = Join-Path $PSScriptRoot 'AutoUniform'
    $startup = Join-Path $PSScriptRoot 'Start_Auto_Uniform.py'
    if (!(Test-Path -LiteralPath (Join-Path $module 'AutoUniform.py')) -or !(Test-Path -LiteralPath $startup)) {
        throw 'Extract the entire ZIP first. Keep the AutoUniform folder beside this launcher.'
    }
    $settingsFolder = Join-Path $env:LOCALAPPDATA 'AutoUniform'
    $settingsFile = Join-Path $settingsFolder 'desktop-slicer.json'
    if (!$SlicerPath -and (Test-Path -LiteralPath $settingsFile)) {
        try { $SlicerPath = (Get-Content -Raw -LiteralPath $settingsFile | ConvertFrom-Json).slicer } catch { $SlicerPath = $null }
    }
    if (!$SlicerPath -or !(Test-Path -LiteralPath $SlicerPath -PathType Leaf)) {
        $candidates = @(
            (Join-Path $env:LOCALAPPDATA 'slicer.org\3D Slicer*\Slicer.exe'),
            (Join-Path $env:LOCALAPPDATA 'slicer.org\Slicer*\Slicer.exe'),
            (Join-Path $env:LOCALAPPDATA 'NA-MIC\3D Slicer*\Slicer.exe'),
            (Join-Path $env:LOCALAPPDATA 'NA-MIC\Slicer*\Slicer.exe'),
            (Join-Path $env:ProgramFiles '3D Slicer*\Slicer.exe'),
            (Join-Path $env:ProgramFiles 'Slicer*\Slicer.exe')
        )
        $found = @($candidates | ForEach-Object { Get-Item -Path $_ -ErrorAction SilentlyContinue } | Sort-Object LastWriteTime -Descending)
        $SlicerPath = if ($found.Count) { $found[0].FullName } else { $null }
    }
    if (!$SlicerPath) {
        $dialog = New-Object System.Windows.Forms.OpenFileDialog
        $dialog.Title = 'Select Slicer.exe from your 3D Slicer 5.12 installation'
        $dialog.Filter = '3D Slicer (Slicer.exe)|Slicer.exe'
        if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit 0 }
        $SlicerPath = $dialog.FileName
    }
    $SlicerPath = (Get-Item -LiteralPath $SlicerPath).FullName
    if ([IO.Path]::GetFileName($SlicerPath) -ine 'Slicer.exe') { throw 'Select the Slicer.exe application.' }
    New-Item -ItemType Directory -Path $settingsFolder -Force | Out-Null
    @{ slicer = $SlicerPath } | ConvertTo-Json | Set-Content -LiteralPath $settingsFile -Encoding UTF8
    # Each path is passed as a separate native argument; no command text is built.
    & $SlicerPath --additional-module-paths $module --python-script $startup
    if ($LASTEXITCODE) { throw "Slicer exited with code $LASTEXITCODE. Diagnostic logs, when available: $env:LOCALAPPDATA\AutoUniform\logs" }
} catch {
    [System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'Rosales could not start') | Out-Null
    exit 1
}
