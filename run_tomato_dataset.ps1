param(
    [int]$Samples = 5000,
    [int]$ChunkSize = 100,
    [int]$FirstChunkSize = 0,
    [string]$IsaacPython = 'C:\Users\andre\Desktop\IsaacSim\IsaacSim\python.bat'
)

$ErrorActionPreference = 'Stop'
$capture = Join-Path $PSScriptRoot 'capture_tomato_dataset.py'
$output = Join-Path $PSScriptRoot "tomato_dataset_${Samples}_right_left"
New-Item -ItemType Directory -Path $output -Force | Out-Null
$manifest = Join-Path $output 'manifest.json'
$log = Join-Path $output 'capture.log'

function Get-CompletedCount {
    if (Test-Path -LiteralPath $manifest) {
        $entries = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
        return @($entries).Count
    }
    return 0
}

$lock = [System.IO.File]::Open((Join-Path $output 'capture.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $done = Get-CompletedCount
    $currentChunkSize = if ($FirstChunkSize -gt 0) { $FirstChunkSize } else { $ChunkSize }
    while ($done -lt $Samples) {
        Add-Content -LiteralPath $log -Value "Starting Isaac Sim at $done/$Samples."
        & $IsaacPython -u $capture --samples $Samples --chunk-size $currentChunkSize --output $output --resume *>> $log
        $newDone = Get-CompletedCount
        # Kit can return exit code 0 even after a Python exception.
        if ($newDone -le $done) {
            throw "Capture did not advance beyond $done/$Samples. See $log."
        }
        $done = $newDone
        $currentChunkSize = $ChunkSize
    }
    Add-Content -LiteralPath $log -Value "COMPLETE $done/$Samples."
} catch {
    Add-Content -LiteralPath $log -Value "STOPPED: $_"
    throw
} finally {
    $lock.Dispose()
}
