# One ENGINE_LAB plan, layers off, on the fixed check clock; copies engine.log to logs/lab/<plan>.engine.log
param(
    [Parameter(Mandatory)][string]$Plan,
    [string]$Tree = (Join-Path $PSScriptRoot "..\build\cafe-release"),
    [string]$Fps = "30"
)
$names = "ENGINE_LAB", "ENGINE_CHECK_FPS", "VK_LOADER_LAYERS_DISABLE", "VK_KHRONOS_VALIDATION_GPUAV_ENABLE"
$saved = @{}
foreach ($n in $names) { $saved[$n] = [Environment]::GetEnvironmentVariable($n, "Process") }
try {
    $env:ENGINE_LAB = $Plan
    $env:ENGINE_CHECK_FPS = $Fps
    $env:VK_LOADER_LAYERS_DISABLE = "*validation*"
    $env:VK_KHRONOS_VALIDATION_GPUAV_ENABLE = "false"
    $start = Get-Date
    $p = Start-Process -FilePath (Join-Path $Tree "engine.exe") -WorkingDirectory $Tree -NoNewWindow -PassThru
    $p.WaitForExit()
    $out = Join-Path $Tree "logs\lab"
    New-Item -ItemType Directory -Force $out | Out-Null
    Copy-Item (Join-Path $Tree "logs\engine.log") (Join-Path $out "$Plan.engine.log") -Force
    "{0} exit {1} {2:F1} min" -f $Plan, $p.ExitCode, ((Get-Date) - $start).TotalMinutes
} finally {
    foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $saved[$n], "Process") }
}
