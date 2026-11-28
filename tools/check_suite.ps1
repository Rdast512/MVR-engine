# Full runner suite (spec/m8/m8_5_stable_settings.md §1): every check runner layers-off, then core + sync + best
# practices validation per pipeline and GPU-AV on two. Needs a -checks tree. Logs and summary.txt land in $OutDir
param(
    [string]$Tree = (Join-Path $PSScriptRoot "..\build\windows-clang-release-checks"),
    [string]$OutDir = "",
    [string]$Fps = "30",
    [string[]]$Only = @()
)
$ErrorActionPreference = "Stop"
if (-not $OutDir) { $OutDir = Join-Path $Tree ("logs\suite_" + (Get-Date -Format "yyyy-MM-dd")) }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$exe = Join-Path $Tree "engine.exe"
$log = Join-Path $Tree "logs\engine.log"
$sdkBin = "C:\VulkanSDK\1.4.363.1\Bin"

$runs = @(
    @{ name = "cull_rt";            env = @{ ENGINE_CULL_CHECK = "1"; ENGINE_RT_CHECK = "1" } },
    @{ name = "motion_rt";          env = @{ ENGINE_MOTION_TEST = "1"; ENGINE_RT_CHECK = "1" } },
    @{ name = "guide_rt";           env = @{ ENGINE_GUIDE_CAPTURE = "1"; ENGINE_RT_CHECK = "1" } },
    @{ name = "dlss";               env = @{ ENGINE_DLSS_CHECK = "1" } },
    @{ name = "gi_seed0";           env = @{ ENGINE_GI_CHECK = "1" } },
    @{ name = "gi_seed1";           env = @{ ENGINE_GI_CHECK = "1"; ENGINE_GI_CHECK_SEED = "1" } },
    @{ name = "stability_sponza";   env = @{ ENGINE_STABILITY_CHECK = "1" } },
    @{ name = "lightchange_sponza"; env = @{ ENGINE_LIGHT_CHANGE_CHECK = "1" } },
    @{ name = "edge_sponza";        env = @{ ENGINE_SCREEN_EDGE_CHECK = "1" } },
    @{ name = "stability_cafe";     env = @{ ENGINE_STABILITY_CHECK = "1"; ENGINE_CHECK_SCENE = "bistro_cafe" } },
    @{ name = "lightchange_cafe";   env = @{ ENGINE_LIGHT_CHANGE_CHECK = "1"; ENGINE_CHECK_SCENE = "bistro_cafe" } },
    @{ name = "edge_cafe";          env = @{ ENGINE_SCREEN_EDGE_CHECK = "1"; ENGINE_CHECK_SCENE = "bistro_cafe" } },
    @{ name = "stability_glass";    env = @{ ENGINE_STABILITY_CHECK = "1"; ENGINE_CHECK_SCENE = "bistro" } },
    @{ name = "edge_glass";         env = @{ ENGINE_SCREEN_EDGE_CHECK = "1"; ENGINE_CHECK_SCENE = "bistro" } }
)
# validation: core + sync + best practices (+ NVIDIA) on bench runs of each pipeline; GPU-AV on two
$validation = @{
    VK_ADD_LAYER_PATH = $sdkBin; VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation";
    VK_KHRONOS_VALIDATION_VALIDATE_SYNC = "true"; VK_KHRONOS_VALIDATION_VALIDATE_BEST_PRACTICES = "true";
    VK_KHRONOS_VALIDATION_VALIDATE_BEST_PRACTICES_NVIDIA = "true"; VK_KHRONOS_VALIDATION_GPUAV_ENABLE = "false"
}
$gpuav = @{
    VK_ADD_LAYER_PATH = $sdkBin; VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation";
    VK_KHRONOS_VALIDATION_GPUAV_ENABLE = "true"; VK_KHRONOS_VALIDATION_VALIDATE_CORE = "false"
}
foreach ($cfg in @("", "pipeline=targetRis", "pipeline=targetTemporal", "pipeline=rtxpt", "pipeline=rtxdi", "pipeline=rtxgi")) {
    $label = if ($cfg) { $cfg.Replace("pipeline=", "") } else { "shipped" }
    $e = $validation.Clone(); $e.ENGINE_BENCH_FRAMES = "360"; $e.ENGINE_CONFIG = $cfg
    $runs += @{ name = "val_$label"; env = $e; layers = $true }
}
$e = $validation.Clone(); $e.ENGINE_BENCH_FRAMES = "360"; $e.ENGINE_CONFIG = "pipeline=targetRis"; $e.ENGINE_MODEL = "models/bistro/bistro.gltf"; $e.ENGINE_BENCH_POSE = "cafe tables"
$runs += @{ name = "val_bistro_targetRis"; env = $e; layers = $true }
foreach ($cfg in @("pipeline=targetRis", "pipeline=rtxdi")) {
    $e = $gpuav.Clone(); $e.ENGINE_BENCH_FRAMES = "240"; $e.ENGINE_CONFIG = $cfg
    $runs += @{ name = "gpuav_$($cfg.Replace('pipeline=', ''))"; env = $e; layers = $true }
}

$allKeys = $runs | ForEach-Object { $_.env.Keys } | Sort-Object -Unique
$allKeys += @("ENGINE_CHECK_FPS", "VK_LOADER_LAYERS_DISABLE", "VK_KHRONOS_VALIDATION_LOG_FILENAME", "VK_KHRONOS_VALIDATION_GPUAV_ENABLE")
$summary = @()
foreach ($run in $runs) {
    if ($Only.Count -gt 0 -and -not ($Only -contains $run.name)) { continue }
    foreach ($k in $allKeys) { [Environment]::SetEnvironmentVariable($k, $null, "Process") }
    [Environment]::SetEnvironmentVariable("ENGINE_CHECK_FPS", $Fps, "Process")
    $layerLog = Join-Path $OutDir "$($run.name)_layers.txt"
    if ($run.layers) {
        Remove-Item $layerLog -ErrorAction SilentlyContinue
        [Environment]::SetEnvironmentVariable("VK_KHRONOS_VALIDATION_LOG_FILENAME", $layerLog, "Process")
    } else {
        [Environment]::SetEnvironmentVariable("VK_LOADER_LAYERS_DISABLE", "*validation*", "Process")
        [Environment]::SetEnvironmentVariable("VK_KHRONOS_VALIDATION_GPUAV_ENABLE", "false", "Process")
    }
    foreach ($k in $run.env.Keys) { [Environment]::SetEnvironmentVariable($k, $run.env[$k], "Process") }
    $start = Get-Date
    $p = Start-Process -FilePath $exe -WorkingDirectory $Tree -NoNewWindow -PassThru
    $p.WaitForExit()
    $minutes = ((Get-Date) - $start).TotalMinutes
    Copy-Item $log (Join-Path $OutDir "$($run.name).log") -Force
    $line = "{0,-24} exit {1,4}  {2,5:F1} min" -f $run.name, $p.ExitCode, $minutes
    $summary += $line
    Add-Content (Join-Path $OutDir "summary.txt") $line
}
foreach ($k in $allKeys) { [Environment]::SetEnvironmentVariable($k, $null, "Process") }
$summary
