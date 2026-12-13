# Automated Vulkan validation runner & log gate (spec/v1/M0_testing_and_validation.md M0.2).
# Modes:
#   cpu   - Profile A: full CPU-centric validation (core, sync, best practices excl. ARM/IMG, legacy), GPU-AV off
#   gpuav - Profile B: GPU-AV only (all CPU checks off, ENGINE_DGC=0 for SDK 1.4.363.1 C-E1-3)
#   clean - Profile C: layers force-disabled (~all~); fails if any validation layer remains active
#   all   - Runs cpu, gpuav, and clean sequentially
param(
    [ValidateSet("cpu", "gpuav", "clean", "all")]
    [string]$Mode = "all",
    [ValidateSet("windows-clang-release", "windows-clang-debug", "windows-clang-release-checks", "windows-clang-debug-checks")]
    [string]$Preset = "windows-clang-release",
    [string]$BuildDir = "",
    [int]$Frames = 15,
    [string]$Model = "",
    [string]$Check = "",
    [string]$CheckFilter = "",
    [string]$WindowSize = "",
    [switch]$Dgc,
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $BuildDir) {
    $BuildDir = Join-Path $repoRoot (Join-Path "build" $Preset)
}
$BuildDir = (Resolve-Path $BuildDir).Path
$exePath = Join-Path $BuildDir "engine.exe"
$logPath = Join-Path $BuildDir "logs\engine.log"

if (-not (Test-Path $exePath)) {
    throw "engine.exe not found at '$exePath'. Build preset '$Preset' first."
}

$cpuSettingsPath = (Resolve-Path (Join-Path $PSScriptRoot "validation\vk_layer_settings_cpu.txt")).Path
$gpuavSettingsPath = (Resolve-Path (Join-Path $PSScriptRoot "validation\vk_layer_settings_gpuav.txt")).Path

if (-not $OutDir) {
    $OutDir = Join-Path $BuildDir "logs\validation"
}
New-Item -ItemType Directory -Force $OutDir | Out-Null

# Explicit allowlist for known external / third-party non-error validation warnings.
# Errors ([error] severity) are NEVER allowlisted.
$allowlist = @(
    @{ Pattern = '\[Loader Message\]'; Reason = "Host OS third-party overlay layers or VK_LOADER_LAYERS_DISABLE notices" }
    @{ Pattern = '\[WARNING-Setting-Limit-Adjusted\]'; Reason = "VVL GPU-AV internal device feature/limit adjustments" }
    @{ Pattern = '\[WARNING-legacy-gpdp2\]'; Reason = "VMA (vk_mem_alloc.h) internal vkGetPhysicalDevice*Properties calls" }
    @{ Pattern = '\[WARNING-legacy-extension-new\].*VK_EXT_opacity_micromap'; Reason = "C-T-2: VK_EXT_opacity_micromap promotion notice (M5)" }
    @{ Pattern = '\[WARNING-legacy-buffer-commands\].*vkCmdDrawMeshTasksIndirectEXT'; Reason = "Plain indirect draw path when ENGINE_DGC=0" }
    @{ Pattern = '\[WARNING-legacy-descriptor-sets\]'; Reason = "Third-party imgui_impl_vulkan descriptor set backend" }
    @{ Pattern = '\[WARNING-legacy-resource-objects\].*vkCreateSampler'; Reason = "Third-party imgui_impl_vulkan font sampler" }
    @{ Pattern = '\[WARNING-deprecation-sync2\].*(vkCmdPipelineBarrier|vkQueueSubmit|vkCmdWriteTimestamp)\(\)'; Reason = "Third-party imgui_impl_vulkan and TracyVulkan.hpp sync/timestamp calls" }
    @{ Pattern = '\[BestPractices-NVIDIA-CreatePipelineLayout-SeparateSampler\]'; Reason = "Third-party imgui_impl_vulkan pipeline layout" }
    @{ Pattern = '\[BestPractices-vkBind(Image|Buffer)Memory-small-dedicated-allocation\]'; Reason = "Third-party imgui_impl_vulkan small dedicated allocations" }
    @{ Pattern = '\[BestPractices-NVIDIA-BindMemory-NoPriority\]'; Reason = "Third-party imgui_impl_vulkan allocations without memory priority" }
    @{ Pattern = '\[BestPractices-NVIDIA-CreateImage-Depth32Format\]'; Reason = "Reverse-Z D32_SFLOAT depth precision (M1+)" }
    @{ Pattern = '\[BestPractices-NVIDIA-AllocateMemory-ReuseAllocations\]'; Reason = "VMA releases transient load/staging/CLAS implicit-build blocks right after compaction or model unload" }
    @{ Pattern = 'VK_NVX_(binary_import|image_view_handle)'; Reason = "C-H1-2: NVIDIA DLSS/NGX required device extensions" }
    @{ Pattern = '\[WARNING-legacy-extension-version\].*(VK_KHR_get_physical_device_properties2|VK_KHR_external_memory_capabilities|VK_KHR_push_descriptor|VK_KHR_buffer_device_address)'; Reason = "M3/M4 §4: NGX DLSS-RR and NRC 0.16 explicitly check for these promoted extensions" }
    @{ Pattern = '\[BestPractices-SpirvDeprecated_WorkgroupSize\]'; Reason = "M3 §4: NGX DLSS-RR internal SPIR-V shaders use deprecated WorkgroupSize built-in" }
    @{ Pattern = '\[BestPractices-AMD-ClearAttachment-ClearImage-color\]'; Reason = "M3 §4: NGX DLSS-RR internal vkCmdClearColorImage on nv.ngx.dlssd.resource" }
    @{ Pattern = '\[WARNING-legacy-buffer-commands\].*vkCmdFillBuffer'; Reason = "M3 §4: NGX DLSS-RR internal vkCmdFillBuffer" }
    @{ Pattern = '\[BestPractices-AMD-LocalWorkgroup-Multiple64\]'; Reason = "M3.3: NVIDIA NRD internal compute shaders use 8x4 (32-thread warp) workgroups" }
)

# Narrowly scoped allowlist for verified unfixable third-party binary errors (M3 §4).
$externalErrorAllowlist = @(
    @{ Pattern = '\[SYNC-HAZARD-WRITE-AFTER-WRITE\].*vkCmdClearColorImage.*\[nv\.ngx\.dlssd\.resource\].*\[nv\.ngx\.dlssd\.Evaluate\]'; Reason = "M3 §4: NGX clears internal nv.ngx.dlssd.resource without barrier on first eval after feature creation" }
)

function Test-Allowlisted([string]$Line, [bool]$IsCheckRun) {
    foreach ($entry in $allowlist) {
        if ($Line -match $entry.Pattern) {
            return $true
        }
    }
    return $false
}

function Test-ExternalErrorAllowlisted([string]$Line) {
    foreach ($entry in $externalErrorAllowlist) {
        if ($Line -match $entry.Pattern) {
            return $true
        }
    }
    return $false
}

$managedEnvVars = @(
    "ENGINE_VALIDATION",
    "ENGINE_MAX_FRAMES",
    "ENGINE_DGC",
    "ENGINE_MODEL",
    "ENGINE_CHECK",
    "ENGINE_CHECK_FILTER",
    "ENGINE_WINDOW_SIZE",
    "VK_LAYER_SETTINGS_PATH",
    "VK_LOADER_LAYERS_DISABLE",
    "VK_INSTANCE_LAYERS",
    "VK_KHRONOS_VALIDATION_GPUAV_ENABLE"
)

$savedEnv = @{}
foreach ($name in $managedEnvVars) {
    $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}

function Invoke-ValidationMode([string]$RunMode) {
    foreach ($name in $managedEnvVars) {
        [Environment]::SetEnvironmentVariable($name, $null, "Process")
    }

    if ($Check) {
        [Environment]::SetEnvironmentVariable("ENGINE_CHECK", $Check, "Process")
        if ($CheckFilter) {
            [Environment]::SetEnvironmentVariable("ENGINE_CHECK_FILTER", $CheckFilter, "Process")
        }
    } else {
        [Environment]::SetEnvironmentVariable("ENGINE_MAX_FRAMES", "$Frames", "Process")
    }
    if ($WindowSize) {
        [Environment]::SetEnvironmentVariable("ENGINE_WINDOW_SIZE", $WindowSize, "Process")
    }
    if ($Model) {
        [Environment]::SetEnvironmentVariable("ENGINE_MODEL", $Model, "Process")
    }

    switch ($RunMode) {
        "cpu" {
            [Environment]::SetEnvironmentVariable("ENGINE_VALIDATION", "1", "Process")
            [Environment]::SetEnvironmentVariable("ENGINE_DGC", $(if ($Dgc) { "1" } else { "0" }), "Process")
            [Environment]::SetEnvironmentVariable("VK_LAYER_SETTINGS_PATH", $cpuSettingsPath, "Process")
            [Environment]::SetEnvironmentVariable("VK_LOADER_LAYERS_DISABLE", "~implicit~", "Process")
        }
        "gpuav" {
            [Environment]::SetEnvironmentVariable("ENGINE_VALIDATION", "1", "Process")
            # Force ENGINE_DGC=0 to avoid SDK 1.4.363.1 VVL crash on INDIRECT_BINDABLE shader objects (C-E1-3)
            [Environment]::SetEnvironmentVariable("ENGINE_DGC", "0", "Process")
            [Environment]::SetEnvironmentVariable("VK_LAYER_SETTINGS_PATH", $gpuavSettingsPath, "Process")
            [Environment]::SetEnvironmentVariable("VK_LOADER_LAYERS_DISABLE", "~implicit~", "Process")
        }
        "clean" {
            [Environment]::SetEnvironmentVariable("ENGINE_VALIDATION", "0", "Process")
            [Environment]::SetEnvironmentVariable("ENGINE_DGC", $(if ($Dgc) { "1" } else { "0" }), "Process")
            [Environment]::SetEnvironmentVariable("VK_LOADER_LAYERS_DISABLE", "~all~", "Process")
            [Environment]::SetEnvironmentVariable("VK_KHRONOS_VALIDATION_GPUAV_ENABLE", "false", "Process")
        }
    }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $exePath -WorkingDirectory $BuildDir -NoNewWindow -PassThru
    $proc.WaitForExit()
    $sw.Stop()

    if (-not (Test-Path $logPath)) {
        return [PSCustomObject]@{
            Mode = $RunMode
            ExitCode = $proc.ExitCode
            Seconds = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
            Errors = 1
            Unexpected = 0
            Allowlisted = 0
            Passed = $false
            Details = @("Missing log file: $logPath")
        }
    }

    $savedLogName = if ($Check) { "${RunMode}_${Check}.engine.log" } else { "$RunMode.engine.log" }
    $savedLog = Join-Path $OutDir $savedLogName
    Copy-Item -Path $logPath -Destination $savedLog -Force

    $lines = Get-Content -Path $savedLog
    $errors = New-Object System.Collections.Generic.List[string]
    $unexpected = New-Object System.Collections.Generic.List[string]
    $allowlistedCount = 0

    $nrcContextRan = [bool]($lines | Select-String -Pattern 'NRC v0\.16 .* Context successfully initialized' -Quiet)

    $completedRun = $false
    foreach ($line in $lines) {
        if ($Check) {
            if ($line -match "CheckHarness \[PASS\] runner='$([regex]::Escape($Check))'") {
                $completedRun = $true
            }
        } else {
            if ($line -match "Reached ENGINE_MAX_FRAMES=$Frames;") {
                $completedRun = $true
            }
        }

        if ($line -match '\[info\] \[Validation\]') {
            $unexpected.Add("Unexpected info-severity validation message: $line")
            continue
        }

        $isValidationLine = ($line -match '\[Validation\]') -or
                            ($line -match '\b(VUID-|SYNC-HAZARD-|BestPractices-|UNASSIGNED-|VALIDATION-SETTINGS)\b') -or
                            ($line -match '^Validation (Error|Warning|Performance Warning):')
        if (-not $isValidationLine) {
            continue
        }

        if ($RunMode -eq "clean") {
            # Loader [General] notices confirming layers were disabled are expected; any Validation/Performance line fails
            if ($line -match '\[\{ General \}\].*\[Loader Message\]') {
                $allowlistedCount++
                continue
            }
            $unexpected.Add("Validation active during clean run: $line")
            continue
        }

        if ($line -match '\[error\] \[Validation\]' -or $line -match '^Validation Error:') {
            if ((Test-ExternalErrorAllowlisted $line) -or
                ($nrcContextRan -and ($line -match '\[VUID-vkDestroyDevice-device-05137\]'))) {
                $allowlistedCount++
            } else {
                $errors.Add($line)
            }
            continue
        }

        if (Test-Allowlisted $line ([bool]$Check)) {
            $allowlistedCount++
        } elseif ($nrcContextRan -and (($line -match '\[BestPractices-SyncObjects-HighNumberOfFences\]') -or
                                       ($line -match 'VUID-vkDestroyDevice-device-05137'))) {
            $allowlistedCount++
        } else {
            $unexpected.Add($line)
        }
    }

    if ($proc.ExitCode -ne 0) {
        $errors.Add("Process exited with non-zero code $($proc.ExitCode)")
    }
    if (-not $completedRun) {
        $expectedMarker = if ($Check) { "CheckHarness [PASS] runner='$Check'" } else { "ENGINE_MAX_FRAMES=$Frames" }
        $errors.Add("Engine did not complete $expectedMarker cleanly (see $savedLog)")
    }

    $details = @()
    $details += $errors
    $details += $unexpected

    return [PSCustomObject]@{
        Mode = $RunMode
        ExitCode = $proc.ExitCode
        Seconds = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
        Errors = $errors.Count
        Unexpected = $unexpected.Count
        Allowlisted = $allowlistedCount
        Passed = ($errors.Count -eq 0 -and $unexpected.Count -eq 0)
        LogFile = $savedLog
        Details = $details
    }
}

$modesToRun = if ($Mode -eq "all") { @("cpu", "gpuav", "clean") } else { @($Mode) }
$results = @()

try {
    foreach ($m in $modesToRun) {
        $res = Invoke-ValidationMode $m
        $results += $res
        $status = if ($res.Passed) { "PASS" } else { "FAIL" }
        Write-Host ("[{0}] mode={1,-5} exit={2} time={3,5:F2}s errors={4} unexpected={5} allowlisted={6} log={7}" -f `
            $status, $res.Mode, $res.ExitCode, $res.Seconds, $res.Errors, $res.Unexpected, $res.Allowlisted, $res.LogFile)
        if (-not $res.Passed) {
            foreach ($d in $res.Details) {
                Write-Host "  -> $d" -ForegroundColor Red
            }
        }
    }
} finally {
    foreach ($name in $managedEnvVars) {
        [Environment]::SetEnvironmentVariable($name, $savedEnv[$name], "Process")
    }
}

$failed = $results | Where-Object { -not $_.Passed }
if ($failed.Count -gt 0) {
    exit 1
}
exit 0
