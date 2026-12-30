param(
    [string]$ComfyRoot = "E:\Comfy-Desktop\ComfyUI-Installs\3d\ComfyUI",
    [switch]$CopyMode,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TargetPlugin = Join-Path $ComfyRoot "custom_nodes\ComfyUI-MossCharacterPreset"
$WorkflowDst = Join-Path $ComfyRoot "user\default\workflows\MOSS 统一工作流 v2 · 预设管理与语义重绘.json"

function Test-IsReparsePoint([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $item = Get-Item -LiteralPath $Path -Force
    return [bool]($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

if ($CopyMode) {
    if (Test-IsReparsePoint $TargetPlugin) {
        [System.IO.Directory]::Delete($TargetPlugin, $false)
    } elseif (Test-Path -LiteralPath $TargetPlugin) {
        Remove-Item -LiteralPath $TargetPlugin -Recurse -Force
    }
    python -c @"
import shutil
from pathlib import Path
shutil.copytree(Path(r"$RepoRoot"), Path(r"$TargetPlugin"), ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
print("Copied plugin to:", r"$TargetPlugin")
"@
} else {
    $alreadyLinked = $false
    if (Test-IsReparsePoint $TargetPlugin) {
        $target = (Get-Item -LiteralPath $TargetPlugin -Force).Target
        if ($target -and ((Resolve-Path $target).Path -ieq $RepoRoot)) {
            $alreadyLinked = $true
            Write-Host "Already live-linked via Junction: $TargetPlugin -> $RepoRoot"
        } else {
            [System.IO.Directory]::Delete($TargetPlugin, $false)
        }
    } elseif (Test-Path -LiteralPath $TargetPlugin) {
        Remove-Item -LiteralPath $TargetPlugin -Recurse -Force
    }
    if (-not $alreadyLinked) {
        New-Item -ItemType Junction -Path $TargetPlugin -Target $RepoRoot | Out-Null
        Write-Host "Created live Junction: $TargetPlugin -> $RepoRoot"
    }
}

$WorkflowSrc = Join-Path $RepoRoot "workflows\MOSS 统一工作流 v2 · 预设管理与语义重绘.json"
$WorkflowDir = Split-Path -Parent $WorkflowDst
if (-not (Test-Path -LiteralPath $WorkflowDir)) {
    New-Item -ItemType Directory -Path $WorkflowDir -Force | Out-Null
}
Copy-Item -LiteralPath $WorkflowSrc -Destination $WorkflowDst -Force
Write-Host "Synced workflow to: $WorkflowDst"

if (-not $SkipTests) {
    $VenvPy = Join-Path $ComfyRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPy) {
        $ParentDir = Split-Path -Parent $RepoRoot
        $env:PYTHONPATH = "$ParentDir;$ComfyRoot"
        Push-Location $ParentDir
        try {
            & $VenvPy -m unittest discover -s (Join-Path $RepoRoot "tests") -p "test_*.py"
        } finally {
            Pop-Location
        }
    }
    node --test (Join-Path $RepoRoot "tests\*.test.mjs")
}
