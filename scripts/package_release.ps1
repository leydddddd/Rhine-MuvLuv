<#
.SYNOPSIS
    Validate/copy RhinesseLoader native bridge DLLs, run PyInstaller, and package dist/MuvLuvAssist-v<Version>-win64.zip.
#>
param(
    [string]$Version = "",
    [string]$LoaderBinDir = "",
    [switch]$SkipNativeCheck
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

$NativeDlls = @("RhinesseInjector.dll", "RhinesseCore.dll", "MuvLuvNative.dll")
$ResolvedLoaderBin = $null
$PrevEnvLoaderDir = $env:RHINESSE_LOADER_DIR

function Resolve-NativeLoaderBinDir {
    param(
        [string]$ExplicitDir,
        [string]$Root
    )
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($ExplicitDir) {
        $candidates.Add($ExplicitDir)
        $candidates.Add((Join-Path $ExplicitDir "build\bin"))
    }
    if ($env:RHINESSE_LOADER_DIR) {
        $candidates.Add((Join-Path $env:RHINESSE_LOADER_DIR "build\bin"))
        $candidates.Add($env:RHINESSE_LOADER_DIR)
    }
    $candidates.Add((Join-Path $Root "..\RhinesseLoader\build\bin"))
    $candidates.Add((Join-Path $Root "..\..\..\RhinesseLoader\build\bin"))

    foreach ($cand in $candidates) {
        if (-not (Test-Path $cand -PathType Container)) {
            continue
        }
        $allPresent = $true
        foreach ($dll in $NativeDlls) {
            if (-not (Test-Path (Join-Path $cand $dll) -PathType Leaf)) {
                $allPresent = $false
                break
            }
        }
        if ($allPresent) {
            return (Resolve-Path $cand).Path
        }
    }
    return $null
}

try {
    if (-not $Version) {
        $pyproject = Get-Content -Path "pyproject.toml" -Raw
        if ($pyproject -match 'version\s*=\s*"([^"]+)"') {
            $Version = $Matches[1]
        } else {
            $Version = "0.0.0"
        }
    }

    Write-Host "[1/5] Checking RhinesseLoader native DLLs..."
    $ResolvedLoaderBin = Resolve-NativeLoaderBinDir -ExplicitDir $LoaderBinDir -Root $RepoRoot
    if ($ResolvedLoaderBin) {
        Write-Host "Found native bridge DLLs in $ResolvedLoaderBin"
        if ($LoaderBinDir) {
            $env:RHINESSE_LOADER_DIR = $LoaderBinDir
        }
    } elseif (-not $SkipNativeCheck) {
        $requiredList = $NativeDlls -join ", "
        throw "Missing RhinesseLoader native DLL(s). Expected all of [$requiredList] in -LoaderBinDir, `$env:RHINESSE_LOADER_DIR, or ..\RhinesseLoader\build\bin (pass -SkipNativeCheck to bypass)."
    } else {
        Write-Host "Native bridge DLLs not found; continuing because -SkipNativeCheck was specified."
    }

    Write-Host "[2/5] Checking PyInstaller..."
    python -m PyInstaller --version | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller is not installed. Run: pip install pyinstaller"
    }

    $DistDir = Join-Path $RepoRoot "dist\MuvLuvAssist"
    if (Test-Path $DistDir) {
        Write-Host "Removing stale $DistDir before build..."
        Remove-Item -Path $DistDir -Recurse -Force
    }

    Write-Host "[3/5] Building dist/MuvLuvAssist via MuvLuvAssist.spec..."
    python -m PyInstaller --clean --noconfirm MuvLuvAssist.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }

    Write-Host "[4/5] Copying release assets into $DistDir..."
    if ($ResolvedLoaderBin) {
        foreach ($dll in $NativeDlls) {
            Copy-Item -Path (Join-Path $ResolvedLoaderBin $dll) -Destination (Join-Path $DistDir $dll) -Force
        }
        $LoaderRootCand = Split-Path (Split-Path $ResolvedLoaderBin -Parent) -Parent
        $LuaCandidates = @(
            (Join-Path $LoaderRootCand "bridges\muvluv.lua"),
            (Join-Path $ResolvedLoaderBin "bridges\muvluv.lua"),
            (Join-Path $RepoRoot "..\RhinesseLoader\bridges\muvluv.lua")
        )
        foreach ($luaSrc in $LuaCandidates) {
            if ($luaSrc -and (Test-Path $luaSrc -PathType Leaf)) {
                $BridgesDst = Join-Path $DistDir "bridges"
                New-Item -ItemType Directory -Path $BridgesDst -Force | Out-Null
                Copy-Item -Path $luaSrc -Destination (Join-Path $BridgesDst "muvluv.lua") -Force
                Write-Host "Bundled Lua bridge $luaSrc into $BridgesDst\muvluv.lua"
                break
            }
        }
    }
    $DefaultConfigOut = Join-Path $DistDir "config.yaml"
    $HeadConfig = $null
    try {
        $HeadConfig = git -C $RepoRoot show HEAD:config.yaml 2>$null
    } catch {
        $HeadConfig = $null
    }
    if ($LASTEXITCODE -eq 0 -and $HeadConfig) {
        [System.IO.File]::WriteAllText($DefaultConfigOut, (($HeadConfig -join "`n") + "`n"), [System.Text.UTF8Encoding]::new($false))
        Write-Host "Bundled clean HEAD:config.yaml into $DefaultConfigOut"
    } elseif (Test-Path "config.yaml") {
        Copy-Item -Path "config.yaml" -Destination $DefaultConfigOut -Force
    }
    if (Test-Path "README.md") {
        Copy-Item -Path "README.md" -Destination (Join-Path $DistDir "README.md") -Force
    }

    $ZipName = "MuvLuvAssist-v$Version-win64.zip"
    $ZipPath = Join-Path $RepoRoot "dist\$ZipName"
    if (Test-Path $ZipPath) {
        Remove-Item -Path $ZipPath -Force
    }

    Write-Host "[5/5] Creating release archive $ZipPath..."
    Compress-Archive -Path $DistDir -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "Release package complete: $ZipPath"
}
finally {
    if ($null -eq $PrevEnvLoaderDir) {
        Remove-Item Env:RHINESSE_LOADER_DIR -ErrorAction SilentlyContinue
    } else {
        $env:RHINESSE_LOADER_DIR = $PrevEnvLoaderDir
    }
    Pop-Location
}
