# RunSegmentationPipeline.ps1

# --- Config ---
$EnvName  = "tissue_segmentation"
$ArgsFile = "input_args.txt"
$Script   = "segmentation_pipeline.py"

# --- Always run from this script's directory ---
Set-Location -Path $PSScriptRoot

# --- Find conda (returns a concrete exe/bat path) ---
function Get-CondaCmd {
    $candidates = @(
        (Get-Command conda -ErrorAction SilentlyContinue | Select-Object -First 1).Path,  # prefer actual path
        "$env:CONDA_PREFIX\condabin\conda.bat",
        "$env:USERPROFILE\miniconda3\condabin\conda.bat",
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\condabin\conda.bat",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
        "$env:ProgramData\miniconda3\condabin\conda.bat",
        "$env:ProgramData\miniconda3\Scripts\conda.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    if (-not $candidates) {
        Write-Error "Could not find 'conda'. Add it to PATH or update the script."
        exit 1
    }
    return ($candidates | Select-Object -First 1)
}
$CondaCmd = Get-CondaCmd

# --- Read args file (ignore blank/comment lines; quote-aware split) ---
if (-not (Test-Path $ArgsFile)) {
    Write-Error "Arguments file not found: $ArgsFile"
    exit 1
}
$lines  = Get-Content $ArgsFile | Where-Object { $_ -and ($_ -notmatch '^\s*#') }
$raw    = ($lines -join "`n")
$tokens = [regex]::Matches($raw, '("[^"]*"|\S+)') | ForEach-Object { $_.Value.Trim('"') }

# --- Resolve script path ---
if (-not (Test-Path $Script)) {
    Write-Error "Script not found: $Script"
    exit 1
}
$ScriptPath = (Resolve-Path $Script).Path

# --- Build argument list safely (no manual quoting) ---
$argList = @('run','-n',$EnvName,'--no-capture-output','python', $ScriptPath) + $tokens

Write-Host "Conda: $CondaCmd"
Write-Host "Running: `"$CondaCmd`" $($argList -join ' ')"

# --- Execute ---
& $CondaCmd @argList
$exitCode = $LASTEXITCODE

if ($exitCode -ne 0) {
    Write-Error "Python exited with code $exitCode"
} else {
    Write-Host "Python ran successfully." -ForegroundColor Green
}

Write-Host "Closing in 5 seconds." -ForegroundColor Green
Start-Sleep -Seconds 5
exit $exitCode
