$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logPath = Join-Path $logDir ("automation_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Output $line
    Add-Content -Path $logPath -Value $line -Encoding UTF8
}

try {
    # Optional local secrets file, ignored by git: secrets/automation.env
    $envFile = Join-Path $root "secrets\automation.env"
    if (Test-Path $envFile) {
        Get-Content $envFile -Encoding UTF8 | ForEach-Object {
            $line = $_.Trim()
            if (-not $line -or $line.StartsWith("#")) { return }
            $equals = $line.IndexOf("=")
            if ($equals -lt 1) { return }
            $name = $line.Substring(0, $equals).Trim()
            $value = $line.Substring($equals + 1).Trim()
            if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            [Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }

    foreach ($required in @("NVIDIA_API_KEY", "PIXABAY_API_KEY")) {
        $value = [Environment]::GetEnvironmentVariable($required, "Process")
        if ([string]::IsNullOrWhiteSpace($value)) {
            throw "Missing $required. Set it as a user environment variable or in secrets\automation.env."
        }
    }

    $tokenPath = Join-Path $root "secrets\youtube_token.json"
    if (-not (Test-Path $tokenPath)) {
        throw "YouTube is not authorized yet. Run: .venv\Scripts\python.exe youtube_auth.py"
    }

    $python = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        throw "Python virtual environment not found at $python"
    }

    Write-Log "Starting daily automation (3 private YouTube drafts)."
    $previousErrorAction = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $python (Join-Path $root "automate_youtube.py") --count 3 --clips 4 2>&1 |
        ForEach-Object {
            $line = $_.ToString()
            Write-Output $line
            Add-Content -Path $logPath -Value $line -Encoding UTF8
        }
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousErrorAction
    Write-Log "Automation exited with code $exitCode. Log: $logPath"
    exit $exitCode
}
catch {
    Write-Log ("ERROR: " + $_.Exception.Message)
    exit 1
}
