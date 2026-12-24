param(
    [string]$TaskName = "ViralShotAI-Daily-YouTube-Drafts",
    [string]$At = "22:00"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$runScript = Join-Path $root "run_daily.ps1"

if (-not (Test-Path $runScript)) {
    throw "Daily runner not found: $runScript"
}

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$runScript`""

$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3)

$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "Generate 3 science/space Shorts and upload them as private YouTube drafts for manual review." `
    -Force | Out-Null

$info = Get-ScheduledTaskInfo -TaskName $TaskName
Write-Output "Scheduled task '$TaskName' registered."
Write-Output "Daily trigger: $At local time"
Write-Output "Next run: $($info.NextRunTime)"
Write-Output "Runner: $runScript"
