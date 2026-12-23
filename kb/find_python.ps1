# Выбор Python для start.ps1 и kb.ps1. Первый попавшийся python не годится: в терминале (например, в PyCharm)
# может быть включено окружение другого проекта, где нужных библиотек нет. Берётся первый, в котором код проверки отработал.
function Find-Python([string[]]$first, [string]$check) {
    $all = @($first | Where-Object { $_ -and (Test-Path $_) }) + @(Get-Command python -All -CommandType Application -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
    foreach ($p in ($all | Select-Object -Unique)) {
        & $p -c $check *> $null
        if ($LASTEXITCODE -eq 0) { return $p }
    }
}
