# Запуск всего проекта на Windows одной командой: Qdrant, база знаний, бэкенд, интерфейс.
#   .\start.ps1              всё сразу, каждый сервис в своём окне, затем откроется браузер
#   .\start.ps1 -Fake        без моделей: вместо ответов ИИ и поиска для черновиков заглушки
#   .\start.ps1 -NoKb        без сервиса базы знаний: раздел не откроется, черновики и чат — только с прежним поиском (RAG_SEARCH=old в .env)
#   .\start.ps1 -NoBrowser   не открывать браузер
#   .\start.ps1 -Restart     закрыть окна сервисов и запустить заново (после обновления кода или если что-то зависло)
#   .\start.ps1 -Stop        закрыть окна сервисов; Qdrant продолжит работать
# Уже запущенные сервисы повторно не запускаются. Для Linux — start.sh.
param([switch]$Fake, [switch]$NoKb, [switch]$NoBrowser, [switch]$Restart, [switch]$Stop)
Set-Location $PSScriptRoot
. "$PSScriptRoot\kb\find_python.ps1"
$failed = @()

function Test-Port($port) {
    $c = New-Object Net.Sockets.TcpClient
    try { $c.Connect('127.0.0.1', $port); $true } catch { $false } finally { $c.Close() }
}
function Wait-Port($port, $seconds) {
    for ($i = 0; $i -lt $seconds; $i++) { if (Test-Port $port) { return $true }; Start-Sleep 1 }
    $false
}
function Start-Part($name, $port, $command, $seconds) {
    if (Test-Port $port) { Write-Host "$name уже работает (порт $port)" -ForegroundColor Yellow; return }
    Write-Host "Запускаю: $name"
    $w = Start-Process powershell -PassThru -ArgumentList '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', "`$Host.UI.RawUI.WindowTitle = '$name'; $command"
    for ($i = 0; $i -lt $seconds; $i++) {
        if (Test-Port $port) { return }
        # сервис завершился: в его окне не осталось ни одной работающей программы
        if ($i -gt 8 -and -not (Get-CimInstance Win32_Process -Filter "ParentProcessId=$($w.Id)" | Where-Object Name -ne 'conhost.exe')) { break }
        Start-Sleep 1
    }
    Write-Host "Не удалось запустить: $name. Причина — в окне «$name»." -ForegroundColor Red
    $script:failed += $name
}

# Закрывает окно сервиса вместе со всем, что в нём работает. Чужие программы на том же порту не трогает.
function Stop-Part($name, $port) {
    $id = (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue).OwningProcess | Select-Object -First 1
    if (-not $id) { return }
    $all = @{}; Get-CimInstance Win32_Process | ForEach-Object { $all[[int]$_.ProcessId] = $_ }
    $p = $all[[int]$id]
    for ($i = 0; $i -lt 8 -and $p; $i++) {
        if ($p.Name -eq 'powershell.exe' -and $p.CommandLine -like "*WindowTitle = '$name';*") {
            taskkill /PID $p.ProcessId /T /F *> $null
            for ($k = 0; $k -lt 10 -and (Test-Port $port); $k++) { Start-Sleep 1 }
            Write-Host "Остановлено: $name"; return
        }
        $p = $all[[int]$p.ParentProcessId]
    }
    Write-Host "Порт $port занят программой, запущенной не через start.ps1 ($($all[[int]$id].Name), номер процесса $id). Закройте её сами." -ForegroundColor Red
}
if ($Stop -or $Restart) {
    Stop-Part 'Интерфейс' 5173; Stop-Part 'Бэкенд' 8000; Stop-Part 'База знаний' 8010
    if ($Stop) { exit 0 }
}

if (-not $Fake -and -not (Test-Path .env)) { Write-Host 'Нет файла .env с настройками и ключами. Без него работает только .\start.ps1 -Fake' -ForegroundColor Red; exit 1 }

# Qdrant: свой контейнер «qdrant», если он уже есть, иначе из pipeline/docker-compose.yml
if (-not (Test-Port 6333)) {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) { Write-Host 'Docker не отвечает: запустите Docker Desktop, дождитесь его загрузки и повторите.' -ForegroundColor Red; exit 1 }
    Write-Host 'Запускаю: Qdrant'
    if (docker ps -a --filter 'name=^qdrant$' -q) { docker start qdrant | Out-Null } else { docker compose -f pipeline/docker-compose.yml up -d }
    if (-not (Wait-Port 6333 60)) { Write-Host 'Qdrant не ответил за 60 с' -ForegroundColor Red; exit 1 }
}
$have = @()
for ($i = 0; $i -lt 30 -and -not $have; $i++) {
    try { $have = @('ok') + @((Invoke-RestMethod http://127.0.0.1:6333/collections -TimeoutSec 5).result.collections.name) } catch { Start-Sleep 1 }
}
$old = $env:RAG_SEARCH -eq 'old' -or ((Test-Path .env) -and (Select-String -Path .env -Pattern '^\s*RAG_SEARCH\s*=\s*["'']?old' -Quiet))
if (-not $NoKb -and $have -notcontains 'rko_guidelines') {
    Write-Host 'В Qdrant нет базы rko_guidelines: поиск, черновики и чат работать не будут. Загрузить: .venv\Scripts\python kb\scripts\report\load_qdrant.py' -ForegroundColor Yellow
}
if ($old -and -not $Fake -and $have -notcontains 'medical_docs') {
    Write-Host 'Включён прежний поиск (RAG_SEARCH=old), а базы medical_docs в Qdrant нет. Восстановить: python -m pipeline.kb_snapshot import <файл из kb_snapshots>' -ForegroundColor Yellow
}
if ($NoKb -and -not $old -and -not $Fake) {
    Write-Host 'Без сервиса базы знаний черновики и чат искать не смогут. Прежний поиск включается строкой RAG_SEARCH=old в .env.' -ForegroundColor Yellow
}

$need = if ($Fake) { 'import fastapi, uvicorn, multipart' } else { "import sys, fastapi, uvicorn, multipart, openai, docx, dotenv, qdrant_client; from importlib.util import find_spec as f; sys.exit(not (f('FlagEmbedding') and f('sentence_transformers')))" }
$py = Find-Python @("$PSScriptRoot\.venv\Scripts\python.exe") $need
if (-not $py) { Write-Host 'Не найден Python с библиотеками сайта. Как их поставить — docs/TEAM.md, раздел 1.' -ForegroundColor Red; exit 1 }
$env:PYTHONIOENCODING = 'utf-8'
if ($Fake) { $env:BACKEND_FAKE_LLM = '1'; $env:BACKEND_FAKE_RAG = '1' }
if (-not $NoKb) { Start-Part 'База знаний' 8010 "& '$PSScriptRoot\kb\kb.ps1'" 120 }
Start-Part 'Бэкенд' 8000 "& '$py' -m uvicorn backend.main:app --port 8000" 120
if (-not (Test-Path frontend\node_modules)) {
    Write-Host 'Ставлю зависимости интерфейса (один раз)'
    npm.cmd --prefix frontend ci
    if ($LASTEXITCODE -ne 0) { Write-Host 'npm ci не прошёл, см. сообщение выше' -ForegroundColor Red; exit 1 }
}
Start-Part 'Интерфейс' 5173 "npm.cmd --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort" 60

# сервис может работать, но с ошибкой в выбранной модели: об этом лучше сказать сразу
try {
    $h = Invoke-WebRequest http://127.0.0.1:8000/api/health -UseBasicParsing -TimeoutSec 30
    $llm = ([Text.Encoding]::UTF8.GetString($h.RawContentStream.ToArray()) | ConvertFrom-Json).llm
    if ($llm.provider -eq 'error') { Write-Host "Модель для черновиков не готова: $($llm.model). Если бэкенд был запущен раньше, выполните .\start.ps1 -Restart" -ForegroundColor Yellow }
} catch { }
if ($failed -contains 'Бэкенд' -or $failed -contains 'Интерфейс') { exit 1 }
Write-Host 'Готово: http://localhost:5173, база знаний: http://localhost:5173/kb/books' -ForegroundColor Green
if (-not $NoBrowser) { Start-Process 'http://localhost:5173' }
