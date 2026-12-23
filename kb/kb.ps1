# Сервис базы знаний (Windows). Запуск из любой папки: .\kb.ps1   Остановка: Ctrl+C
# Python: KB_PYTHON, иначе python из PATH. Настройки машины — .env.kb (образец .env.kb.example). Qdrant должен быть запущен.
Set-Location $PSScriptRoot
$py = if ($env:KB_PYTHON) { $env:KB_PYTHON } else { "python" }
& $py scripts/kb/server.py
