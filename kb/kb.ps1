# Сервис базы знаний (Windows). Запуск из любой папки: .\kb.ps1   Остановка: Ctrl+C
# Python: KB_PYTHON, иначе первый подходящий из .venv проекта и PATH. Настройки машины — .env.kb (образец .env.kb.example). Qdrant должен быть запущен.
Set-Location $PSScriptRoot
. "$PSScriptRoot\find_python.ps1"
$check = "import sys; sys.path.insert(0, 'scripts/kb'); import _env, numpy, pymupdf, fastapi, uvicorn, qdrant_client; from importlib.util import find_spec as f; sys.exit(not (f('torch') and f('transformers')))"
$py = if ($env:KB_PYTHON) { $env:KB_PYTHON } else { Find-Python @("$PSScriptRoot\..\.venv\Scripts\python.exe", "$PSScriptRoot\.venv\Scripts\python.exe") $check }
if (-not $py) { Write-Host 'Не найден Python с библиотеками базы знаний. Как их поставить — docs/TEAM.md, раздел 1.' -ForegroundColor Red; exit 1 }
Write-Host "Python: $py"
& $py scripts/kb/server.py
