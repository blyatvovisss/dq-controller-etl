# Запуск панели на отдельной демо-БД или на настроенной БД с -KeepDb.
param([switch]$WithApi, [switch]$KeepDb)

$root = Split-Path $PSScriptRoot -Parent
$previousMetadata = $env:DQ_DB_URL
$previousTarget = $env:DQ_TARGET_URL
$api = $null
Push-Location $root
try {
    python -m pip install -e ".[ui,api]" --quiet
    if ($LASTEXITCODE -ne 0) { throw "Не удалось установить зависимости" }

    if (-not $KeepDb) {
        $database = (Join-Path $env:TEMP ("dq-demo-" + [guid]::NewGuid() + ".db")).Replace("\", "/")
        $env:DQ_DB_URL = "sqlite:///$database"
        $env:DQ_TARGET_URL = $env:DQ_DB_URL
        python ui/populate_demo.py
        if ($LASTEXITCODE -ne 0) { throw "Не удалось подготовить демо-БД" }
    }
    if ($WithApi) {
        $api = Start-Process python -ArgumentList "-m", "uvicorn",
            "dq_controller.api.app:app", "--port", "8000" -WorkingDirectory $root -WindowStyle Hidden -PassThru
        Write-Host "REST API: http://localhost:8000/docs"
    }
    python -m streamlit run ui/app.py
    if ($LASTEXITCODE -ne 0) { throw "Не удалось запустить Streamlit" }
} finally {
    if ($api -and -not $api.HasExited) { Stop-Process -Id $api.Id -ErrorAction SilentlyContinue }
    $env:DQ_DB_URL = $previousMetadata
    $env:DQ_TARGET_URL = $previousTarget
    Pop-Location
}
