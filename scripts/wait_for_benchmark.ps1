# Script de PowerShell para esperar resultados del benchmark
# Uso: .\scripts\wait_for_benchmark.ps1

$maxWait = 1800  # 30 minutos máximo
$elapsed = 0
$checkInterval = 30  # Verificar cada 30 segundos
$benchmarkDir = "results\benchmark"

Write-Host "Esperando resultados del benchmark..."
Write-Host "Directorio: $benchmarkDir"
Write-Host "Intervalo de verificación: $checkInterval segundos"
Write-Host "Tiempo máximo de espera: $maxWait segundos ($($maxWait/60) minutos)"
Write-Host ""

while ($elapsed -lt $maxWait) {
    if (Test-Path $benchmarkDir) {
        $jsonFiles = Get-ChildItem "$benchmarkDir\*.json" -ErrorAction SilentlyContinue
        if ($jsonFiles) {
            $latest = $jsonFiles | Sort-Object LastWriteTime -Descending | Select-Object -First 1
            $sizeMB = [math]::Round($latest.Length / 1MB, 2)
            
            Write-Host ""
            Write-Host "========================================" -ForegroundColor Green
            Write-Host "✅ RESULTADO ENCONTRADO!" -ForegroundColor Green
            Write-Host "========================================" -ForegroundColor Green
            Write-Host "Archivo: $($latest.Name)" -ForegroundColor Green
            Write-Host "Tamaño: $sizeMB MB" -ForegroundColor Green
            Write-Host "Fecha: $($latest.LastWriteTime)" -ForegroundColor Green
            Write-Host "Ruta completa: $($latest.FullName)" -ForegroundColor Green
            Write-Host ""
            Write-Host "Primeras líneas del archivo:" -ForegroundColor Cyan
            Write-Host "----------------------------------------" -ForegroundColor Cyan
            Get-Content $latest.FullName -TotalCount 50 -ErrorAction SilentlyContinue
            break
        }
    }
    
    # Mostrar progreso
    $minutes = [math]::Floor($elapsed / 60)
    $seconds = $elapsed % 60
    Write-Host "Esperando... ($minutes min $seconds seg / $([math]::Floor($maxWait/60)) min)" -ForegroundColor Yellow
    
    Start-Sleep -Seconds $checkInterval
    $elapsed += $checkInterval
}

if ($elapsed -ge $maxWait) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Red
    Write-Host "⏱️ Tiempo máximo de espera alcanzado" -ForegroundColor Red
    Write-Host "========================================" -ForegroundColor Red
    Write-Host "El benchmark puede estar aún ejecutándose."
    Write-Host "Verifica el proceso Python manualmente."
}
