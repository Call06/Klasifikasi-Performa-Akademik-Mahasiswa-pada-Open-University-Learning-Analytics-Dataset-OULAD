# Menjalankan seluruh pipeline OULAD dari nol di Windows (PowerShell 5.1+).
# Prasyarat: Docker Desktop aktif, Python lokal beserta dependensi di requirements.txt.
# Penggunaan:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$LogDir = Join-Path $Root "outputs\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "outputs\analysis") | Out-Null

$SparkSubmit = "/opt/spark/bin/spark-submit"
$Master = "--master spark://spark-master:7077"
# Klaster dibatasi 4 GB RAM: driver dan executor masing-masing 1g.
$Memory = @("--driver-memory", "1g", "--executor-memory", "1g", "--executor-cores", "2",
    "--conf", "spark.executor.memoryOverhead=512m", "--conf", "spark.driver.maxResultSize=256m")

function Invoke-Compose {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ComposeArgs)
    & cmd /c "docker compose $($ComposeArgs -join ' ')"
    if ($LASTEXITCODE -ne 0) { throw "docker compose gagal: $($ComposeArgs -join ' ')" }
}

function Invoke-Spark {
    param([string]$Script, [string[]]$ScriptArgs = @(), [string]$LogName)
    $cmdArgs = @($SparkSubmit, $Master) + $Memory + @("/app/src/$Script") + $ScriptArgs
    Write-Host "`n>>> $Script $($ScriptArgs -join ' ')" -ForegroundColor Cyan
    & cmd /c "docker compose exec -T spark-master $($cmdArgs -join ' ') > outputs\logs\$LogName.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "Spark job gagal: $Script (lihat outputs/logs/$LogName.log)" }
}

# ---------- 1. Klaster & HDFS ----------
Write-Host ">>> Menyalakan klaster Docker" -ForegroundColor Cyan
Invoke-Compose up -d
Start-Sleep -Seconds 15

Write-Host ">>> Menyiapkan direktori HDFS" -ForegroundColor Cyan
Invoke-Compose exec -T namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results /oulad/models

& cmd /c "docker compose exec -T namenode hdfs dfs -test -e /oulad/raw/studentVle.csv" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host ">>> Mengunggah 7 CSV ke /oulad/raw" -ForegroundColor Cyan
    foreach ($file in @("assessments", "courses", "studentAssessment", "studentInfo",
            "studentRegistration", "studentVle", "vle")) {
        Invoke-Compose exec -T namenode hdfs dfs -put "/data/raw/$file.csv" /oulad/raw/
    }
}
Invoke-Compose exec -T namenode hdfs dfs -ls -h /oulad/raw

# ---------- 2. Eksplorasi & pemahaman data ----------
Invoke-Spark "01_data_exploration.py" -LogName "01_data_exploration"
Invoke-Spark "02_data_understanding.py" -LogName "02_data_understanding"

# ---------- 3. Rekayasa fitur ----------
Invoke-Spark "03_prepare_dataset.py" -LogName "03_prepare_full"
Invoke-Spark "03_prepare_dataset.py" @("--cutoff_day", "60") -LogName "03_prepare_d60"
Invoke-Spark "03_prepare_dataset.py" @("--cutoff_day", "120") -LogName "03_prepare_d120"

# ---------- 4. Baseline ----------
Invoke-Spark "04_train_random_forest.py" @("--target", "binary") -LogName "04_baseline_binary"
Invoke-Spark "04_train_random_forest.py" @("--target", "multiclass") -LogName "04_baseline_multiclass"

# ---------- 5-6. Eksperimen & tuning ----------
Invoke-Spark "05_experiment_scenarios.py" -LogName "05_experiments"
Invoke-Spark "06_hyperparameter_tuning.py" @("--target", "binary", "--mode", "compare") -LogName "06_compare_binary"
Invoke-Spark "06_hyperparameter_tuning.py" @("--target", "multiclass", "--mode", "both") -LogName "06_tuning_multiclass"

# ---------- 7-9. Analisis & visualisasi ----------
Invoke-Spark "07_prediction_analysis.py" @("--model", "rf_tuned_multiclass", "--target", "multiclass") -LogName "07_analysis_multiclass"
Invoke-Spark "08_export_visualization_data.py" -LogName "08_export"

Write-Host "`n>>> Membuat grafik lokal" -ForegroundColor Cyan
python src\09_visualize_results.py

Write-Host "`nSelesai. Hasil: outputs\analysis (CSV) dan outputs\visualizations (PNG)." -ForegroundColor Green
