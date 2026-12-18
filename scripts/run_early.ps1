# Menjalankan pipeline klasifikasi dini OULAD (E01-E11) dari nol di Windows.
# Prasyarat: Docker Desktop aktif dan Python dengan pandas/matplotlib/seaborn.
# Penggunaan: powershell -ExecutionPolicy Bypass -File scripts\run_early.ps1
#
# Catatan: setiap perintah docker compose dikirim sebagai SATU string ke cmd /c.
# Jika argumen seperti -d, -T, atau -p dipanggil langsung sebagai argumen fungsi
# PowerShell, tanda tersebut akan tertafsir sebagai common parameter (-Debug,
# -PipelineVariable, dll.) sehingga perintah berubah dan bisa menggantung.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$LogDir = Join-Path $Root "outputs\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "outputs\early") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "outputs\visualizations\early") | Out-Null

$SparkSubmit = "/opt/spark/bin/spark-submit"
$Master = "--master spark://spark-master:7077"
$Memory = @("--driver-memory", "1g", "--executor-memory", "1g", "--executor-cores", "2",
    "--conf", "spark.executor.memoryOverhead=512m", "--conf", "spark.driver.maxResultSize=256m")

function Invoke-Compose {
    param([string]$CommandLine)
    Write-Host "docker compose $CommandLine" -ForegroundColor DarkGray
    & cmd /c "docker compose $CommandLine"
    if ($LASTEXITCODE -ne 0) { throw "docker compose gagal: $CommandLine" }
}

function Invoke-Spark {
    param([string]$Script, [string]$ScriptArgs = "", [string]$LogName)
    $cmdArgs = @($SparkSubmit, $Master) + $Memory + @("/app/src/$Script")
    if ($ScriptArgs) { $cmdArgs += $ScriptArgs }
    Write-Host "`n>>> $Script $ScriptArgs" -ForegroundColor Cyan
    & cmd /c "docker compose exec -T spark-master $($cmdArgs -join ' ') > outputs\logs\$LogName.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "Spark job gagal: $Script (lihat outputs/logs/$LogName.log)" }
}

Write-Host ">>> Menyalakan klaster Docker" -ForegroundColor Cyan
Invoke-Compose "up -d"
Start-Sleep -Seconds 10

Invoke-Compose "exec -T namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results /oulad/models"
& cmd /c "docker compose exec -T namenode hdfs dfs -test -e /oulad/raw/studentVle.csv" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host ">>> Mengunggah 7 CSV ke /oulad/raw" -ForegroundColor Cyan
    foreach ($file in @("assessments", "courses", "studentAssessment", "studentInfo",
            "studentRegistration", "studentVle", "vle")) {
        Invoke-Compose "exec -T namenode hdfs dfs -put /data/raw/$file.csv /oulad/raw/"
    }
}
Invoke-Compose "exec -T namenode hdfs dfs -ls -h /oulad/raw"

# Eksplorasi dan pemahaman data
Invoke-Spark "early_01_explore.py" -LogName "early_01_explore"
Invoke-Spark "early_02_understand.py" -LogName "early_02_understand"

Write-Host "`n>>> EDA lokal Step 2b" -ForegroundColor Cyan
python src\early_02b_eda_local.py
if ($LASTEXITCODE -ne 0) { throw "EDA lokal gagal" }

# Dataset dini: d30/d60/d120 sebagai pembanding, full sebagai batas atas
Invoke-Spark "early_03_prepare.py" "--include_full" -LogName "early_03_prepare"
Invoke-Spark "early_04_spark_sql.py" -LogName "early_04_spark_sql"

# Training, pembobotan kelas, threshold, skalabilitas, prediksi
Invoke-Spark "early_05_train.py" -LogName "early_05_train"
Invoke-Spark "early_06_class_weight.py" -LogName "early_06_class_weight"
Invoke-Spark "early_07_threshold.py" -LogName "early_07_threshold"
Invoke-Spark "early_08_scalability.py" -LogName "early_08_scalability"
Invoke-Spark "early_09_predict_export.py" -LogName "early_09_predict_export"

Write-Host "`n>>> Visualisasi dan verifikasi lokal" -ForegroundColor Cyan
python src\early_10_visualize.py
if ($LASTEXITCODE -ne 0) { throw "Visualisasi gagal" }
python src\early_11_verify.py
if ($LASTEXITCODE -ne 0) { throw "Verifikasi artefak gagal" }

Write-Host "`nSelesai. Hasil: outputs\early, outputs\visualizations\early, outputs\logs." -ForegroundColor Green
