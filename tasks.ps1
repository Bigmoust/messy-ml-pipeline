param(
  [Parameter(Mandatory=$true)]
  [ValidateSet("install","ingest","validate","train","evaluate","predict","monitor","retrain","all")]
  [string]$task
)

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$config = Join-Path $PSScriptRoot "configs\config.yaml"

function Run([string]$cmd) {
  Write-Host "[RUN] $cmd"
  iex $cmd
  if ($LASTEXITCODE -ne 0) { throw "Command failed: $cmd" }
}

switch ($task) {
  "install"  { Run "$py -m pip install -r requirements.txt" }
  "ingest"   { Run "$py -m src.data.ingest --config $config" }
  "validate" {
    Run "$py -m src.data.validate --config $config --split train"
    Run "$py -m src.data.validate --config $config --split test"
    Run "$py -m src.data.validate --config $config --split reference"
    Run "$py -m src.data.validate --config $config --split current"
  }
  "train"    { Run "$py -m src.models.train --config $config" }
  "evaluate" { Run "$py -m src.models.evaluate --config $config" }
  "predict"  { Run "$py -m src.serve.batch_predict --config $config --input data/test.csv" }
  "monitor"  { Run "$py -m src.monitor.drift --config $config" }
  "retrain"  { Run "$py -m src.pipelines.retrain --config $config" }
  "all"      {
    Run "$py -m pip install -r requirements.txt"
    Run "$py -m src.data.ingest --config $config"
    Run "$py -m src.data.validate --config $config --split train"
    Run "$py -m src.data.validate --config $config --split test"
    Run "$py -m src.models.train --config $config"
    Run "$py -m src.models.evaluate --config $config"
    Run "$py -m src.serve.batch_predict --config $config --input data/test.csv"
    Run "$py -m src.monitor.drift --config $config"
    Run "$py -m src.pipelines.retrain --config $config"
  }
}
