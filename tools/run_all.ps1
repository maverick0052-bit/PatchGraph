# Runs every long step of the experiment. Finished steps are listed in tools\run_all.done and are skipped.
# Finished AI replies are in data\cache.db. It replaces data\settings.json and the files in results\ with new ones.
$root = Split-Path $PSScriptRoot
Set-Location $root
$env:PYTHONUTF8 = '1'
$log = "$root\results\run_all.log"; $done = "$root\tools\run_all.done"; $models = "$root\tools\models"
$script:servers = @()

function Write-Step($text) { Add-Content -LiteralPath $log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') == $text" -Encoding ascii }

function Stop-Servers {
    foreach ($p in $script:servers) { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; [void]$p.WaitForExit(20000) } }
    $script:servers = @()
}

$options = @{
    chat   = "-m `"$models\Qwen3.5-9B-Q4_K_M.gguf`" --port 8001 -c 8192 -np 1 -ngl 99 --jinja --reasoning-budget 0 --chat-template-kwargs {\`"enable_thinking\`":false}"
    embed  = "-m `"$models\mxbai-embed-large-v1-f16.gguf`" --port 8002 --embedding --pooling cls -c 512 -b 512 -ub 512 -np 1 -ngl 99"
    rerank = "-m `"$models\qwen3-reranker-0.6b-q8_0.gguf`" --port 8003 --reranking -c 4096 -b 4096 -ub 4096 -np 1 -ngl 99"
}
$options.rerankCpu = $options.rerank -replace '-ngl 99', '-ngl 0'
$port = @{ chat = 8001; embed = 8002; rerank = 8003; rerankCpu = 8003 }

function Start-Servers($names) {
    Stop-Servers
    foreach ($n in $names) {
        $p = Start-Process -FilePath "$root\tools\llama\llama-server.exe" -ArgumentList ('--host 127.0.0.1 ' + $options[$n]) -WorkingDirectory "$root\tools" -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\tools\server-$n.out.log" -RedirectStandardError "$root\tools\server-$n.err.log"
        $script:servers += $p
        $ready = $false
        for ($i = 0; $i -lt 180 -and -not $p.HasExited -and -not $ready; $i++) {
            Start-Sleep 1
            try { $ready = (Invoke-WebRequest "http://127.0.0.1:$($port[$n])/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { }
        }
        # a server that exited at once can mean that another program holds the port
        if ($p.HasExited -or -not $ready) { Write-Step "server $n did not start"; return $false }
    }
    return $true
}

function Invoke-Stage($name, $servers, $command) {
    if ((Test-Path $done) -and ((Get-Content $done) -contains $name)) { Write-Step "$name : already done"; return }
    for ($try = 1; $try -le 5; $try++) {
        $t = Get-Date
        Write-Step "$name : start, try $try"
        if (Start-Servers $servers) {
            cmd /c ".venv\Scripts\python.exe -u tools\local.py $command >> results\run_all.log 2>&1"
            $code = $LASTEXITCODE
            Add-Content -LiteralPath $log -Value '' -Encoding ascii
            Write-Step "$name : exit $code after $([int]((Get-Date) - $t).TotalSeconds) s"
            if ($code -eq 0) { Add-Content -LiteralPath $done -Value $name -Encoding ascii; return }
        }
        Stop-Servers
        Start-Sleep 20
    }
    throw "$name failed 5 times"
}

try {
    Write-Step "RUN STARTED, process $PID"
    Invoke-Stage 'dev-facts' @('chat', 'embed') 'tools\extract.py dev vectors'
    Invoke-Stage 'tune' @('embed', 'rerank') 'tune.py'
    Invoke-Stage 'dev-experiment' @('chat', 'embed', 'rerankCpu') 'experiment.py --set dev'
    cmd /c ".venv\Scripts\python.exe tools\check.py >> results\run_all.log 2>&1"
    if ($LASTEXITCODE -ne 0) { Write-Step "RUN STOPPED: the check after the dev experiment did not pass (exit $LASTEXITCODE)"; return }
    Invoke-Stage 'test-facts' @('chat', 'embed') 'tools\extract.py test vectors'
    Invoke-Stage 'test-experiment' @('chat', 'embed', 'rerankCpu') 'experiment.py'
    Invoke-Stage 'full-facts' @('chat', 'embed') 'tools\extract.py full vectors'
    Invoke-Stage 'full-experiment' @('chat', 'embed', 'rerankCpu') 'experiment.py --set full'
    Write-Step 'RUN FINISHED'
} catch { Write-Step "RUN FAILED: $_" }
finally { Stop-Servers; Write-Step 'servers stopped' }
