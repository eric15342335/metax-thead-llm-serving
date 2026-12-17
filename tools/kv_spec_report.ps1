<#
.SYNOPSIS
Print the KV cache and speculative decoding tables for one or more serving hosts.

.DESCRIPTION
Runs lib/kv_spec_report.py on each host through tools/sx.ps1 (so it reuses the
existing SSH path and server.env) and renders its JSON as the two Markdown
tables the workspace reports use. The collector must already be on the host:
serve/c550/bootstrap.sh puts it at /root/deepseek-w8a8/kv_spec_report.py.

A figure the engine does not export prints as "not exported", so an engine
version that renames or drops a metric leaves one cell empty and the rest intact.

.EXAMPLE
.\tools\kv_spec_report.ps1 -Ports 31070,31550

.EXAMPLE
.\tools\kv_spec_report.ps1 -Ports 31070 -Json | Set-Content kv-spec-31070.json
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [int[]]$Ports,

    # Print the collector's JSON instead of the tables.
    [switch]$Json,

    # Show a batch size whose share of all decode samples reaches this fraction,
    # on top of the milestone sizes. 0 shows every batch size the log holds.
    [double]$MinShare = 0.05,

    [string]$Remote = '/root/deepseek-w8a8/kv_spec_report.py'
)

$ErrorActionPreference = 'Stop'
$sx = Join-Path $PSScriptRoot 'sx.ps1'
$milestones = @(1, 2, 4, 8, 16, 32, 64)

function Format-Number {
    param($Value, [int]$Decimals = 0, [string]$Suffix = '')
    if ($null -eq $Value) { return 'not exported' }
    $text = [string]::Format("{0:N$Decimals}", $Value)
    return "$text$Suffix"
}

function Format-Gib {
    param($Bytes)
    if ($null -eq $Bytes) { return 'not exported' }
    return (Format-Number ($Bytes / 1GB) 1 ' GiB')
}

function Write-KvTable {
    param($Data, [int]$Port)

    $l1 = $Data.l1
    $l2 = $Data.l2
    $l3 = $Data.l3
    $pf = $Data.prefill

    $pools = $l1.pools | ForEach-Object { (Format-Number $_.size_gb 2 ' GB') }
    $l1Tokens = if ($l1.pools.Count) { Format-Number $l1.pools[0].tokens } else { 'not exported' }
    $l1Dtype = if ($l1.pools.Count) { $l1.pools[0].dtype } else { 'unknown' }

    $l2Share = ''
    if ($null -ne $l2.used_tokens -and $l2.total_tokens) {
        $l2Share = " ({0:P1})" -f ($l2.used_tokens / $l2.total_tokens)
    }

    $l3Capacity = if ($null -ne $l3.shared_gib) {
        (Format-Number $l3.shared_gib 1 ' GiB shared registered (token count not exported)')
    } else { 'not exported' }
    $l3Notes = 'no SharedRAMHiCache pool in this log'
    if ($l3.config) {
        $l3Notes = "max_kv_gb=$($l3.config.max_kv_gb), extra_shared_gb=$($l3.config.extra_shared_gb), " +
        "rank_local_gb=$($l3.config.rank_local_gb), workers=$($l3.config.workers), shm_dir=$($l3.config.shm_dir)"
    }

    "## KV Cache Table - port $Port ($($Data.host))"
    ''
    # ConvertFrom-Json turns the ISO timestamp into local time; the tables say UTC.
    $collected = $Data.collected_utc
    if ($collected -is [datetime]) {
        $collected = $collected.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
    "Model ``$($Data.model)``, log ``$($Data.log)``, collected $collected."
    ''
    '| Tier | Backing | Capacity (KV tokens) | Live Used (KV tokens) | Footprint / Notes |'
    '| --- | --- | --- | --- | --- |'
    "| L1 (HBM) | device, ``$l1Dtype`` | $l1Tokens per rank | $(Format-Number $l1.used_tokens) | $($pools -join ' + ') per rank |"
    "| L2 (Host Pinned) | SGLang hierarchical host pool | $(Format-Number $l2.total_tokens) | $(Format-Number $l2.used_tokens)$l2Share | $(Format-Number $l2.host_gb 2 ' GB') per rank; mamba states $(Format-Number $l2.mamba_used_states) / $(Format-Number $l2.mamba_total_states) |"
    "| L3 (``SharedRAMHiCache`` ``/dev/shm``) | $($l3.shm_dir) | $l3Capacity | $(Format-Gib $l3.shm_bytes) resident | $l3Notes |"
    "| Total Pool | L1 + L2 + L3 | not exported (L3 is sized in GiB, not tokens) | - | Running $(Format-Number $Data.live.running_reqs), queued $(Format-Number $Data.live.queue_reqs) |"
    ''

    $hit = if ($null -ne $pf.hit_rate) { '{0:N4}' -f $pf.hit_rate } else { 'not exported' }
    $gauge = Format-Number $pf.cache_hit_rate_gauge 4
    "Prefill hit breakdown: ``cache_hit_rate`` $hit over the log " +
    "($(Format-Number $pf.cached_tokens) cached vs $(Format-Number $pf.new_tokens) new tokens, " +
    "$(Format-Number $pf.batches) prefill batches); instantaneous gauge $gauge. " +
    'No `device_hit` / `host_hit` / `storage_hit` split is exported; nearest proxies: ' +
    "``load_back_tokens_total`` (kv) $(Format-Number $pf.load_back_tokens) = L2 to L1, " +
    "``hicache_backup_tokens_total`` (kv) $(Format-Number $pf.backup_tokens) = L1 to L2, " +
    "``evicted_tokens_total`` $(Format-Number $pf.evicted_tokens), " +
    "``storage_prefetch_unfulfilled_tokens_total{reason=`"already_cached`"}`` $(Format-Number $pf.prefetch_already_cached), " +
    "dropped $(Format-Number $pf.dropped_host_pressure) (host_pressure) and $(Format-Number $pf.dropped_unbacked_eviction) (write_through_unbacked_eviction)."
    ''
}

function Write-SpecTable {
    param($Data, [int]$Port)

    $spec = $Data.spec
    $rows = @($spec.rows)
    $samples = ($rows | Measure-Object -Property samples -Sum).Sum
    $shown = $rows | Where-Object {
        $milestones -contains $_.batch_size -or
        ($MinShare -le 0) -or
        ($samples -gt 0 -and ($_.samples / $samples) -ge $MinShare)
    }

    $graph = if ($spec.cuda_graph_bs_decode) { ($spec.cuda_graph_bs_decode -join ', ') } else { 'not exported' }
    $specArgs = ($spec.launch_args.PSObject.Properties | ForEach-Object { "``$($_.Name)`` $($_.Value)" }) -join ', '
    if (-not $specArgs) { $specArgs = 'not in log' }

    "## Speculative Decoding Table - port $Port ($($Data.host))"
    ''
    "Active config: $specArgs; ``spec_num_steps`` $(Format-Number $spec.num_steps), " +
    "``spec_num_draft_tokens`` $(Format-Number $spec.num_draft_tokens), " +
    "``spec_verify_calls_total`` $(Format-Number $spec.verify_calls_total). " +
    "Decode CUDA graph batch sizes: $graph."
    ''
    '| Batch Size (#running-req) | Samples (n) | Mean accept_len | Mean accept_rate | Mean agg tok/s | Per-stream tok/s | Peak agg tok/s |'
    '| --- | --- | --- | --- | --- | --- | --- |'
    foreach ($row in $shown) {
        $flag = if ($row.in_cuda_graph) { '' } else { ' *' }
        $perStream = if ($row.batch_size) { $row.mean_throughput / $row.batch_size } else { 0 }
        "| $($row.batch_size)$flag | $(Format-Number $row.samples) | $(Format-Number $row.accept_len 2) | $(Format-Number $row.accept_rate 3) | $('{0:N1}' -f $row.mean_throughput) | $('{0:N1}' -f $perStream) | $('{0:N1}' -f $row.peak_throughput) |"
    }
    if ($shown | Where-Object { -not $_.in_cuda_graph }) {
        ''
        '`*` some decode steps at this batch size ran outside the decode CUDA graph: the log says `cuda graph: False`, or, where the log omits that field, the size is above the largest captured size.'
    }
    ''
    "Rows are live traffic, not a controlled sweep, so each batch size mixes prompt lengths and cache states."
    ''
}

if (-not (Test-Path $sx)) { throw "Missing $sx" }

foreach ($port in $Ports) {
    $raw = & $sx -p $port "python3 $Remote"
    if ($LASTEXITCODE -ne 0) { throw "Collector failed on port ${port} (exit $LASTEXITCODE)" }
    # ssh writes its own progress lines, so start the document at the first brace.
    $text = ($raw -join "`n")
    $start = $text.IndexOf('{')
    if ($start -gt 0) { $text = $text.Substring($start) }
    if ($Json) { $text; continue }
    try {
        $data = $text | ConvertFrom-Json
    }
    catch {
        throw "Port ${port} did not return JSON. First 200 characters: $($text.Substring(0, [Math]::Min(200, $text.Length)))"
    }
    Write-KvTable -Data $data -Port $port
    Write-SpecTable -Data $data -Port $port
}
