# Source-derived calculation for the installed MetaX vLLM 0.28 DeepSeek V4 cache.
# Fixed inputs: BF16 main KV, INT8 indexer, block256, prefill budget4096,
# one concurrent scheduler batch, no speculative decoding, 43 model layers.
$ErrorActionPreference = 'Stop'

# First43 compress ratios: 2 uncompressed, 21 C4, 20 C128.
# Page bytes: C4 attention64*512*2, C4 index64*132, C128 attention2*512*2.
$tupleBytes = 65536 + 8448 + 2048
$poolBlockBytes = 21 * 65536 + 21 * 8448 + 20 * 2048
# Group tuple counts21,43,21,20 select padding size22 in _approximate_gcd.
$startupBlockBytes = 22 * $tupleBytes

# Recover integer block count from int(blocks / 1722 * 8192) == 49213.
$poolBlocks = [int][math]::Ceiling(49213 * 1722 / 8192)
if ([math]::Floor($poolBlocks * 8192 / 1722) -ne 49213) {
    throw 'Observed 8K capacity did not reproduce.'
}
if ([math]::Floor(($poolBlocks + 1) * 8192 / 1722) -eq 49213) {
    throw 'Observed capacity does not uniquely determine block count.'
}

$rows = foreach ($length in 8192, 32768, 65536, 131072, 262144, 524288, 1048576) {
    # SWA: two groups; C4 compressor and C128 compressor: one group each.
    $swa = [math]::Ceiling([math]::Min(127 + 4096, $length) / 64) + 1
    $c4State = [math]::Ceiling([math]::Min(7 + 4096, $length) / 4) + 1
    $c128State = [math]::Ceiling([math]::Min(127 + 4096, $length) / 8) + 1
    $pages = [math]::Ceiling($length / 256) + 2 * $swa + $c4State + $c128State
    [pscustomobject]@{
        ContextTokens = $length
        BlocksPerRequest = $pages
        PhysicalCacheGiBPerGPU = [math]::Round($pages * $poolBlockBytes / 1GB, 6)
        ConservativeStartupGiBPerGPU = [math]::Round($pages * $startupBlockBytes / 1GB, 6)
        FullRequestsCacheOnly = [math]::Floor($poolBlocks / $pages)
    }
}
[pscustomobject]@{
    PoolBlocks = $poolBlocks
    PoolBlockBytes = $poolBlockBytes
    AllocatedPoolGiBPerGPU = $poolBlocks * $poolBlockBytes / 1GB
    Rows = @($rows)
} | ConvertTo-Json -Depth 4
