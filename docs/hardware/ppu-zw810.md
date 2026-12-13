# PPU-ZW810

Repository benchmarks on the T-Head PPU-ZW810 exceed vendor slide claims by wide margins, while single-user decode stalls on inter-card synchronization.

## Hardware and topology

Instances here carry four or eight devices with 2.0 TiB host RAM; one observed host ran Ubuntu 24.04. The vendor tool `ppu-smi` reports 98,304 MiB per card, equal to 96 GiB. Device queries report 72 SMs and 64 MB of L2 cache.

On the captured eight-card instance, `ppu-smi topo -m -po` reports 7 ICN link slots per card with links 1, 2 and 6 reading `<inactive>`. Each card reaches four peers over 50 GB/s `ICN1` links and three over `SYS` through PCIe and NUMA interconnects. Under `ppu-smi topo -mp -po`, every pair crosses PCIe and NUMA, confirming ICN carries peer traffic, and `ppu-smi topo -p2p n` reports `OK` for every pair. Two cards map to each of four PPU NUMA nodes, with CPU affinity split across devices 0 to 3 and 4 to 7.

No driver or firmware version is recorded in this repository, nor is a vendor spec sheet. The link pattern and NUMA mapping come from one capture and remain unconfirmed on other instances.

## Measured performance

Repository microbenchmarks on four idle cards under the PPU PyTorch build measured 1.6x the BF16 compute and 1.8x the memory bandwidth of the MetaX C550.

| Metric | Repository measurement | Notes |
| --- | --- | --- |
| BF16 / FP16 matmul | 406.5 to 407.4 / 405.1 to 406.7 TFLOP/s | Cards agreed within 1% |
| FP32 / INT8 matmul | 107.6 to 107.8 TFLOP/s / 666 to 669 TOPS | TF32 off; internal FP32 format unverified |
| 1 GiB memory copy | 2,086 to 2,093 GB/s | Read plus write; 1,864 to 1,879 GB/s write-only |
| Eight-card AllReduce | 157.35 GB/s at 128 MiB; 62.09 µs at 8 KiB | SDK single-process, default algorithm |

External vendor slides claim 123 TFLOP/s BF16 and 246 TOPS INT8. An external vendor spec sheet quotes 2,765 GB/s memory bandwidth.

In repository measurements, single-user decode spent roughly 7 ms across about 96 inter-card synchronizations at 75 µs each, while weight reads took 0.8 ms. Peer copy tests split into two bands near 88 GB/s and 43 GB/s across card pairs. In that AllReduce sweep, numeric and ICN device orders matched within noise, while Ring trailed at small payloads. One loaded benchmark recorded 236 W mean power, 278 W peak, and 48 °C max; no sustained thermal test or eight-card compute measurement exists.

## Stack and operational traps

MACA images from the MetaX stack do not run here. Instances use vLLM or SGLang; `glmctl.sh` and the serving runbook live in [serve/ppu-zw810/README.md](../../serve/ppu-zw810/README.md).

* **Isolated runtimes:** The vLLM stack ran from `/opt` on `vllm 0.31.1.dev0+gdb9527a46.d20261022`, `vllm-sail 0.1.dev1+gbab03b443.d20261022`, and `torch 2.13.0+v0.1.0.ppu2.2.0`. The SGLang controller needs PCCL 2.2.1 at its tested path; it creates or reuses an isolated copy with a separate IPC path and leaves vendor libraries unchanged.
* **Cold-start cost:** Startup stages checkpoints into RAM under `/root/` without integrity checks. Cold staging and cold graph compilation each took about 14 minutes in one session, so reuse live RAM checkpoints and compiled caches.
* **Staging lock:** If staging fails with `OSError: [Errno 16] Device or resource busy` in `fcntl(F_ADD_SEALS)`, retry the same command.
* **Allocator headroom:** Long-context runs hold VRAM near 97.8% because the allocator reserves it, so a 95% VRAM guard fires false alarms.

## Serving runs

All three passing runs below used W8A8 weights, with BF16 KV cache unless noted.

| Model | Config | Repository result |
| --- | --- | --- |
| DeepSeek V4 Flash 0731 | TP4, SGLang 0.5.17, FP8 KV | 3,687 peak output tok/s; 41/41 retrieval to 998,863 tokens; W4A8 preflight only |
| [Qwen3.8-Flash-Next](../models/qwen3.8-flash-next.md) | TP4, vLLM | 60/60 long-context answers to 250K at 124.1 tok/s single-stream; 5,839 tok/s peak at 256 clients |
| GLM-5.3-Flash | TP8, SGLang | 46.3 tok/s at 1 client, 1,145.6 at 64; 1,048,000-token retrieval passed |

On four devices under SGLang 0.5.21, that last model failed before serving with `AssertionError: warp_row_tiles must be greater than 16, got 8` during prefill CUDA graph capture. Disabling prefill graphs hit the same TileLang assertion in decode capture, blocking EAGLE too; no fix has been attempted.

[MiniMax-H3](../models/minimax-h3.md) does not run here: the diffusion module fails to import, and no PPU platform or recipe exists.

## Appendix: ppu-smi capture

```text
[root:~]$ # Clean topology matrix without NIC columns
ppu-smi topo -m -po

# PCIe topology without ICN connections
ppu-smi topo -mp -po

# Actual ICN link states and rated bandwidth
ppu-smi icn -s

# Show which remote devices each ICN link reaches
ppu-smi icn -r

# Check direct ICN peer-to-peer capabilities
ppu-smi topo -p2p n
         PPU0    PPU1    PPU2    PPU3    PPU4    PPU5    PPU6    PPU7    CPU Affinity    NUMA Affinity   PPU NUMA ID
 PPU0    X       ICN1    ICN1    ICN1    SYS     SYS     ICN1    SYS     0-47,96-143     0-1             0
 PPU1    ICN1    X       ICN1    ICN1    SYS     SYS     SYS     ICN1    0-47,96-143     0-1             0
 PPU2    ICN1    ICN1    X       ICN1    ICN1    SYS     SYS     SYS     0-47,96-143     0-1             1
 PPU3    ICN1    ICN1    ICN1    X       SYS     ICN1    SYS     SYS     0-47,96-143     0-1             1
 PPU4    SYS     SYS     ICN1    SYS     X       ICN1    ICN1    ICN1    48-95,144-191   2-3             2
 PPU5    SYS     SYS     SYS     ICN1    ICN1    X       ICN1    ICN1    48-95,144-191   2-3             2
 PPU6    ICN1    SYS     SYS     SYS     ICN1    ICN1    X       ICN1    48-95,144-191   2-3             3
 PPU7    SYS     ICN1    SYS     SYS     ICN1    ICN1    ICN1    X       48-95,144-191   2-3             3

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  ICN# = Connection traversing a bonded set of # ICN links

PPU Rear Group:

  Rear ID 0: PPU 0,1,2,3,4,5,6,7
         PPU0    PPU1    PPU2    PPU3    PPU4    PPU5    PPU6    PPU7    CPU Affinity    NUMA Affinity   PPU NUMA ID
 PPU0    X       SYS     SYS     SYS     SYS     SYS     SYS     SYS     0-47,96-143     0-1             0
 PPU1    SYS     X       SYS     SYS     SYS     SYS     SYS     SYS     0-47,96-143     0-1             0
 PPU2    SYS     SYS     X       SYS     SYS     SYS     SYS     SYS     0-47,96-143     0-1             1
 PPU3    SYS     SYS     SYS     X       SYS     SYS     SYS     SYS     0-47,96-143     0-1             1
 PPU4    SYS     SYS     SYS     SYS     X       SYS     SYS     SYS     48-95,144-191   2-3             2
 PPU5    SYS     SYS     SYS     SYS     SYS     X       SYS     SYS     48-95,144-191   2-3             2
 PPU6    SYS     SYS     SYS     SYS     SYS     SYS     X       SYS     48-95,144-191   2-3             3
 PPU7    SYS     SYS     SYS     SYS     SYS     SYS     SYS     X       48-95,144-191   2-3             3

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge

PPU Rear Group:

  Rear ID 0: PPU 0,1,2,3,4,5,6,7
PPU 0: PPU-ZW810 (UUID: GPU-019e101a-4621-0316-0000-000000d6a841)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 1: PPU-ZW810 (UUID: GPU-019e101a-4621-0306-0000-0000a083b378)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 2: PPU-ZW810 (UUID: GPU-019e101a-4651-0a14-0000-0000a0206163)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 3: PPU-ZW810 (UUID: GPU-019e101a-06f1-0020-0000-0000e024e230)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 4: PPU-ZW810 (UUID: GPU-019e101a-0641-0100-0000-0000e0a38679)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 5: PPU-ZW810 (UUID: GPU-019e101a-4691-0708-0000-0000201e012d)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 6: PPU-ZW810 (UUID: GPU-019e101a-4641-0014-0000-00008065755a)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 7: PPU-ZW810 (UUID: GPU-019e101a-4611-0508-0000-000020ed2e0c)
    Link 0: 50 GB/s
    Link 1: <inactive>
    Link 2: <inactive>
    Link 3: 50 GB/s
    Link 4: 50 GB/s
    Link 5: 50 GB/s
    Link 6: <inactive>
PPU 0: PPU-ZW810 (UUID: GPU-019e101a-4621-0316-0000-000000d6a841)
    Link 0: Remote Device 00000001:AA:00.0: Link 0
    Link 3: Remote Device 00000000:A2:00.0: Link 3
    Link 4: Remote Device 00000000:C6:00.0: Link 4
    Link 5: Remote Device 00000000:7E:00.0: Link 3
PPU 1: PPU-ZW810 (UUID: GPU-019e101a-4621-0306-0000-0000a083b378)
    Link 0: Remote Device 00000001:CE:00.0: Link 0
    Link 3: Remote Device 00000000:08:00.0: Link 5
    Link 4: Remote Device 00000000:A2:00.0: Link 4
    Link 5: Remote Device 00000000:C6:00.0: Link 5
PPU 2: PPU-ZW810 (UUID: GPU-019e101a-4651-0a14-0000-0000a0206163)
    Link 0: Remote Device 00000001:10:00.0: Link 0
    Link 3: Remote Device 00000000:08:00.0: Link 3
    Link 4: Remote Device 00000000:7E:00.0: Link 4
    Link 5: Remote Device 00000000:C6:00.0: Link 3
PPU 3: PPU-ZW810 (UUID: GPU-019e101a-06f1-0020-0000-0000e024e230)
    Link 0: Remote Device 00000001:86:00.0: Link 0
    Link 3: Remote Device 00000000:A2:00.0: Link 5
    Link 4: Remote Device 00000000:08:00.0: Link 4
    Link 5: Remote Device 00000000:7E:00.0: Link 5
PPU 4: PPU-ZW810 (UUID: GPU-019e101a-0641-0100-0000-0000e0a38679)
    Link 0: Remote Device 00000000:A2:00.0: Link 0
    Link 3: Remote Device 00000001:AA:00.0: Link 3
    Link 4: Remote Device 00000001:CE:00.0: Link 4
    Link 5: Remote Device 00000001:86:00.0: Link 3
PPU 5: PPU-ZW810 (UUID: GPU-019e101a-4691-0708-0000-0000201e012d)
    Link 0: Remote Device 00000000:C6:00.0: Link 0
    Link 3: Remote Device 00000001:10:00.0: Link 5
    Link 4: Remote Device 00000001:AA:00.0: Link 4
    Link 5: Remote Device 00000001:CE:00.0: Link 5
PPU 6: PPU-ZW810 (UUID: GPU-019e101a-4641-0014-0000-00008065755a)
    Link 0: Remote Device 00000000:08:00.0: Link 0
    Link 3: Remote Device 00000001:10:00.0: Link 3
    Link 4: Remote Device 00000001:86:00.0: Link 4
    Link 5: Remote Device 00000001:CE:00.0: Link 3
PPU 7: PPU-ZW810 (UUID: GPU-019e101a-4611-0508-0000-000020ed2e0c)
    Link 0: Remote Device 00000000:7E:00.0: Link 0
    Link 3: Remote Device 00000001:AA:00.0: Link 5
    Link 4: Remote Device 00000001:10:00.0: Link 4
    Link 5: Remote Device 00000001:86:00.0: Link 5
         PPU0    PPU1    PPU2    PPU3    PPU4    PPU5    PPU6    PPU7
 PPU0    X       OK      OK      OK      OK      OK      OK      OK
 PPU1    OK      X       OK      OK      OK      OK      OK      OK
 PPU2    OK      OK      X       OK      OK      OK      OK      OK
 PPU3    OK      OK      OK      X       OK      OK      OK      OK
 PPU4    OK      OK      OK      OK      X       OK      OK      OK
 PPU5    OK      OK      OK      OK      OK      X       OK      OK
 PPU6    OK      OK      OK      OK      OK      OK      X       OK
 PPU7    OK      OK      OK      OK      OK      OK      OK      X

Legend:

  X    = Self
  OK   = Status Ok
  CNS  = Chipset not supported
  PNS  = PPU not supported
  TNS  = Topology not supported
  NS   = Not supported
  U    = Unknown
[root:~]$
```
