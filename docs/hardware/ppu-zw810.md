# PPU-ZW810

T-Head PPU-ZW810 cards (96 GB each). The serving runbook is [serve/ppu-zw810/README.md](../../serve/ppu-zw810/README.md).

## Appendix: topology and ICN commands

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
