# SDRAM subsystem: chip contract and controller spec

Phase 4 starts with memory, because at MXFP4 the decoder is bandwidth-bound. This
document is the spec from which both `model/sdram.py` (chip model) and
`rtl/mem/sdram_ctrl.sv` (controller) are written. Nothing here is derived from
the other: the chip model comes from the JEDEC command truth table and timing
rules, the controller comes from the request contract below.

## 1. The chip

A single 16-bit SDR SDRAM, 4 banks x 8,192 rows x 512 columns (= 32 MiB), the
size class of a common 256 Mbit part. One data beat per command (burst length 1,
sequential), CAS latency 2, write latency 0. Signals:

| Pin | Meaning |
|---|---|
| `CLK` | all inputs sampled on the rising edge |
| `CKE` | clock enable, tied high here |
| `CS#` | chip select, active low |
| `RAS#`, `CAS#`, `WE#` | command bits (table below), active low |
| `BA[1:0]` | bank |
| `A[12:0]` | row on ACT, column on RD/WR, mode register on MRS, `A10` = precharge-all flag on PRE |
| `DQ[15:0]` | data, driven by the chip `CL` cycles after RD |
| `DQM[1:0]` | input data mask, one bit per byte, high = masked |

Commands, as `{CS#, RAS#, CAS#, WE#}`:

| Name | Bits | Notes |
|---|---|---|
| NOP | `0111` | none |
| ACT | `0011` | opens `BA` at row `A[12:0]` |
| RD | `0101` | reads column `A[8:0]` of the open row |
| WR | `0100` | writes column `A[8:0]` of the open row |
| PRE | `0010` | precharges `BA`; `A10=1` precharges all banks |
| REF | `0001` | auto-refresh, legal only with all banks precharged |
| MRS | `0000` | load mode register, `A[6:4]=CL`, `A[2:0]=001` (BL=1) |

Timing, in clock cycles, as parameters of both models (`T_RCD`, `T_RP`, `T_RAS`,
`T_RC`, `T_RRD`, `T_WR`, `T_MRD`, `T_RFC`): ACT to RD/WR 2; PRE to ACT 2; ACT to
PRE 5; ACT to ACT, same bank 7; ACT to ACT, different bank 2; last write to PRE
2; MRS to any command 2; REF to any command 6.

Rules the chip model enforces, and which the controller must therefore never
break:

1. RD/WR require the addressed bank to be open, `T_RCD` after its ACT.
2. ACT requires the bank precharged, and not ACTed within `T_RC`.
3. PRE requires the bank open and `T_RAS` past its ACT; after a write, `T_WR`
   past the last column command.
4. REF requires every bank precharged, `T_RP` past the last PRE, and `T_RFC`
   past the previous REF.
5. Two column commands to the same bank are legal in consecutive cycles.

Refresh budget: one REF every `REF_INTERVAL` cycles. At 100 MHz a 8,192-row part
needs 64 ms / 8,192 = 7.8 us, so the default is 780 cycles.

## 2. The controller

One 32-bit word per request, single outstanding request, open-row policy: a bank
stays open between transactions so sequential accesses hit the row. A 32-bit
word is two 16-bit beats at columns `{col, 0}` and `{col, 1}`.

Address map of a byte address `addr` (`addr[1:0]` ignored, word-aligned). Columns
are the low bits, so sequential streaming stays inside one row:

```
w      = addr[24:2]                       // 23-bit word index, 32 MiB
col    = w[7:0]                            // 8-bit word column
bank   = w[9:8]
row    = w[22:10]                          // 13-bit row
half   = beat index (0 = DQ[15:0], 1 = DQ[31:16] of the word)
```

Request/response contract:

- `req_ready` is high only when the controller is idle, holds no latched
  request, and no refresh is due. A request is accepted on `req_valid &&
  req_ready`.
- `req_addr` is a byte address; `req_be[3:0]` masks bytes of `req_wdata`
  (bit *n* high = byte *n* written). `DQM` is derived per halfword, low half
  from `be[1:0]`, high half from `be[3:2]`.
- A read produces exactly one `rsp_valid` pulse with `rsp_rdata`.
- Writes are complete once the request is accepted; there is no write response.
- Refresh has priority at transaction boundaries. The longest a request can wait
  behind a refresh is a precharge-all, `T_RP`, the REF itself, `T_RFC`, and at
  most one in-flight transaction.

Initialisation: the controller issues MRS with `CL` and burst length 1, waits
`T_MRD`, then serves requests.

## 3. Verification

`model/sdram.py` is the chip model; it raises on any timing violation, so
every cocotb run is also a protocol checker. `tb/test_sdram_ctrl.py` drives the
pins through the model and checks read data against an independent expected
memory, plus that the chip's bank/row/column decode matches the map above.
`formal/sdram_ctrl.sby` proves the controller never presents an illegal command:
no ACT to an open bank, no RD/WR to a closed bank, and `T_RAS`/`T_RC`/`T_RRD`
respected at the pins.
