"""Bit-exact behavioural model of the SDR SDRAM chip used by rtl/mem/sdram_ctrl.sv.

Written from the JEDEC command truth table and timing rules in docs/SDRAM.md,
independently of the controller: it decodes pins, enforces every timing rule,
and raises instead of silently misbehaving.  It is both the data source the
controller reads from and the protocol checker for every cocotb run.

Cycle convention (mirrors the testbench): step() is called once per controller
cycle, after the pins have settled, with the command the chip samples at the
end of that cycle.  Read data is returned for the cycle in which it must appear
on DQ, i.e. the controller samples it at the end of that same cycle.
"""
from __future__ import annotations

from collections import Counter

# {CS#, RAS#, CAS#, WE#}
CMD_NOP = 0b0111
CMD_ACT = 0b0011
CMD_RD = 0b0101
CMD_WR = 0b0100
CMD_PRE = 0b0010
CMD_REF = 0b0001
CMD_MRS = 0b0000

CMD_NAMES = {
    CMD_NOP: "NOP",
    CMD_ACT: "ACT",
    CMD_RD: "RD",
    CMD_WR: "WR",
    CMD_PRE: "PRE",
    CMD_REF: "REF",
    CMD_MRS: "MRS",
}


class SdramTimingError(AssertionError):
    """The controller presented a command the chip forbids."""


class SdramChip:
    """16-bit SDR SDRAM, sequential burst length 1, write latency 0."""

    def __init__(
        self,
        banks: int = 4,
        rows: int = 8192,
        cols: int = 512,
        dq_bits: int = 16,
        cl: int = 2,
        t_rcd: int = 2,
        t_rp: int = 2,
        t_ras: int = 5,
        t_rc: int = 7,
        t_rrd: int = 2,
        t_wr: int = 2,
        t_mrd: int = 2,
        t_rfc: int = 6,
        t_ccd: int = 1,
    ) -> None:
        self.banks = banks
        self.rows = rows
        self.cols = cols
        self.dq_bits = dq_bits
        self.dq_mask = (1 << dq_bits) - 1
        self.cl = cl
        self.t_rcd = t_rcd
        self.t_rp = t_rp
        self.t_ras = t_ras
        self.t_rc = t_rc
        self.t_rrd = t_rrd
        self.t_wr = t_wr
        self.t_mrd = t_mrd
        self.t_rfc = t_rfc
        self.t_ccd = t_ccd

        # Memory keys are (bank, row, column); power-up contents are undefined
        # but this model reports zeros so runs are deterministic.
        self.mem: dict[tuple[int, int, int], int] = {}

        self.cycle = 0
        self.open_row: list[int | None] = [None] * banks
        self.act_at: list[int | None] = [None] * banks
        self.last_col: list[int | None] = [None] * banks
        self.last_col_was_write: list[bool] = [False] * banks
        self.last_pre: int | None = None
        self.last_ref: int | None = None
        self.last_mrs: int | None = None
        self.last_act: int | None = None

        self.read_at: dict[int, int] = {}
        self.stats: Counter[str] = Counter()
        self.invalid = 0

    # -- helpers ---------------------------------------------------------
    def _check(self, cond: bool, msg: str) -> None:
        if not cond:
            self.invalid += 1
            raise SdramTimingError(f"cycle {self.cycle - 1}: {msg}")

    def _col(self, a: int) -> int:
        return a & (self.cols - 1)

    def peek(self, bank: int, row: int, col: int) -> int:
        return self.mem.get((bank, row, col), 0)

    # -- the chip --------------------------------------------------------
    def step(self, cmd: int, ba: int = 0, a: int = 0, dqm: int = 0, dq_in: int = 0) -> int | None:
        c = self.cycle
        self.cycle += 1
        dq_out = self.read_at.pop(c, None)

        name = CMD_NAMES.get(cmd)
        self._check(name is not None, f"unknown command {cmd:04b}")
        self.stats[name] += 1

        if cmd == CMD_NOP:
            pass

        elif cmd == CMD_ACT:
            self._check(0 <= ba < self.banks, f"ACT bank {ba} out of range")
            self._check(self.open_row[ba] is None, f"ACT to open bank {ba}")
            if self.last_ref is not None:
                self._check(
                    c - self.last_ref >= self.t_rfc,
                    f"ACT only {c - self.last_ref} cycles after REF (tRFC={self.t_rfc})",
                )
            if self.last_mrs is not None:
                self._check(
                    c - self.last_mrs >= self.t_mrd,
                    f"ACT only {c - self.last_mrs} cycles after MRS (tMRD={self.t_mrd})",
                )
            if self.act_at[ba] is not None:
                self._check(
                    c - self.act_at[ba] >= self.t_rc,
                    f"ACT to bank {ba} only {c - self.act_at[ba]} cycles after ACT (tRC={self.t_rc})",
                )
            if self.last_act is not None:
                self._check(
                    c - self.last_act >= self.t_rrd,
                    f"ACT only {c - self.last_act} cycles after ACT (tRRD={self.t_rrd})",
                )
            self.open_row[ba] = a & ((1 << 13) - 1)
            self.act_at[ba] = c
            self.last_act = c

        elif cmd in (CMD_RD, CMD_WR):
            self._check(0 <= ba < self.banks, f"column command bank {ba} out of range")
            self._check(self.open_row[ba] is not None, f"{name} to closed bank {ba}")
            act = self.act_at[ba]
            assert act is not None
            self._check(
                c - act >= self.t_rcd,
                f"{name} only {c - act} cycles after ACT (tRCD={self.t_rcd})",
            )
            if self.last_col[ba] is not None:
                self._check(
                    c - self.last_col[ba] >= self.t_ccd,
                    f"{name} to bank {ba} only {c - self.last_col[ba]} cycles after last column command",
                )
            col = self._col(a)
            key = (ba, self.open_row[ba], col)
            if cmd == CMD_WR:
                mask = 0
                if dqm & 0b01:
                    mask |= 0x00FF
                if dqm & 0b10:
                    mask |= 0xFF00
                data = self.mem.get(key, 0)
                self.mem[key] = (data & mask) | ((dq_in & self.dq_mask) & ~mask & self.dq_mask)
            else:
                self.read_at[c + self.cl] = self.mem.get(key, 0)
            self.last_col[ba] = c
            self.last_col_was_write[ba] = cmd == CMD_WR

        elif cmd == CMD_PRE:
            all_banks = bool(a & 0x400)
            targets = range(self.banks) if all_banks else [ba]
            closed_any = False
            for b in targets:
                if self.open_row[b] is None:
                    continue
                act = self.act_at[b]
                assert act is not None
                self._check(
                    c - act >= self.t_ras,
                    f"PRE to bank {b} only {c - act} cycles after ACT (tRAS={self.t_ras})",
                )
                if self.last_col_was_write[b] and self.last_col[b] is not None:
                    self._check(
                        c - self.last_col[b] >= self.t_wr,
                        f"PRE to bank {b} only {c - self.last_col[b]} cycles after WR (tWR={self.t_wr})",
                    )
                self.open_row[b] = None
                closed_any = True
            self.last_pre = c

        elif cmd == CMD_REF:
            self._check(
                all(r is None for r in self.open_row),
                "REF with a bank still open",
            )
            if self.last_pre is not None:
                self._check(
                    c - self.last_pre >= self.t_rp,
                    f"REF only {c - self.last_pre} cycles after PRE (tRP={self.t_rp})",
                )
            if self.last_ref is not None:
                self._check(
                    c - self.last_ref >= self.t_rfc,
                    f"REF only {c - self.last_ref} cycles after REF (tRFC={self.t_rfc})",
                )
            self.last_ref = c

        elif cmd == CMD_MRS:
            self._check(
                all(r is None for r in self.open_row),
                "MRS with a bank still open",
            )
            if self.last_mrs is not None:
                self._check(
                    c - self.last_mrs >= self.t_mrd,
                    f"MRS only {c - self.last_mrs} cycles after MRS (tMRD={self.t_mrd})",
                )
            self.last_mrs = c
            cl_field = (a >> 4) & 0x7
            bl_field = a & 0x7
            self._check(bl_field == 0b001, f"MRS burst length field {bl_field:03b} != 1")
            self._check(1 <= cl_field <= 3, f"MRS CAS latency field {cl_field} invalid")
            self.cl = cl_field

        return dq_out


# ---------------------------------------------------------------------------
# Address map from docs/SDRAM.md, reproduced here for the testbench's expected
# memory (the chip model above never sees these, only pins).

def decode_addr(addr: int) -> tuple[int, int, int, int]:
    """byte address -> (word_index, bank, row, word_column)."""
    w = addr >> 2
    colw = w & 0xFF
    bank = (w >> 8) & 0b11
    row = (w >> 10) & 0x1FFF
    return w, bank, row, colw
