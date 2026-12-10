"""Unit tests for the SDRAM chip model itself (no RTL)."""
from __future__ import annotations

import pytest

from model.sdram import (
    CMD_ACT,
    CMD_NOP,
    CMD_PRE,
    CMD_RD,
    CMD_REF,
    CMD_WR,
    SdramChip,
    SdramTimingError,
)


def test_write_read_roundtrip():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=1, a=17)
    chip.step(CMD_NOP)
    chip.step(CMD_WR, ba=1, a=9, dq_in=0xBEEF)
    chip.step(CMD_NOP)
    chip.step(CMD_RD, ba=1, a=9)
    assert chip.step(CMD_NOP) is None
    assert chip.step(CMD_NOP) == 0xBEEF


def test_dqm_masks_bytes():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=0, a=0)
    chip.step(CMD_NOP)
    chip.step(CMD_WR, ba=0, a=3, dqm=0b10, dq_in=0x1234)
    assert chip.mem[(0, 0, 3)] == 0x0034


def test_act_to_closed_bank_violation():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=2, a=5)
    with pytest.raises(SdramTimingError):
        chip.step(CMD_ACT, ba=2, a=6)


def test_t_rcd_violation():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=0, a=0)
    with pytest.raises(SdramTimingError):
        chip.step(CMD_RD, ba=0, a=0)


def test_t_ras_violation():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=0, a=0)
    chip.step(CMD_NOP)
    with pytest.raises(SdramTimingError):
        chip.step(CMD_PRE, ba=0)


def test_refresh_requires_precharge():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=3, a=1)
    with pytest.raises(SdramTimingError):
        chip.step(CMD_REF)


def test_refresh_after_precharge_is_legal():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=3, a=1)
    for _ in range(4):
        chip.step(CMD_NOP)
    chip.step(CMD_PRE, ba=3)
    chip.step(CMD_NOP)
    chip.step(CMD_REF)
    assert chip.stats["REF"] == 1


def test_t_rp_violation_after_precharge():
    chip = SdramChip()
    chip.step(CMD_ACT, ba=0, a=0)
    for _ in range(4):
        chip.step(CMD_NOP)
    chip.step(CMD_PRE, ba=0)
    with pytest.raises(SdramTimingError):
        chip.step(CMD_ACT, ba=0, a=1)
