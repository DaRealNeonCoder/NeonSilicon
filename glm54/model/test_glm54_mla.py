import math
import numpy as np
import pytest
from model.rope import yarn_phase_u16
from glm54.model.mla_rope_unit import CONTEXT, ROM, STEPS, frequencies, phase, render, rotate


def test_every_text_phase():
    # Work modulo one turn. Splitting off eight bits allows uint64 to
    # retain the exact rounding decision for a 72-bit product.
    pos = np.arange(CONTEXT,dtype=np.uint64)
    for yarn in (False,True):
        for i,f in enumerate(frequencies(yarn)):
            step = STEPS[yarn][i]
            low = pos * np.uint64(step & 255)
            high = pos * np.uint64(step >> 8) + (low >> 8)
            up = ((high >> 47) & 1) & (((high & ((1<<47)-1)) != 0) |
                                       ((low & 255) != 0) | (((high >> 48) & 1) != 0))
            actual = ((high >> 48) + up).astype(np.uint16)
            expected = np.rint(pos * f / math.tau * 65536).astype(np.uint64).astype(np.uint16)
            np.testing.assert_array_equal(actual,expected,err_msg=f"pair={i} yarn={yarn}")


def test_phase_rom():
    assert ROM.read_text() == render()
    for yarn in (False,True):
        for i,freq in enumerate(frequencies(yarn)):
            for pos in (0,1,4096,32768,65536,CONTEXT-1):
                assert phase(pos,i,yarn) == yarn_phase_u16(pos,freq)
    assert phase(CONTEXT-1,31,True) != phase(CONTEXT-1,31,False)
    with pytest.raises(ValueError):
        phase(CONTEXT,0)


def test_position_zero():
    prefix = [0x7fc00001,0x80000001]*96
    head = prefix + [0x3f800000,0xbf800000]*32
    assert rotate(head,0) == head
    assert rotate(head,CONTEXT-1)[:192] == prefix
    with pytest.raises(ValueError):
        rotate(head[:-1],1)
