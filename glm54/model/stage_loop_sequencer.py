"""Expand the frozen layer schedule into physical visits, independent of RTL."""

from .glm54_types import MINI_CONSTS, MODEL_CONSTS, IntertilePkt as Packet, LayerPhase as Phase


def schedule(mini, count, drafts):
    c = MINI_CONSTS if mini else MODEL_CONSTS
    pre = c["loop_prelude_layers"]
    end = pre + c["loop_layers"]
    n = c["num_hidden_layers"]
    visits = []
    for phase, layers in (
        (Phase.PHASE_PRELUDE, range(0, pre, 2)),
        (Phase.PHASE_LOOP_PASS1, range(pre, end, 2)),
        (Phase.PHASE_LOOP_PASS2, range(pre, end, 2)),
        (Phase.PHASE_CODA, range(end, n, 2)),
    ):
        for layer in layers:
            visits.append((layer//2, phase, layer))
    for i, (stage, phase, layer) in enumerate(visits):
        dest, after, _ = visits[(i+1) % len(visits)]
        packet = Packet.PKT_ACT_FORWARD
        if dest == 0:
            packet = Packet.PKT_MTP_RETURN
        elif after == Phase.PHASE_LOOP_PASS2 and phase != after:
            packet = Packet.PKT_LOOP_RETURN
        mask = (1 << count)-1
        # layer, phase, token mask, dense, gate, save entry, replay, draft index
        ops = [(j, phase, mask, j < c["first_k_dense_replace"], False, j == pre,
                phase == Phase.PHASE_LOOP_PASS2, 0) for j in (layer, layer+1)]
        if layer+2 == end:
            ops.append((layer+1, phase, mask, False, True, False, False, 0))
        draft_ops = [(n, Phase.PHASE_MTP_DRAFT, 1, True, False, False, False, j)
                     for j in range(drafts)] if dest == 0 else []
        yield stage, phase, ops, draft_ops, (packet, dest, after, drafts+1 if dest == 0 else count)
