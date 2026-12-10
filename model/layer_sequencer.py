"""Independent Python golden model for rtl/ctrl/layer_sequencer.sv."""

from dataclasses import dataclass
from enum import IntEnum


class SeqState(IntEnum):
    IDLE = 0
    LAYER_START = 1
    RMSNORM_ATTN = 2
    QKV_PROJ = 3
    ROPE = 4
    KV_UPDATE = 5
    ATTN_SCORE_SOFTMAX = 6
    O_PROJ = 7
    RESIDUAL_1 = 8
    RMSNORM_MLP = 9
    ROUTER_TOP4 = 10
    EXPERT_LOOP = 11
    RESIDUAL_2 = 12
    NEXT_LAYER = 13
    DONE = 14


SUBBLOCK_STATES = (
    SeqState.RMSNORM_ATTN,
    SeqState.QKV_PROJ,
    SeqState.ROPE,
    SeqState.KV_UPDATE,
    SeqState.ATTN_SCORE_SOFTMAX,
    SeqState.O_PROJ,
    SeqState.RESIDUAL_1,
    SeqState.RMSNORM_MLP,
    SeqState.ROUTER_TOP4,
    SeqState.EXPERT_LOOP,
    SeqState.RESIDUAL_2,
)

STATE_TO_SUBBLOCK = {
    SeqState.RMSNORM_ATTN: "rmsnorm_attn",
    SeqState.QKV_PROJ: "qkv_proj",
    SeqState.ROPE: "rope",
    SeqState.KV_UPDATE: "kv_update",
    SeqState.ATTN_SCORE_SOFTMAX: "attn_score",
    SeqState.O_PROJ: "o_proj",
    SeqState.RESIDUAL_1: "residual_1",
    SeqState.RMSNORM_MLP: "rmsnorm_mlp",
    SeqState.ROUTER_TOP4: "router_top4",
    SeqState.EXPERT_LOOP: "expert",
    SeqState.RESIDUAL_2: "residual_2",
}

NEXT_SUBBLOCK_STATE = {
    SeqState.RMSNORM_ATTN: SeqState.QKV_PROJ,
    SeqState.QKV_PROJ: SeqState.ROPE,
    SeqState.ROPE: SeqState.KV_UPDATE,
    SeqState.KV_UPDATE: SeqState.ATTN_SCORE_SOFTMAX,
    SeqState.ATTN_SCORE_SOFTMAX: SeqState.O_PROJ,
    SeqState.O_PROJ: SeqState.RESIDUAL_1,
    SeqState.RESIDUAL_1: SeqState.RMSNORM_MLP,
    SeqState.RMSNORM_MLP: SeqState.ROUTER_TOP4,
    SeqState.ROUTER_TOP4: SeqState.EXPERT_LOOP,
    SeqState.RESIDUAL_2: SeqState.NEXT_LAYER,
}


@dataclass
class SequencerOutputs:
    state: SeqState
    busy: int
    done: int
    layer_idx: int
    token_pos: int
    expert_slot: int
    valids: dict[str, int]


class LayerSequencerModel:
    """Cycle-accurate golden model of layer_sequencer."""

    def __init__(self, max_layers: int = 32, pos_w: int = 16) -> None:
        self.layer_mask = max_layers - 1
        self.pos_mask = (1 << pos_w) - 1
        self.reset()

    def reset(self) -> None:
        self.state = SeqState.IDLE
        self.num_layers_reg = 0
        self.layer_idx = 0
        self.token_pos = 0
        self.expert_slot = 0
        self.req_issued = False

    def outputs(self) -> SequencerOutputs:
        valids = {name: 0 for name in STATE_TO_SUBBLOCK.values()}
        if self.state in STATE_TO_SUBBLOCK and not self.req_issued:
            valids[STATE_TO_SUBBLOCK[self.state]] = 1
        return SequencerOutputs(
            state=self.state,
            busy=int(self.state not in (SeqState.IDLE, SeqState.DONE)),
            done=int(self.state == SeqState.DONE),
            layer_idx=self.layer_idx,
            token_pos=self.token_pos,
            expert_slot=self.expert_slot,
            valids=valids,
        )

    def step(
        self,
        start: int,
        num_layers: int,
        token_pos_in: int,
        ready: dict[str, int],
        done: dict[str, int],
    ) -> SequencerOutputs:
        cur_name = STATE_TO_SUBBLOCK.get(self.state)
        cur_valid = int(cur_name is not None and not self.req_issued)
        cur_ready = ready.get(cur_name, 0) if cur_name is not None else 0
        cur_done = done.get(cur_name, 0) if cur_name is not None else 0

        subblock_complete = bool((cur_valid and cur_ready and cur_done) or (self.req_issued and cur_done))

        next_state = self.state
        if self.state == SeqState.IDLE:
            if start:
                next_state = SeqState.LAYER_START
        elif self.state == SeqState.LAYER_START:
            next_state = SeqState.DONE if self.num_layers_reg == 0 else SeqState.RMSNORM_ATTN
        elif self.state in NEXT_SUBBLOCK_STATE:
            if subblock_complete:
                next_state = NEXT_SUBBLOCK_STATE[self.state]
        elif self.state == SeqState.EXPERT_LOOP:
            if subblock_complete and self.expert_slot == 3:
                next_state = SeqState.RESIDUAL_2
        elif self.state == SeqState.NEXT_LAYER:
            if self.layer_idx + 1 >= self.num_layers_reg:
                next_state = SeqState.DONE
            else:
                next_state = SeqState.LAYER_START
        elif self.state == SeqState.DONE:
            next_state = SeqState.IDLE

        if self.state == SeqState.IDLE and start:
            self.num_layers_reg = num_layers & self.layer_mask
            self.token_pos = token_pos_in & self.pos_mask
            self.layer_idx = 0
            self.expert_slot = 0
            self.req_issued = False
        elif self.state == SeqState.NEXT_LAYER and next_state == SeqState.LAYER_START:
            self.layer_idx = (self.layer_idx + 1) & self.layer_mask
            self.expert_slot = 0
            self.req_issued = False
        elif self.state == SeqState.EXPERT_LOOP and subblock_complete:
            self.req_issued = False
            self.expert_slot = (self.expert_slot + 1) & 0x3 if self.expert_slot != 3 else 0
        elif subblock_complete:
            self.req_issued = False
        elif cur_valid and cur_ready:
            self.req_issued = True

        self.state = next_state
        return self.outputs()
