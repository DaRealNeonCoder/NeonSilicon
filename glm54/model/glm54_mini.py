"""Deterministic GLM-5.4-Mini functional vectors. See glm54/docs/mini.md."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import glm54_types as wire
else:
    import glm54_types as wire

C = wire.MINI_CONSTS
H, TP = C["hidden_size"], C["tp_dies"]
T = wire.POD_CONSTS["mtp_max_tokens"]
F = np.float32
P = wire.LayerPhase
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=F)
# Positive finite E4M3FN codes in order, including subnormals.
FP8 = np.array([i / 512 if i < 8 else (8 + i % 8) * 2.0 ** (i // 8 - 10)
                for i in range(127)], dtype=F)
MID = (FP8[1:] + FP8[:-1]) / 2


def mx8(x):
    """Return decoded values and packed SV words, lane zero in the low byte."""
    blocks = x.reshape(-1, wire.NUMERIC_CONSTS["mx_block_size"])
    peak = np.abs(blocks).max(axis=1)
    exp = np.frexp(peak)[1]
    scale = np.where(peak == 0, -127, np.clip(exp - 1 - 8, -127, 127))
    mag = np.ldexp(np.abs(blocks), -scale[:, None])
    code = np.searchsorted(MID, mag)
    code += (code % 2 == 1) & (mag == MID[np.minimum(code, len(MID)-1)])
    decoded = np.copysign(np.ldexp(FP8[code], scale[:, None]), blocks)
    raw = (code + 128 * np.signbit(blocks)).astype('u1')
    words = [f"{wire.Mxfp8Block(int(e)+127, int.from_bytes(row.tobytes(), 'little')).pack():066x}"
             for e, row in zip(scale, raw)]
    return decoded.reshape(x.shape), words


def total(x):
    return np.cumsum(x, axis=-1, dtype=F)[..., -1]


def norm(x):
    return x / F(math.sqrt(float(total(x*x)) / x.size + 1e-6))


def exp(x):
    return np.array([math.exp(float(v)) for v in x.flat], dtype=F).reshape(x.shape)


def sigmoid(x):
    return 1 / (1 + exp(-x))


def bits(x):
    return np.asarray(x, dtype=">f4").tobytes().hex()


def rope(x, pos):
    y = x.copy()
    for j in range(0, x.shape[-1], 2):
        angle = pos * 10000 ** (-j / x.shape[-1])
        c, s = F(math.cos(angle)), F(math.sin(angle))
        a, b = x[..., j], x[..., j+1]
        y[..., j], y[..., j+1] = a*c-b*s, a*s+b*c
    return y


class Mini:
    def __init__(self, seed=54):
        self.seed = seed
        self.weights = {}
        self.cache = {}
        self.indices = {}
        self.rows = [[] for _ in range(TP * C["pp_stages"])]

    def weight(self, name, shape, fp4=False):
        key = name, shape, fp4
        if key not in self.weights:
            stream = hashlib.shake_256(f"{self.seed}/{name}".encode())
            u = np.frombuffer(stream.digest(math.prod(shape)), 'u1').reshape(shape)
            if fp4:
                w = FP4[u & 7] * np.where(u & 8, F(-1), F(1)) / 64
            else:
                w = ((u & 31).astype(F) - 16) / 128
            self.weights[key] = w
        return self.weights[key]

    def linear(self, name, x, size, fp4=False, split=False):
        w = self.weight(name, (size, x.size), fp4)
        a, _ = mx8(x)
        # Exact block dots for these dyadic weights, then ordered FP32 sums.
        dots = (w.astype('f8') * a).reshape(size, -1, 32).sum(axis=-1).astype(F)
        if not split:
            return total(dots)
        partial = total(dots.reshape(size, TP, -1)).T
        return total(partial.T), partial

    def attention(self, name, x, phase, pos):
        heads = C["num_attention_heads"]
        d, r, v = (C[k] for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
        def project(tag, a, n):
            return self.linear(name + "/" + tag, a, n)

        qlow = norm(project("qa", x, C["q_lora_rank"]))
        q = project("qb", qlow, heads*(d+r)).reshape(heads, -1)
        q[:, d:] = rope(q[:, d:], pos)
        kv = project("kv", x, C["kv_lora_rank"] + r)
        latent = mx8(norm(kv[:-r]))[0]
        kr = rope(kv[-r:], pos)
        bank = self.cache.setdefault((name, phase), [])
        replay = phase == P.PHASE_LOOP_PASS2
        if replay:
            ids = self.indices[name, pos]
            first = self.cache[name, P.PHASE_LOOP_PASS1]
            start = max(0, pos + 1 - C["loop_swa_window"])
            bank.append((latent, kr, None))
            selected = [first[i] for i in ids if i < start] + bank[start:]
        else:
            width = C["index_head_dim"]
            ik = project("ik", x, width)
            bank.append((latent, kr, ik))
            iq = project("iq", qlow, C["index_n_heads"] * width).reshape(-1, width)
            scores = total(np.maximum(total(iq * np.stack([b[2] for b in bank])[:, None]), 0))
            ids = np.argsort(-scores, kind="stable")[:C["index_topk"]].tolist()
            self.indices[name, pos] = ids
            selected = [bank[i] for i in ids]

        logits, values = [], []
        for z, rot, _ in selected:
            up = project("up", z, heads*(d+v)).reshape(heads, -1)
            logits.append((total(q[:, :d]*up[:, :d]) + total(q[:, d:]*rot)) / F(math.sqrt(d+r)))
            values.append(up[:, d:])
        scores = np.stack(logits, axis=-1)
        prob = exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= total(prob)[:, None]
        context = total(np.stack(values, axis=-1) * prob[:, None]).flatten()
        out, partial = self.linear(name+"/out", context, H, split=True)
        return out, partial, ids, bits(latent), bits(kr)

    def ffn(self, name, x, dense):
        def expert(tag, width, low):
            prefix = name + "/" + tag
            gate, up = np.split(self.linear(prefix+"/gu", x, 2*width, low), 2)
            return self.linear(prefix+"/down", gate*sigmoid(gate)*up, H, low, True)[1]

        if dense:
            return expert("dense", C["intermediate_size"], False), []
        n = C["n_routed_experts"]
        affinity = sigmoid(self.linear(name+"/router", x, n))
        bias = self.weight(name+"/bias", (n,))
        ids = np.argsort(-(affinity+bias), kind="stable")[:C["num_experts_per_tok"]]
        weights = affinity[ids] / total(affinity[ids]) * F(wire.MODEL_CONSTS["routed_scaling_factor_x10"]/10)
        width = C["moe_intermediate_size"]
        partial = expert("shared", width, True)
        routes = []
        for i, w in zip(ids, weights):
            partial += w * expert(str(i), width, True)
            routes.append([int(i), bits(w)])
        return partial, routes

    def layer(self, x, layer, phase, stage, pos, residual=None, beta=None):
        name = f"layer{layer}"
        att, ap, ids, latent, rot = self.attention(name, norm(x), phase, pos)
        mid = x + att
        fp, routes = self.ffn(name, norm(mid), layer < C["first_k_dense_replace"]
                              or phase == P.PHASE_MTP_DRAFT)
        h = mid + total(fp.T)
        y = h if residual is None else residual + beta*(h-residual)
        words = mx8(norm(x))[1]
        for rank in range(TP):
            row = dict(layer=layer, phase=int(phase), pos=pos, routes=routes,
                       input=bits(x), input_norm_mx8=words, indices=ids,
                       attention_partial=bits(ap[rank]), ffn_partial=bits(fp[rank]),
                       output=bits(y))
            if pos % TP == rank:
                row.update(kv=latent, rope_key=rot, slot=pos//TP)
            if residual is not None:
                row.update(beta=bits(beta), residual=bits(residual))
            self.rows[stage*TP+rank].append(row)
        return y

    def embed(self, token):
        return self.weight(f"token{token}", (H,)) * 8

    def sample(self, x):
        logits = self.linear("lm", norm(x), C["vocab_size"])
        for rank, shard in enumerate(np.split(logits, TP)):
            self.rows[-TP+rank][-1]["logits"] = bits(shard)
        return int(logits.argmax())

    def verify(self, token, pos):
        x = self.embed(token)
        start = C["loop_prelude_layers"]
        end = start + C["loop_layers"]
        for i in range(start):
            x = self.layer(x, i, P.PHASE_PRELUDE, 0, pos)
        for phase, beta in zip((P.PHASE_LOOP_PASS1, P.PHASE_LOOP_PASS2), (F(.5), F(.75))):
            entry = x
            for i in range(start, end):
                x = self.layer(x, i, phase, 1, pos, entry if i == end-1 else None, beta)
        for i in range(end, C["num_hidden_layers"]):
            x = self.layer(x, i, P.PHASE_CODA, 2, pos)
        return x, self.sample(x)

    def run(self, token=1, drafts=None):
        """Verify one committed token and up to three proposed continuations."""
        if self.cache:
            raise ValueError("use a fresh Mini for each bundle")
        if drafts is not None and len(drafts) != T-1:
            raise ValueError(f"expected {T-1} drafts")
        tokens = [token, *(drafts or [])]
        if any(not 0 <= t < C["vocab_size"] for t in tokens):
            raise ValueError("token outside vocabulary")
        x, prediction = self.verify(token, 0)
        predictions = [prediction]
        if drafts is None:
            for i in range(T-1):
                x = self.layer(norm(x)+self.embed(tokens[-1]), C["num_hidden_layers"],
                               P.PHASE_MTP_DRAFT, 2, i)
                tokens.append(self.sample(x))
        for pos, t in enumerate(tokens[1:], 1):
            predictions.append(self.verify(t, pos)[1])
        keep = next((i for i in range(1, T) if tokens[i] != predictions[i-1]), T)
        for bank in self.cache.values():
            del bank[keep:]
        self.indices = {k: v for k, v in self.indices.items() if k[1] < keep}
        cmd = wire.KvRollbackCmd(commit_epoch=1, new_kv_tail=keep, accepted_count=keep)
        return dict(tokens=tokens, predictions=predictions, accepted=keep,
                    next_token=predictions[keep-1], rollback=f"{cmd.pack():08x}")


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n").encode()


def generate(out, seed=54, token=1, drafts=None):
    model = Mini(seed)
    result = model.run(token, drafts)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for die, rows in enumerate(model.rows):
        stage, rank = divmod(die, TP)
        y, x = divmod(rank, C["torus_x"])
        data = encode(dict(die=die, stage=stage, rank=rank, x=x, y=y,
                           rows=rows, rollback=result["rollback"]))
        name = f"die_{die:02d}.json"
        (out/name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    manifest = dict(format=1, spec=wire.SPEC_VERSION, seed=seed, config=C,
                    generated_drafts=drafts is None, sha256=hashes, **result)
    (out/"manifest.json").write_bytes(encode(manifest))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/glm54-mini"))
    parser.add_argument("--seed", type=int, default=54)
    parser.add_argument("--token", type=int, default=1)
    parser.add_argument("--drafts", type=int, nargs=T-1)
    args = parser.parse_args()
    try:
        manifest = generate(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(args.out/"manifest.json", hashlib.sha256(encode(manifest)).hexdigest())
    print(manifest["tokens"], manifest["predictions"], manifest["accepted"])
