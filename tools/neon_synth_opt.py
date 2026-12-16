#!/usr/bin/env python3
"""BOiLS-inspired Yosys/ABC logic synthesis recipe optimizer (v2) for NeonSilicon.

Searches sequences of ABC optimization primitives (balance, rewrite, refactor,
resub, fraig, dc2, strash), target delay constraints (``abc -D <delay>``), and
optional sequential retiming (``abc -dff`` / ``retime``) to find Pareto-optimal
(delay_ps, area_um2) recipes for SystemVerilog RTL blocks targeting SKY130,
GF180, or ASAP7 standard cell libraries.

Execution modes (Rule of Iron):
- ``yosys`` (primary when ``--rtl`` is given): invokes real Yosys
  (``read_slang`` with ``read_verilog -sv`` fallback) + ABC + ``stat -liberty``
  and declares ``measurement_kind = "post_synth_extracted"``.
- ``surrogate`` (explicit offline fallback / legacy callers): deterministic
  analytical cost model declaring ``measurement_kind = "analytical_proxy"``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

# Short primitive names preserved for backwards compatibility with callers/tests.
ABC_PRIMITIVES: tuple[str, ...] = (
    "b",       # balance
    "rw",      # rewrite
    "rw -z",   # zero-gain rewrite
    "rf",      # refactor
    "rf -z",   # zero-gain refactor
    "rs",      # resub
    "rs -z",   # zero-gain resub
    "dc2",     # combinational optimization
    "fraig",   # functional reduction
)

# Full built-in ABC commands (yosys-abc does not load abc.rc aliases by default).
_ABC_ALIAS_MAP: dict[str, str] = {
    "b": "balance",
    "b -l": "balance -l",
    "rw": "rewrite",
    "rw -z": "rewrite -z",
    "rw -l": "rewrite -l",
    "rwz": "rewrite -z",
    "rwz -l": "rewrite -l -z",
    "rf": "refactor",
    "rf -z": "refactor -z",
    "rf -l": "refactor -l",
    "rfz": "refactor -z",
    "rs": "resub",
    "rs -z": "resub -z",
    "dc2": "dc2",
    "fraig": "fraig",
    "strash": "strash",
}

SEED_RECIPES: dict[str, tuple[str, ...]] = {
    "resyn": ("b", "rw", "rw -z", "b", "rw -z", "b"),
    "resyn2": ("b", "rw", "rf", "b", "rw", "rw -z", "b", "rf -z", "rw -z", "b"),
    "resyn2a": ("b", "rw", "b", "rw", "rw -z", "b", "rw -z", "b"),
    "compress2": ("b -l", "rw -l", "rwz -l", "b -l", "rwz -l", "b -l"),
    "delay_focus": ("b", "dc2", "b", "rw", "b", "rf", "b"),
    "area_focus": ("rw", "rf", "rs", "rw -z", "rf -z", "rs -z", "dc2"),
}

# Default delay-target sweep (ps) for area / balanced / delay regimes per PDK.
DEFAULT_DELAY_TARGETS_PS: dict[str, tuple[float | None, ...]] = {
    "sky130": (None, 5000.0, 2500.0, 1200.0),
    "gf180": (None, 12000.0, 6000.0, 3000.0),
    "asap7": (None, 1500.0, 800.0, 400.0),
}

# Preferred Liberty filename globs for auto-discovery per PDK.
_LIBERTY_PATTERNS: dict[str, tuple[str, ...]] = {
    "sky130": (
        "sky130_fd_sc_hd__tt_025C_1v80.lib",
        "sky130_fd_sc_hd__tt_100C_1v80.lib",
        "*sky130_fd_sc_hd*tt*.lib",
    ),
    "gf180": (
        "gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib",
        "gf180mcu_fd_sc_mcu9t5v0__tt_025C_5v00.lib",
        "*gf180mcu_fd_sc*tt*.lib",
    ),
    "asap7": (
        "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
        "*asap7*RVT*TT*.lib",
        "*asap7*TT*.lib",
    ),
}

try:
    import optuna as _optuna  # type: ignore[import-not-found]
    HAS_OPTUNA = True
except Exception:
    _optuna = None
    HAS_OPTUNA = False


@dataclass(frozen=True)
class SynthResult:
    recipe_name: str
    ops: tuple[str, ...]
    delay_ps: float
    area_um2: float
    cell_count: int
    mode: str
    abc_script: str
    status: str = "ok"
    measurement_kind: str = "analytical_proxy"
    target_delay_ps: float | None = None
    retime: bool = False
    frontend: str = ""
    liberty: str = ""

    @property
    def fmax_mhz(self) -> float:
        return 1_000_000.0 / self.delay_ps if self.delay_ps > 0 else 0.0

    @property
    def adp(self) -> float:
        """Area-Delay Product (um^2 * ns)."""
        return self.area_um2 * (self.delay_ps / 1000.0)


@dataclass
class SynthOptReport:
    top_module: str
    pdk: str
    mode: str
    trials: list[SynthResult] = field(default_factory=list)
    pareto: list[SynthResult] = field(default_factory=list)
    best_delay: SynthResult | None = None
    best_area: SynthResult | None = None
    best_adp: SynthResult | None = None
    measurement_kind: str = "analytical_proxy"
    optimizer: str = "tpe_ucb"
    frontend: str = ""
    liberty: str = ""


def expand_abc_op(op: str) -> str:
    """Expand a short ABC alias (e.g. ``rw -z``) into a full built-in ABC command."""
    stripped = " ".join(op.strip().split())
    if stripped in _ABC_ALIAS_MAP:
        return _ABC_ALIAS_MAP[stripped]
    tokens = stripped.split()
    if tokens and tokens[0] in _ABC_ALIAS_MAP:
        base = _ABC_ALIAS_MAP[tokens[0]]
        return " ".join([base, *tokens[1:]])
    return stripped


def format_abc_script(ops: Sequence[str], target_delay_ps: float | None = None) -> str:
    """Build a human-readable ABC script string (backwards-compatible format)."""
    parts = ["strash"]
    parts.extend(ops)
    if target_delay_ps is not None:
        parts.append(f"map -D {target_delay_ps:.1f}")
    else:
        parts.append("map")
    parts.append("topo")
    parts.append("stime")
    return "; ".join(parts)


def format_yosys_abc_script(
    ops: Sequence[str],
    target_delay_ps: float | None = None,
    retime: bool = False,
) -> list[str]:
    """Build a real Yosys-ABC SCL mapping script using built-in ABC commands.

    Yosys 0.71 loads Liberty libraries via ``read_scl``, so standard-cell
    mapping uses ``&get -n; &dch -f; &nf [-D <delay>]; &put`` followed by
    ``topo; stime`` to report exact post-mapping delay in ps.
    """
    lines = ["strash"]
    for op in ops:
        lines.append(expand_abc_op(op))
    if retime:
        if target_delay_ps is not None:
            lines.append(f"retime -o -D {target_delay_ps:.1f}")
        else:
            lines.append("dretime")
        lines.append("strash")
    lines.append("&get -n")
    lines.append("&dch -f")
    if target_delay_ps is not None:
        lines.append(f"&nf -D {target_delay_ps:.1f}")
    else:
        lines.append("&nf")
    lines.append("&put")
    lines.append("topo")
    lines.append("stime")
    return lines


def find_liberty(pdk: str, search_roots: Sequence[str | Path] | None = None) -> str:
    """Locate a standard-cell Liberty (.lib) file for the requested PDK."""
    pdk_key = pdk.lower()
    patterns = _LIBERTY_PATTERNS.get(pdk_key, (f"*{pdk_key}*tt*.lib",))
    roots: list[Path] = []
    if search_roots:
        roots.extend(Path(r).expanduser() for r in search_roots)
    else:
        home = Path.home()
        roots.extend([
            home / ".ciel" / "ciel" / pdk_key,
            home / ".ciel",
            home / "tools" / "pdk",
            Path("/opt/pdk"),
        ])

    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            matches = sorted(root.rglob(pat))
            if matches:
                return str(matches[0])
    return ""


def probe_slang_plugin(yosys_bin: str = "yosys") -> bool:
    """Return True if ``yosys -m slang`` loads the slang frontend plugin."""
    if shutil.which(yosys_bin) is None:
        return False
    try:
        proc = subprocess.run(
            [yosys_bin, "-q", "-m", "slang", "-p", "help read_slang"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _yosys_path(p: str | Path) -> str:
    s = Path(p).as_posix()
    return f'"{s}"' if " " in s else s


def _build_read_commands(
    rtl_files: Sequence[str],
    top_module: str,
    use_slang: bool,
    params: Mapping[str, Any] | None = None,
) -> tuple[list[str], str]:
    """Return (yosys_cli_prefix, read_command_str) for slang or read_verilog -sv."""
    formatted_files = " ".join(_yosys_path(f) for f in rtl_files)
    if use_slang:
        param_flags = ""
        if params:
            param_flags = " " + " ".join(f"-G {k}={v}" for k, v in params.items())
        return (
            ["-m", "slang"],
            f"read_slang --top {top_module}{param_flags} {formatted_files}",
        )
    read_cmds = "; ".join(f"read_verilog -sv {_yosys_path(f)}" for f in rtl_files)
    if params:
        chparams = " ".join(f"-chparam {k} {v}" for k, v in params.items())
        read_cmds += f"; hierarchy -top {top_module} {chparams}"
    return ([], read_cmds)


def parse_yosys_abc_output(stdout: str) -> tuple[float, float, int]:
    """Extract (delay_ps, area_um2, cell_count) from Yosys/ABC stime + stat output."""
    delay_ps = 0.0
    area_um2 = 0.0
    cell_count = 0

    delays = re.findall(r"Delay\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ps", stdout)
    if delays:
        delay_ps = float(delays[-1])
    else:
        arrivals = re.findall(r"Arrival\s*=\s*([0-9]+(?:\.[0-9]+)?)", stdout)
        if arrivals:
            delay_ps = float(arrivals[-1])

    areas = re.findall(r"Chip area for module[^:]*:\s*([0-9]+(?:\.[0-9]+)?)", stdout)
    if areas:
        area_um2 = float(areas[-1])
    else:
        abc_areas = re.findall(r"Area\s*=\s*([0-9]+(?:\.[0-9]+)?)", stdout)
        if abc_areas:
            area_um2 = float(abc_areas[-1])

    m_cells = re.findall(r"Number of cells:\s*([0-9]+)", stdout)
    if m_cells:
        cell_count = int(m_cells[-1])
    else:
        table_cells = re.findall(
            r"^\s*([0-9]+)\s+[0-9.eE+-]+\s+cells\s*$", stdout, flags=re.MULTILINE
        )
        if table_cells:
            cell_count = int(table_cells[-1])
        else:
            plain_cells = re.findall(r"^\s*([0-9]+)\s+cells\s*$", stdout, flags=re.MULTILINE)
            if plain_cells:
                cell_count = int(plain_cells[-1])
            else:
                gates = re.findall(r"Gates\s*=\s*([0-9]+)", stdout)
                if gates:
                    cell_count = int(gates[-1])

    return delay_ps, area_um2, cell_count


def evaluate_surrogate(
    top_module: str,
    ops: Sequence[str],
    pdk: str = "asap7",
    recipe_name: str = "candidate",
    target_delay_ps: float | None = None,
    retime: bool = False,
) -> SynthResult:
    """Deterministic analytical proxy for ABC recipe delay/area trade-offs.

    Always labeled ``measurement_kind="analytical_proxy"``.
    """
    base_delay = 1800.0 if pdk.lower() == "asap7" else 14500.0
    base_area = 620.0 if pdk.lower() == "asap7" else 8400.0

    h = int(hashlib.sha256(top_module.encode()).hexdigest()[:8], 16)
    mod_scale = 0.8 + (h % 40) / 100.0
    delay = base_delay * mod_scale
    area = base_area * mod_scale

    seen: dict[str, int] = {}
    for op in ops:
        key = op.split()[0]
        count = seen.get(key, 0)
        decay = 0.65 ** count
        seen[key] = count + 1
        if key == "b":
            delay *= 1.0 - 0.055 * decay
            area *= 1.0 + 0.012 * decay
        elif key in ("rw", "rwz"):
            delay *= 1.0 - 0.018 * decay
            area *= 1.0 - 0.045 * decay
        elif key == "rf":
            delay *= 1.0 - 0.022 * decay
            area *= 1.0 - 0.038 * decay
        elif key == "rs":
            delay *= 1.0 + 0.010 * decay
            area *= 1.0 - 0.050 * decay
        elif key == "dc2":
            delay *= 1.0 - 0.035 * decay
            area *= 1.0 - 0.042 * decay
        elif key == "fraig":
            delay *= 1.0 - 0.015 * decay
            area *= 1.0 - 0.030 * decay

    if target_delay_ps is not None and target_delay_ps > 0:
        ratio = max(0.6, min(1.3, target_delay_ps / max(delay, 1.0)))
        if ratio < 1.0:
            delay *= 0.92 + 0.08 * ratio
            area *= 1.0 + 0.08 * (1.0 - ratio)
    if retime:
        delay *= 0.96
        area *= 1.02

    cell_unit = 0.85 if pdk.lower() == "asap7" else 11.5
    cells = max(1, int(round(area / cell_unit)))
    script = format_abc_script(ops, target_delay_ps=target_delay_ps)
    return SynthResult(
        recipe_name=recipe_name,
        ops=tuple(ops),
        delay_ps=round(delay, 2),
        area_um2=round(area, 2),
        cell_count=cells,
        mode="surrogate",
        abc_script=script,
        status="ok",
        measurement_kind="analytical_proxy",
        target_delay_ps=target_delay_ps,
        retime=retime,
        frontend="none",
        liberty="",
    )


def _prepare_yosys_rtlil(
    rtl_files: Sequence[str],
    top_module: str,
    liberty: str,
    rtlil_out: Path,
    use_slang: bool = True,
    params: Mapping[str, Any] | None = None,
    timeout_s: int = 180,
) -> tuple[bool, str, str]:
    """Elaborate + generic synth + dfflibmap once into a cached RTLIL file."""
    candidates = [True, False] if use_slang else [False]
    last_err = ""
    for slang_try in candidates:
        prefix, read_cmd = _build_read_commands(rtl_files, top_module, slang_try, params=params)
        frontend = "read_slang" if slang_try else "read_verilog_sv"
        yosys_cmd = (
            f"{read_cmd}; "
            f"synth -top {top_module} -noabc; "
            f'dfflibmap -liberty "{Path(liberty).as_posix()}"; '
            f'write_rtlil "{rtlil_out.as_posix()}"'
        )
        try:
            proc = subprocess.run(
                ["yosys", *prefix, "-p", yosys_cmd],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except Exception as exc:
            last_err = str(exc)
            continue
        if proc.returncode == 0 and rtlil_out.exists():
            return True, frontend, ""
        last_err = (proc.stderr or proc.stdout)[-400:]
    return False, "", last_err


def evaluate_yosys(
    rtl_files: Sequence[str],
    top_module: str,
    liberty: str,
    ops: Sequence[str],
    pdk: str = "sky130",
    recipe_name: str = "candidate",
    target_delay_ps: float | None = None,
    timeout_s: int = 120,
    retime: bool = False,
    use_slang: bool = True,
    params: Mapping[str, Any] | None = None,
    cached_rtlil: Path | None = None,
    cached_frontend: str = "",
) -> SynthResult:
    """Run real Yosys + ABC with a specific recipe and parse PPA results."""
    abc_lines = format_yosys_abc_script(ops, target_delay_ps=target_delay_ps, retime=retime)
    script_display = "; ".join(abc_lines)

    if shutil.which("yosys") is None:
        return SynthResult(
            recipe_name=recipe_name,
            ops=tuple(ops),
            delay_ps=0.0,
            area_um2=0.0,
            cell_count=0,
            mode="yosys",
            abc_script=script_display,
            status="yosys_not_found",
            measurement_kind="post_synth_extracted",
            target_delay_ps=target_delay_ps,
            retime=retime,
            liberty=liberty,
        )

    lib_path = liberty or find_liberty(pdk)
    if not lib_path or not Path(lib_path).exists():
        return SynthResult(
            recipe_name=recipe_name,
            ops=tuple(ops),
            delay_ps=0.0,
            area_um2=0.0,
            cell_count=0,
            mode="yosys",
            abc_script=script_display,
            status="liberty_not_found",
            measurement_kind="post_synth_extracted",
            target_delay_ps=target_delay_ps,
            retime=retime,
            liberty=lib_path,
        )

    with tempfile.TemporaryDirectory(prefix="neon_synth_opt_") as tmpdir:
        abc_file = Path(tmpdir) / "recipe.abc"
        abc_file.write_text("\n".join(abc_lines) + "\n", encoding="utf-8")
        abc_flags = "-dff " if retime else ""
        abc_tail = (
            f'abc {abc_flags}-liberty "{Path(lib_path).as_posix()}" '
            f'-script "{abc_file.as_posix()}"; '
            f'opt_clean; stat -liberty "{Path(lib_path).as_posix()}"'
        )

        if cached_rtlil is not None and cached_rtlil.exists():
            yosys_cmd = f'read_rtlil "{cached_rtlil.as_posix()}"; {abc_tail}'
            proc = subprocess.run(
                ["yosys", "-p", yosys_cmd],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            frontend_used = cached_frontend or "read_rtlil"
        else:
            frontend_used = ""
            proc = None
            candidates = [True, False] if use_slang else [False]
            for slang_try in candidates:
                prefix, read_cmd = _build_read_commands(
                    rtl_files, top_module, slang_try, params=params
                )
                yosys_cmd = (
                    f"{read_cmd}; "
                    f"synth -top {top_module} -noabc; "
                    f'dfflibmap -liberty "{Path(lib_path).as_posix()}"; '
                    f"{abc_tail}"
                )
                proc = subprocess.run(
                    ["yosys", *prefix, "-p", yosys_cmd],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if proc.returncode == 0:
                    frontend_used = "read_slang" if slang_try else "read_verilog_sv"
                    break

        if proc is None or proc.returncode != 0:
            code = proc.returncode if proc is not None else -1
            return SynthResult(
                recipe_name=recipe_name,
                ops=tuple(ops),
                delay_ps=0.0,
                area_um2=0.0,
                cell_count=0,
                mode="yosys",
                abc_script=script_display,
                status=f"error_{code}",
                measurement_kind="post_synth_extracted",
                target_delay_ps=target_delay_ps,
                retime=retime,
                frontend=frontend_used,
                liberty=lib_path,
            )

        combined = proc.stdout + "\n" + proc.stderr
        delay_ps, area_um2, cells = parse_yosys_abc_output(combined)
        status = "ok" if (area_um2 > 0 and cells > 0) else "parse_incomplete"
        return SynthResult(
            recipe_name=recipe_name,
            ops=tuple(ops),
            delay_ps=round(delay_ps, 2),
            area_um2=round(area_um2, 4),
            cell_count=cells,
            mode="yosys",
            abc_script=script_display,
            status=status,
            measurement_kind="post_synth_extracted",
            target_delay_ps=target_delay_ps,
            retime=retime,
            frontend=frontend_used,
            liberty=lib_path,
        )


def compute_pareto(results: Iterable[SynthResult]) -> list[SynthResult]:
    """Return non-dominated (delay_ps, area_um2) frontier sorted by delay."""
    valid = [r for r in results if r.status == "ok" and r.delay_ps > 0 and r.area_um2 > 0]
    valid.sort(key=lambda r: (r.delay_ps, r.area_um2))
    frontier: list[SynthResult] = []
    best_area = math.inf
    for r in valid:
        if r.area_um2 < best_area:
            frontier.append(r)
            best_area = r.area_um2
    return frontier


def mutate_recipe(ops: Sequence[str], rng: random.Random, max_len: int = 12) -> tuple[str, ...]:
    """Mutate an ABC recipe by substituting, inserting, deleting, or swapping a primitive."""
    seq = list(ops)
    action = rng.choice(["sub", "ins", "del", "swap"])
    if action == "sub" and seq:
        seq[rng.randrange(len(seq))] = rng.choice(ABC_PRIMITIVES)
    elif action == "ins" and len(seq) < max_len:
        seq.insert(rng.randrange(len(seq) + 1), rng.choice(ABC_PRIMITIVES))
    elif action == "del" and len(seq) > 3:
        seq.pop(rng.randrange(len(seq)))
    elif action == "swap" and len(seq) >= 2:
        i, j = rng.sample(range(len(seq)), 2)
        seq[i], seq[j] = seq[j], seq[i]
    return tuple(seq)


class _UCBRecipeBandit:
    """Zero-dependency TPE/UCB1 Bayesian bandit over ABC primitives and delay targets."""

    def __init__(
        self,
        delay_targets: Sequence[float | None],
        allow_retime: bool,
        rng: random.Random,
    ) -> None:
        self.delay_targets = list(delay_targets) if delay_targets else [None]
        self.allow_retime = allow_retime
        self.rng = rng
        self.op_counts: dict[str, int] = {op: 0 for op in ABC_PRIMITIVES}
        self.op_rewards: dict[str, float] = {op: 0.0 for op in ABC_PRIMITIVES}
        self.dt_counts: dict[float | None, int] = {dt: 0 for dt in self.delay_targets}
        self.dt_rewards: dict[float | None, float] = {dt: 0.0 for dt in self.delay_targets}
        self.total_updates: int = 0
        self.best_adp: float = math.inf

    def observe(self, res: SynthResult) -> None:
        if res.status != "ok" or res.adp <= 0:
            return
        self.total_updates += 1
        if res.adp < self.best_adp:
            self.best_adp = res.adp
        reward = self.best_adp / max(res.adp, 1e-9)
        for op in set(res.ops):
            if op in self.op_counts:
                self.op_counts[op] += 1
                self.op_rewards[op] += reward
        if res.target_delay_ps in self.dt_counts:
            self.dt_counts[res.target_delay_ps] += 1
            self.dt_rewards[res.target_delay_ps] += reward

    def _ucb_choice(self, counts: dict[Any, int], rewards: dict[Any, float]) -> Any:
        t = max(1, self.total_updates)
        best_score = -1.0
        best_items: list[Any] = []
        for item, n in counts.items():
            if n == 0:
                score = math.inf
            else:
                score = (rewards[item] / n) + math.sqrt(2.0 * math.log(t + 1.0) / n)
            if score > best_score:
                best_score = score
                best_items = [item]
            elif score == best_score:
                best_items.append(item)
        return self.rng.choice(best_items)

    def propose(
        self,
        frontier: Sequence[SynthResult],
        trials: Sequence[SynthResult],
        max_len: int = 12,
    ) -> tuple[tuple[str, ...], float | None, bool]:
        target_delay = self._ucb_choice(self.dt_counts, self.dt_rewards)
        retime = self.allow_retime and (self.rng.random() < 0.35)

        if frontier and self.rng.random() < 0.65:
            parent = self.rng.choice(frontier)
            seq = list(mutate_recipe(parent.ops, self.rng, max_len=max_len))
            if seq:
                seq[self.rng.randrange(len(seq))] = self._ucb_choice(
                    self.op_counts, self.op_rewards
                )
            return tuple(seq), target_delay, retime

        length = self.rng.randint(5, min(10, max_len))
        seq = []
        for _ in range(length):
            if self.rng.random() < 0.5:
                seq.append(self._ucb_choice(self.op_counts, self.op_rewards))
            else:
                seq.append(self.rng.choice(ABC_PRIMITIVES))
        return tuple(seq), target_delay, retime


def optimize_recipes(
    top_module: str,
    pdk: str = "asap7",
    iterations: int = 20,
    seed: int = 42,
    mode: str = "surrogate",
    rtl_files: Sequence[str] = (),
    liberty: str = "",
    delay_targets_ps: Sequence[float | None] | None = None,
    enable_retime: bool = False,
    use_slang: bool = True,
    params: Mapping[str, Any] | None = None,
    optimizer: str = "auto",
) -> SynthOptReport:
    """Run BOiLS / TPE-UCB / Optuna search over ABC recipes."""
    rng = random.Random(seed)
    trials: list[SynthResult] = []
    seen_keys: set[tuple[tuple[str, ...], float | None, bool]] = set()
    measurement_kind = "post_synth_extracted" if mode == "yosys" else "analytical_proxy"
    resolved_lib = liberty
    if mode == "yosys" and not resolved_lib:
        resolved_lib = find_liberty(pdk)

    if delay_targets_ps is None:
        if mode == "yosys":
            delay_targets = DEFAULT_DELAY_TARGETS_PS.get(pdk.lower(), (None, 3000.0, 1500.0))
        else:
            delay_targets = (None,)
    else:
        delay_targets = tuple(delay_targets_ps)

    use_optuna = (optimizer == "optuna" or (optimizer == "auto" and HAS_OPTUNA)) and HAS_OPTUNA
    opt_name = "optuna_tpe" if use_optuna else "tpe_ucb"

    cached_rtlil: Path | None = None
    cached_frontend = ""
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if mode == "yosys" and rtl_files and resolved_lib and shutil.which("yosys"):
        tmp_ctx = tempfile.TemporaryDirectory(prefix="neon_synth_cache_")
        rtlil_path = Path(tmp_ctx.name) / f"{top_module}.il"
        ok, cached_frontend, _ = _prepare_yosys_rtlil(
            rtl_files=rtl_files,
            top_module=top_module,
            liberty=resolved_lib,
            rtlil_out=rtlil_path,
            use_slang=use_slang,
            params=params,
        )
        if ok:
            cached_rtlil = rtlil_path

    try:
        def _eval(
            name: str,
            ops: tuple[str, ...],
            dt: float | None = None,
            retime: bool = False,
        ) -> SynthResult:
            if mode == "yosys":
                return evaluate_yosys(
                    rtl_files=rtl_files,
                    top_module=top_module,
                    liberty=resolved_lib,
                    ops=ops,
                    pdk=pdk,
                    recipe_name=name,
                    target_delay_ps=dt,
                    retime=retime,
                    use_slang=use_slang,
                    params=params,
                    cached_rtlil=cached_rtlil,
                    cached_frontend=cached_frontend,
                )
            return evaluate_surrogate(
                top_module=top_module,
                ops=ops,
                pdk=pdk,
                recipe_name=name,
                target_delay_ps=dt,
                retime=retime,
            )

        bandit = _UCBRecipeBandit(delay_targets, allow_retime=enable_retime, rng=rng)

        for idx, (name, ops) in enumerate(SEED_RECIPES.items()):
            dt = delay_targets[idx % len(delay_targets)] if mode == "yosys" else None
            key = (ops, dt, False)
            if key not in seen_keys:
                seen_keys.add(key)
                res = _eval(name, ops, dt=dt, retime=False)
                trials.append(res)
                bandit.observe(res)

        if use_optuna and _optuna is not None:
            _optuna.logging.set_verbosity(_optuna.logging.WARNING)
            study = _optuna.create_study(
                direction="minimize",
                sampler=_optuna.samplers.TPESampler(seed=seed),
            )
            for idx in range(iterations):
                trial = study.ask()
                length = trial.suggest_int("len", 5, 10)
                cand_ops = tuple(
                    trial.suggest_categorical(f"op_{k}", list(ABC_PRIMITIVES))
                    for k in range(length)
                )
                dt_idx = trial.suggest_int("dt_idx", 0, len(delay_targets) - 1)
                dt = delay_targets[dt_idx]
                retime = enable_retime and trial.suggest_categorical("retime", [False, True])
                res = _eval(f"optuna_{idx:03d}", cand_ops, dt=dt, retime=retime)
                trials.append(res)
                obj = res.adp if (res.status == "ok" and res.adp > 0) else 1e18
                study.tell(trial, obj)
        else:
            for idx in range(iterations):
                frontier = compute_pareto(trials)
                cand_ops, dt, retime = bandit.propose(frontier, trials)
                key = (cand_ops, dt, retime)
                if key in seen_keys:
                    cand_ops = tuple(rng.choices(ABC_PRIMITIVES, k=rng.randint(5, 10)))
                    dt = rng.choice(delay_targets)
                    retime = enable_retime and rng.choice([False, True])
                    key = (cand_ops, dt, retime)
                seen_keys.add(key)
                res = _eval(f"boils_{idx:03d}", cand_ops, dt=dt, retime=retime)
                trials.append(res)
                bandit.observe(res)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    pareto = compute_pareto(trials)
    valid = [t for t in trials if t.status == "ok" and t.delay_ps > 0 and t.area_um2 > 0]
    best_delay = min(valid, key=lambda r: r.delay_ps) if valid else None
    best_area = min(valid, key=lambda r: r.area_um2) if valid else None
    best_adp = min(valid, key=lambda r: r.adp) if valid else None
    frontend_out = cached_frontend or (valid[0].frontend if valid else ("none" if mode == "surrogate" else ""))

    return SynthOptReport(
        top_module=top_module,
        pdk=pdk,
        mode=mode,
        trials=trials,
        pareto=pareto,
        best_delay=best_delay,
        best_area=best_area,
        best_adp=best_adp,
        measurement_kind=measurement_kind,
        optimizer=opt_name,
        frontend=frontend_out,
        liberty=resolved_lib,
    )


def _parse_params(param_args: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in param_args:
        if "=" not in item:
            raise ValueError(f"Expected PARAM=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        parsed[k.strip()] = v.strip()
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="BOiLS-style Yosys/ABC synthesis recipe optimizer (v2)."
    )
    parser.add_argument("--top", required=True, help="Top module name")
    parser.add_argument("--pdk", default="asap7", choices=["asap7", "sky130", "gf180"])
    parser.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "surrogate", "yosys"],
        help="Execution mode: 'auto' selects yosys when --rtl is given, else surrogate.",
    )
    parser.add_argument("--rtl", nargs="*", default=[], help="RTL files (for yosys mode)")
    parser.add_argument("--liberty", default="", help="Liberty file path (auto-discovered if omitted)")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        help="RTL parameter override PARAM=VALUE (repeatable)",
    )
    parser.add_argument(
        "--delay-targets",
        default="",
        help="Comma-separated ABC -D delay targets in ps (e.g. 'none,5000,2500,1500')",
    )
    parser.add_argument("--retime", action="store_true", help="Enable ABC sequential retiming (-dff)")
    parser.add_argument("--no-slang", action="store_true", help="Force read_verilog -sv instead of read_slang")
    parser.add_argument("--optimizer", default="auto", choices=["auto", "tpe_ucb", "optuna"])
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="", help="Optional JSON report path")
    args = parser.parse_args(argv)

    mode = args.mode
    if mode == "auto":
        mode = "yosys" if args.rtl else "surrogate"

    delay_targets: list[float | None] | None = None
    if args.delay_targets:
        delay_targets = []
        for tok in args.delay_targets.split(","):
            tok = tok.strip().lower()
            if tok in ("", "none", "auto"):
                delay_targets.append(None)
            else:
                delay_targets.append(float(tok))

    report = optimize_recipes(
        top_module=args.top,
        pdk=args.pdk,
        iterations=args.iterations,
        seed=args.seed,
        mode=mode,
        rtl_files=args.rtl,
        liberty=args.liberty,
        delay_targets_ps=delay_targets,
        enable_retime=args.retime,
        use_slang=not args.no_slang,
        params=_parse_params(args.param) if args.param else None,
        optimizer=args.optimizer,
    )
    payload = asdict(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
