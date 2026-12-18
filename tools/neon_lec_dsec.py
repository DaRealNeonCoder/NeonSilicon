"""Run standalone ABC dsec on checked gold and gate Yosys designs."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time


LOWER_AIG = """
memory_map
techmap
opt -fast -keepdc
dffunmap
simplemap
aigmap
opt_clean
check -assert
"""


def _run(command, directory, logfile, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(command, 0)
    with logfile.open("w", encoding="utf-8") as output:
        with subprocess.Popen(
            command, cwd=directory, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        ) as process:
            try:
                return process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                raise


def _clock(netlist_path):
    modules = json.loads(netlist_path.read_text(encoding="utf-8"))["modules"]
    if len(modules) != 1:
        raise ValueError("dsec requires one flattened module")
    module = next(iter(modules.values()))
    ports = module["ports"]
    cells = module["cells"].values()
    if any(port["direction"] == "inout" for port in ports.values()):
        raise ValueError("dsec does not support inout ports")
    signals = [port["bits"] for port in ports.values()]
    signals.extend(bits for cell in cells for bits in cell["connections"].values())
    if any(bit in {"x", "z"} for bits in signals for bit in bits):
        raise ValueError("dsec cannot prove a design containing X/Z values")

    clocks = set()
    for cell in cells:
        if cell["type"] in {"$_AND_", "$_NOT_"}:
            continue
        if cell["type"] != "$_DFF_P_":
            raise ValueError(f"dsec does not support cell type {cell['type']}")
        clocks.update(cell["connections"]["C"])
    if not clocks:
        return None
    for name, port in ports.items():
        if port["direction"] == "input" and len(port["bits"]) == 1 and set(port["bits"]) == clocks:
            return name
    raise ValueError("dsec requires a single positive-edge clock on a scalar input")


def _aiger_ports(path):
    with path.open("rb") as graph:
        header = graph.readline().split()
        if len(header) < 6 or header[0] != b"aig" or any(int(x) for x in header[6:]):
            raise ValueError("dsec requires a plain binary AIG without formal properties")
        _, inputs, latches, outputs, ands = map(int, header[1:6])
        for _ in range(latches + outputs):
            graph.readline()
        # Each binary AND record contains two unsigned variable-length deltas.
        for _ in range(2 * ands):
            while byte := graph.read(1):
                if byte[0] < 128:
                    break
            else:
                raise ValueError("truncated AIG AND records")
        ports = {b"i": {}, b"o": {}}
        for line in graph.read().splitlines():
            if line == b"c":
                break
            match = re.fullmatch(rb"([io])([0-9]+) (.+)", line)
            if not match:
                continue
            kind, index, labels = match.groups()
            if any(label.startswith(b"init:") for label in labels.split()):
                raise ValueError("dsec requires explicitly initialized sequential state")
            ports[kind][int(index)] = labels
    if set(ports[b"i"]) != set(range(inputs)) or set(ports[b"o"]) != set(range(outputs)) or not outputs:
        raise ValueError("dsec requires complete ordered AIG input/output symbols")
    return tuple(ports[b"i"][i] for i in range(inputs)), tuple(ports[b"o"][i] for i in range(outputs))


def run_dsec(run, gold_script, gate_script, *, timeout, frames=6, yosys="yosys", abc="yosys-abc"):
    """Return 0 for proof, 1 for inequivalence, 2 for errors, or 124 for timeout.

    The caller supplies trusted Yosys setup scripts, including hierarchy checks,
    flattening and any desired asynchronous-reset normalization. AIGER discards
    clock timing, so sequential comparisons require a common positive-edge clock.
    """
    deadline = time.monotonic() + timeout
    run = Path(run).resolve()
    try:
        if not math.isfinite(timeout) or timeout <= 0 or frames <= 0:
            raise ValueError("timeout and induction frames must be positive")
        run.mkdir(parents=True, exist_ok=True)
        signatures = []
        for side, script in (("gold", gold_script), ("gate", gate_script)):
            script_path = run / f"{side}.ys"
            script_path.write_text(
                f"{script}\n{LOWER_AIG}\nwrite_json {side}.json\n"
                f"write_aiger -zinit -symbols {side}.aig\n",
                encoding="utf-8",
            )
            logfile = run / f"{side}.log"
            if _run([yosys, "-Q", "-s", script_path.name], run, logfile, deadline):
                raise ValueError(f"Yosys could not lower {side} to AIGER. See {logfile}")
            clock = _clock(run / f"{side}.json")
            signatures.append((clock, _aiger_ports(run / f"{side}.aig")))
        if signatures[0] != signatures[1]:
            raise ValueError("gold and gate AIG input/output order or clock differs")

        logfile = run / "dsec.log"
        mode = "cec" if signatures[0][0] is None else f"dsec -F {int(frames)}"
        command = f"{mode} -n -v gold.aig gate.aig"
        if _run([abc, "-c", command], run, logfile, deadline):
            raise ValueError(f"ABC execution failed. See {logfile}")
        output = logfile.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^Networks are equivalent\b", output, re.IGNORECASE | re.MULTILINE):
            print(f"ABC dsec proved equivalence. See {logfile}", flush=True)
            return 0
        if re.search(r"^Networks are (?:not equivalent|inequivalent)\b", output, re.IGNORECASE | re.MULTILINE):
            print(f"ABC dsec found inequivalence. See {logfile}", flush=True)
            return 1
        raise ValueError(f"ABC dsec did not establish a result. See {logfile}")
    except subprocess.TimeoutExpired:
        print(f"ABC dsec flow timed out after {timeout:g} seconds. See {run}", flush=True)
        return 124
    except (OSError, ValueError, KeyError) as error:
        print(f"ABC dsec flow could not prove equivalence. {error}", flush=True)
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-script", type=Path, required=True)
    parser.add_argument("--gate-script", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()
    try:
        gold_script = args.gold_script.read_text(encoding="utf-8")
        gate_script = args.gate_script.read_text(encoding="utf-8")
    except OSError as error:
        parser.error(str(error))
    return run_dsec(args.output_dir, gold_script, gate_script, timeout=args.timeout, frames=args.frames)


if __name__ == "__main__":
    raise SystemExit(main())
