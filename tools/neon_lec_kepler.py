"""Run Kepler-Formal SEC on functional Verilog from the shared Yosys frontend."""

import json
import os
from pathlib import Path
import subprocess
import sys


def run_kepler(
    executable: str, top: str, gold: Path, gate: Path, run: Path, timeout: int, *, python_api=False
) -> int:
    """Return success only when Kepler reports a proof of every observed output."""
    output = run / "kepler"
    output.mkdir()
    log = output / "console.log"
    command = [
        executable,
        "-verilog",
        "-v",
        "sec",
        "--design1",
        str(gold.resolve()),
        "--design2",
        str(gate.resolve()),
        "--verilog_design1_top",
        top,
        "--verilog_design2_top",
        top,
        "--report-skipped-pos",
        "--output-dir",
        str(output.resolve()),
    ]
    environment = os.environ.copy()
    if python_api:
        environment = {name: os.environ[name] for name in ("HOME", "LANG", "LC_ALL", "TMPDIR") if name in os.environ}
        environment["PATH"] = os.defpath
        command = [executable, "-E", str(Path(__file__).resolve()), top, str(gold), str(gate), str(output)]
    try:
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=output,
                env=environment,
                timeout=timeout,
                check=False,
            )
    except subprocess.TimeoutExpired:
        print(f"Kepler SEC timed out after {timeout} seconds. See {log}", file=sys.stderr)
        return 124
    except OSError as error:
        print(f"Could not run Kepler-Formal: {error}", file=sys.stderr)
        return 1

    report = output / "results.json"
    try:
        verdict = json.loads(report.read_text(encoding="utf-8"))
        outputs = verdict["outputs"]
        total = outputs["total"]
        proved = outputs["proved"]
        status = verdict["status"]
        full_proof = (
            verdict["verification"] == "sec"
            and verdict["exit_code"] == 0
            and status == "equivalent"
            and type(total) is int
            and total > 0
            and outputs["skipped"] == 0
            and proved == outputs["checked"] == total
        )
    except (OSError, ValueError, KeyError, TypeError):
        print(f"No valid Kepler SEC verdict. See {log}", file=sys.stderr)
        return result.returncode or 1

    print(f"Kepler SEC {status}: {proved}/{total} outputs proved. See {report}")
    return result.returncode or (0 if full_proof else 1)

def verify_with_python(top, gold, gate, output):
    from kepler_formal import VerificationMode, VerificationOptions, load_design, verify_designs

    designs = [
        load_design(path, format="systemverilog", top=top, blackbox_unknown_modules=False)
        for path in (gold, gate)
    ]
    result = verify_designs(*designs, options=VerificationOptions(
        mode=VerificationMode.SEC, output_dir=output, report_skipped_outputs=True,
    ))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(verify_with_python(*sys.argv[1:]))
