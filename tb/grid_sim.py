"""Reuse only compiled Verilator executables. Always run cocotb in a fresh directory."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from time import perf_counter

import cocotb
from cocotb_tools.runner import get_runner


_COVERAGE_FLAGS = ("--coverage-line", "--coverage-toggle", "--coverage-user")


def _resolve_gem_executable(gem_bin=None):
    """Resolve the GEM executable: explicit arg -> NEON_GEM_BIN -> NEON_GEM_PATH -> PATH."""
    candidates = []
    if gem_bin:
        candidates.append(str(gem_bin))
    env_bin = os.getenv("NEON_GEM_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
        found = shutil.which(candidate)
        if found:
            return found
    search_dirs = [
        part for part in os.getenv("NEON_GEM_PATH", "").split(os.pathsep) if part.strip()
    ]
    for directory in search_dirs:
        exp = Path(directory.strip()).expanduser()
        for name in ("gem", "gem.sh", "gem.exe"):
            cand = exp / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand.resolve())
    return shutil.which("gem")


def probe_gem_backend(*, gem_bin=None, check_cuda=True):
    """Probe availability of the NVIDIA GEM GPU RTL simulator and CUDA runtime.

    Never fabricates availability: returns ``status="available"`` only when a
    GEM executable is found and (if ``check_cuda`` is True) a CUDA GPU is
    present on the host.
    """
    resolved_bin = _resolve_gem_executable(gem_bin)

    cuda_available = False
    gpu_devices = []
    nvidia_smi = shutil.which("nvidia-smi")
    if check_cuda and nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "-L"], text=True, stderr=subprocess.PIPE, timeout=10
            )
            gpu_devices = [line.strip() for line in out.splitlines() if line.strip().startswith("GPU ")]
            cuda_available = len(gpu_devices) > 0
        except (OSError, subprocess.SubprocessError):
            cuda_available = False
            gpu_devices = []

    available = bool(resolved_bin) and (cuda_available if check_cuda else True)
    reasons = []
    if not resolved_bin:
        reasons.append(
            "NVIDIA GEM executable not found (set NEON_GEM_BIN or install 'gem' on PATH)"
        )
    if check_cuda and not cuda_available:
        reasons.append(
            "CUDA GPU not detected via nvidia-smi (run on a CUDA-capable host for GPU RTL simulation)"
        )

    return {
        "backend": "gem",
        "status": "available" if available else "unavailable",
        "gem_bin": resolved_bin,
        "cuda_available": cuda_available,
        "gpu_devices": gpu_devices,
        "measurement_kind": "gpu_rtl_simulation",
        "reason": "; ".join(reasons) if reasons else "ready",
    }


def build_gem_command(
    top,
    sources,
    *,
    build_dir,
    gem_bin=None,
    parameters=None,
    defines=None,
    includes=None,
    extra_args=(),
    num_cycles=None,
    vcd_out=None,
):
    """Build a deterministic NVIDIA GEM CLI invocation for GPU RTL simulation."""
    if not str(top).strip():
        raise ValueError("GEM simulation requires a non-empty top module name")
    sources = [Path(src) for src in sources]
    missing = [str(src) for src in sources if not src.is_file()]
    if missing:
        raise FileNotFoundError(f"GEM source file(s) not found: {', '.join(missing)}")
    exe = (
        _resolve_gem_executable(gem_bin)
        or os.getenv("NEON_GEM_BIN", "").strip()
        or "gem"
    )
    cmd = [str(exe), "--top", str(top), "--work-dir", str(Path(build_dir).resolve())]
    for inc in includes or ():
        cmd.append(f"-I{Path(inc).resolve()}")
    for name, value in sorted((defines or {}).items()):
        cmd.append(f"-D{name}={value}")
    for name, value in sorted((parameters or {}).items()):
        cmd.append(f"-G{name}={value}")
    if num_cycles is not None:
        cmd.extend(["--cycles", str(int(num_cycles))])
    if vcd_out is not None:
        cmd.extend(["--vcd", str(Path(vcd_out).resolve())])
    cmd.extend(str(a) for a in (extra_args or ()))
    cmd.extend(str(Path(src).resolve()) for src in sources)
    return cmd


def generate_gem_wrapper(
    build_dir,
    top,
    sources,
    *,
    module=None,
    gem_bin=None,
    parameters=None,
    defines=None,
    includes=None,
    extra_args=(),
    num_cycles=None,
    vcd_out=None,
):
    """Emit a reproducible GEM launch script and JSON invocation manifest."""
    out_dir = Path(build_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_gem_command(
        top,
        sources,
        build_dir=out_dir,
        gem_bin=gem_bin,
        parameters=parameters,
        defines=defines,
        includes=includes,
        extra_args=extra_args,
        num_cycles=num_cycles,
        vcd_out=vcd_out,
    )
    wrapper_path = out_dir / "run_gem.sh"
    quoted = " ".join(shlex.quote(tok) for tok in cmd)
    wrapper_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"exec {quoted}\n",
        encoding="utf-8",
    )
    wrapper_path.chmod(0o755)
    manifest = {
        "backend": "gem",
        "measurement_kind": "gpu_rtl_simulation",
        "top": str(top),
        "module": module,
        "command": cmd,
        "wrapper": str(wrapper_path),
        "sources": [str(Path(s).resolve()) for s in sources],
        "parameters": dict(parameters or {}),
        "defines": dict(defines or {}),
        "includes": [str(Path(p).resolve()) for p in (includes or ())],
        "num_cycles": None if num_cycles is None else int(num_cycles),
        "vcd_out": None if vcd_out is None else str(Path(vcd_out).resolve()),
    }
    manifest_path = out_dir / "gem_invocation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return wrapper_path, manifest_path


def _run_gem_sim(build_dir, module, top, sources, *, extra_env=None, **kwargs):
    """Dispatch GPU full-chip RTL simulation to NVIDIA GEM (never faked).

    Raises ``RuntimeError`` when the GEM executable or a CUDA GPU is absent —
    GPU simulation is never silently downgraded or fabricated.
    """
    gem_bin = kwargs.pop("gem_bin", None)
    check_cuda = kwargs.pop("check_cuda", True)
    num_cycles = kwargs.pop("num_cycles", None)
    vcd_out = kwargs.pop("vcd_out", None)
    extra_args = kwargs.pop("build_args", ())
    kwargs.pop("timescale", None)  # GEM handles timescales internally
    kwargs.pop("waves", None)
    kwargs.pop("always", None)
    if num_cycles is not None:
        num_cycles = int(num_cycles)
        if num_cycles <= 0:
            raise ValueError("num_cycles must be a positive integer")
    parameters = kwargs.get("parameters")
    defines = kwargs.get("defines")
    includes = kwargs.get("includes")

    probe = probe_gem_backend(gem_bin=gem_bin, check_cuda=check_cuda)
    if probe["status"] != "available":
        raise RuntimeError(
            f"NVIDIA GEM GPU simulation unavailable for top '{top}': {probe['reason']}"
        )

    Path(build_dir).mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="gem-run-", dir=build_dir)).resolve()
    sources = list(sources)
    wrapper_path, manifest_path = generate_gem_wrapper(
        run,
        top,
        sources,
        module=module,
        gem_bin=probe["gem_bin"],
        parameters=parameters,
        defines=defines,
        includes=includes,
        extra_args=extra_args,
        num_cycles=num_cycles,
        vcd_out=vcd_out,
    )
    cmd = json.loads(manifest_path.read_text(encoding="utf-8"))["command"]
    env = os.environ.copy()
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    started = perf_counter()
    try:
        subprocess.run(cmd, cwd=run, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"NVIDIA GEM simulation failed (exit {exc.returncode}) for top '{top}'; "
            f"run_dir={run}"
        ) from exc
    return {
        "backend": "gem",
        "status": "completed",
        "run_dir": str(run),
        "wrapper": str(wrapper_path),
        "manifest": str(manifest_path),
        "command": cmd,
        "num_cycles": num_cycles,
        "elapsed_s": perf_counter() - started,
        "measurement_kind": "gpu_rtl_simulation",
    }


def _coverage_enabled(coverage=None):
    if coverage is not None:
        return bool(coverage)
    value = os.getenv("COVERAGE", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _collect_coverage(run_dir, top, module):
    src = run_dir / "coverage.dat"
    if not src.is_file():
        return None
    dest_dir = Path(os.getenv("NEON_COVERAGE_DIR") or "build/coverage/raw")
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_top = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(top))
    safe_mod = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(module))
    dest = dest_dir / f"{safe_top}__{safe_mod}__{run_dir.name}.dat"
    shutil.copy2(src, dest)
    return dest


def _preprocess(sources, build_dir, options):
    """Mirror cocotb's Verilator input options, letting Verilator resolve nested headers."""
    args = ["verilator", "-E", "--preproc-comments", "-cc", "-Mdir", str(build_dir),
            "--vpi", "--public-flat-rw"]
    if options.get("hdl_toplevel"):
        args.extend(["--top-module", options["hdl_toplevel"]])
    if os.getenv("WAVES", options.get("waves")):
        args.append("--trace")
    args.extend(options.get("build_args", ()))
    if options.get("timescale"):
        args.extend(["--timescale", "/".join(options["timescale"])])
    for name, value in options.get("defines", {}).items():
        # String quoting varies between cocotb releases.
        if not isinstance(value, (int, float)):
            return None
        args.append(f"-D{name}={value}")
    args.extend(f"-I{Path(path).absolute()}" for path in options.get("includes", ()))
    args.extend(f"-G{name}={value}" for name, value in options.get("parameters", {}).items())
    args.extend(str(Path(path).absolute()) for path in sources)
    try:
        return subprocess.check_output(args, cwd=build_dir, stderr=subprocess.PIPE)
    except (OSError, subprocess.CalledProcessError):
        # Let the actual build emit diagnostics, never reuse an unchecked binary.
        return None


def cache_key(sources, options, *, build_dir=None, build_options=None):
    if build_options is not None:
        # File lists and arbitrary flags can introduce dependencies absent from sources.
        allowed = {"hdl_toplevel", "parameters", "defines", "includes", "build_args",
                   "timescale", "always", "waves"}
        if build_options.keys() - allowed or any(
            not re.fullmatch(r"(?:-W(?:all|no-[A-Z0-9_]+)|--coverage(?:-(?:line|toggle|user))?)", arg)
            for arg in build_options.get("build_args", ())
        ):
            return None
    sources = list(sources)
    digest = hashlib.sha256(json.dumps(options, sort_keys=True, default=os.fspath).encode())
    has_include = False
    for source in sources:
        source = Path(source)
        data = source.read_bytes()
        has_include |= b"`include" in data
        digest.update(str(source.resolve()).encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
    if has_include:
        if build_dir is None or build_options is None:
            return None
        expanded = _preprocess(sources, build_dir, build_options)
        if not expanded:
            return None
        digest.update(hashlib.sha256(expanded).digest())
    return digest.hexdigest()


def _signature(options):
    env = {k: os.getenv(k) for k in ("WAVES", "CFLAGS", "CXXFLAGS", "LDFLAGS",
                                      "VERILATOR_ROOT", "CXX")}
    for name in ("OBJCACHE", "OPT_FAST", "OPT_SLOW"):
        if name in os.environ:
            env[name] = os.environ[name]
    # GNU make propagates command-line variable assignments through MAKEFLAGS.
    flags = os.getenv("MAKEFLAGS", "")
    flags = re.sub(r"\s+NEON_CACHE_TRACE=(?:\\.|[^\s\\])*", "", flags)
    env["MAKEFLAGS"] = flags.removesuffix(" --") or None
    version = subprocess.check_output(["verilator", "--version"], text=True)
    return [options, env, version, shutil.which("verilator"),
            cocotb.__version__, cocotb.__file__]


def _publish(cache, key, binary):
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / binary.name
        shutil.copy(binary, staged)
        staged.replace(cache / key)
    # Bound retained executables. Concurrent readers use private copies.
    entries = []
    for path in cache.glob("[0-9a-f]" * 64):
        try:
            entries.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    for _, old in sorted(entries)[:-32]:
        old.unlink(missing_ok=True)


def run_grid(build_dir, module, top, sources, **kwargs):
    kwargs.setdefault("timescale", ("1ns", "1ps"))
    if "sim" not in kwargs and os.getenv("SIM"):
        kwargs["sim"] = os.getenv("SIM")
    return run_sim(build_dir, module, top, sources, **kwargs)


def run_sim(build_dir, module, top, sources, *, sim="verilator", extra_env=None,
            coverage=None, **kwargs):
    """Run cocotb in a private directory, optionally appending JSONL cache telemetry."""
    if str(sim).strip().lower() == "gem":
        return _run_gem_sim(build_dir, module, top, sources, extra_env=extra_env, **kwargs)
    start = perf_counter()
    trace = os.getenv("NEON_CACHE_TRACE") if sim == "verilator" else None
    cov = sim == "verilator" and _coverage_enabled(coverage)
    runner = get_runner(sim)
    sources = list(sources)
    options = dict(hdl_toplevel=top, **kwargs)
    if cov:
        build_args = list(options.get("build_args", ()))
        for flag in _COVERAGE_FLAGS:
            if flag not in build_args:
                build_args.append(flag)
        options["build_args"] = build_args
    # Never trust a previous build or its results, even on a forced rebuild.
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=build_dir)).resolve()
    binary = run / top
    key = None
    status = "bypass"
    reason = "ci" if os.getenv("CI") else "disabled"
    try:
        if sim == "verilator" and os.getenv("NEON_CACHE", "1") != "0" and not os.getenv("CI"):
            signature = _signature(options)
            key = cache_key(sources, signature, build_dir=run, build_options=options)
            reason = None if key else "dependencies"
        if key:
            root = os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
            cache = Path(root) / "neonsilicon/v1"
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                shutil.copy(cache / key, binary)
                status = "hit"
            except FileNotFoundError:
                status = "miss"
        if status != "hit":
            runner.build(sources=sources, build_dir=run, **options)
            if key and key == cache_key(sources, signature, build_dir=run, build_options=options):
                _publish(cache, key, binary)
        saved_cov_env = os.environ.pop("COVERAGE", None) if (cov and (not extra_env or "COVERAGE" not in extra_env)) else None
        try:
            runner.test(build_dir=run, hdl_toplevel=top, hdl_toplevel_lang="verilog",
                        test_module=module, extra_env={} if extra_env is None else dict(extra_env))
        finally:
            if saved_cov_env is not None:
                os.environ["COVERAGE"] = saved_cov_env
    finally:
        if cov:
            _collect_coverage(run, top, module)
        if trace:
            event = dict(status=status, top=top, module=module, key=key, bypass_reason=reason,
                         bytes=binary.stat().st_size if binary.exists() else 0,
                         elapsed_s=perf_counter() - start)
            Path(trace).parent.mkdir(parents=True, exist_ok=True)
            with Path(trace).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
