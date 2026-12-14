"""Reuse only compiled Verilator executables. Always run cocotb in a fresh directory."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import perf_counter

import cocotb
from cocotb_tools.runner import get_runner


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
            not re.fullmatch(r"-W(?:all|no-[A-Z0-9_]+)", arg)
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
    run_sim(build_dir, module, top, sources, **kwargs)


def run_sim(build_dir, module, top, sources, *, sim="verilator", extra_env=None, **kwargs):
    """Run cocotb in a private directory, optionally appending JSONL cache telemetry."""
    start = perf_counter()
    trace = os.getenv("NEON_CACHE_TRACE") if sim == "verilator" else None
    runner = get_runner(sim)
    sources = list(sources)
    options = dict(hdl_toplevel=top, **kwargs)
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
        runner.test(build_dir=run, hdl_toplevel=top, hdl_toplevel_lang="verilog",
                    test_module=module, extra_env={} if extra_env is None else dict(extra_env))
    finally:
        if trace:
            event = dict(status=status, top=top, module=module, key=key, bypass_reason=reason,
                         bytes=binary.stat().st_size if binary.exists() else 0,
                         elapsed_s=perf_counter() - start)
            Path(trace).parent.mkdir(parents=True, exist_ok=True)
            with Path(trace).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
