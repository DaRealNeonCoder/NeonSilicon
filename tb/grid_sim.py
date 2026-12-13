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


def cache_key(sources, options):
    digest = hashlib.sha256(json.dumps(options, sort_keys=True, default=os.fspath).encode())
    for source in sources:
        source = Path(source)
        data = source.read_bytes()
        # These builds list every source explicitly. Fall back for external headers.
        if b"`include" in data:
            return None
        digest.update(str(source.resolve()).encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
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
    try:
        if sim == "verilator" and os.getenv("NEON_CACHE", "1") != "0" and not os.getenv("CI"):
            signature = _signature(options)
            key = cache_key(sources, signature)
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
            if key and key == cache_key(sources, signature):
                _publish(cache, key, binary)
        runner.test(build_dir=run, hdl_toplevel=top, hdl_toplevel_lang="verilog",
                    test_module=module, extra_env={} if extra_env is None else dict(extra_env))
    finally:
        if trace:
            event = dict(status=status, top=top, key=key,
                         bytes=binary.stat().st_size if binary.exists() else 0,
                         elapsed_s=perf_counter() - start)
            Path(trace).parent.mkdir(parents=True, exist_ok=True)
            with Path(trace).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
