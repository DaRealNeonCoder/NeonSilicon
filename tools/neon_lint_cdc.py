#!/usr/bin/env python3
"""Static SystemVerilog lint, CDC and RDC engine for NeonSilicon.

This tool elaborates SystemVerilog with pyslang (the official Python bindings
to slang, IEEE 1800-2023) and builds a queryable clock/reset/dataflow graph.
It detects:

  * unsynchronized clock-domain crossings (CDC) -- only 2-FF synchronizers
    and the Gray-coded ``async_fifo`` storage handoff are recognized;
  * reset-domain crossings (RDC) and mixed asynchronous/synchronous reset use;
  * inferred latches in combinational procedural blocks;
  * width mismatches on assignments and port connections (reported by slang's
    elaborated conversion diagnostics);
  * dead/unreachable module definitions (not instantiated from the chosen top).

All results are static analysis only.  The JSON payload always carries
``measurement_kind: "static_analysis"``; nothing here is a physical or
extracted measurement.

CLI:
    python3 tools/neon_lint_cdc.py [files-or-dirs ...] --top TOP \\
        [-I include_dir ...] [-D NAME[=VAL] ...] [--json]

Exit status is non-zero when any finding has severity "error".

Python API:
    analyze(files, top=None, include_dirs=(), defines=()) -> dict
    lint_files(...)  # alias of analyze

pyslang is installed for WSL's system Python (3.12) in this environment while
``source env.sh`` puts the OSS CAD Suite Python (3.11) first.  If the current
interpreter cannot import pyslang, analyze() transparently re-executes itself
under an interpreter that can (``/usr/bin/python3`` or ``python3.12``) and
returns the parsed JSON result.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

__version__ = "1.0.0"

_RESET_LIKE_RE = re.compile(
    r"(^|_)(rst|reset|resetn|rstn|arst|srst|nrst|clear|clr)(_?n|_?b|_?l)?($|_)",
    re.IGNORECASE,
)

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}

_DEFAULT_TIMESCALE = "1ns/1ps"


# ---------------------------------------------------------------------------
# pyslang loading / interpreter fallback
# ---------------------------------------------------------------------------

def _import_pyslang():
    """Import pyslang in the current interpreter or return None."""
    try:
        import pyslang  # type: ignore

        return pyslang
    except Exception:
        return None


def _clean_subprocess_env():
    """Return an environment avoiding OSS CAD Suite PYTHONHOME leakage."""
    env = dict(os.environ)
    # `source env.sh` exports PYTHONHOME=/opt/oss-cad-suite, which breaks
    # launching the system Python that has pyslang installed for it.
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    env.pop("PYTHONEXECUTABLE", None)
    env.pop("PYTHONUSERBASE", None)
    env.pop("PYTHONSTARTUP", None)
    return env


def _find_pyslang_python():
    """Find another Python interpreter that can import pyslang."""
    here = os.path.normcase(os.path.abspath(sys.executable))
    candidates = []
    for c in (
        "/usr/bin/python3",
        "/usr/bin/python3.12",
        shutil.which("python3.12"),
        os.path.expanduser("~/.local/bin/python3.12"),
        "/opt/oss-cad-suite/py3bin/python3",
        shutil.which("python3"),
    ):
        if c and os.path.normcase(os.path.abspath(c)) != here and c not in candidates:
            candidates.append(c)
    env = _clean_subprocess_env()
    for c in candidates:
        try:
            r = subprocess.run(
                [c, "-c", "import pyslang"],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
            )
        except Exception:
            continue
        if r.returncode == 0:
            return c
    return None


def _normalize_inputs(paths):
    """Expand directories and return a de-duplicated list of SV source files."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files = []
    seen = set()
    for p in paths or []:
        pp = Path(p)
        if pp.is_dir():
            entries = sorted(pp.rglob("*.sv"))
        elif pp.is_file():
            entries = [pp]
        else:
            raise FileNotFoundError(f"input path not found: {p}")
        for f in entries:
            s = str(f)
            key = os.path.normcase(os.path.abspath(s))
            if key not in seen:
                seen.add(key)
                files.append(s)
    return files


def _run_via_python(interpreter, files, top, include_dirs, defines, check_dead):
    cmd = [interpreter, os.path.abspath(__file__), "--json"]
    if top:
        if isinstance(top, (list, tuple, set)):
            for t in top:
                cmd += ["--top", str(t)]
        else:
            cmd += ["--top", str(top)]
    for inc in include_dirs or ():
        cmd += ["-I", str(inc)]
    for d in defines or ():
        cmd += ["-D", str(d)]
    if not check_dead:
        cmd += ["--no-dead-modules"]
    cmd += ["--"] + list(files)
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.getcwd(),
        env=_clean_subprocess_env(),
    )
    stdout = r.stdout.strip()
    if stdout:
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            pass
    if r.returncode not in (0, 1):
        raise RuntimeError(
            "pyslang fallback failed (interpreter %s, rc=%s): %s"
            % (interpreter, r.returncode, r.stderr.strip() or stdout)
        )
    # rc 0/1 with non-JSON stdout means the tool itself failed.
    raise RuntimeError(
        "pyslang fallback produced no JSON (interpreter %s, rc=%s): %s"
        % (interpreter, r.returncode, r.stderr.strip() or stdout)
    )


# ---------------------------------------------------------------------------
# AST helper utilities
# ---------------------------------------------------------------------------

def _sym_key(sym):
    try:
        return sym.hierarchicalPath
    except Exception:
        return str(sym)


def _display_name(sym):
    try:
        return sym.name
    except Exception:
        return str(sym)


def _is_uninstantiated(sym):
    try:
        return bool(sym.isUninstantiated)
    except Exception:
        return False


def _loc_info(ps, sm, loc):
    try:
        if not loc:
            return "", 0, 0
        return (
            str(sm.getFileName(loc)),
            int(sm.getLineNumber(loc)),
            int(sm.getColumnNumber(loc)),
        )
    except Exception:
        return "", 0, 0


def _range_start_loc(ps, item):
    try:
        return item.sourceRange.start
    except Exception:
        try:
            return item.syntax.sourceRange.start
        except Exception:
            return None


def _expr_symbols(ps, expr, out=None):
    """Collect ValueSymbols referenced by an expression."""
    if out is None:
        out = []
    if expr is None:
        return out
    ast = ps.ast

    if isinstance(expr, (ast.NamedValueExpression, ast.HierarchicalValueExpression)):
        try:
            out.append(expr.symbol)
        except Exception:
            pass
        return out

    # Walk the common child attributes across expression kinds.
    child_attrs = (
        "left",
        "right",
        "operand",
        "value",
        "selector",
        "count",
        "concat",
        "valueExpr",
        "initExpr",
        "expr",
    )
    for attr in child_attrs:
        try:
            v = getattr(expr, attr, None)
        except Exception:
            v = None
        if v is not None and hasattr(v, "kind"):
            _expr_symbols(ps, v, out)

    list_attrs = ("operands", "arguments", "rangeList", "conditions")
    for attr in list_attrs:
        try:
            v = getattr(expr, attr, None)
        except Exception:
            v = None
        if v is None:
            continue
        try:
            items = list(v)
        except Exception:
            continue
        for item in items:
            if hasattr(item, "kind"):
                _expr_symbols(ps, item, out)
            elif hasattr(item, "expr"):
                _expr_symbols(ps, item.expr, out)
    return out


def _lhs_symbols(ps, expr, out=None):
    """Collect base ValueSymbols assigned by an lvalue expression."""
    if out is None:
        out = []
    if expr is None:
        return out
    ast = ps.ast
    kind = getattr(getattr(expr, "kind", None), "name", "")
    if isinstance(expr, (ast.NamedValueExpression, ast.HierarchicalValueExpression)):
        try:
            out.append(expr.symbol)
        except Exception:
            pass
        return out
    if kind in ("ElementSelect", "RangeSelect", "MemberAccess"):
        try:
            return _lhs_symbols(ps, expr.value, out)
        except Exception:
            pass
    if kind == "Concatenation":
        try:
            for op in expr.operands:
                _lhs_symbols(ps, op, out)
        except Exception:
            pass
        return out
    if kind == "Assignment":
        try:
            return _lhs_symbols(ps, expr.left, out)
        except Exception:
            pass
    # Fallback: any referenced values.
    return _expr_symbols(ps, expr, out)


def _is_reset_like(name):
    return bool(_RESET_LIKE_RE.search(name or ""))


def _dedupe_syms(ps, syms):
    seen = set()
    out = []
    for s in syms:
        if s is None:
            continue
        k = _sym_key(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def _filter_scope(sym):
    """Filter uninstantiated symbols and flatten generate blocks."""
    try:
        if _is_uninstantiated(sym):
            return
    except Exception:
        pass
    tname = type(sym).__name__
    if tname in ("GenerateBlockSymbol", "GenerateBlockArraySymbol"):
        try:
            for m in sym:
                yield from _filter_scope(m)
        except Exception:
            return
        return
    if tname == "InstanceBodySymbol":
        return
    yield sym


def _iter_members(ps, scope):
    out = []
    try:
        members = list(scope)
    except Exception:
        return out
    for sym in members:
        for m in _filter_scope(sym):
            out.append(m)
    return out


def _timing_events(ps, stmt):
    """Return (timing_kind_name, [SignalEventControl ...]) for a block body."""
    ast = ps.ast
    timing = None
    try:
        if isinstance(stmt, ast.TimedStatement):
            timing = stmt.timing
    except Exception:
        timing = None
    if timing is None:
        return "", []
    tkind = getattr(getattr(timing, "kind", None), "name", "")
    events = []
    try:
        if isinstance(timing, ast.EventListControl):
            raw = list(timing.events)
        elif isinstance(timing, ast.SignalEventControl):
            raw = [timing]
        else:
            raw = []
    except Exception:
        raw = []
    for ev in raw:
        if isinstance(ev, ast.SignalEventControl):
            events.append(ev)
    return tkind, events


def _unwrap_first_stmt(ps, stmt):
    ast = ps.ast
    while stmt is not None:
        kind = getattr(getattr(stmt, "kind", None), "name", "")
        if kind == "Timed":
            stmt = stmt.stmt
        elif kind == "Block":
            stmt = stmt.body
        elif kind == "List":
            lst = list(stmt.list)
            if len(lst) == 1:
                stmt = lst[0]
            else:
                return stmt
        else:
            return stmt
    return stmt


def _top_condition_symbols(ps, stmt):
    ast = ps.ast
    s = _unwrap_first_stmt(ps, stmt)
    if s is None:
        return []
    kind = getattr(getattr(s, "kind", None), "name", "")
    syms = []
    if kind == "Conditional":
        try:
            for c in s.conditions:
                syms.extend(_expr_symbols(ps, c.expr))
        except Exception:
            pass
    elif kind == "Case":
        try:
            syms.extend(_expr_symbols(ps, s.expr))
        except Exception:
            pass
    return _dedupe_syms(ps, syms)


# ---------------------------------------------------------------------------
# Statement walkers (assignment collection and latch must-assign analysis)
# ---------------------------------------------------------------------------

def _iter_statement_assignments(ps, stmt, cond_syms, callback):
    """Walk statements, calling callback(assignment_expr, cond_syms) for each."""
    ast = ps.ast
    if stmt is None:
        return
    kind = getattr(getattr(stmt, "kind", None), "name", "")

    if kind in ("Empty", "Invalid"):
        return
    if kind == "List":
        try:
            for s in stmt.list:
                _iter_statement_assignments(ps, s, list(cond_syms), callback)
        except Exception:
            pass
        return
    if kind == "Block":
        try:
            _iter_statement_assignments(ps, stmt.body, cond_syms, callback)
        except Exception:
            pass
        return
    if kind == "Timed":
        try:
            _iter_statement_assignments(ps, stmt.stmt, cond_syms, callback)
        except Exception:
            pass
        return
    if kind == "ExpressionStatement":
        expr = stmt.expr
        ekind = getattr(getattr(expr, "kind", None), "name", "")
        if ekind == "Assignment":
            callback(expr, cond_syms)
        return
    if kind == "Conditional":
        cs = []
        try:
            for c in stmt.conditions:
                cs.extend(_expr_symbols(ps, c.expr))
        except Exception:
            pass
        cs = _dedupe_syms(ps, cs)
        _iter_statement_assignments(ps, stmt.ifTrue, cond_syms + cs, callback)
        if stmt.ifFalse is not None:
            _iter_statement_assignments(ps, stmt.ifFalse, cond_syms + cs, callback)
        return
    if kind in ("Case", "PatternCase"):
        cs = []
        try:
            cs.extend(_expr_symbols(ps, stmt.expr))
        except Exception:
            pass
        cs = _dedupe_syms(ps, cs)
        try:
            for item in stmt.items:
                _iter_statement_assignments(
                    ps, item.stmt, cond_syms + cs, callback
                )
        except Exception:
            pass
        if stmt.defaultCase is not None:
            _iter_statement_assignments(
                ps, stmt.defaultCase, cond_syms + cs, callback
            )
        return
    if kind == "ForLoop":
        cs = []
        try:
            cs.extend(_expr_symbols(ps, stmt.stopExpr))
        except Exception:
            pass
        _iter_statement_assignments(
            ps, stmt.body, cond_syms + _dedupe_syms(ps, cs), callback
        )
        return
    if kind in ("WhileLoop", "DoWhileLoop", "RepeatLoop", "ForeverLoop", "ForeachLoop"):
        cs = []
        for attr in ("cond", "count"):
            try:
                v = getattr(stmt, attr, None)
                if v is not None:
                    cs.extend(_expr_symbols(ps, v))
            except Exception:
                pass
        try:
            _iter_statement_assignments(
                ps, stmt.body, cond_syms + _dedupe_syms(ps, cs), callback
            )
        except Exception:
            pass
        return
    # Other statements (assertions, variable decls, returns...) may still
    # contain nested statements? ignore for assignment collection.


def _stmt_must_assign(ps, stmt):
    """Return (assigned_any_keys, must_assigned_keys) for one statement."""
    ast = ps.ast
    if stmt is None:
        return set(), set()
    kind = getattr(getattr(stmt, "kind", None), "name", "")

    if kind in ("Empty", "Invalid"):
        return set(), set()
    if kind == "Timed":
        return _stmt_must_assign(ps, stmt.stmt)
    if kind == "Block":
        return _stmt_must_assign(ps, stmt.body)
    if kind == "List":
        any_s, must_s = set(), set()
        try:
            stmts = list(stmt.list)
        except Exception:
            stmts = []
        for s in stmts:
            a, m = _stmt_must_assign(ps, s)
            any_s |= a
            must_s |= m
        return any_s, must_s
    if kind == "ExpressionStatement":
        expr = stmt.expr
        ekind = getattr(getattr(expr, "kind", None), "name", "")
        if ekind == "Assignment":
            keys = {_sym_key(s) for s in _lhs_symbols(ps, expr.left)}
            return keys, set(keys)
        return set(), set()
    if kind == "Conditional":
        a_t, m_t = _stmt_must_assign(ps, stmt.ifTrue)
        a_f, m_f = _stmt_must_assign(ps, stmt.ifFalse)
        return a_t | a_f, m_t & m_f
    if kind in ("Case", "PatternCase"):
        any_s = set()
        must_s = None
        n_paths = 0
        try:
            for item in stmt.items:
                a, m = _stmt_must_assign(ps, item.stmt)
                any_s |= a
                must_s = set(m) if must_s is None else (must_s & m)
                n_paths += 1
        except Exception:
            pass
        if stmt.defaultCase is not None:
            a, m = _stmt_must_assign(ps, stmt.defaultCase)
            any_s |= a
            must_s = set(m) if must_s is None else (must_s & m)
            n_paths += 1
        else:
            # Missing default means there is a path with no assignments.
            must_s = set()
        if must_s is None:
            must_s = set()
        return any_s, must_s
    if kind in ("ForLoop", "RepeatLoop", "ForeachLoop", "DoWhileLoop"):
        # Fixed/looping constructs normally execute their body; treat body
        # assignments as unconditional to avoid false latches on array loops.
        a, m = _stmt_must_assign(ps, getattr(stmt, "body", None))
        return a, m
    if kind in ("WhileLoop", "ForeverLoop"):
        a, _m = _stmt_must_assign(ps, getattr(stmt, "body", None))
        return a, set()
    if kind == "VariableDeclStatement":
        try:
            sym = stmt.symbol
            if getattr(sym, "initializer", None) is not None:
                k = _sym_key(sym)
                return {k}, {k}
        except Exception:
            pass
        return set(), set()
    return set(), set()


# ---------------------------------------------------------------------------
# Main pyslang analyzer
# ---------------------------------------------------------------------------

class _Analyzer:
    def __init__(self, ps, files, top, include_dirs, defines, check_dead):
        self.ps = ps
        self.files = files
        self.top = top
        self.include_dirs = list(include_dirs or [])
        self.defines = list(defines or [])
        self.check_dead = check_dead

        self.sm = ps.SourceManager()
        self.comp = None
        self.eng = None

        self.signals = {}
        self.edges = []
        self.assigns = []
        self.blocks = []
        self.port_edges = []
        self.instances = []
        self._block_seq = 0

        self.findings = []
        self._finding_keys = set()
        self.elab_diags = []
        self.ignored_diags = []
        self._pending_children = []
        self._reachable_modules = set()
        self._instances_total = 0
        self._analysis_scope = "full"
        self._limitations = []
        self._full_instance_limit = 500
        self._selected_paths = None

    # -- diagnostics / findings -------------------------------------------

    def _add_finding(self, kind, severity, file, line, column, message, **extra):
        rec = {
            "kind": kind,
            "severity": severity,
            "file": file or "",
            "line": int(line or 0),
            "column": int(column or 0),
            "message": message,
        }
        rec.update(extra)
        key = (
            kind,
            rec["file"],
            rec["line"],
            rec["column"],
            rec.get("source_signal", ""),
            rec.get("target_signal", ""),
            rec.get("source_clock", ""),
            rec.get("target_clock", ""),
            rec.get("module", ""),
            message,
        )
        if key in self._finding_keys:
            return
        self._finding_keys.add(key)
        self.findings.append(rec)

    def _diag_option(self, diag):
        try:
            return self.eng.getOptionName(diag.code)
        except Exception:
            return ""

    def _collect_compilation(self):
        ps = self.ps
        sm = self.sm
        bag = ps.Bag()
        try:
            if self.defines:
                bag.preprocessorOptions.predefines = list(self.defines)
            if self.include_dirs:
                bag.preprocessorOptions.additionalIncludePaths = [
                    str(p) for p in self.include_dirs
                ]
        except Exception as exc:
            self._add_finding(
                "tool_error",
                "error",
                "",
                0,
                0,
                f"failed to configure preprocessor options: {exc}",
            )
            return None, None

        trees = []
        for f in self.files:
            try:
                st = ps.syntax.SyntaxTree.fromFile(
                    str(f), sm, options=bag
                )
                trees.append(st)
            except Exception as exc:
                self._add_finding(
                    "tool_error",
                    "error",
                    str(f),
                    0,
                    0,
                    f"failed to parse source tree: {exc}",
                )
        if not trees:
            return None, None

        comp = ps.ast.Compilation()
        for st in trees:
            comp.addSyntaxTree(st)
        if self.top:
            tops = self.top if isinstance(self.top, (list, tuple, set)) else [self.top]
            comp.options.topModules = set(str(t) for t in tops if t)
        try:
            ts = ps.TimeScale.fromString(_DEFAULT_TIMESCALE)
            if ts is not None:
                comp.options.defaultTimeScale = ts
        except Exception:
            pass
        self.comp = comp
        self.eng = ps.DiagnosticEngine(sm)
        return comp, sm

    def _process_diagnostics(self):
        if self.comp is None:
            return
        try:
            diags = list(self.comp.getAllDiagnostics())
        except Exception as exc:
            self._add_finding(
                "tool_error", "error", "", 0, 0, f"diagnostic collection failed: {exc}"
            )
            return
        for d in diags:
            opt = self._diag_option(d)
            try:
                msg = self.eng.formatMessage(d)
            except Exception:
                msg = str(d)
            try:
                sev_enum = self.eng.getSeverity(d.code, d.location)
                is_err = bool(d.isError()) or "Error" in str(sev_enum) or "Fatal" in str(sev_enum)
                is_warn = "Warning" in str(sev_enum)
            except Exception:
                is_err = bool(getattr(d, "isError", lambda: False)())
                is_warn = False
            file, line, col = _loc_info(self.ps, self.sm, d.location)
            opt_l = (opt or "").lower()

            # A timescale mismatch between RTL files is not a design finding.
            if (
                opt_l in ("missing-timescale", "timescale-mismatch")
                or "timescale" in opt_l
                or "time scale" in msg.lower()
                or "timescale" in msg.lower()
            ):
                self.ignored_diags.append(
                    {
                        "severity": "error" if is_err else "warning",
                        "option": opt,
                        "file": file,
                        "line": line,
                        "column": col,
                        "message": msg,
                    }
                )
                continue

            if opt_l.startswith("width-") or opt_l.startswith("port-width-"):
                self._add_finding(
                    "width_mismatch",
                    "warning",
                    file,
                    line,
                    col,
                    msg,
                    option=opt,
                )
            elif is_err:
                self._add_finding(
                    "elaboration_error",
                    "error",
                    file,
                    line,
                    col,
                    msg,
                    option=opt,
                )
            elif is_warn:
                # Keep non-width slang warnings in the diagnostics list only.
                self.elab_diags.append(
                    {
                        "severity": "warning",
                        "option": opt,
                        "file": file,
                        "line": line,
                        "column": col,
                        "message": msg,
                    }
                )
            # Notes are ignored.

    # -- elaboration hierarchy --------------------------------------------

    def _iter_child_instance_symbols(self, members):
        ps = self.ps
        ast = ps.ast
        for m in members:
            tname = type(m).__name__
            if tname == "InstanceSymbol":
                yield m
            elif tname == "InstanceArraySymbol":
                try:
                    for elem in m.elements:
                        if isinstance(elem, ast.InstanceSymbol):
                            yield elem
                except Exception:
                    pass

    def _collect_hierarchy(self):
        if self.comp is None:
            return
        try:
            root = self.comp.getRoot()
        except Exception as exc:
            self._add_finding(
                "tool_error", "error", "", 0, 0, f"elaboration failed: {exc}"
            )
            return
        tops = list(root.topInstances)
        if self.top and not tops:
            wanted = self.top if isinstance(self.top, (list, tuple, set)) else [self.top]
            self._add_finding(
                "elaboration_error",
                "error",
                "",
                0,
                0,
                f"top module(s) not found during elaboration: {', '.join(map(str, wanted))}",
            )
            return

        # Discovery pass over the full elaborated hierarchy.
        all_instances = []
        queue = list(tops)
        visited = set()
        while queue:
            inst = queue.pop(0)
            ipath = _sym_key(inst)
            if ipath in visited:
                continue
            visited.add(ipath)
            all_instances.append(inst)
            members = _iter_members(self.ps, inst.body)
            for child in self._iter_child_instance_symbols(members):
                queue.append(child)

        self._instances_total = len(all_instances)
        self._reachable_modules = {
            _display_name(i.definition) for i in all_instances
        }

        if len(all_instances) > self._full_instance_limit:
            top_paths = {_sym_key(t) for t in tops}
            selected = []
            seen_mod = set()
            for inst in all_instances:
                mod = _display_name(inst.definition)
                if _sym_key(inst) in top_paths or mod not in seen_mod:
                    selected.append(inst)
                    seen_mod.add(mod)
            self._analysis_scope = "module_representative"
            self._limitations.append(
                "Elaborated hierarchy has %d instances; above the %d-instance "
                "full-analysis limit, so one representative instance per module "
                "definition (plus all top instances) was analyzed. Module-internal "
                "CDC/RDC/latch/width findings are preserved; per-instance "
                "cross-hierarchy port connectivity for repeated instances is not "
                "fully traced."
                % (self._instances_total, self._full_instance_limit)
            )
            instances_to_process = selected
            self._selected_paths = {_sym_key(i) for i in selected}
        else:
            instances_to_process = all_instances
            self._selected_paths = None

        for inst in instances_to_process:
            self._process_instance(inst)

    def _process_instance(self, inst):
        ps = self.ps
        ast = ps.ast
        if not hasattr(self, "_pending_children"):
            self._pending_children = []
        body = inst.body
        mod = _display_name(inst.definition)
        ipath = _sym_key(inst)
        members = _iter_members(ps, body)

        port_names = set()
        try:
            for p in body.portList:
                port_names.add(_display_name(p))
        except Exception:
            pass
        is_async_fifo = (
            ("wr_clk" in port_names and "rd_clk" in port_names)
            or "async_fifo" in mod.lower()
            or "afifo" in mod.lower()
        )

        self.instances.append(
            {
                "instance": ipath,
                "module": mod,
                "file": _loc_info(ps, self.sm, inst.location)[0],
                "is_async_fifo": is_async_fifo,
            }
        )

        # Pass 1: signals + records
        for m in members:
            tname = type(m).__name__
            if tname in ("VariableSymbol", "NetSymbol"):
                key = _sym_key(m)
                if key in self.signals:
                    continue
                file, line, col = _loc_info(ps, self.sm, m.location)
                try:
                    width = int(m.type.bitWidth)
                except Exception:
                    width = 0
                tstr = ""
                tcls = ""
                try:
                    tstr = str(m.type)
                    tcls = type(m.type).__name__
                except Exception:
                    pass
                is_storage = is_async_fifo and (
                    _display_name(m).lower() in ("mem", "memory", "storage", "fifo_mem")
                    or "UnpackedArray" in tcls
                    or "UnpackedArray" in tstr
                )
                self.signals[key] = {
                    "key": key,
                    "name": _display_name(m),
                    "type": tstr,
                    "width": width,
                    "module": mod,
                    "instance": ipath,
                    "file": file,
                    "line": line,
                    "column": col,
                    "domains": set(),
                    "reset_domains": set(),
                    "is_fifo_storage": bool(is_storage),
                }
            elif tname == "ContinuousAssignSymbol":
                try:
                    expr = m.assignment
                except Exception:
                    expr = None
                if expr is None:
                    continue
                self._record_assignment(
                    expr,
                    kind="continuous",
                    block_info=None,
                    cond_syms=[],
                    module=mod,
                    instance=ipath,
                )
            elif tname == "ProceduralBlockSymbol":
                self._process_procedural_block(m, mod, ipath)
            elif tname == "InstanceSymbol":
                if self._selected_paths is None or _sym_key(m) in self._selected_paths:
                    self._process_port_connections(m, ipath)
            elif tname == "InstanceArraySymbol":
                try:
                    for elem in m.elements:
                        if isinstance(elem, ast.InstanceSymbol):
                            if (
                                self._selected_paths is None
                                or _sym_key(elem) in self._selected_paths
                            ):
                                self._process_port_connections(elem, ipath)
                except Exception:
                    pass

    def _process_port_connections(self, child, parent_ipath):
        ps = self.ps
        ast = ps.ast
        try:
            pcs = list(child.portConnections)
        except Exception:
            return
        for pc in pcs:
            try:
                port = pc.port
                internal = port.internalSymbol
                child_key = _sym_key(internal)
                direction = getattr(port, "direction", None)
                dname = getattr(direction, "name", str(direction).split(".")[-1])
            except Exception:
                continue
            expr = pc.expression
            if expr is None:
                continue
            file, line, col = _loc_info(
                ps, self.sm, _range_start_loc(ps, expr) or getattr(port, "location", None)
            )
            if dname == "In":
                for s in _dedupe_syms(ps, _expr_symbols(ps, expr)):
                    self._add_port_edge(_sym_key(s), child_key, file, line, col)
            elif dname == "Out":
                left = expr
                try:
                    if getattr(getattr(expr, "kind", None), "name", "") == "Assignment":
                        left = expr.left
                except Exception:
                    pass
                for s in _dedupe_syms(ps, _lhs_symbols(ps, left)):
                    self._add_port_edge(child_key, _sym_key(s), file, line, col)
            elif dname == "InOut":
                for s in _dedupe_syms(ps, _expr_symbols(ps, expr)):
                    self._add_port_edge(_sym_key(s), child_key, file, line, col)
                for s in _dedupe_syms(ps, _lhs_symbols(ps, expr)):
                    self._add_port_edge(child_key, _sym_key(s), file, line, col)

    def _add_port_edge(self, src, dst, file, line, col):
        self.port_edges.append(
            {
                "kind": "port",
                "src": src,
                "dst": dst,
                "file": file,
                "line": line,
                "column": col,
                "module": "",
                "instance": "",
            }
        )

    def _process_procedural_block(self, m, mod, ipath):
        ps = self.ps
        ast = ps.ast
        try:
            proc_kind = getattr(m.procedureKind, "name", str(m.procedureKind))
        except Exception:
            proc_kind = ""
        body = m.body
        if body is None:
            return
        block_id = self._block_seq
        self._block_seq += 1
        loc = _range_start_loc(ps, m)
        file, line, col = _loc_info(ps, self.sm, loc)

        tkind, events = _timing_events(ps, body)
        edge_events = []
        for ev in events:
            ename = ""
            try:
                ename = getattr(ev.edge, "name", str(ev.edge))
            except Exception:
                pass
            if ename in ("PosEdge", "NegEdge"):
                edge_events.append((ev, ename))

        if proc_kind == "AlwaysFF":
            clocked = True
        elif proc_kind in ("AlwaysComb", "AlwaysLatch"):
            clocked = False
        elif proc_kind == "Always":
            clocked = bool(edge_events)
        else:
            clocked = False

        top_cond_syms = _top_condition_symbols(ps, body) if clocked else []
        top_cond_keys = {_sym_key(s) for s in top_cond_syms}

        clock_events = []
        async_events = []
        if clocked:
            if len(edge_events) >= 2:
                remaining = list(edge_events)
                for ev, ename in list(remaining):
                    evsym = None
                    try:
                        syms = _expr_symbols(ps, ev.expr)
                        evsym = syms[0] if syms else None
                    except Exception:
                        evsym = None
                    evkey = _sym_key(evsym) if evsym is not None else ""
                    evname = _display_name(evsym) if evsym is not None else ""
                    if evkey in top_cond_keys or _is_reset_like(evname):
                        async_events.append((ev, ename, evsym))
                        remaining.remove((ev, ename))
                if not async_events:
                    # Fall back: first event is the clock, remaining are resets.
                    for ev, ename in remaining[1:]:
                        syms = _expr_symbols(ps, ev.expr)
                        async_events.append(
                            (ev, ename, syms[0] if syms else None)
                        )
                    remaining = remaining[:1]
                clock_events = remaining
            elif len(edge_events) == 1:
                clock_events = list(edge_events)
            else:
                # AlwaysFF without explicit edge event: treat as clockless.
                clock_events = []

        clock_keys = []
        clock_names = []
        for ev, ename in clock_events:
            syms = _expr_symbols(ps, ev.expr)
            if syms:
                clock_keys.append(_sym_key(syms[0]))
                clock_names.append(_display_name(syms[0]))
            else:
                try:
                    clock_names.append(str(ev.expr))
                except Exception:
                    clock_names.append("clk")

        async_keys = []
        async_names = []
        for ev, ename, sym in async_events:
            if sym is not None:
                async_keys.append(_sym_key(sym))
                async_names.append(_display_name(sym))

        sync_keys = []
        sync_names = []
        if clocked:
            async_key_set = set(async_keys)
            for s in top_cond_syms:
                k = _sym_key(s)
                n = _display_name(s)
                if k in async_key_set:
                    continue
                if _is_reset_like(n):
                    sync_keys.append(k)
                    sync_names.append(n)

        reset_keys = async_keys + sync_keys
        reset_names = async_names + sync_names

        block_info = {
            "id": block_id,
            "module": mod,
            "instance": ipath,
            "proc_kind": proc_kind,
            "kind": "ff" if clocked else "comb",
            "clocked": clocked,
            "clock_keys": clock_keys,
            "clock_names": clock_names,
            "clock": clock_names[0] if clock_names else "",
            "async_reset_keys": async_keys,
            "async_reset_names": async_names,
            "sync_reset_keys": sync_keys,
            "sync_reset_names": sync_names,
            "reset_keys": reset_keys,
            "reset_names": reset_names,
            "reset": reset_names[0] if reset_names else "",
            "file": file,
            "line": line,
            "column": col,
            "timing_kind": tkind,
            "top_cond_keys": sorted(top_cond_keys),
            "events": events,
        }
        self.blocks.append(block_info)

        # Assignment collection
        def cb(expr, cond_syms):
            self._record_assignment(
                expr,
                kind="ff" if clocked else "comb",
                block_info=block_info,
                cond_syms=cond_syms,
                module=mod,
                instance=ipath,
            )

        _iter_statement_assignments(ps, body, [], cb)

        # Latch detection for combinational blocks.
        if not clocked and proc_kind in ("AlwaysComb", "AlwaysLatch", "Always"):
            any_s, must_s = _stmt_must_assign(ps, body)
            missing = any_s - must_s
            if proc_kind == "AlwaysLatch":
                latch_keys = any_s if any_s else set()
                for k in sorted(latch_keys):
                    nm = self.signals.get(k, {}).get("name", k)
                    self._add_finding(
                        "inferred_latch",
                        "warning",
                        file,
                        line,
                        col,
                        "explicit always_latch block infers latch on '%s' (module %s)"
                        % (nm, mod),
                        module=mod,
                        instance=ipath,
                        signal=nm,
                    )
            else:
                for k in sorted(missing):
                    nm = self.signals.get(k, {}).get("name", k)
                    self._add_finding(
                        "inferred_latch",
                        "error",
                        file,
                        line,
                        col,
                        "inferred latch: '%s' is not assigned on all paths in combinational block (module %s)"
                        % (nm, mod),
                        module=mod,
                        instance=ipath,
                        signal=nm,
                    )

    def _record_assignment(self, expr, kind, block_info, cond_syms, module, instance):
        ps = self.ps
        ast = ps.ast
        if expr is None:
            return
        ekind = getattr(getattr(expr, "kind", None), "name", "")
        if ekind != "Assignment":
            return
        try:
            left = expr.left
            right = expr.right
        except Exception:
            return
        lhs_syms = _dedupe_syms(ps, _lhs_symbols(ps, left))
        if not lhs_syms:
            return
        rhs_raw = _dedupe_syms(ps, _expr_symbols(ps, right))
        cond_raw = _dedupe_syms(ps, cond_syms or [])

        # Filter clocks/resets out of control dependencies for CDC purposes.
        block_clock_keys = set(block_info["clock_keys"]) if block_info else set()
        block_reset_keys = set(block_info["reset_keys"]) if block_info else set()
        ctrl_syms = []
        for s in cond_raw:
            k = _sym_key(s)
            n = _display_name(s)
            if k in block_clock_keys or k in block_reset_keys or _is_reset_like(n):
                continue
            ctrl_syms.append(s)
        ctrl_syms = _dedupe_syms(ps, ctrl_syms)

        rhs_plain = (
            ekind == "Assignment"
            and getattr(getattr(right, "kind", None), "name", "")
            in ("NamedValue", "HierarchicalValue")
            and len(rhs_raw) == 1
        )
        loc = _range_start_loc(ps, expr)
        file, line, col = _loc_info(ps, self.sm, loc)
        rec = {
            "kind": kind,
            "block": block_info,
            "lhs": [_sym_key(s) for s in lhs_syms],
            "lhs_names": [_display_name(s) for s in lhs_syms],
            "rhs": [_sym_key(s) for s in rhs_raw],
            "rhs_names": [_display_name(s) for s in rhs_raw],
            "ctrl": [_sym_key(s) for s in ctrl_syms],
            "rhs_plain": bool(rhs_plain),
            "file": file,
            "line": line,
            "column": col,
            "module": module,
            "instance": instance,
        }
        self.assigns.append(rec)
        for dst in rec["lhs"]:
            if dst not in self.signals:
                self.signals[dst] = {
                    "key": dst,
                    "name": dst.split(".")[-1],
                    "type": "",
                    "width": 0,
                    "module": module,
                    "instance": instance,
                    "file": file,
                    "line": line,
                    "column": col,
                    "domains": set(),
                    "reset_domains": set(),
                    "is_fifo_storage": False,
                }
            srcs = list(dict.fromkeys(rec["rhs"] + rec["ctrl"]))
            for src in srcs:
                role = "rhs" if src in rec["rhs"] else "ctrl"
                self.edges.append(
                    {
                        "kind": kind,
                        "src": src,
                        "dst": dst,
                        "role": role,
                        "file": file,
                        "line": line,
                        "column": col,
                        "module": module,
                        "instance": instance,
                        "record": rec,
                    }
                )

    # -- analysis passes ---------------------------------------------------

    def _finalize_clock_labels(self):
        """Unify clock signals connected through ports; assign domain labels."""
        # Union-find over clock signal keys connected via port edges.
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        clock_keys = set()
        for b in self.blocks:
            if b["clocked"]:
                for k in b["clock_keys"]:
                    clock_keys.add(k)
                    find(k)
        for pe in self.port_edges:
            if pe["src"] in clock_keys and pe["dst"] in clock_keys:
                union(pe["src"], pe["dst"])

        groups = {}
        for k in clock_keys:
            groups.setdefault(find(k), []).append(k)

        key_to_label = {}
        for root, members in groups.items():
            # Prefer the shortest hierarchical path / simplest name as label.
            best = sorted(
                members,
                key=lambda k: (
                    self.signals.get(k, {}).get("name", k).count("."),
                    k.count("."),
                    self.signals.get(k, {}).get("name", k),
                    k,
                ),
            )[0]
            label = self.signals.get(best, {}).get("name", best.split(".")[-1])
            for m in members:
                key_to_label[m] = label

        for b in self.blocks:
            labels = []
            for k in b["clock_keys"]:
                lab = key_to_label.get(k, k.split(".")[-1])
                if lab not in labels:
                    labels.append(lab)
            b["clock_labels"] = labels
            b["clock"] = labels[0] if labels else ""
        self._clock_labels = key_to_label

    def _build_flow_and_domains(self):
        # Determine which assignments are in clocked blocks and collect flop
        # launch domains and reset labels.
        launch_clocks = {}
        flop_resets = {}
        for rec in self.assigns:
            b = rec["block"]
            if rec["kind"] == "ff" and b is not None and b.get("clocked"):
                labs = b.get("clock_labels") or ([b["clock"]] if b["clock"] else [])
                for dst in rec["lhs"]:
                    if dst in self.signals:
                        for lab in labs:
                            if lab:
                                launch_clocks.setdefault(dst, set()).add(lab)
                        rst = b.get("reset", "")
                        if rst:
                            flop_resets.setdefault(dst, set()).add(rst)

        # Initialize flop outputs first.
        for key, clocks in launch_clocks.items():
            self.signals[key]["domains"] |= set(clocks)
        for key, rst in flop_resets.items():
            self.signals[key]["reset_domains"] |= set(rst)

        # Safe handoff edge: FIFO storage symbol -> combinational read.
        safe_edges = set()
        for edge in self.edges:
            src_info = self.signals.get(edge["src"])
            if src_info and src_info.get("is_fifo_storage"):
                # Only treat as handoff when source storage is in an async_fifo.
                safe_edges.add(id(edge))

        # Propagate combinational/continuous/port domains to fixed point.
        flow_edges = [
            e for e in self.edges if e["kind"] in ("comb", "continuous")
        ] + list(self.port_edges)
        changed = True
        iters = 0
        while changed and iters < 1000:
            changed = False
            iters += 1
            for edge in flow_edges:
                if id(edge) in safe_edges:
                    continue
                src = edge["src"]
                dst = edge["dst"]
                si = self.signals.get(src)
                di = self.signals.get(dst)
                if si is None or di is None:
                    continue
                new = si["domains"] - di["domains"]
                if new:
                    di["domains"] |= new
                    changed = True
                newr = si["reset_domains"] - di["reset_domains"]
                if newr:
                    di["reset_domains"] |= newr
                    changed = True

    def _recognize_synchronizers(self):
        """Find 2-FF synchronizer first stages: per clock, S1->{X} and S2->{S1}."""
        per_clock = {}
        for rec in self.assigns:
            if rec["kind"] != "ff" or rec["block"] is None:
                continue
            b = rec["block"]
            if not b.get("clocked"):
                continue
            labs = b.get("clock_labels") or ([b["clock"]] if b["clock"] else [])
            if not labs:
                continue
            lab = labs[0]
            if len(rec["lhs"]) != 1:
                continue
            dst = rec["lhs"][0]
            if not rec["rhs"]:
                continue
            if not rec["rhs_plain"] or len(rec["rhs"]) != 1:
                continue
            src = rec["rhs"][0]
            per_clock.setdefault(lab, {}).setdefault(dst, set()).add(src)

        stage1 = set()
        for lab, dst_map in per_clock.items():
            # first-stage candidates: assigned from exactly one direct source
            # and feeding exactly one other flop directly in the same clock.
            for s1, sources in dst_map.items():
                if len(sources) != 1:
                    continue
                x = next(iter(sources))
                if s1 == x:
                    continue
                for s2, s2_sources in dst_map.items():
                    if s2 == s1:
                        continue
                    if s2_sources == {s1}:
                        stage1.add((lab, s1))
                        break
        self._stage1 = stage1

    def _cdc_checks(self):
        stage1 = getattr(self, "_stage1", set())
        for rec in self.assigns:
            if rec["kind"] != "ff" or rec["block"] is None:
                continue
            b = rec["block"]
            if not b.get("clocked"):
                continue
            labs = b.get("clock_labels") or ([b["clock"]] if b["clock"] else [])
            if not labs:
                continue
            capture_clock = labs[0]
            target_reset = b.get("reset", "")
            # Recognize stage1 assignment: direct single RHS into S1 and S1 is
            # a first stage of a 2-FF chain in this clock.
            synchronized_2ff = (
                len(rec["lhs"]) == 1
                and (capture_clock, rec["lhs"][0]) in stage1
                and rec["rhs_plain"]
                and len(rec["rhs"]) == 1
            )
            srcs = list(rec["rhs"]) + [s for s in rec["ctrl"] if s not in rec["rhs"]]
            for src in srcs:
                si = self.signals.get(src)
                if si is None:
                    continue
                if not si["domains"]:
                    continue
                # Clock nets themselves never count as data crossings.
                if src in getattr(self, "_clock_signal_keys", set()):
                    continue
                if _is_reset_like(si["name"]) and src in b.get("async_reset_keys", []):
                    continue
                # Recognized async_fifo Gray storage handoff.
                handoff = False
                if si.get("is_fifo_storage"):
                    dst_info = self.signals.get(rec["lhs"][0]) if len(rec["lhs"]) == 1 else None
                    if dst_info is not None and dst_info.get("instance") == si.get("instance"):
                        handoff = True
                if handoff:
                    continue
                if synchronized_2ff:
                    continue
                for src_clock in sorted(si["domains"]):
                    if src_clock == capture_clock:
                        continue
                    src_reset = ""
                    if si.get("reset_domains"):
                        src_reset = sorted(si["reset_domains"])[0]
                    dst_name = (
                        rec["lhs_names"][0] if len(rec["lhs_names"]) == 1 else ",".join(rec["lhs_names"])
                    )
                    src_name = si["name"]
                    msg = (
                        "unsynchronized CDC: '%s' (clock domain %s) crosses to '%s' "
                        "(clock domain %s) without a recognized 2-FF synchronizer or "
                        "Gray-coded async_fifo handoff (module %s)"
                        % (src_name, src_clock, dst_name, capture_clock, rec["module"])
                    )
                    self._add_finding(
                        "cdc_unsynchronized",
                        "error",
                        rec["file"],
                        rec["line"],
                        rec["column"],
                        msg,
                        source_signal=src_name,
                        target_signal=dst_name,
                        source_clock=src_clock,
                        target_clock=capture_clock,
                        source_reset=src_reset,
                        target_reset=target_reset,
                        module=rec["module"],
                        instance=rec["instance"],
                        lineage="rhs" if src in rec["rhs"] else "ctrl",
                    )

    def _rdc_and_reset_checks(self):
        # Reset-domain crossings: a reset generated/driven in one clock domain
        # is used as an asynchronous reset of flops in a different domain.
        for b in self.blocks:
            if not b.get("clocked"):
                continue
            labs = b.get("clock_labels") or ([b["clock"]] if b["clock"] else [])
            if not labs:
                continue
            target_clock = labs[0]
            target_reset = b.get("reset", "")
            for rkey in b.get("async_reset_keys", []):
                ri = self.signals.get(rkey)
                if ri is None or not ri["domains"]:
                    continue
                if rkey in getattr(self, "_clock_signal_keys", set()):
                    continue
                for src_clock in sorted(ri["domains"]):
                    if src_clock == target_clock:
                        continue
                    src_reset = ""
                    if ri.get("reset_domains"):
                        src_reset = sorted(ri["reset_domains"])[0]
                    msg = (
                        "reset-domain crossing (RDC): reset '%s' launched in clock "
                        "domain %s is used as an asynchronous reset in clock domain %s "
                        "(module %s)"
                        % (ri["name"], src_clock, target_clock, b["module"])
                    )
                    self._add_finding(
                        "rdc_unsynchronized",
                        "error",
                        b["file"],
                        b["line"],
                        b["column"],
                        msg,
                        source_signal=ri["name"],
                        target_signal="",
                        source_clock=src_clock,
                        target_clock=target_clock,
                        source_reset=src_reset,
                        target_reset=target_reset,
                        module=b["module"],
                        instance=b["instance"],
                    )

        # Mixed async/sync reset within one block and across blocks.
        style_by_signal = {}
        polarity_by_signal = {}
        for b in self.blocks:
            if not b.get("clocked"):
                continue
            async_keys = list(b.get("async_reset_keys", []))
            sync_keys = list(b.get("sync_reset_keys", []))
            if async_keys and sync_keys:
                async_names = ", ".join(b.get("async_reset_names", []))
                sync_names = ", ".join(b.get("sync_reset_names", []))
                self._add_finding(
                    "mixed_async_sync_reset",
                    "error",
                    b["file"],
                    b["line"],
                    b["column"],
                    "block mixes asynchronous reset (%s) with synchronous reset (%s) (module %s)"
                    % (async_names, sync_names, b["module"]),
                    source_reset=async_names,
                    target_reset=sync_names,
                    source_clock="",
                    target_clock=",".join(b.get("clock_labels", [])),
                    module=b["module"],
                    instance=b["instance"],
                )
            for k in async_keys:
                style_by_signal.setdefault((b["instance"], k), set()).add("async")
            for k in sync_keys:
                style_by_signal.setdefault((b["instance"], k), set()).add("sync")
            for ev in b.get("events", []):
                try:
                    ename = getattr(ev.edge, "name", "")
                except Exception:
                    ename = ""
                if ename not in ("PosEdge", "NegEdge"):
                    continue
                syms = _expr_symbols(self.ps, ev.expr)
                if not syms:
                    continue
                skey = _sym_key(syms[0])
                if skey in b.get("async_reset_keys", []):
                    polarity_by_signal.setdefault((b["instance"], skey), set()).add(ename)
        for (inst, k), styles in style_by_signal.items():
            if len(styles) > 1:
                si = self.signals.get(k, {})
                nm = si.get("name", k)
                file = si.get("file", "")
                line = si.get("line", 0)
                col = si.get("column", 0)
                self._add_finding(
                    "mixed_reset_style",
                    "error",
                    file,
                    line,
                    col,
                    "reset signal '%s' is used as both asynchronous and synchronous reset in the same module/instance"
                    % nm,
                    module=si.get("module", ""),
                    instance=inst,
                    source_reset=nm,
                    target_reset=nm,
                )
        for (inst, k), pols in polarity_by_signal.items():
            if len(pols) > 1:
                si = self.signals.get(k, {})
                nm = si.get("name", k)
                self._add_finding(
                    "mixed_reset_polarity",
                    "error",
                    si.get("file", ""),
                    si.get("line", 0),
                    si.get("column", 0),
                    "reset signal '%s' is used with both posedge and negedge polarity"
                    % nm,
                    module=si.get("module", ""),
                    instance=inst,
                    source_reset=nm,
                    target_reset=nm,
                )

    def _dead_module_checks(self):
        ps = self.ps
        ast = ps.ast
        try:
            defs = list(self.comp.getDefinitions())
        except Exception:
            return
        reachable = set(getattr(self, "_reachable_modules", set()))
        if not reachable:
            reachable = {i["module"] for i in self.instances}
        tops = []
        if self.top:
            tops = list(self.top) if isinstance(self.top, (list, tuple, set)) else [self.top]
        for d in defs:
            try:
                if getattr(d.definitionKind, "name", "") != "Module":
                    continue
                name = _display_name(d)
                if name in reachable:
                    continue
                file, line, col = _loc_info(ps, self.sm, d.location)
                msg = (
                    "dead/unreachable module '%s' is never instantiated from top %s"
                    % (name, ", ".join(map(str, tops)) if tops else "<unspecified>")
                )
                self._add_finding(
                    "dead_module",
                    "warning",
                    file,
                    line,
                    col,
                    msg,
                    module=name,
                )
            except Exception:
                continue

    def run(self):
        self._pending_children = []
        comp, sm = self._collect_compilation()
        self._process_diagnostics()
        if comp is not None:
            self._collect_hierarchy()
        self._finalize_clock_labels()
        # Record clock signal keys for exclusion from data crossings.
        clock_signal_keys = set()
        for b in self.blocks:
            if b.get("clocked"):
                for k in b.get("clock_keys", []):
                    clock_signal_keys.add(k)
        self._clock_signal_keys = clock_signal_keys
        self._build_flow_and_domains()
        self._recognize_synchronizers()
        self._cdc_checks()
        self._rdc_and_reset_checks()
        if self.check_dead:
            self._dead_module_checks()

        findings = sorted(
            self.findings,
            key=lambda f: (
                _SEVERITY_ORDER.get(f["severity"], 9),
                f["file"],
                f["line"],
                f["column"],
                f["kind"],
                f["message"],
            ),
        )
        error_count = sum(1 for f in findings if f["severity"] == "error")
        warning_count = sum(1 for f in findings if f["severity"] == "warning")
        info_count = sum(1 for f in findings if f["severity"] == "info")
        by_kind = {}
        for f in findings:
            by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
        static_limits = [
            "Static analysis of elaborated SystemVerilog only; no timing, metastability, or physical measurement.",
            "2-FF synchronizer recognition requires a direct two-stage register chain in the destination clock; any bus width is accepted structurally (Gray coding is only assumed for recognized async_fifo storage handoff).",
            "Latch detection uses path must-assign analysis; fixed for/repeat/foreach loops are treated as executing their body.",
            "Width mismatches are sourced from slang's elaborated conversion diagnostics (width-trunc/width-expand and port-width-trunc/port-width-expand).",
            "Dead-module detection is relative to the chosen top module(s); other top-level modules not reachable from the chosen top are reported as dead.",
        ]
        all_limits = static_limits + list(self._limitations)
        result = {
            "tool": "neon_lint_cdc",
            "version": __version__,
            "measurement_kind": "static_analysis",
            "note": (
                "Static analysis of elaborated SystemVerilog via pyslang; "
                "no physical or extracted measurement is claimed."
            ),
            "top": (
                list(self.top)
                if isinstance(self.top, (list, tuple, set))
                else ([self.top] if self.top else [])
            ),
            "files": list(self.files),
            "findings": findings,
            "summary": {
                "total": len(findings),
                "errors": error_count,
                "warnings": warning_count,
                "info": info_count,
                "by_kind": by_kind,
            },
            "error_count": error_count,
            "warning_count": warning_count,
            "diagnostics": self.elab_diags,
            "ignored_diagnostics": self.ignored_diags,
            "instances": self.instances,
            "instances_total": self._instances_total,
            "instances_analyzed": len(self.instances),
            "analysis_scope": self._analysis_scope,
            "limitations": all_limits,
            "signal_count": len(self.signals),
            "edge_count": len(self.edges) + len(self.port_edges),
        }
        return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze(
    files=None,
    top=None,
    include_dirs=(),
    defines=(),
    check_dead=True,
    paths=None,
):
    """Analyze SystemVerilog sources for lint/CDC/RDC issues.

    Parameters
    ----------
    files : list of str or path, or a directory
        Source files or directories to analyze.  ``paths`` is accepted as an
        alias.
    top : str or list of str, optional
        Top-level module name(s).  Required for meaningful dead-module checks.
    include_dirs : sequence of str
        Additional ``+incdir`` search directories.
    defines : sequence of str
        Preprocessor defines, e.g. ``["FOO=1", "BAR"]``.
    check_dead : bool
        Enable dead/unreachable module detection.

    Returns
    -------
    dict
        JSON-serializable result with ``measurement_kind == "static_analysis"``.
    """
    if files is None:
        files = paths if paths is not None else []
    file_list = _normalize_inputs(files)
    if not file_list:
        raise ValueError("no SystemVerilog source files found")
    include_dirs = list(include_dirs or [])
    defines = list(defines or [])
    ps = _import_pyslang()
    if ps is None:
        py = _find_pyslang_python()
        if py is None:
            raise RuntimeError(
                "pyslang is not importable in this interpreter and no alternate "
                "Python with pyslang (/usr/bin/python3, python3.12) was found"
            )
        return _run_via_python(
            py, file_list, top, include_dirs, defines, check_dead
        )
    analyzer = _Analyzer(ps, file_list, top, include_dirs, defines, check_dead)
    return analyzer.run()


def lint_files(files=None, top=None, include_dirs=(), defines=(), **kwargs):
    """Alias for analyze(); also accepts ``paths=``."""
    paths = kwargs.pop("paths", None)
    check_dead = kwargs.pop("check_dead", True)
    return analyze(
        files=files,
        top=top,
        include_dirs=include_dirs,
        defines=defines,
        check_dead=check_dead,
        paths=paths,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser():
    p = argparse.ArgumentParser(
        prog="neon_lint_cdc.py",
        description=(
            "Static SystemVerilog lint, CDC & RDC engine (pyslang elaborated AST). "
            "Emits JSON; exits non-zero when any error-severity finding is present."
        ),
    )
    p.add_argument("paths", nargs="*", help="SystemVerilog files or directories")
    p.add_argument(
        "--files",
        "-f",
        nargs="+",
        default=None,
        help="Additional SystemVerilog files or directories",
    )
    p.add_argument(
        "--top",
        "-t",
        action="append",
        default=None,
        help="Top-level module name (repeatable, comma-separated accepted)",
    )
    p.add_argument(
        "--include-dir",
        "-I",
        action="append",
        default=[],
        help="Include search directory (repeatable)",
    )
    p.add_argument(
        "--define",
        "-D",
        action="append",
        default=[],
        help="Preprocessor define NAME[=VALUE] (repeatable)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON (default and only supported output format)",
    )
    p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write JSON to this file instead of stdout",
    )
    p.add_argument(
        "--no-dead-modules",
        action="store_true",
        help="Disable dead/unreachable module detection",
    )
    return p


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    inputs = list(args.paths)
    if args.files:
        inputs.extend(args.files)
    if not inputs:
        parser.error("at least one file or directory is required")
    top = None
    if args.top:
        tops = []
        for t in args.top:
            for part in str(t).split(","):
                part = part.strip()
                if part and part not in tops:
                    tops.append(part)
        top = tops
    try:
        result = analyze(
            files=inputs,
            top=top,
            include_dirs=args.include_dir,
            defines=args.define,
            check_dead=not args.no_dead_modules,
        )
    except Exception as exc:
        err = {
            "tool": "neon_lint_cdc",
            "version": __version__,
            "measurement_kind": "static_analysis",
            "fatal_error": str(exc),
            "findings": [
                {
                    "kind": "tool_error",
                    "severity": "error",
                    "file": "",
                    "line": 0,
                    "column": 0,
                    "message": str(exc),
                }
            ],
            "summary": {"total": 1, "errors": 1, "warnings": 0, "info": 0,
                        "by_kind": {"tool_error": 1}},
            "error_count": 1,
            "warning_count": 0,
        }
        text = json.dumps(err, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 2

    text = json.dumps(result, indent=2, sort_keys=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 1 if result.get("error_count", 0) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
