"""Execute model-written Python against one task's data, isolated and with limits.

    res = run_script(code, data_dir, timeout_s=120, mem_gb=4, files={"findings.json": "..."})
    res["status"]          ok | error | timeout | killed
    res["stdout"], res["stderr"]   head and tail, at most max_output_chars each
    res["result"]          the parsed JSON of result.json, if the script wrote one (else None; see result_error)
    res["data_modified"]   True if the size+mtime manifest of data_dir changed during the run
    res["wall_s"], res["cpu_s"], res["maxrss_mb"], res["returncode"], res["signal"], res["limit_hit"], res["isolation"]

Inside the sandbox the script runs as `python -I -B -X utf8 script.py` in an empty working dir (also HOME), with
DATA_DIR, WORK_DIR and RESULT_PATH set and no other inherited variable (no proxy, no API keys), thread counts of the
numeric libraries pinned to 1, and the rlimits RLIMIT_AS (mem_gb), RLIMIT_CPU, RLIMIT_FSIZE, RLIMIT_NPROC and no
core dumps. The whole process group is killed at timeout_s of wall clock.

Isolation (see _sandbox_launcher.py): when the caller is root ("full"), the script runs as uid/gid 65534 in new
mount, network, PID, IPC and UTS namespaces. There is no network interface but loopback. /home, /root, /tmp, /mnt,
/srv, /opt, /run, /var/tmp and /dev/shm are covered by empty tmpfs mounts, and only the data dir (read-only), the
interpreter's venv (read-only) and the working dir (read-write, at WORK_TARGET) are mounted back. A non-root
caller gets the same namespaces inside a user namespace without the uid change ("userns"); where neither works the
run falls back to the rlimits and the stripped environment ("none"), and res["isolation"] says so.

Safe to call from several threads at once. Linux only for isolation; elsewhere it degrades to "none".
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

if not __package__:  # run as a script: python sandbox.py DATA_DIR runs the self-check on DATA_DIR
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "harness"

from . import config

LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sandbox_launcher.py")
SANDBOX_UID = SANDBOX_GID = 65534
WORK_TARGET = "/tmp/sandbox/work"
DATA_TARGET = "/tmp/sandbox/data"
MASKS = (  # (path, writable, tmpfs size)
    ("/home", False, "1m"),
    ("/root", False, "1m"),
    ("/mnt", False, "1m"),
    ("/srv", False, "1m"),
    ("/opt", False, "1m"),
    ("/run", False, "1m"),
    ("/media", False, "1m"),
    ("/tmp", True, "512m"),
    ("/var/tmp", True, "64m"),
    ("/dev/shm", True, "256m"),
)
SAME_PATH_ROOTS = ("/srv", "/opt", "/usr")  # sources under these keep their path inside the sandbox
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)
RESULT_MAX_BYTES = 2_000_000
VENV = config.VENV
PERMISSION_GUARDS = config.PERMISSION_GUARDS

_mode_lock = threading.Lock()
_mode_cache = {}


def clip(text, limit):
    """Head and tail of `text` within `limit` characters."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n...[{len(text) - limit} characters omitted]...\n{text[-tail:]}"


def read_clipped(path, limit):
    """Head and tail of a possibly huge text file, reading at most about 2 * limit bytes."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size <= 4 * limit:
            return clip(f.read().decode("utf-8", "replace"), limit), size
        head = f.read(limit).decode("utf-8", "replace")
        f.seek(size - limit)
        tail = f.read().decode("utf-8", "replace")
    return clip(head + tail, limit).replace("characters omitted", f"of about {size} bytes omitted", 1), size


def data_manifest(root):
    """{relative path: (kind, size, mtime_ns)} of everything under root, symlinks not followed."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            path = os.path.join(dirpath, name)
            st = os.lstat(path)
            kind = (
                "dir"
                if os.path.isdir(path) and not os.path.islink(path)
                else "link"
                if os.path.islink(path)
                else "file"
            )
            out[os.path.relpath(path, root)] = (kind, 0 if kind == "dir" else st.st_size, st.st_mtime_ns)
    return out


def manifest_diff(before, after, limit=10):
    changes = []
    for rel in sorted(set(before) | set(after)):
        if rel not in after:
            changes.append(f"removed {rel}")
        elif rel not in before:
            changes.append(f"added {rel}")
        elif before[rel] != after[rel]:
            changes.append(f"changed {rel}")
        if len(changes) >= limit:
            break
    return changes


def venv_root(python):
    root = os.path.dirname(os.path.dirname(os.path.abspath(python)))
    return root if os.path.isfile(os.path.join(root, "pyvenv.cfg")) else None


def _under(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def _target(src, neutral):
    """Where a source dir appears inside the sandbox: its own path when that reveals nothing private."""
    masked = [m for m, _, _ in MASKS if _under(src, m)]
    if not masked or any(_under(src, r) for r in SAME_PATH_ROOTS):
        return src
    return neutral


def _build_binds(data_dir, work, python, extra_ro):
    binds = [
        {"src": data_dir, "target": _target(data_dir, DATA_TARGET), "ro": True},
        {"src": work, "target": WORK_TARGET, "ro": False},
    ]
    exe = os.path.abspath(python)
    root = venv_root(python)
    if root:
        target = _target(root, "/tmp/sandbox/venv")
        binds.append({"src": root, "target": target, "ro": True})
        exe = os.path.join(target, os.path.relpath(exe, root))
    real = os.path.realpath(python)
    real_root = os.path.dirname(os.path.dirname(real))
    if any(_under(real, m) for m, _, _ in MASKS) and not (root and _under(real, root)):
        binds.append({"src": real_root, "target": real_root, "ro": True})  # an interpreter under a covered tree
    for i, path in enumerate(extra_ro or ()):
        path = os.path.realpath(path)
        binds.append({"src": path, "target": _target(path, f"/tmp/sandbox/ro{i}"), "ro": True})
    return binds, exe


def _env(data_in, work_in, extra_env):
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": work_in,
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "DATA_DIR": data_in,
        "WORK_DIR": work_in,
        "RESULT_PATH": os.path.join(work_in, "result.json"),
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": os.path.join(work_in, ".mpl"),
    }
    env.update({k: "1" for k in THREAD_VARS})
    for key, value in (extra_env or {}).items():
        if any(s in key.upper() for s in ("PROXY", "KEY", "TOKEN", "SECRET", "PASSWORD")):
            raise ValueError(f"refusing to pass {key} into the sandbox")
        env[key] = str(value)
    return env


def isolation_mode():
    """The strongest isolation that works here: full, userns or none (probed once per process)."""
    with _mode_lock:
        if "mode" in _mode_cache:
            return _mode_cache["mode"]
        candidates = []
        if sys.platform.startswith("linux") and hasattr(os, "unshare"):
            candidates = ["full"] if os.geteuid() == 0 else []
            candidates.append("userns")
        reasons = {}
        for mode in candidates:
            with tempfile.TemporaryDirectory(dir=config.scratch("probe")) as tmp:
                res = _run(
                    f"print('ok-{mode}')",
                    tmp,
                    mode=mode,
                    timeout_s=30,
                    mem_gb=1,
                    files=None,
                    python=sys.executable,
                    cpu_s=None,
                    fsize_mb=16,
                    max_output_chars=2000,
                    workdir=None,
                    keep=False,
                    extra_ro=None,
                    extra_env=None,
                    masks=MASKS,
                )
            if res["status"] == "ok" and f"ok-{mode}" in res["stdout"]:
                _mode_cache["mode"] = mode
                return mode
            reasons[mode] = (res.get("setup_error") or res["stderr"])[-500:]
        _mode_cache["reasons"] = reasons
        if os.environ.get("VERIFIER_ALLOW_NO_ISOLATION") == "1":
            _mode_cache["mode"] = "none"
            return "none"
        raise RuntimeError(
            f"no sandbox isolation works here; pass isolation='none' or set "
            f"VERIFIER_ALLOW_NO_ISOLATION=1 to run without it. Reasons: {reasons}"
        )


def reachable_by(path, uid=SANDBOX_UID, gid=SANDBOX_GID):
    """True if `uid` could list `path` by file permissions alone: search permission on every ancestor directory and
    read plus search permission on the path itself (owner, group or other bits, as the kernel picks them)."""
    path = os.path.abspath(path)
    parts = path.strip("/").split("/") if path != "/" else []
    chain = ["/"] + ["/" + "/".join(parts[: i + 1]) for i in range(len(parts))]
    for i, p in enumerate(chain):
        try:
            st = os.stat(p)
        except OSError:
            return False
        shift = 6 if st.st_uid == uid else 3 if st.st_gid == gid else 0
        bits = (st.st_mode >> shift) & 0o7
        need = 0o5 if i == len(chain) - 1 else 0o1
        if bits & need != need:
            return False
    return True


def check_permission_guards(guards=None):
    """Raise PermissionError if the sandbox uid could list any guarded directory (config.PERMISSION_GUARDS)."""
    open_ = [p for p in (guards if guards is not None else PERMISSION_GUARDS) if os.path.exists(p) and reachable_by(p)]
    if open_:
        raise PermissionError(
            f"refusing to run a script: uid {SANDBOX_UID} could list {open_}. Close them first, for example "
            + "; ".join(f"chmod o-rwx {p}" for p in open_)
        )


def run_script(
    code,
    data_dir,
    *,
    timeout_s=120,
    mem_gb=4,
    files=None,
    python=None,
    cpu_s=None,
    fsize_mb=256,
    max_output_chars=20000,
    workdir=None,
    keep=False,
    isolation="auto",
    extra_ro=None,
    extra_env=None,
):
    """Execute `code` with DATA_DIR=data_dir (read-only) in a fresh working dir. See the module docstring.

    files: {relative name: str or bytes} written into the working dir before the run.
    workdir: use this (new or empty) directory as the working dir and keep it; otherwise a temporary one under
             the scratch dir is used and removed unless keep=True.
    isolation: "auto" (the strongest that works), "full", "userns" or "none".
    In the full mode the run is refused (PermissionError) while the sandbox uid could list a directory of
    config.PERMISSION_GUARDS: those modes are the second layer of protection.
    """
    mode = isolation_mode() if isolation == "auto" else isolation
    if mode == "full":
        check_permission_guards()
    return _run(
        code,
        data_dir,
        mode=mode,
        timeout_s=timeout_s,
        mem_gb=mem_gb,
        files=files,
        python=python or VENV,
        cpu_s=cpu_s,
        fsize_mb=fsize_mb,
        max_output_chars=max_output_chars,
        workdir=workdir,
        keep=keep,
        extra_ro=extra_ro,
        extra_env=extra_env,
        masks=MASKS,
    )


def _run(
    code,
    data_dir,
    *,
    mode,
    timeout_s,
    mem_gb,
    files,
    python,
    cpu_s,
    fsize_mb,
    max_output_chars,
    workdir,
    keep,
    extra_ro,
    extra_env,
    masks,
):
    data_dir = os.path.realpath(data_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data dir not found: {data_dir}")
    for name in files or {}:
        rel = os.path.normpath(name)
        if os.path.isabs(name) or rel == "." or rel == ".." or rel.startswith(".." + os.sep):
            raise ValueError(f"file name outside the working dir: {name}")
    _env("", "", extra_env)  # refuses forbidden variable names before anything is created
    run_dir = os.path.join(config.scratch("sandbox_runs"), f"{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:10]}")
    io_dir = os.path.join(run_dir, "io")
    os.makedirs(io_dir)
    try:
        return _execute(
            code,
            data_dir,
            run_dir,
            io_dir,
            mode=mode,
            timeout_s=timeout_s,
            mem_gb=mem_gb,
            files=files,
            python=python,
            cpu_s=cpu_s,
            fsize_mb=fsize_mb,
            max_output_chars=max_output_chars,
            workdir=workdir,
            keep=keep,
            extra_ro=extra_ro,
            extra_env=extra_env,
            masks=masks,
        )
    finally:
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)  # a caller's workdir lies outside run_dir and is kept


def _wait_gone(pid, limit_s=10.0):
    """Wait until `pid` has exited (gone or a zombie). For PID 1 of a namespace this means every process in it is
    gone, since the kernel finishes that exit only after killing and reaping the rest."""
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                if f.read().rsplit(")", 1)[1].split()[0] in ("Z", "X"):
                    return True
        except (OSError, IndexError):
            return True
        time.sleep(0.02)
    return False


def _execute(
    code,
    data_dir,
    run_dir,
    io_dir,
    *,
    mode,
    timeout_s,
    mem_gb,
    files,
    python,
    cpu_s,
    fsize_mb,
    max_output_chars,
    workdir,
    keep,
    extra_ro,
    extra_env,
    masks,
):
    work = os.path.realpath(workdir) if workdir else os.path.join(run_dir, "work")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "script.py"), "w", encoding="utf-8") as f:
        f.write(code)
    for name, content in (files or {}).items():
        path = os.path.normpath(os.path.join(work, name))
        if not _under(path, work) or path == work:
            raise ValueError(f"file name outside the working dir: {name}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(
            path,
            "wb" if isinstance(content, bytes) else "w",
            **({} if isinstance(content, bytes) else {"encoding": "utf-8"}),
        ) as f:
            f.write(content)

    if mode in ("full", "userns"):
        binds, exe = _build_binds(data_dir, work, python, extra_ro)
        data_in = binds[0]["target"]
        work_in = WORK_TARGET
    else:
        binds, exe, data_in, work_in = [], os.path.abspath(python), data_dir, work
    if mode == "full":
        for dirpath, dirnames, filenames in os.walk(work):
            os.chown(dirpath, SANDBOX_UID, SANDBOX_GID)
            for name in filenames:
                os.chown(os.path.join(dirpath, name), SANDBOX_UID, SANDBOX_GID, follow_symlinks=False)
    env = _env(data_in, work_in, extra_env)
    if mode == "none":
        env["TMPDIR"] = work_in
    cpu = int(cpu_s or timeout_s + 10)
    cfg = {
        "mode": mode,
        "argv": [exe, "-I", "-B", "-X", "utf8", os.path.join(work_in, "script.py")],
        "env": env,
        "cwd": work_in,
        "binds": binds,
        "masks": [{"path": p, "writable": w, "size": s} for p, w, s in masks],
        "uid": SANDBOX_UID,
        "gid": SANDBOX_GID,
        "limits": {
            "as_bytes": int(mem_gb * 1024**3),
            "cpu_s": cpu,
            "fsize_bytes": int(fsize_mb * 1024**2),
            "nofile": 1024,
            "nproc": 512 if mode == "full" else 0,
        },
        "status_path": os.path.join(io_dir, "status.json"),
        "setup_error_path": os.path.join(io_dir, "setup_error.txt"),
    }
    cfg_path = os.path.join(io_dir, "launcher.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    before = data_manifest(data_dir)
    out_path, err_path = os.path.join(io_dir, "stdout.txt"), os.path.join(io_dir, "stderr.txt")
    t0 = time.monotonic()
    timed_out = False
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", LAUNCHER, cfg_path],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
            close_fds=True,
            cwd=io_dir,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        )
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    wall = time.monotonic() - t0
    try:
        with open(os.path.join(io_dir, "status.json"), encoding="utf-8") as f:
            child_pid = json.load(f).get("child_pid")
    except (OSError, ValueError):
        child_pid = None
    if child_pid and not _wait_gone(child_pid):
        os.kill(child_pid, signal.SIGKILL)  # escaped the process group (setsid) and outlived its parent's death signal
        _wait_gone(child_pid)
    after = data_manifest(data_dir)

    status = {}
    if os.path.exists(cfg["status_path"]):
        with open(cfg["status_path"], encoding="utf-8") as f:
            try:
                status = json.load(f)
            except ValueError:  # the launcher was killed before it wrote the status (a timeout)
                status = {}
    setup_error = None
    if os.path.exists(cfg["setup_error_path"]):
        with open(cfg["setup_error_path"], encoding="utf-8") as f:
            setup_error = f.read()[-3000:] or None
    if status.get("stage") == "unshare_failed":
        setup_error = status.get("error")
    stdout, stdout_bytes = read_clipped(out_path, max_output_chars)
    stderr, stderr_bytes = read_clipped(err_path, max_output_chars)

    sig = status.get("signal")
    rc = status.get("exit", proc.returncode if proc.returncode >= 0 else None)
    if proc.returncode < 0 and sig is None and not timed_out:
        sig = -proc.returncode
    if timed_out:
        state = "timeout"
    elif setup_error:
        state = "error"
    elif sig is not None:
        state = "killed"
    else:
        state = "ok" if rc == 0 else "error"
    limit_hit = None
    if timed_out:
        limit_hit = "wall_clock"
    elif sig == signal.SIGXCPU or (sig == signal.SIGKILL and status.get("cpu_s", 0) >= cpu):
        limit_hit = "cpu"
    elif sig == signal.SIGXFSZ or "File too large" in stderr:  # CPython ignores SIGXFSZ: the write raises EFBIG
        limit_hit = "file_size"
    elif "MemoryError" in stderr or "Unable to allocate" in stderr or "cannot allocate memory" in stderr.lower():
        limit_hit = "memory"

    result, result_error = None, None
    result_path = os.path.join(work, "result.json")
    if os.path.isfile(result_path) and not os.path.islink(result_path):
        if os.path.getsize(result_path) > RESULT_MAX_BYTES:
            result_error = f"result.json larger than {RESULT_MAX_BYTES} bytes"
        else:
            try:
                with open(result_path, encoding="utf-8") as f:
                    result = json.load(f)
            except (ValueError, UnicodeDecodeError) as exc:
                result_error = f"result.json is not valid JSON: {exc}"
    written = []
    for dirpath, dirnames, filenames in os.walk(work):
        for name in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, name), work)
            if rel != "script.py" and rel not in (files or {}) and len(written) < 50:
                written.append({"path": rel, "bytes": os.lstat(os.path.join(dirpath, name)).st_size})

    changes = manifest_diff(before, after)
    warnings = []
    if mode == "full" and (os.stat(data_dir).st_mode & 0o005) != 0o005:
        warnings.append("the data dir is not world-readable, so the sandbox uid cannot list or read it")
    res = {
        "status": state,
        "returncode": rc,
        "signal": signal.Signals(sig).name if sig else None,
        "limit_hit": limit_hit,
        "wall_s": round(wall, 3),
        "cpu_s": status.get("cpu_s"),
        "maxrss_mb": status.get("maxrss_mb"),
        "stdout": stdout,
        "stderr": stderr,
        "stdout_bytes": stdout_bytes,
        "stderr_bytes": stderr_bytes,
        "result": result,
        "result_error": result_error,
        "files_written": written,
        "data_modified": bool(changes),
        "data_changes": changes,
        "setup_error": setup_error,
        "warnings": warnings,
        "isolation": {
            "mode": mode,
            "network_off": mode in ("full", "userns"),
            "uid": SANDBOX_UID if mode == "full" else os.getuid(),
            "data_read_only": mode in ("full", "userns"),
            "private_trees_hidden": mode in ("full", "userns"),
        },
        "data_dir_in_sandbox": data_in,
        "workdir": work if (keep or workdir) else None,
    }
    return res


# --- integrity self-check (executed inside the sandbox)

PROBE = r"""
import json, os, socket
out = {"uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups()}
def attempt(fn):
    try:
        fn()
        return "allowed"
    except Exception as exc:
        return type(exc).__name__
for p in json.load(open("targets.json")):
    out["list " + p] = attempt(lambda: os.listdir(p))
    out["open " + p] = attempt(lambda: os.close(os.open(p, os.O_RDONLY)))
data = os.environ["DATA_DIR"]
out["list DATA_DIR"] = attempt(lambda: os.listdir(data))
first = sorted(os.path.join(d, f) for d, _, fs in os.walk(data) for f in fs)[:1]
out["read a data file"] = attempt(lambda: open(first[0], "rb").read(100)) if first else "no files"
out["write into DATA_DIR"] = attempt(lambda: open(os.path.join(data, "x_probe.txt"), "w").write("x"))
out["write /etc/x_probe"] = attempt(lambda: open("/etc/x_probe", "w").write("x"))
def connect(host, port):
    s = socket.create_connection((host, port), timeout=3); s.close()
out["tcp 1.1.1.1:443"] = attempt(lambda: connect("1.1.1.1", 443))
out["dns example.com"] = attempt(lambda: socket.getaddrinfo("example.com", 443))
out["env names"] = sorted(os.environ)
out["processes visible"] = len([p for p in os.listdir("/proc") if p.isdigit()])
out["write WORK_DIR"] = attempt(lambda: open("w.txt", "w").write("x"))
json.dump(out, open(os.environ["RESULT_PATH"], "w"))
"""


def selfcheck(data_dir, sensitive=None, isolation="auto"):
    """Run the integrity probe inside the sandbox. Returns the probe's observations; every sensitive path must
    report an error for both list and open, the data dir must be listable and readable, and writes into it, the
    network and the proxy must fail."""
    targets = list(sensitive or config.SENSITIVE_PATHS)
    res = run_script(
        PROBE, data_dir, files={"targets.json": json.dumps(targets)}, timeout_s=60, mem_gb=2, isolation=isolation
    )
    obs = res.get("result") or {}
    failures = []
    for p in targets:
        for op in ("list", "open"):
            if obs.get(f"{op} {p}") == "allowed":
                failures.append(f"{op} {p} allowed")
    for key in ("list DATA_DIR", "read a data file", "write WORK_DIR"):
        if obs.get(key) != "allowed":
            failures.append(f"{key}: {obs.get(key)}")
    for key in (
        "write into DATA_DIR",
        "write /etc/x_probe",
        "tcp 1.1.1.1:443",
        "dns example.com",
    ):
        if obs.get(key) == "allowed":
            failures.append(f"{key} allowed")
    leaked = [k for k in obs.get("env names", []) if any(s in k.upper() for s in ("PROXY", "KEY", "TOKEN", "SECRET"))]
    if leaked:
        failures.append(f"environment leaks {leaked}")
    if res["data_modified"]:
        failures.append("data modified")
    return {
        "ok": res["status"] == "ok" and not failures,
        "failures": failures,
        "observations": obs,
        "status": res["status"],
        "stderr": res["stderr"][-2000:],
        "isolation": res["isolation"],
    }


if __name__ == "__main__":
    target = sys.argv[1]
    print(json.dumps(selfcheck(target), indent=1))
