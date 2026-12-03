"""Sandbox launcher: runs one script in fresh namespaces with limits. Started by sandbox.run_script, never by hand.

    python -I -S _sandbox_launcher.py CONFIG.json

Standard library only; it must start as a single-threaded process. Modes:

  full    (the caller is root) new mount, network, PID, IPC and UTS namespaces; the sensitive trees are covered
          with empty tmpfs mounts; the data, the interpreter and the working dir are bind-mounted back (data and
          interpreter read-only); a fresh /proc; loopback only; then setgroups/setgid/setuid to the unprivileged
          uid, no_new_privs, a parent-death signal, the rlimits, and exec.
  userns  (the caller is not root) the same namespaces inside a new user namespace that maps only the caller's
          own uid; no change of uid.
  none    no namespaces: only the rlimits and the stripped environment.

The parent stays outside the PID namespace, waits for the child (PID 1 of the namespace, so the kernel kills
every process in it when it dies), writes CONFIG's status file, and exits with the child's code or signal.
"""

import ctypes
import json
import os
import resource
import signal
import socket
import struct
import sys
import traceback

MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_REMOUNT, MS_NOATIME, MS_NODIRATIME, MS_BIND, MS_REC = 32, 1024, 2048, 4096, 16384
MS_PRIVATE, MS_RELATIME = 1 << 18, 1 << 21
ST_RELATIME = 4096
PR_SET_PDEATHSIG, PR_SET_NO_NEW_PRIVS = 1, 38
O_PATH = getattr(os, "O_PATH", 0o10000000)

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mount.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p)


def _b(text):
    return None if text is None else os.fsencode(text)


def mount(source, target, fstype, flags, data=None):
    if _libc.mount(_b(source), _b(target), _b(fstype), flags, _b(data)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mount({source!r}, {target!r}, {fstype!r}, {flags:#x}): {os.strerror(err)}")


def prctl(option, value):
    if _libc.prctl(option, ctypes.c_ulong(value), 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl({option}): {os.strerror(err)}")


def locked_flags(path):
    """Mount flags of `path` that a bind remount must keep (required inside a user namespace)."""
    f = os.statvfs(path).f_flag
    flags = f & (MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_NOATIME | MS_NODIRATIME)
    if f & ST_RELATIME:
        flags |= MS_RELATIME
    return flags


def under(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def loopback_up():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        import fcntl

        ifr = struct.pack("16sh22x", b"lo", 0)
        flags = struct.unpack("16sh22x", fcntl.ioctl(s, 0x8913, ifr))[1]  # SIOCGIFFLAGS
        fcntl.ioctl(s, 0x8914, struct.pack("16sh22x", b"lo", flags | 1))  # SIOCSIFFLAGS, IFF_UP


def build_namespace(cfg):
    """In the child (PID 1 of the new namespaces): mounts, then loopback and hostname."""
    mount(None, "/", None, MS_REC | MS_PRIVATE)
    binds = cfg["binds"]
    fds = [os.open(b["src"], O_PATH | os.O_CLOEXEC) for b in binds]
    is_dir = [os.path.isdir(b["src"]) for b in binds]  # decided before the masks hide the sources
    masks = [m for m in cfg["masks"] if os.path.isdir(m["path"]) and not os.path.islink(m["path"])]
    for m in masks:
        # a covering tmpfs is closed (0700, so listing fails) unless a bind target must be reached through it
        needed = any(under(b["target"], m["path"]) for b in binds)
        mode = "1777" if m["writable"] else "0755" if needed else "0700"
        mount("tmpfs", m["path"], "tmpfs", MS_NOSUID | MS_NODEV, f"size={m['size']},mode={mode}")
    for b, fd, src_is_dir in zip(binds, fds, is_dir):
        target = b["target"]
        if any(under(target, m["path"]) for m in masks):
            parent = os.path.dirname(target)
            os.makedirs(parent, mode=0o755, exist_ok=True)
            if src_is_dir:
                os.makedirs(target, mode=0o755, exist_ok=True)
            elif not os.path.exists(target):
                open(target, "w").close()
        mount(f"/proc/self/fd/{fd}", target, None, MS_BIND | MS_REC)
        flags = MS_REMOUNT | MS_BIND | MS_NOSUID | MS_NODEV | locked_flags(target)
        if b["ro"]:
            flags |= MS_RDONLY
        else:
            flags &= ~MS_RDONLY
        mount(None, target, None, flags)
        os.close(fd)
    for m in masks:  # the covering tmpfs of a sensitive tree becomes read-only once its bind targets exist
        if not m["writable"]:
            mount(None, m["path"], None, MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NODEV)
    mount("proc", "/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
    loopback_up()
    socket.sethostname("sandbox")


def set_limits(cfg):
    lim = cfg["limits"]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if lim.get("as_bytes"):
        resource.setrlimit(resource.RLIMIT_AS, (lim["as_bytes"], lim["as_bytes"]))
    if lim.get("cpu_s"):
        resource.setrlimit(resource.RLIMIT_CPU, (lim["cpu_s"], lim["cpu_s"] + 5))
    if lim.get("fsize_bytes"):
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim["fsize_bytes"], lim["fsize_bytes"]))
    if lim.get("nofile"):
        resource.setrlimit(resource.RLIMIT_NOFILE, (lim["nofile"], lim["nofile"]))
    if lim.get("nproc"):
        resource.setrlimit(resource.RLIMIT_NPROC, (lim["nproc"], lim["nproc"]))


def child(cfg, error_file):
    try:
        mode = cfg["mode"]
        if mode in ("full", "userns"):
            build_namespace(cfg)
        os.chdir(cfg["cwd"])
        os.umask(0o022)
        if mode == "full":
            uid, gid = cfg["uid"], cfg["gid"]
            os.setgroups([])
            os.setresgid(gid, gid, gid)
            os.setresuid(uid, uid, uid)
            if os.getuid() != uid or os.geteuid() != uid or os.getgroups():
                raise RuntimeError("privileges were not dropped")
        if mode != "none":
            prctl(PR_SET_NO_NEW_PRIVS, 1)
        prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        set_limits(cfg)
        os.execve(cfg["argv"][0], cfg["argv"], cfg["env"])
    except BaseException:  # noqa: BLE001 - report every setup failure to the caller
        try:
            error_file.write(traceback.format_exc())
            error_file.flush()
        finally:
            os._exit(125)


def enter_user_namespace(flags):
    uid, gid = os.getuid(), os.getgid()
    os.unshare(os.CLONE_NEWUSER | flags)
    with open("/proc/self/setgroups", "w") as f:
        f.write("deny")
    with open("/proc/self/uid_map", "w") as f:
        f.write(f"{uid} {uid} 1")
    with open("/proc/self/gid_map", "w") as f:
        f.write(f"{gid} {gid} 1")


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        cfg = json.load(f)
    # both files are opened before the namespaces exist: the child's mounts cover their directory (O_CLOEXEC is
    # Python's default, so the script never inherits them)
    status_file = open(cfg["status_path"], "w", encoding="utf-8")  # noqa: SIM115 - held until exit
    error_file = open(cfg["setup_error_path"], "w", encoding="utf-8")  # noqa: SIM115 - held until exit
    status = {"mode": cfg["mode"], "stage": "start"}

    def write_status():
        status_file.seek(0)
        status_file.truncate()
        json.dump(status, status_file)
        status_file.flush()

    try:
        flags = os.CLONE_NEWNS | os.CLONE_NEWNET | os.CLONE_NEWPID | os.CLONE_NEWIPC | os.CLONE_NEWUTS
        if cfg["mode"] == "full":
            os.unshare(flags)
        elif cfg["mode"] == "userns":
            enter_user_namespace(flags)
    except OSError as exc:
        status.update(stage="unshare_failed", error=str(exc))
        write_status()
        os._exit(125)
    pid = os.fork()
    if pid == 0:
        child(cfg, error_file)
    # the caller waits for this pid after a kill: PID 1 of a namespace exits only once every process in it is gone
    status.update(stage="running", child_pid=pid)
    write_status()
    signal.signal(signal.SIGTERM, lambda *_: os.kill(pid, signal.SIGKILL))
    _, wstatus, usage = os.wait4(pid, 0)
    del status["child_pid"]
    status.update(
        stage="done", cpu_s=round(usage.ru_utime + usage.ru_stime, 3), maxrss_mb=round(usage.ru_maxrss / 1024, 1)
    )
    if os.WIFSIGNALED(wstatus):
        status["signal"] = os.WTERMSIG(wstatus)
    else:
        status["exit"] = os.WEXITSTATUS(wstatus)
    write_status()
    if "signal" in status:
        os._exit(128 + status["signal"])
    os._exit(status["exit"])


if __name__ == "__main__":
    main()
