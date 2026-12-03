#!/usr/bin/env python3
"""evkit_ledgerd.py -- the root-owned ledger service of one TIB run: started by the runner (code/runner/run_one.sh)
as root before the agent's user is set, stopped after the run. It listens on an abstract Unix socket; each connection
sends one JSON line and gets one back:

    {"op": "append", "event": {...}}   the event is appended to the ledger file with its sequence number, the hash of
                                        the line before it, the time it arrived and the sender's pid and uid
                                        (SO_PEERCRED); reply {"ok": true, "seq": n}
    {"op": "read"}                      reply {"ok": true, "events": [...], "intact": true}

The ledger file is root's (0600) and outside the agent's reach: the agent's evkit adds events but can never rewrite
or remove one. evkit reads its ledger from here when EVKIT_LEDGER_SOCKET is set.

    python3 evkit_ledgerd.py --socket NAME --out /path/to/ledger.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import socket
import struct
import threading

MAX_REQUEST = 32 << 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--socket", required=True, help="abstract socket name (without the leading NUL)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    lines: list[str] = []
    if os.path.exists(args.out):  # a restarted service continues the same chain
        with open(args.out) as f:
            lines = [line.rstrip("\n") for line in f if line.strip()]
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    lock = threading.Lock()

    def handle(conn: socket.socket) -> None:
        with conn:
            conn.settimeout(30)
            try:
                pid, uid, _ = struct.unpack(
                    "3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                )
                data = b""
                while not data.endswith(b"\n") and len(data) < MAX_REQUEST:
                    chunk = conn.recv(1 << 20)
                    if not chunk:
                        break
                    data += chunk
                request = json.loads(data)
                if request.get("op") == "append" and isinstance(request.get("event"), dict):
                    with lock:
                        entry = {
                            **request["event"],
                            "seq": len(lines),
                            "prev_sha256": hashlib.sha256(lines[-1].encode()).hexdigest() if lines else "",
                            "received_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "sender_pid": pid,
                            "sender_uid": uid,
                        }
                        line = json.dumps(entry, allow_nan=False)
                        os.write(fd, (line + "\n").encode())
                        lines.append(line)
                        reply = {"ok": True, "seq": entry["seq"]}
                elif request.get("op") == "read":
                    with lock:
                        events = [json.loads(line) for line in lines]
                    reply = {"ok": True, "events": events, "intact": True}
                else:
                    reply = {"ok": False, "error": "unknown request"}
            except (OSError, ValueError, TypeError) as e:
                reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            try:
                conn.sendall((json.dumps(reply) + "\n").encode())
            except OSError:
                pass

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind("\0" + args.socket)
    server.listen(64)
    print(f"evkit ledger service on @{args.socket}, ledger {args.out}, {len(lines)} events", flush=True)
    while True:
        conn, _ = server.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
