#!/usr/bin/env python3
"""
LLM-free smoke test for kernel/rlm_kernel.py.

Acts as the pi-rlm host: binds a unix socket, spawns the shim, and drives
the JSONL protocol directly. Covers: ready, exec + namespace persistence,
trailing-expression repr, error tracebacks, set/vars, the rlm() and
refine() request/response round-trips, and snapshot save/restore across
two kernel lifecycles.

Run: python3 test/shim_smoke.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time

KERNEL = os.path.join(os.path.dirname(__file__), "..", "kernel", "rlm_kernel.py")

failures = []


def check(name, cond, detail=""):
    status = "ok " if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(name)


class Kernel:
    """Host-side handle for one kernel lifecycle."""

    def __init__(self, snapshot_path=None):
        self.sock_path = tempfile.mktemp(prefix="pi-rlm-test-", suffix=".sock")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.sock_path)
        self.server.listen(1)
        env = dict(os.environ, PI_RLM_SOCKET=self.sock_path, PI_RLM_DEPTH="0")
        if snapshot_path:
            env["PI_RLM_SNAPSHOT"] = snapshot_path
        self.proc = subprocess.Popen(
            [sys.executable, KERNEL],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.conn, _ = self.server.accept()
        self.rfile = self.conn.makefile("r", encoding="utf-8", newline="\n")
        self.ready = self.recv()

    def send(self, msg):
        self.conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def recv(self):
        return json.loads(self.rfile.readline())

    def wait(self, msg_type):
        while True:
            msg = self.recv()
            if msg["type"] == msg_type:
                return msg

    def wait_result(self):
        return self.wait("result")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.server.close()
        os.unlink(self.sock_path)


def check_rlm_map(k) -> None:
    code = "mapped = rlm_map(['p0', 'p1', 'p2'], contexts=['a', None, 'c'], concurrency=2, timeout=9, model='p/m')"
    k.send({"type": "exec", "id": 30, "code": code})
    time.sleep(0.3)
    waiting = k.conn.recv(65536, socket.MSG_PEEK).count(b"\n")
    check("rlm_map sends only `concurrency` requests at once", waiting == 2, repr(waiting))
    first, second = k.recv(), k.recv()
    check(
        "rlm_map request shape",
        [first["prompt"], second["prompt"]] == ["p0\n\na", "p1"]
        and all(m["timeout"] == 9 and m["model"] == "p/m" for m in (first, second)),
        repr((first, second)),
    )
    # Finish out of order, with a failure in the middle.
    k.send({"type": "rlm_response", "id": second["id"], "ok": False, "error": "nope"})
    third = k.recv()
    check("rlm_map refills a free slot", third.get("prompt") == "p2\n\nc", repr(third))
    k.send({"type": "rlm_response", "id": third["id"], "ok": True, "result": "R2"})
    k.send({"type": "rlm_response", "id": first["id"], "ok": True, "result": "R0"})
    r = k.wait_result()
    check("rlm_map does not raise on a failed call", r["ok"], repr(r))
    k.send({"type": "exec", "id": 31, "code": "mapped"})
    r = k.wait_result()
    check(
        "rlm_map keeps input order and returns errors in place",
        r["result"] == "['R0', RuntimeError('rlm() failed: nope'), 'R2']",
        repr(r),
    )

    k.send({"type": "exec", "id": 32, "code": "rlm_map([])"})
    r = k.wait_result()
    check("rlm_map accepts no prompts", r["ok"] and r["result"] == "[]", repr(r))

    k.send({"type": "exec", "id": 33, "code": "rlm_map([str(i) for i in range(10)], concurrency=99)"})
    time.sleep(0.3)
    waiting = k.conn.recv(65536, socket.MSG_PEEK).count(b"\n")
    check("rlm_map caps concurrency at 8", waiting == 8, repr(waiting))
    for _ in range(10):
        k.send({"type": "rlm_response", "id": k.wait("rlm_request")["id"], "ok": True, "result": ""})
    k.wait_result()

    for args, error in (
        ("'text'", "TypeError"),
        ("['a'], contexts='b'", "TypeError"),
        ("['a'], contexts=['b', 'c']", "ValueError"),
        ("['a'], concurrency=0", "ValueError"),
        ("['a'], model=''", "ValueError"),
    ):
        k.send({"type": "exec", "id": 34, "code": f"rlm_map({args})"})
        r = k.wait_result()
        check(f"rlm_map({args}) raises {error}", not r["ok"] and error in r["stderr"], repr(r))


def main() -> None:
    snapshot_path = tempfile.mktemp(prefix="pi-rlm-snap-", suffix=".pickle")

    # ------------------------------------------------------ first lifecycle
    k = Kernel(snapshot_path=snapshot_path)
    check("ready handshake", k.ready.get("type") == "ready", repr(k.ready))
    check("no restore on fresh boot", k.ready.get("restored") == [], repr(k.ready))

    k.send({"type": "exec", "id": 1, "code": "x = sum(i*i for i in range(10))\nprint('x =', x)"})
    r = k.wait_result()
    check("exec + stdout capture", r["ok"] and "x = 285" in r["stdout"], repr(r))

    k.send({"type": "exec", "id": 2, "code": "x * 2"})
    r = k.wait_result()
    check("persistence + trailing expr repr", r["ok"] and r["result"] == "570", repr(r))

    k.send({"type": "exec", "id": 3, "code": "1/0"})
    r = k.wait_result()
    check("error traceback", not r["ok"] and "ZeroDivisionError" in r["stderr"], repr(r))

    k.send({"type": "set", "id": 4, "name": "user_prompt", "value": "hello world"})
    k.wait("set_done")
    k.send({"type": "vars_request", "id": 5})
    msg = k.wait("vars")
    var_names = {v["name"] for v in msg["vars"]}
    check("set + vars snapshot", {"x", "user_prompt", "rlm", "refine"} <= var_names, repr(sorted(var_names)))

    k.send({"type": "exec", "id": 6, "code": "ans = rlm('say hi')"})
    while True:
        msg = k.recv()
        if msg["type"] == "rlm_request":
            check("rlm request shape", msg["prompt"] == "say hi" and msg["depth"] == 1, repr(msg))
            check(
                "rlm timeout and model default to host config",
                msg["timeout"] is None and msg["model"] is None,
                repr(msg),
            )
            k.send({"type": "rlm_response", "id": msg["id"], "ok": True, "result": "HI"})
        elif msg["type"] == "result":
            r = msg
            break
    check("rlm round-trip", r["ok"], repr(r))

    k.send({"type": "exec", "id": 7, "code": "ans"})
    r = k.wait_result()
    check("rlm result persisted", r["ok"] and r["result"] == "'HI'", repr(r))

    k.send({"type": "exec", "id": 20, "code": "rlm('x', timeout=-1)"})
    r = k.wait_result()
    check("rlm rejects a negative timeout", not r["ok"] and "ValueError" in r["stderr"], repr(r))

    k.send({"type": "exec", "id": 8, "code": "rlm('boom', timeout=5, model='p/m')"})
    while True:
        msg = k.recv()
        if msg["type"] == "rlm_request":
            check("rlm forwards timeout and model", msg["timeout"] == 5 and msg["model"] == "p/m", repr(msg))
            k.send({"type": "rlm_response", "id": msg["id"], "ok": False, "error": "max depth reached"})
        elif msg["type"] == "result":
            r = msg
            break
    check("rlm error surfaces as exception", not r["ok"] and "max depth reached" in r["stderr"], repr(r))

    check_rlm_map(k)

    k.send({"type": "exec", "id": 9, "code": "out = refine('remember to run tests', global_=True)"})
    while True:
        msg = k.recv()
        if msg["type"] == "refine_request":
            check(
                "refine request shape",
                msg["instructions"] == "remember to run tests" and msg["global"] is True,
                repr(msg),
            )
            k.send({"type": "refine_response", "id": msg["id"], "scheduled": True})
        elif msg["type"] == "result":
            r = msg
            break
    check("refine round-trip", r["ok"], repr(r))

    k.send({"type": "exec", "id": 10, "code": "out"})
    r = k.wait_result()
    check("refine result persisted", r["ok"] and "'scheduled': True" in (r["result"] or ""), repr(r))

    # snapshot: x and ans should be saved; rlm/refine/user_prompt must not be
    k.send({"type": "snapshot_request", "id": 11})
    msg = k.wait("snapshot_done")
    check("snapshot saved", msg.get("ok") and "x" in msg.get("saved", []), repr(msg))
    check(
        "snapshot excludes host names",
        not {"rlm", "rlm_map", "refine", "user_prompt"} & set(msg.get("saved", [])),
        repr(msg),
    )
    check("snapshot file exists", os.path.exists(snapshot_path))

    before = open(snapshot_path, "rb").read()
    k.send({"type": "snapshot_request", "id": 12, "max_bytes": 5})
    msg = k.wait("snapshot_done")
    check("oversized snapshot is refused", not msg["ok"] and msg.get("too_large") is True, repr(msg))
    check("refused snapshot keeps the previous file", open(snapshot_path, "rb").read() == before)

    # Picklable while measuring, but fails in the final write.
    code = (
        "import collections\n"
        "class Flaky(collections.UserList):\n"
        "    calls = 0\n"
        "    def __reduce__(self):\n"
        "        Flaky.calls += 1\n"
        "        if Flaky.calls > 1: raise RuntimeError('changed during save')\n"
        "        return (list, ())\n"
        "flaky = Flaky()"
    )
    k.send({"type": "exec", "id": 40, "code": code})
    k.wait_result()
    k.send({"type": "snapshot_request", "id": 13})
    msg = k.wait("snapshot_done")
    check("failed write is reported", not msg["ok"] and "changed during save" in msg["error"], repr(msg))
    check("failed write keeps the previous file", open(snapshot_path, "rb").read() == before)
    check("failed write leaves no temp file", not os.path.exists(snapshot_path + ".tmp"))
    k.send({"type": "exec", "id": 41, "code": "x"})
    r = k.wait_result()
    check("kernel survives a failed write", r["ok"] and r["result"] == "285", repr(r))
    k.stop()

    # ----------------------------------------------------- second lifecycle
    k2 = Kernel(snapshot_path=snapshot_path)
    check("ready on reboot", k2.ready.get("type") == "ready", repr(k2.ready))
    check(
        "namespace restored from snapshot",
        "x" in k2.ready.get("restored", []) and "ans" in k2.ready.get("restored", []),
        repr(k2.ready),
    )
    k2.send({"type": "exec", "id": 1, "code": "x * 2"})
    r = k2.wait_result()
    check("restored value is usable", r["ok"] and r["result"] == "570", repr(r))
    k2.stop()

    os.unlink(snapshot_path)

    if failures:
        print(f"\nshim smoke: {len(failures)} FAILURE(S): {', '.join(failures)}")
        sys.exit(1)
    print("\nshim smoke: ALL PASS")


if __name__ == "__main__":
    main()
