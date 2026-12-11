#!/usr/bin/env python3
"""Tiny TCP proxy: expose dashboard on an extra high port without root."""
from __future__ import annotations

import select
import socket
import sys
import threading


def pipe(a: socket.socket, b: socket.socket) -> None:
    try:
        while True:
            r, _, _ = select.select([a, b], [], [], 120)
            if not r:
                break
            for s in r:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except Exception:
        pass
    finally:
        for s in (a, b):
            try:
                s.close()
            except Exception:
                pass


def main() -> int:
    listen_host = sys.argv[1] if len(sys.argv) > 1 else "0.0.0.0"
    listen_port = int(sys.argv[2] if len(sys.argv) > 2 else "8080")
    remote_host = sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1"
    remote_port = int(sys.argv[4] if len(sys.argv) > 4 else "8787")

    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((listen_host, listen_port))
    ls.listen(64)
    print(
        f"proxy {listen_host}:{listen_port} -> {remote_host}:{remote_port}",
        flush=True,
    )
    while True:
        client, _addr = ls.accept()
        try:
            remote = socket.create_connection((remote_host, remote_port), timeout=8)
        except OSError:
            client.close()
            continue
        threading.Thread(target=pipe, args=(client, remote), daemon=True).start()
        threading.Thread(target=pipe, args=(remote, client), daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
