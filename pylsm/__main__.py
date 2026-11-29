"""Interactive shell: `python -m pylsm ./data`."""

from __future__ import annotations

import argparse
import json
import shlex

from .db import DB

HELP = """commands:
  put <key> <value>      set a key
  get <key>              read a key
  del <key>              delete a key
  scan [start] [end]     list keys in [start, end)
  flush                  write the memtable to disk
  compact                merge every table into one sorted run
  stats                  engine statistics
  quit"""


def main() -> None:
    parser = argparse.ArgumentParser(prog="pylsm", description="PyLSM interactive shell")
    parser.add_argument("path", help="database directory (created if missing)")
    parser.add_argument("--sync", action="store_true", help="fsync the WAL on every write")
    args = parser.parse_args()

    with DB(args.path, sync=args.sync) as db:
        print(f"PyLSM at {args.path}. Type 'help' for commands.")
        while True:
            try:
                line = input("pylsm> ").lstrip("﻿").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            try:
                cmd, *rest = shlex.split(line)
            except ValueError as e:
                print(f"error: {e}")
                continue
            cmd = cmd.lower()
            if cmd in ("quit", "exit"):
                break
            elif cmd == "help":
                print(HELP)
            elif cmd == "put" and len(rest) == 2:
                db.put(rest[0], rest[1])
                print("OK")
            elif cmd == "get" and len(rest) == 1:
                value = db.get(rest[0])
                print("(not found)" if value is None else value.decode("utf-8", "replace"))
            elif cmd == "del" and len(rest) == 1:
                db.delete(rest[0])
                print("OK")
            elif cmd == "scan" and len(rest) <= 2:
                n = 0
                for k, v in db.scan(*rest):
                    print(f"{k.decode('utf-8', 'replace')} = {v.decode('utf-8', 'replace')}")
                    n += 1
                print(f"({n} keys)")
            elif cmd == "flush":
                db.flush()
                print("OK")
            elif cmd == "compact":
                db.compact()
                print("OK")
            elif cmd == "stats":
                print(json.dumps(db.stats(), indent=2))
            else:
                print("unknown command; type 'help'")


if __name__ == "__main__":
    main()
