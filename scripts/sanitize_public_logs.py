#!/usr/bin/env python3
"""
Copies Phase 8 v1 experimental raw logs/JSONs from muse-memory/glimmer-phase8 into
phase8/experiment_v1/ while sanitizing local username paths (e.g. /home/Kurenai -> /home/user),
verifying that blind_key_secret.json is excluded, and scanning for accidental tokens/keys.
"""
import argparse
import re
import sys
from pathlib import Path

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]
PATH_SUBS = [
    (re.compile(r"/home/[A-Za-z0-9_-]+/"), "/home/user/"),
    (re.compile(r"/Users/[A-Za-z0-9_-]+/"), "/Users/user/"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to muse-memory/glimmer-phase8")
    ap.add_argument("--dst", default=str(Path(__file__).resolve().parent.parent / "phase8/experiment_v1"))
    args = ap.parse_args()

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for fp in sorted(src_dir.iterdir()):
        if not fp.is_file():
            continue
        if "secret" in fp.name.lower():
            print(f"[SKIP SECRET] {fp.name}")
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                print(f"[ERROR] Potential secret token detected in {fp.name}! Aborting.", file=sys.stderr)
                sys.exit(1)
        for p_re, repl in PATH_SUBS:
            txt = p_re.sub(repl, txt)
        (dst_dir / fp.name).write_text(txt, encoding="utf-8")
        copied += 1
        print(f"[SANITIZED] {fp.name} -> {dst_dir / fp.name}")

    print(f"Done. Sanitized {copied} files into {dst_dir}.")


if __name__ == "__main__":
    main()
