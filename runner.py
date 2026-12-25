"""Small common subprocess helper for reproducible experiment commands."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


def run_module(module, args, log_path, *, dry_run=False, gpu=None):
    cmd = [sys.executable, "-u", "-m", module, *map(str, args)]
    print("\n$ " + shlex.join(cmd), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              bufsize=1, env=env) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)


def require_files(paths):
    missing = [str(x) for x in paths if not Path(x).is_file()]
    if missing:
        raise FileNotFoundError("Required files not found:\n  " + "\n  ".join(missing))
