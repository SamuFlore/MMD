"""Wait safely until GPU VRAM is completely free before launching a training command.

Prevents colliding with a teammate's active job (even during inter-epoch pauses
where GPU utilization momentarily drops while VRAM remains allocated).
Requires memory.used < max_mem_mb for `consecutive` checks spaced `interval` seconds apart.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def query_gpu(gpu_id: int = 0) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", str(gpu_id),
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    mem_mb, util = [int(x.strip()) for x in out.split(",")]
    return mem_mb, util


def main():
    parser = argparse.ArgumentParser(description="Wait for free GPU then exec command.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-mem-mb", type=int, default=500, help="Consider GPU free only below this VRAM (MiB)")
    parser.add_argument("--interval", type=int, default=20, help="Seconds between checks")
    parser.add_argument("--consecutive", type=int, default=3, help="Consecutive free checks required")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run after '--'")
    args = parser.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("No command provided after --", file=sys.stderr)
        sys.exit(2)

    free_streak = 0
    while free_streak < args.consecutive:
        mem_mb, util = query_gpu(args.gpu)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        if mem_mb <= args.max_mem_mb and util <= 15:
            free_streak += 1
            print(f"[{ts}] GPU {args.gpu} free ({mem_mb} MiB, {util}% util) — streak {free_streak}/{args.consecutive}", flush=True)
            if free_streak < args.consecutive:
                time.sleep(args.interval)
        else:
            if free_streak > 0:
                print(f"[{ts}] GPU {args.gpu} busy again ({mem_mb} MiB, {util}% util) — resetting streak", flush=True)
            else:
                print(f"[{ts}] Waiting for GPU {args.gpu} ({mem_mb} MiB used, {util}% util)...", flush=True)
            free_streak = 0
            time.sleep(args.interval)

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] GPU {args.gpu} confirmed free! Launching: {' '.join(cmd)}", flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
