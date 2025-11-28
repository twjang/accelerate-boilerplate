#!/usr/bin/env python3

import re
import os
import subprocess
import argparse
import sys
import pynvml

PATH_ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Accelerate Training Launcher with Auto-Configuration"
    )

    DEFAULT_CFG_PATH = os.path.join(PATH_ROOT, "configs", "accelerate.yaml")
    DEFAULT_CFG_ARG = os.path.relpath(DEFAULT_CFG_PATH, os.getcwd())

    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated list of GPU IDs to use (e.g., '0,1,2'). "
                             "If not set, all available GPUs will be used.")

    parser.add_argument('--config', type=str, default=DEFAULT_CFG_ARG,
                        help="Path to an optional configuration file for training settings.")


    default_usage = parser.format_usage().strip()
    default_usage = re.sub(r'\s*usage\s*:\s*', '', default_usage, flags=re.MULTILINE | re.IGNORECASE)
    parser.usage = default_usage + " -- [ additional arguments forwarded to accelerate launch ]"
    
    cur_argv = None
    forward_argv = None
    dash_found = False


    for argidx, arg in enumerate(sys.argv):
        if arg == "--":
            cur_argv = sys.argv[1:argidx-1]  # Remove the '--'
            forward_argv = sys.argv[argidx+1:]
            dash_found = True
            break
    
    if not dash_found:
        parser.print_help()
        exit(1)


    if cur_argv is None:
        cur_argv = sys.argv[1:]
        forward_argv = []

    args = parser.parse_args(cur_argv)
    args.forward_argv = forward_argv

    gpus = []
    if args.gpus is None:
        env_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        if env_gpus is not None:
            gpus = [int(x) for x in env_gpus.split(",")]
        else:
            n_gpus = pynvml.nvmlDeviceGetCount()
            gpus = list(range(n_gpus))
    else:
        gpus = [int(x.strip()) for x in args.gpus.split(",")]

    gpus.sort()
    args.gpus = gpus

    return args



def main() -> None:
    """Main function to launch training."""
    pynvml.nvmlInit()
    args = parse_args()
    
    # Determine which GPUs to use
    num_processes = len(args.gpus)

    command = ['uv', 'run', 'accelerate', 'launch'] 
    command += ['--config_file', args.config]
    if num_processes > 1:
        command += ['--num_processes', str(num_processes)]

    command += args.forward_argv

    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, args.gpus))

    print(f"Launching training with command: {command}")
    print(f"Using GPUs: {args.gpus}")

    p = subprocess.Popen(
        command,
        env=os.environ.copy()
    )
    p.wait()


if __name__ == "__main__":
    main()
