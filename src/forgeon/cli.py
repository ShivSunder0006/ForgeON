"""Command line: forgeon devices | config | smoke."""

import argparse
import json
import sys

from forgeon.config import ConfigError, SmokeConfig, config_hash, load_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="forgeon", description="ForgeON tools")
    commands = parser.add_subparsers(dest="command", required=True)
    devices = commands.add_parser("devices", help="show the hardware JAX sees")
    config = commands.add_parser("config", help="check a settings file and print its hash")
    smoke = commands.add_parser("smoke", help="run the Phase 1 smoke test without uploads")
    for command in (config, smoke):
        command.add_argument("path")
    for command in (devices, smoke):
        command.add_argument("--simulate", type=int, metavar="N", help="use N simulated CPUs")
    args = parser.parse_args(argv)

    try:
        settings = load_config(args.path, SmokeConfig) if args.command != "devices" else None
        if args.command == "config":
            print(config_hash(settings))
            return 0
        # Imported late, so checking a settings file does not start JAX.
        from forgeon.devices import describe_hardware, simulate_cpu_devices

        if args.simulate:
            simulate_cpu_devices(args.simulate)
        if args.command == "devices":
            print(json.dumps(describe_hardware(), indent=2))
            return 0
        from forgeon.smoke import SmokeError, run_smoke

        try:
            print(run_smoke(settings).folder)
        except SmokeError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0
    except (ConfigError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
