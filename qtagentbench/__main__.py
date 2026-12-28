"""QTAgentBench. Default commands are local; collection requires explicit opt-in."""

import argparse
import asyncio
import json
from pathlib import Path

from . import (
    MODEL_NAMES,
    disclosure,
    disclosure_retry,
    dispatch,
    linkage,
    stream,
    stress,
    stress_run,
)
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Rebuild paired orders and verify market calibration")
    commands.add_parser("evaluate", help="Replay both tasks and the separate order-book study")
    commands.add_parser("stress", help="Replay both order panels and the identification audit")
    commands.add_parser("high-k", help="Replay only the 128-draw panel")
    commands.add_parser("transfer", help="Replay matched windows and no-trade pairs")
    commands.add_parser(
        "linkage", help="Replay choices of an event record and conditional loss bounds"
    )
    commands.add_parser(
        "disclosure", help="Replay the main information audit and separate Grok retry"
    )
    commands.add_parser("display", help="Recompute displayed-depth errors from local aggregates")
    commands.add_parser("depth", help="Replay one- versus ten-level snapshot comparisons")
    commands.add_parser("response", help="Compare controller service in preview and shared books")
    commands.add_parser("stream", help="Replay full controllers in the calibrated regimes")
    commands.add_parser("book", help="Run the paired market-feedback mechanism study")
    trace = commands.add_parser(
        "stream-trace", help="Print a 512-event execution trace as JSON lines"
    )
    trace.add_argument(
        "--profile",
        nargs=4,
        metavar=("MARKET", "NOISE", "FOIL", "TASK"),
        default=stream.HARD,
        help="Use a calibrated market with mixed rotating full",
    )
    trace.add_argument("--actor", choices=(*stream.CONTROLS, *MODEL_NAMES), default="desk")
    trace.add_argument("--draw", type=int, default=1)
    trace.add_argument("--path-id", type=int, default=0)
    trial = commands.add_parser("run", help="Collect a new paired execution panel via Copilot")
    trial.add_argument("--comparison", action="store_true", help="Run Gemini 4 Neon and Grok 4.7")
    trial.add_argument("--out", type=Path, required=True)
    trial.add_argument("--max-calls", type=int, required=True)
    trial.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    commands.add_parser("analyze", help="Verify an existing run offline").add_argument(
        "run_dir", type=Path
    )
    options = parser.parse_args()
    if options.command == "build":
        stress.build()
        stream.build()
    elif options.command == "stream-trace":
        profile = tuple(options.profile)
        if profile not in stream.profiles():
            parser.error(f"Supported profiles: {stream.profiles()}")
        if options.actor in stream.CONTROLS:
            if options.draw != 1:
                parser.error("A fixed rule has no additional model draws")
            program = stream.CONTROLS[options.actor]
        else:
            key = f"{options.actor}_{options.draw}"
            source = (
                dispatch.OUT
                if options.actor in stream.SPEC["program_models"]
                else dispatch.MATCHED_OUT
            )
            record = next((r for r in dispatch.verify(source) if r["key"] == key), None)
            if not record or record["program"] is None:
                parser.error(f"No valid recorded controller for {key}")
            program = record["program"]
        _, log = stream.simulate(profile, stream.tapes([options.path_id]), [program], trace=True)
        for event in log:
            print(json.dumps(event, separators=(",", ":")))
    elif options.command == "run":
        asyncio.run(
            stress_run.run(
                options.out, options.workers, options.max_calls, comparison=options.comparison
            )
        )
    elif options.command == "analyze":
        manifest = json.loads((options.run_dir / "manifest.json").read_text())
        track = manifest["track"]
        if track == "dispatch":
            print("Verified controller slots:", len(dispatch.verify(options.run_dir)))
        elif track == "linkage":
            print("Verified linkage slots:", len(linkage.read(options.run_dir)[0]))
        elif track == "disclosure" and manifest.get("arm") == disclosure_retry.OUT.name:
            print("Verified Grok retry slots:", len(disclosure_retry.read(options.run_dir)[1]))
        elif track == "disclosure":
            print(
                "Verified information slots:",
                len(disclosure.read(options.run_dir, disclosure.schedule())[1]),
            )
        elif track in ("challenge", "high-k", "transfer"):
            asyncio.run(stress_run.verify_high_k(options.run_dir))
        else:
            parser.error(f"Unknown collection type: {track}")
    else:
        evaluate("all" if options.command == "evaluate" else options.command)


if __name__ == "__main__":
    main()
