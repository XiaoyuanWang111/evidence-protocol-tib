#!/usr/bin/env python3
"""OpenScience 2.0.1 adapter of the baseline: the agent with the benchmark's task turn alone.

This is TruthInsightBench's OpenScience adapter, with bounded delivery-only continuation turns, plus one setting: the
context the model server actually serves. `openscience local add` gives a local model a 32,768-token context and an
8,192-token output, so the agent compacts its history after a few file reads. This adapter writes the model's limits
into the same global config from OS_CONTEXT_LIMIT (default 262144) and OS_OUTPUT_LIMIT (default 32768). Nothing else
differs from the benchmark's adapter.

The agent runs the task's launch prompt. After each turn the benchmark's validate_output.py checks the delivery; while
it fails, a continuation turn lists the errors, at most --max-continuations times. Every turn is recorded in
<runtime root>/openscience/adapter_receipt.json."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from common import (
    continuation_prompt,
    executable,
    model_endpoint,
    output_validation,
    redact_secret_tree,
    require_version,
    write_json,
)


EXPECTED_VERSION = "2.0.1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--max-continuations", type=int, default=8)
    args = parser.parse_args()

    binary = executable("TIB_OPENSCIENCE_BIN", "openscience")
    require_version([binary, "--version"], EXPECTED_VERSION, "OpenScience")
    workspace = args.workspace.resolve()
    runtime = args.runtime_root.resolve() / "openscience"
    xdg = {name: runtime / name for name in ("config", "data", "state", "cache")}
    for path in xdg.values():
        path.mkdir(parents=True, exist_ok=True)
    base_url, api_key = model_endpoint()
    env = {
        **os.environ,
        "HOME": str(runtime),
        "XDG_CONFIG_HOME": str(xdg["config"]),
        "XDG_DATA_HOME": str(xdg["data"]),
        "XDG_STATE_HOME": str(xdg["state"]),
        "XDG_CACHE_HOME": str(xdg["cache"]),
    }
    try:
        configured = subprocess.run(
            [
                binary,
                "local",
                "add",
                "--url",
                f"{base_url.removesuffix('/v1')}/v1",
                "--model",
                args.model,
                "--id",
                "truthinsightbench",
                "--key",
                api_key,
                "--default",
            ],
            cwd=workspace,
            env=env,
        )
        if configured.returncode:
            return configured.returncode
        config_path = xdg["config"] / "openscience" / "openscience.jsonc"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["provider"]["truthinsightbench"]["models"][args.model]["limit"] = {
            "context": int(os.environ.get("OS_CONTEXT_LIMIT", "262144")),
            "output": int(os.environ.get("OS_OUTPUT_LIMIT", "32768")),
        }
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        turns = []
        prompt = args.prompt_file.read_text(encoding="utf-8")
        for index in range(args.max_continuations + 1):
            command = [
                binary,
                "run",
                "--model",
                f"truthinsightbench/{args.model}",
                "--agent",
                "research",
                "--format",
                "json",
            ]
            if index:
                command.append("--continue")
            command.append(prompt)
            completed = subprocess.run(command, cwd=workspace, env=env)
            validation = output_validation(
                workspace, runtime / f"validation-{index + 1:02d}.json"
            )
            turns.append(
                {
                    "turn": index + 1,
                    "platform_exit_code": completed.returncode,
                    "output_validation_passed": validation.get("passed") is True,
                    "validation_errors": validation.get("errors", []),
                }
            )
            write_json(
                runtime / "adapter_receipt.json",
                {
                    "schema": "truthinsightbench-openscience-adapter-receipt",
                    "release": "V1.0",
                    "max_continuations": args.max_continuations,
                    "turns": turns,
                },
            )
            if completed.returncode:
                return completed.returncode
            if validation.get("passed") is True:
                return 0
            prompt = continuation_prompt(validation.get("errors", []))
        return 2
    finally:
        redact_secret_tree(runtime, [api_key])


if __name__ == "__main__":
    raise SystemExit(main())
