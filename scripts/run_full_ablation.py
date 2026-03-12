#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Experiment:
    name: str
    overrides: tuple[str, ...]


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment(
        name="baseline_tds",
        overrides=("model=tds_conv_ctc", "transforms=log_spectrogram"),
    ),
    Experiment(
        name="conformer",
        overrides=(
            "model=conformer_ctc",
            "transforms=conformer_log_spectrogram",
        ),
    ),
    Experiment(
        name="tds_conv_augmented",
        overrides=(
            "model=tds_conv_augmented_ctc",
            "transforms=augmented_log_spectrogram",
        ),
    ),
    Experiment(
        name="tds_lstm",
        overrides=("model=tds_lstm_ctc", "transforms=log_spectrogram"),
    ),
    Experiment(
        name="tds_gru",
        overrides=("model=tds_gru_ctc", "transforms=log_spectrogram"),
    ),
    Experiment(
        name="tds_rnn",
        overrides=("model=tds_rnn_ctc", "transforms=log_spectrogram"),
    ),
    Experiment(
        name="tds_lstm_transformer",
        overrides=(
            "model=tds_lstm_transformer_ctc",
            "transforms=log_spectrogram",
        ),
    ),
    Experiment(
        name="tds_phase_randomized",
        overrides=(
            "model=tds_conv_ctc",
            "transforms=phase_randomized_log_spectrogram",
        ),
    ),
)


def _extract_results_dict(output: str) -> dict:
    marker = "{'val_metrics':"
    start = output.rfind(marker)
    if start == -1:
        return {}

    depth = 0
    end = None
    for i in range(start, len(output)):
        ch = output[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end is None:
        return {}

    try:
        return ast.literal_eval(output[start:end])
    except Exception:
        return {}


def _run(cmd: list[str], env: dict[str, str], log_path: Path) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output: list[str] = []

    with log_path.open("w") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,
            universal_newlines=True,
        )
        stdout = proc.stdout
        assert stdout is not None
        while True:
            chunk = stdout.read(1)
            if chunk == "":
                break
            print(chunk, end="", flush=True)
            log_file.write(chunk)
            output.append(chunk)
        returncode = proc.wait()

    return returncode, "".join(output)


def _flatten_metric(results: dict, split: str, key: str) -> float | None:
    vals = results.get(f"{split}_metrics", [])
    if not vals:
        return None
    d = vals[0]
    val = d.get(f"{split}/{key}")
    return float(val) if val is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full emg2qwerty ablation sweep.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", default="1")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--user", default="single_user")
    parser.add_argument("--logger", default="wandb")
    parser.add_argument("--eval-beam", action="store_true")
    parser.add_argument("--beam-on-cpu", action="store_true")
    parser.add_argument("--output-dir", default="ablation_runs")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of experiment names.",
    )
    args = parser.parse_args()

    selected = [e for e in EXPERIMENTS if args.only is None or e.name in set(args.only)]
    if not selected:
        raise SystemExit("No experiments selected. Check --only values.")

    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")

    all_rows: list[dict[str, object]] = []

    for exp in selected:
        exp_dir = root / exp.name
        exp_dir.mkdir(parents=True, exist_ok=True)
        train_run_dir = exp_dir / "train"
        use_wandb = args.logger == "wandb"

        base_overrides = [
            f"user={args.user}",
            f"logger={args.logger}",
            f"trainer.max_epochs={args.epochs}",
            f"trainer.accelerator={args.accelerator}",
            f"trainer.devices={args.devices}",
            f"num_workers={args.num_workers}",
            f"hydra.run.dir={train_run_dir}",
            "+trainer.limit_test_batches=0",
        ]
        if use_wandb:
            base_overrides.extend(
                [
                    f"loggers.0.name={exp.name}_train",
                    "+loggers.0.group=ablation_sweep",
                ]
            )

        train_cmd = [
            sys.executable,
            "-m",
            "emg2qwerty.train",
            *base_overrides,
            *exp.overrides,
            "decoder=ctc_greedy",
        ]

        print(f"\n=== Training {exp.name} ===")
        train_log = exp_dir / "train.log"
        code, out = _run(train_cmd, env, train_log)
        if code != 0:
            all_rows.append(
                {
                    "experiment": exp.name,
                    "status": "train_failed",
                    "train_log": str(train_log),
                }
            )
            continue

        train_results = _extract_results_dict(out)
        checkpoint = str(train_results.get("best_checkpoint", ""))
        eval_checkpoint = ""
        if not checkpoint:
            fallback = train_run_dir / "checkpoints" / "last.ckpt"
            if fallback.exists():
                checkpoint = str(fallback)
        last_ckpt = train_run_dir / "checkpoints" / "last.ckpt"
        if last_ckpt.exists():
            eval_checkpoint = str(last_ckpt)
        else:
            eval_checkpoint = checkpoint

        row: dict[str, object] = {
            "experiment": exp.name,
            "status": "ok",
            "checkpoint": checkpoint,
            "train_val_CER": _flatten_metric(train_results, "val", "CER"),
            "train_test_CER": _flatten_metric(train_results, "test", "CER"),
        }

        if eval_checkpoint and Path(eval_checkpoint).exists():
            eval_greedy_dir = exp_dir / "eval_greedy"
            eval_cmd = [
                sys.executable,
                "-m",
                "emg2qwerty.train",
                f"user={args.user}",
                f"logger={args.logger}",
                "train=False",
                f"checkpoint={eval_checkpoint}",
                "decoder=ctc_greedy",
                f"trainer.accelerator={args.accelerator}",
                f"trainer.devices={args.devices}",
                f"num_workers={args.num_workers}",
                f"hydra.run.dir={eval_greedy_dir}",
                *exp.overrides,
            ]
            if use_wandb:
                eval_cmd.extend(
                    [
                        f"loggers.0.name={exp.name}_eval_greedy",
                        "+loggers.0.group=ablation_sweep",
                    ]
                )
            print(f"=== Evaluating (greedy) {exp.name} ===")
            eval_greedy_log = exp_dir / "eval_greedy.log"
            code, out = _run(eval_cmd, env, eval_greedy_log)
            if code == 0:
                greedy_results = _extract_results_dict(out)
                row["greedy_val_CER"] = _flatten_metric(greedy_results, "val", "CER")
                row["greedy_test_CER"] = _flatten_metric(greedy_results, "test", "CER")
            else:
                row["greedy_eval"] = "failed"
                row["greedy_log"] = str(eval_greedy_log)

            if args.eval_beam:
                eval_beam_dir = exp_dir / "eval_beam"
                beam_accel = "cpu" if args.beam_on_cpu else args.accelerator
                beam_devs = "1"
                beam_cmd = [
                    sys.executable,
                    "-m",
                    "emg2qwerty.train",
                    f"user={args.user}",
                    f"logger={args.logger}",
                    "train=False",
                    f"checkpoint={eval_checkpoint}",
                    "decoder=ctc_beam",
                    f"trainer.accelerator={beam_accel}",
                    f"trainer.devices={beam_devs}",
                    f"num_workers={args.num_workers}",
                    f"hydra.run.dir={eval_beam_dir}",
                    *exp.overrides,
                ]
                if use_wandb:
                    beam_cmd.extend(
                        [
                            f"loggers.0.name={exp.name}_eval_beam",
                            "+loggers.0.group=ablation_sweep",
                        ]
                    )
                print(f"=== Evaluating (beam) {exp.name} ===")
                eval_beam_log = exp_dir / "eval_beam.log"
                code, out = _run(beam_cmd, env, eval_beam_log)
                if code == 0:
                    beam_results = _extract_results_dict(out)
                    row["beam_val_CER"] = _flatten_metric(beam_results, "val", "CER")
                    row["beam_test_CER"] = _flatten_metric(beam_results, "test", "CER")
                else:
                    row["beam_eval"] = "failed"
                    row["beam_log"] = str(eval_beam_log)
        else:
            row["status"] = "missing_checkpoint"

        all_rows.append(row)

    json_path = root / "ablation_summary.json"
    json_path.write_text(json.dumps(all_rows, indent=2))

    csv_path = root / "ablation_summary.csv"
    fieldnames: list[str] = sorted({k for row in all_rows for k in row.keys()})
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved summary JSON: {json_path}")
    print(f"Saved summary CSV:  {csv_path}")


if __name__ == "__main__":
    main()
