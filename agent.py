#!/usr/bin/env python3
"""Multi-model audio transcription agent.

Runs Whisper, Google Speech-to-Text and XLS-R over a folder of audio files and
writes ONE CSV per model (columns: Audio_filename, transcript, validation) so
the three models can be compared side by side. The `validation` column is left
blank for manual human checking.

Usage:
    python agent.py                      # run all three models
    python agent.py --model whisper      # run a single model
    python agent.py --list               # show audio files + what's pending
    python agent.py --overwrite          # re-transcribe everything

Resume: by default a file already present in a model's CSV is skipped, so you
can stop and re-run without redoing work.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import config
from transcribers import SkipModel, get_transcriber

MODELS = ["whisper", "google", "xlsr"]


def find_audio_files(audio_dir: Path) -> list[Path]:
    if not audio_dir.exists():
        return []
    return sorted(
        p
        for p in audio_dir.iterdir()
        if p.is_file() and p.suffix.lower() in config.AUDIO_EXTS
    )


def csv_path_for(model: str, output_dir: Path) -> Path:
    return output_dir / config.CSV_FILENAMES[model]


def read_done_filenames(csv_path: Path) -> set[str]:
    """Filenames already transcribed (for resume). Errored rows are NOT counted
    as done, so a re-run retries them."""
    if not csv_path.exists():
        return set()
    done: set[str] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row.get("Audio_filename")
            transcript = row.get("transcript", "")
            if name and not str(transcript).startswith("[ERROR"):
                done.add(name)
    return done


def ensure_csv_header(csv_path: Path) -> None:
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(config.CSV_COLUMNS)


def append_row(csv_path: Path, filename: str, transcript: str) -> None:
    """Append one row and flush immediately (crash-safe progress)."""
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([filename, transcript, ""])  # validation left blank
        f.flush()


def run_model(model: str, audio_files: list[Path], output_dir: Path, overwrite: bool) -> None:
    csv_path = csv_path_for(model, output_dir)
    print(f"\n=== Model: {model}  ->  {csv_path} ===")

    if overwrite and csv_path.exists():
        csv_path.unlink()
    ensure_csv_header(csv_path)

    done = set() if overwrite else read_done_filenames(csv_path)
    pending = [p for p in audio_files if p.name not in done]
    if not pending:
        print(f"  Nothing to do ({len(done)} already transcribed).")
        return
    print(f"  {len(pending)} file(s) to transcribe, {len(done)} already done.")

    # Lazily build the backend; if it can't load (missing dep/creds) skip it.
    try:
        transcriber = get_transcriber(model)
        # Trigger model load once up front so a SkipModel surfaces before the loop.
        for audio_path in pending:
            try:
                transcript = transcriber.transcribe(audio_path)
                preview = transcript[:60].replace("\n", " ")
                print(f"  [ok] {audio_path.name}: {preview!r}")
            except SkipModel:
                raise  # whole-model problem -> handled below
            except Exception as e:  # per-file failure: record and continue
                transcript = f"[ERROR: {type(e).__name__}: {e}]"
                print(f"  [err] {audio_path.name}: {e}")
            append_row(csv_path, audio_path.name, transcript)
    except SkipModel as e:
        print(f"  SKIPPED model '{model}': {e}")


def cmd_list(audio_files: list[Path], output_dir: Path) -> None:
    print(f"Audio dir : {config.AUDIO_DIR}")
    print(f"Output dir: {output_dir}")
    print(f"Found {len(audio_files)} audio file(s):")
    if not audio_files:
        print("  (none) — drop audio files into the audio/ folder.")
    for p in audio_files:
        statuses = []
        for model in MODELS:
            done = read_done_filenames(csv_path_for(model, output_dir))
            statuses.append(f"{model}:{'done' if p.name in done else 'pending'}")
        print(f"  {p.name}  [{', '.join(statuses)}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS + ["all"], default="all",
                        help="Which model to run (default: all).")
    parser.add_argument("--audio-dir", type=Path, default=config.AUDIO_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-transcribe everything (ignore existing CSV rows).")
    parser.add_argument("--list", action="store_true",
                        help="List audio files and their per-model status, then exit.")
    args = parser.parse_args(argv)

    # config is the single source of truth for paths used by backends.
    config.AUDIO_DIR = args.audio_dir
    config.OUTPUT_DIR = args.output_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.audio_dir.mkdir(parents=True, exist_ok=True)

    audio_files = find_audio_files(args.audio_dir)

    if args.list:
        cmd_list(audio_files, args.output_dir)
        return 0

    if not audio_files:
        print(f"No audio files found in {args.audio_dir}. "
              "Drop some files there and re-run. (Try --list.)")
        return 0

    models = MODELS if args.model == "all" else [args.model]
    for model in models:
        run_model(model, audio_files, args.output_dir, args.overwrite)

    print("\nDone. CSVs are in:", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
