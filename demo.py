
import argparse
import glob
import json
import subprocess
import sys

from datetime import datetime
from pathlib import Path

import librosa
import numpy as np

from run_song import predict_knobs
from send_knobs import build_line, send
from capture_audio import record_mono


ROOT = Path(__file__).resolve().parent

MODEL = (
    ROOT / "model"
    / "pod_bluesdriver_model_v3_gfx.joblib"
)


def find_daisy():

    ports = sorted(
        glob.glob("/dev/cu.usbmodem*")
        + glob.glob("/dev/ttyACM*")
    )

    if not ports:
        raise RuntimeError("Daisy not detected.")

    if len(ports) > 1:
        raise RuntimeError(
            "Multiple devices detected. Specify --port."
        )

    return ports[0]


def configure_daisy(port, drive, tone, level):

    message = build_line(drive, tone, level)

    print(f"\nSending: {message.strip()}")

    reply = send(port, message)

    print(f"Daisy response: {reply}")

    if not str(reply).strip().startswith("OK"):
        raise RuntimeError(
            "Daisy did not acknowledge settings."
        )


def best_window(path):

    y, sr = librosa.load(
        path,
        sr=22050,
        mono=True
    )

    n = 5 * sr

    if len(y) < n:
        raise ValueError(
            "Recording must be at least five seconds."
        )

    starts = range(0, len(y) - n + 1, n)

    best = max(
        starts,
        key=lambda s: np.mean(y[s:s+n] ** 2)
    )

    return best / sr


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stem", required=True, type=Path
    )

    parser.add_argument(
        "--model", type=Path, default=MODEL
    )

    parser.add_argument(
        "--duration", type=float, default=15
    )

    parser.add_argument(
        "--device", type=int, default=1
    )

    parser.add_argument(
        "--level", type=float, default=0.5
    )

    parser.add_argument(
        "--port", default=None
    )

    args = parser.parse_args()

    if args.duration < 5:
        parser.error("Duration must be at least 5 seconds.")

    if not 0 <= args.level <= 1:
        parser.error("Level must be between 0 and 1.")

    if not args.stem.is_file():
        parser.error("Reference audio not found.")

    if not args.model.is_file():
        parser.error("ML model not found.")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = (
        ROOT / "demo_results"
        / f"{args.stem.stem}_{timestamp}"
    )

    output.mkdir(parents=True, exist_ok=True)

    port = args.port or find_daisy()

    print("\n" + "=" * 60)
    print("SONG-INJECTED ADAPTIVE ML GUITAR PEDAL")
    print("=" * 60)

    # STEP 1: Predict reference tone

    print("\n[1/5] Analyzing reference guitar...")

    drive, tone, level, start = predict_knobs(
        args.stem,
        args.model,
        args.level
    )

    print(f"Drive: {drive:.4f}")
    print(f"Tone:  {tone:.4f}")
    print(f"Level: {level:.4f}")
    print(f"Reference window: {start:.2f}s")

    # STEP 2: Record minimum-drive baseline

    print("\n[2/5] Recording baseline guitar...")

    configure_daisy(
        port,
        drive=0.0,
        tone=0.5,
        level=args.level
    )

    print("\nPlay your chosen guitar riff.")
    print("Remember this riff for the next recording.")

    clean = record_mono(
        output / "clean.wav",
        duration=args.duration,
        device=args.device,
        label="Minimum-drive baseline"
    )

    # STEP 3: Record ML-processed guitar

    print("\n[3/5] Applying ML-predicted effects...")

    configure_daisy(
        port,
        drive=drive,
        tone=tone,
        level=level
    )

    print("\nPlay the SAME guitar riff again.")
    print("Keep your amplifier and pickup settings unchanged.")

    processed = record_mono(
        output / "processed.wav",
        duration=args.duration,
        device=args.device,
        label="ML-processed guitar"
    )

    # Automatically undo ML-predicted settings
    print("\n" + "=" * 60)
    print("ML EFFECTS DEMONSTRATION COMPLETE")
    print("Restoring baseline guitar settings...")
    print("=" * 60)

    configure_daisy(
        port,
        drive=0.0,
        tone=0.5,
        level=args.level
    )

    print("\nBaseline settings restored.")
    print("Continue playing to hear the difference.")

    # Save configuration

    metadata = {
        "reference": str(args.stem.resolve()),
        "model": str(args.model.resolve()),
        "drive": float(drive),
        "tone": float(tone),
        "level": float(level),
        "reference_start": float(start),
        "baseline_drive": 0.0,
        "baseline_tone": 0.5,
        "baseline_level": args.level,
        "baseline_is_true_bypass": False,
        "capture_method": "sequential_microphone",
        "audio_device": args.device,
        "duration": args.duration,
        "port": port
    }

    with open(output / "demo_config.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # STEP 4: Evaluate recordings

    print("\n[4/5] Evaluating guitar tone...")

    clean_start = best_window(clean)
    processed_start = best_window(processed)

    subprocess.run([
        sys.executable,
        str(ROOT / "evaluate_tone.py"),

        "--reference", str(args.stem),
        "--reference-start", str(start),

        "--clean", str(clean),
        "--clean-start", str(clean_start),

        "--processed", str(processed),
        "--processed-start", str(processed_start),

        "--output", str(output)

    ], check=True)

    # STEP 5: Display results

    print("\n[5/5] Demo complete!")

    print(f"\nResults saved to: {output}")

    print(
        "\nNOTE: Clean Input in the evaluation plots "
        "represents a minimum-drive baseline, "
        "not true bypass."
    )

    if sys.platform == "darwin":

        subprocess.run([
            "open",
            str(output / "tone_similarity.png"),
            str(output / "frequency_comparison.png"),
            str(output / "spectrograms.png")
        ])

    print("\nDemo finished successfully.")


if __name__ == "__main__":
    main()
