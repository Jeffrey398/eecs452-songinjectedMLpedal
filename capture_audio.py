
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


def record_mono(
    output_path,
    duration=15,
    device=1,
    label="Guitar"
):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    info = sd.query_devices(device, "input")
    sr = int(info["default_samplerate"])

    sd.check_input_settings(
        device=device,
        channels=1,
        samplerate=sr,
        dtype="float32"
    )

    print(f"\nRecording: {label}")
    print(f"Device: {info['name']}")
    print(f"Sample rate: {sr} Hz")
    print(f"Duration: {duration} seconds")

    input("\nPress ENTER when ready to play...")

    for count in range(3, 0, -1):
        print(count, flush=True)
        time.sleep(1)

    print("RECORDING — PLAY NOW!", flush=True)

    recording = sd.rec(
        int(duration * sr),
        samplerate=sr,
        channels=1,
        dtype="float32",
        device=device
    )

    sd.wait()

    signal = recording[:, 0]

    sf.write(
        output_path,
        signal,
        sr,
        subtype="FLOAT"
    )

    peak = np.max(np.abs(signal))
    rms = np.sqrt(np.mean(signal ** 2))

    print("\nRecording complete.")
    print(f"Peak: {peak:.4f}")
    print(f"RMS:  {rms:.4f}")

    if peak >= 0.99:
        print("WARNING: Recording may be clipping.")

    if rms < 0.0001:
        print("WARNING: Recording is very quiet.")

    print(f"Saved: {output_path}")

    return output_path
