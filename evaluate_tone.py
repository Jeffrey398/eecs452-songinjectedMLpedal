
import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.signal import welch

SR = 22050
WINDOW_SECONDS = 5
EPS = 1e-10

COLORS = {
    "Reference": "tab:blue",
    "Clean Input": "tab:gray",
    "Processed": "tab:green",
}


def load_audio(path, start=None):
    """Load a five-second audio segment."""

    y, sr = librosa.load(path, sr=SR, mono=True)

    n = int(WINDOW_SECONDS * sr)

    if len(y) < n:
        raise ValueError(
            f"{path} must contain at least "
            f"{WINDOW_SECONDS} seconds of audio."
        )

    # Match run_song.py's highest-energy window
    # selection when no start time is specified.
    if start is None:
        starts = range(0, len(y) - n + 1, n)

        index = max(
            starts,
            key=lambda s: np.mean(y[s:s+n] ** 2)
        )
    else:
        index = int(start * sr)

    if index < 0 or index + n > len(y):
        raise ValueError(f"Invalid start time for {path}")

    y = y[index:index+n]

    if np.sqrt(np.mean(y ** 2)) < 1e-6:
        raise ValueError(f"Selected segment is silent: {path}")

    return y, index / sr


def normalize(y):
    """Peak normalization for tone-shape comparison."""

    return y / (np.max(np.abs(y)) + EPS)


def extract_metrics(y):
    """Calculate interpretable audio characteristics."""

    rms = np.sqrt(np.mean(y ** 2))

    centroid = librosa.feature.spectral_centroid(
        y=y, sr=SR
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=SR
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=SR, roll_percent=0.85
    )

    flatness = librosa.feature.spectral_flatness(y=y)

    zcr = librosa.feature.zero_crossing_rate(y)

    crest = np.max(np.abs(y)) / (rms + EPS)

    return {
        "Centroid (Hz)": float(np.mean(centroid)),
        "Bandwidth (Hz)": float(np.mean(bandwidth)),
        "Rolloff (Hz)": float(np.mean(rolloff)),
        "Spectral Flatness": float(np.mean(flatness)),
        "Zero Crossing Rate": float(np.mean(zcr)),
        "Crest Factor": float(crest),
        "RMS (dBFS)": float(20 * np.log10(rms + EPS)),
    }


def spectral_profile(y):
    """Normalized energy distribution across frequency bands."""

    frequencies, power = welch(
        y,
        fs=SR,
        nperseg=2048
    )

    edges = np.geomspace(80, 10000, 25)

    bands = []

    for low, high in zip(edges[:-1], edges[1:]):
        mask = (frequencies >= low) & (frequencies < high)
        bands.append(np.sum(power[mask]))

    bands = np.asarray(bands)

    return bands / (np.sum(bands) + EPS)


def spectral_similarity(reference, candidate):
    """
    Compare normalized spectral energy distributions.

    100 means identical band-energy distributions.
    This is not perceptual accuracy.
    """

    p = spectral_profile(reference)
    q = spectral_profile(candidate)

    distance = 0.5 * np.sum(np.abs(p - q))

    return float(100 * np.clip(1 - distance, 0, 1))


def plot_waveforms(signals, output_dir):

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True
    )

    for ax, (name, y) in zip(axes, signals.items()):

        time = np.arange(len(y)) / SR

        ax.plot(
            time, y,
            color=COLORS[name],
            linewidth=0.6
        )

        ax.set_title(name)
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle("Guitar Signal Waveforms")
    fig.tight_layout()

    fig.savefig(
        output_dir / "waveforms.png", dpi=160
    )


def plot_spectra(signals, output_dir):

    fig, ax = plt.subplots(figsize=(12, 6))

    for name, y in signals.items():

        frequencies, power = welch(
            y,
            fs=SR,
            nperseg=2048
        )

        power_db = 10 * np.log10(
            power / (np.max(power) + EPS) + EPS
        )

        ax.semilogx(
            frequencies[1:],
            power_db[1:],
            label=name,
            color=COLORS[name],
            linewidth=1.5
        )

    ax.set_xlim(80, 10000)
    ax.set_ylim(-80, 5)

    ax.set_title("Guitar Frequency Spectrum Comparison")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Power (dB)")

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "frequency_comparison.png",
        dpi=160
    )


def plot_spectrograms(signals, output_dir):

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 10),
        constrained_layout=True
    )

    for ax, (name, y) in zip(axes, signals.items()):

        S = np.abs(
            librosa.stft(
                y,
                n_fft=1024,
                hop_length=256
            )
        )

        S_db = librosa.amplitude_to_db(
            S, ref=np.max
        )

        image = librosa.display.specshow(
            S_db,
            sr=SR,
            hop_length=256,
            x_axis="time",
            y_axis="log",
            cmap="magma",
            vmin=-80,
            vmax=0,
            ax=ax
        )

        ax.set_title(name)
        ax.set_ylim(80, 10000)

    fig.colorbar(
        image, ax=axes,
        format="%+2.0f dB"
    )

    fig.suptitle("Time-Frequency Tone Comparison")

    fig.savefig(
        output_dir / "spectrograms.png",
        dpi=160
    )


def plot_similarity(before, after, output_dir):

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Clean Input", "Processed"],
        [before, after],
        color=["tab:gray", "tab:green"],
        width=0.5
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=4)

    ax.set_ylim(0, 110)
    ax.set_ylabel("Spectral Similarity (%)")

    ax.set_title(
        "Similarity to Reference Guitar Tone"
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "tone_similarity.png",
        dpi=160
    )


def plot_band_energy(signals, output_dir):

    fig, ax = plt.subplots(figsize=(12, 5))

    edges = np.geomspace(80, 10000, 25)
    centers = np.sqrt(edges[:-1] * edges[1:])

    for name, y in signals.items():

        profile = spectral_profile(y)

        ax.semilogx(
            centers,
            100 * profile,
            marker="o",
            markersize=3,
            label=name,
            color=COLORS[name]
        )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Share of Band Energy (%)")
    ax.set_title("Spectral Energy Distribution")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "band_energy.png",
        dpi=160
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference", required=True, type=Path
    )

    parser.add_argument(
        "--clean", required=True, type=Path
    )

    parser.add_argument(
        "--processed", required=True, type=Path
    )

    parser.add_argument(
        "--reference-start", type=float, default=None
    )

    parser.add_argument(
        "--clean-start", type=float, default=0.0
    )

    parser.add_argument(
        "--processed-start", type=float, default=0.0
    )

    parser.add_argument(
        "--output", type=Path,
        default=Path("tone_evaluation")
    )

    parser.add_argument(
        "--show", action="store_true"
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True, exist_ok=True
    )

    reference, ref_start = load_audio(
        args.reference, args.reference_start
    )

    clean, clean_start = load_audio(
        args.clean, args.clean_start
    )

    processed, proc_start = load_audio(
        args.processed, args.processed_start
    )

    raw_signals = {
        "Reference": reference,
        "Clean Input": clean,
        "Processed": processed
    }

    # Preserve original levels for RMS measurements.
    metrics = pd.DataFrame({
        name: extract_metrics(y)
        for name, y in raw_signals.items()
    })

    metrics["Processed - Clean"] = (
        metrics["Processed"] - metrics["Clean Input"]
    )

    metrics.to_csv(
        args.output / "audio_metrics.csv"
    )

    signals = {
        name: normalize(y)
        for name, y in raw_signals.items()
    }

    before = spectral_similarity(
        signals["Reference"],
        signals["Clean Input"]
    )

    after = spectral_similarity(
        signals["Reference"],
        signals["Processed"]
    )

    improvement = after - before

    print("\n" + "=" * 65)
    print("ML GUITAR PEDAL — TONE EVALUATION")
    print("=" * 65)

    print(f"\nReference: {args.reference}")
    print(f"Reference window: {ref_start:.2f} s")

    print(f"Clean input window: {clean_start:.2f} s")
    print(f"Processed window: {proc_start:.2f} s")

    print("\nAUDIO CHARACTERISTICS")
    print(metrics.round(4).to_string())

    print("\nREFERENCE SPECTRAL SIMILARITY")
    print(f"Before effects: {before:.2f}%")
    print(f"After effects:  {after:.2f}%")

    print(
        f"Change:         "
        f"{improvement:+.2f} percentage points"
    )

    if improvement > 0:
        print(
            "\nThe processed guitar's spectral "
            "distribution is closer to the reference."
        )

    elif improvement < 0:
        print(
            "\nThe processed guitar's spectral "
            "distribution is farther from the reference."
        )

    else:
        print("\nNo measured similarity change.")

    pd.DataFrame([{
        "reference": str(args.reference),
        "clean": str(args.clean),
        "processed": str(args.processed),
        "similarity_before": before,
        "similarity_after": after,
        "improvement_pp": improvement
    }]).to_csv(
        args.output / "similarity_results.csv",
        index=False
    )

    plot_waveforms(signals, args.output)
    plot_spectra(signals, args.output)
    plot_spectrograms(signals, args.output)
    plot_similarity(before, after, args.output)
    plot_band_energy(signals, args.output)

    print(f"\nResults saved to: {args.output.resolve()}")

    if args.show:
        plt.show()

    plt.close("all")


if __name__ == "__main__":
    main()
