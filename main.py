from __future__ import annotations

import csv
import struct
from pathlib import Path
from statistics import median


SUPPORTED_TYPES = {
    ".scp": "SCP-ECG",
    ".xml": "XML ECG",
    ".dcm": "DICOM ECG / waveform",
    ".dicom": "DICOM ECG / waveform",
    ".hea": "WFDB header",
    ".dat": "WFDB signal / raw ECG data",
    ".atr": "WFDB annotation",
    ".edf": "EDF / EDF+ biosignal",
    ".mat": "MATLAB ECG data",
    ".csv": "CSV/tabular ECG data",
    ".txt": "Plain text ECG data",
    ".pdf": "PDF report with ECG image or embedded data",
    ".png": "Image of ECG",
    ".jpg": "Image of ECG",
    ".jpeg": "Image of ECG",
    ".bmp": "Image of ECG",
    ".tif": "Image of ECG",
    ".tiff": "Image of ECG",
}


def percentile(values: list[float], p: float) -> float:
    if not values:
        raise ValueError("Pusta lista.")
    if p <= 0:
        return min(values)
    if p >= 100:
        return max(values)

    vals = sorted(values)
    idx = (len(vals) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(vals) - 1)
    w = idx - lo
    return vals[lo] * (1 - w) + vals[hi] * w


def detect_ecg_file_type(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    detected = SUPPORTED_TYPES.get(ext, f"Nieznane po rozszerzeniu: {ext or '[brak]'}")

    with file_path.open("rb") as f:
        head = f.read(128)

    if head.startswith(b"DICM"):
        return "DICOM ECG / waveform"
    if head.startswith(b"<?xml") or b"<ECG" in head or b"<RestingECG" in head:
        return "XML ECG"
    if ext == ".scp":
        return "SCP-ECG"

    return detected


def find_best_16bit_signal_block(data: bytes, window_size: int = 9000) -> tuple[int, list[int]]:
    if len(data) < 4:
        raise ValueError("Plik za mały.")

    if len(data) < window_size:
        window_size = len(data) - (len(data) % 2)

    best_offset = 0
    best_score = float("-inf")
    best_samples: list[int] = []

    for offset in range(0, max(1, len(data) - window_size), 64):
        chunk = data[offset:offset + window_size]
        if len(chunk) % 2 != 0:
            chunk = chunk[:-1]
        if len(chunk) < 4:
            continue

        samples = list(struct.unpack("<" + "h" * (len(chunk) // 2), chunk))
        score = score_signal_block(samples)

        if score > best_score:
            best_score = score
            best_offset = offset
            best_samples = samples

    if not best_samples:
        raise ValueError("Nie znaleziono sensownego bloku.")

    return best_offset, best_samples


def score_signal_block(samples: list[int]) -> float:
    if len(samples) < 20:
        return float("-inf")

    vals = [float(x) for x in samples]
    p01 = percentile(vals, 1)
    p99 = percentile(vals, 99)
    med = percentile(vals, 50)

    clipped = [min(max(x, p01), p99) for x in vals]
    diffs = [abs(clipped[i] - clipped[i - 1]) for i in range(1, len(clipped))]
    zero_ratio = sum(1 for x in samples if x == 0) / len(samples)

    amplitude_span = p99 - p01
    mean_diff = sum(diffs) / len(diffs) if diffs else 1e9

    outlier_ratio = sum(1 for x in vals if x < p01 or x > p99) / len(vals)

    # Chcemy:
    # - sensowną rozpiętość amplitudy
    # - niezbyt wielkie średnie skoki
    # - mało zer
    # - mało wartości odstających
    score = (
        amplitude_span * 0.5
        - mean_diff * 1.2
        - zero_ratio * 3000
        - outlier_ratio * 1000
        - abs(med) * 0.0
    )
    return score


def clip_outliers(samples: list[int], low_p: float = 1.0, high_p: float = 99.0) -> list[float]:
    vals = [float(x) for x in samples]
    lo = percentile(vals, low_p)
    hi = percentile(vals, high_p)
    return [min(max(x, lo), hi) for x in vals]


def center_signal(samples: list[float]) -> tuple[list[float], float]:
    med = float(median(samples))
    centered = [x - med for x in samples]
    return centered, med


def moving_average(samples: list[float], window: int = 5) -> list[float]:
    if window <= 1:
        return samples[:]
    out: list[float] = []
    half = window // 2
    n = len(samples)
    for i in range(n):
        left = max(0, i - half)
        right = min(n, i + half + 1)
        out.append(sum(samples[left:right]) / (right - left))
    return out


def save_csv(
    raw_samples: list[int],
    clipped_samples: list[float],
    centered_samples: list[float],
    fs_hz: float,
    output_csv: Path,
) -> None:
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "time_s", "raw_value", "clipped_value", "centered_value"])
        for i, (raw_v, clip_v, cent_v) in enumerate(zip(raw_samples, clipped_samples, centered_samples)):
            writer.writerow([i, f"{i / fs_hz:.6f}", raw_v, f"{clip_v:.3f}", f"{cent_v:.3f}"])


def plot_signal(
    samples: list[float],
    fs_hz: float,
    output_png: Path,
    title: str = "ECG cleaned preview",
    max_points: int = 5000,
) -> None:
    import matplotlib.pyplot as plt

    plot_data = samples[:max_points]
    time_axis = [i / fs_hz for i in range(len(plot_data))]

    plt.figure(figsize=(16, 5))
    plt.plot(time_axis, plot_data)
    plt.title(title)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude (centered, raw units)")
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close()


def print_signal_stats(name: str, samples: list[float]) -> None:
    vals = [float(x) for x in samples]
    print(f"\n=== {name} ===")
    print(f"min: {min(vals):.3f}")
    print(f"max: {max(vals):.3f}")
    print(f"p01: {percentile(vals, 1):.3f}")
    print(f"p05: {percentile(vals, 5):.3f}")
    print(f"p50: {percentile(vals, 50):.3f}")
    print(f"p95: {percentile(vals, 95):.3f}")
    print(f"p99: {percentile(vals, 99):.3f}")


def main() -> None:
    input_path = Path(r"C:\repo\AnalizaEMG\data\1.SCP")
    output_csv = Path(r"C:\repo\AnalizaEMG\data\1_cleaned_ecg.csv")
    output_png = Path(r"C:\repo\AnalizaEMG\data\1_cleaned_ecg.png")

    fs_hz = 500.0

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku: {input_path}")

    detected_type = detect_ecg_file_type(input_path)
    print(f"Wykryty typ: {detected_type}")

    data = input_path.read_bytes()
    offset, raw_samples = find_best_16bit_signal_block(data)

    print(f"Wybrany offset: {offset}")
    print_signal_stats("RAW", [float(x) for x in raw_samples])

    clipped = clip_outliers(raw_samples, low_p=1.0, high_p=99.0)
    centered, med = center_signal(clipped)
    smoothed = moving_average(centered, window=5)

    print(f"\nMediana użyta do centrowania: {med:.3f}")
    print_signal_stats("CLIPPED + CENTERED", centered)

    save_csv(raw_samples, clipped, smoothed, fs_hz, output_csv)
    plot_signal(smoothed, fs_hz, output_png, title="ECG cleaned preview")

    print(f"\nCSV zapisany do: {output_csv}")
    print(f"Wykres zapisany do: {output_png}")


if __name__ == "__main__":
    main()