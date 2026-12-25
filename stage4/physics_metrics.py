"""
Physical / spectral metrics for generated vs GT audio.

Legacy (kept for compatibility):
  1. Dominant frequency RMSE (Hz)
  2. Modal peak location RMSE — top-K spectral peaks (Hz)
  3. Log-Spectral Distance (LSD)

Primary paper metrics (paired GT vs generated):
  4. Log-Mel Spectrogram Distance (LMSD)
  5. Multi-Resolution STFT Distance (MR-STFT)
  6. Energy Decay Curve Error (EDC)

Frequency extraction (impact / modal sounds, not pitched F0):
  - Remove DC (demean), apply Hann window, take one-sided rFFT magnitude
  - Keep only [MIN_FREQ_HZ, MAX_FREQ_HZ] (default 100–8000 Hz) to avoid
    rumble / near-DC and ultrasonic bins winning the argmax
  - Dominant = global max in the retained band
  - Peaks = scipy find_peaks by prominence, top-K, sorted low→high
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.functional as AF
from scipy.signal import find_peaks
from tqdm import tqdm


PHYSICAL_METRIC_KEYS = {
    "DomFreq_RMSE": "dominant_freq_rmse_hz",
    "Peak_RMSE": "peak_rmse_hz",
    "LSD": "lsd",
    "LMSD": "log_mel_distance",
    "MR_STFT": "mr_stft_distance",
    "EDC": "edc_error",
}

# Multi-resolution STFT configs from 新增评估指标.md
MR_STFT_CONFIGS = (
    {"n_fft": 512, "win_length": 512, "hop_length": 128},
    {"n_fft": 1024, "win_length": 1024, "hop_length": 256},
    {"n_fft": 2048, "win_length": 2048, "hop_length": 512},
)

# Band for DomFreq / Peak (Hz). Impact modal energy for containers sits here;
# cutting below ~100 Hz avoids rumble / near-DC bins falsely winning the argmax.
MIN_FREQ_HZ = 100.0
MAX_FREQ_HZ = 8000.0


def load_mono(path: str, sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    waveform, loaded_sr = torchaudio.load(path)
    y = waveform.mean(dim=0).numpy().astype(np.float64)
    if sr is not None and loaded_sr != sr:
        y = AF.resample(torch.from_numpy(y).unsqueeze(0), loaded_sr, sr).squeeze(0).numpy()
        loaded_sr = sr
    return y, int(loaded_sr)


def magnitude_spectrum(y: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (freqs_hz, magnitude) from one-sided FFT.

    Preprocess: demean + Hann window to suppress DC bias and spectral leakage.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    y = y - np.mean(y)
    if y.size > 1:
        y = y * np.hanning(y.size)
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    return freqs, spec


def _band_limited_spectrum(
    y: np.ndarray,
    sr: int,
    min_freq: float = MIN_FREQ_HZ,
    max_freq: float = MAX_FREQ_HZ,
) -> Tuple[np.ndarray, np.ndarray]:
    freqs, mag = magnitude_spectrum(y, sr)
    hi = min(float(max_freq), float(sr) / 2.0 - 1e-6)
    mask = (freqs >= min_freq) & (freqs <= hi)
    return freqs[mask], mag[mask]


def dominant_frequency(
    y: np.ndarray,
    sr: int,
    min_freq: float = MIN_FREQ_HZ,
    max_freq: float = MAX_FREQ_HZ,
) -> float:
    """Band-limited spectral peak frequency (Hz); not harmonic F0."""
    freqs, mag = _band_limited_spectrum(y, sr, min_freq=min_freq, max_freq=max_freq)
    if len(mag) == 0:
        return 0.0
    return float(freqs[int(np.argmax(mag))])


def top_k_peak_frequencies(
    y: np.ndarray,
    sr: int,
    k: int = 3,
    min_freq: float = MIN_FREQ_HZ,
    max_freq: float = MAX_FREQ_HZ,
    prominence_frac: float = 0.05,
) -> np.ndarray:
    """
    Extract top-K peak frequencies ordered low -> high for GT/Pred matching.
    """
    freqs, mag = _band_limited_spectrum(y, sr, min_freq=min_freq, max_freq=max_freq)
    if len(mag) == 0:
        return np.zeros(k, dtype=np.float64)

    prominence = max(float(prominence_frac) * float(mag.max()), 1e-12)
    peak_idx, _ = find_peaks(mag, prominence=prominence)
    if len(peak_idx) == 0:
        dom = np.array([freqs[int(np.argmax(mag))]], dtype=np.float64)
        return np.pad(dom, (0, max(0, k - len(dom))), mode="edge")[:k]

    top_idx = peak_idx[np.argsort(mag[peak_idx])[::-1][:k]]
    peak_freqs = np.sort(freqs[top_idx])
    if len(peak_freqs) < k:
        peak_freqs = np.pad(peak_freqs, (0, k - len(peak_freqs)), mode="edge")
    return peak_freqs[:k].astype(np.float64)


def log_spectral_distance(
    y_pred: np.ndarray,
    y_gt: np.ndarray,
    sr: int,
    eps: float = 1e-10,
) -> float:
    """
    LSD = sqrt( mean_f ( 10*log10(S_gt(f) / S_pred(f)) )^2 )
    """
    min_len = min(len(y_pred), len(y_gt))
    y_pred = y_pred[:min_len]
    y_gt = y_gt[:min_len]

    _, mag_pred = magnitude_spectrum(y_pred, sr)
    _, mag_gt = magnitude_spectrum(y_gt, sr)
    m = min(len(mag_pred), len(mag_gt))
    mag_pred = np.maximum(mag_pred[:m], eps)
    mag_gt = np.maximum(mag_gt[:m], eps)

    log_ratio = 10.0 * np.log10(mag_gt / mag_pred)
    return float(np.sqrt(np.mean(log_ratio**2)))


def _frame_energy(y: np.ndarray, frame: int = 512, hop: int = 128) -> np.ndarray:
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    n_frames = 1 + max(0, (len(y) - frame) // hop)
    out = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = y[i * hop : i * hop + frame]
        out[i] = float(np.dot(seg, seg) / max(len(seg), 1))
    return out


def detect_onset_sample(y: np.ndarray, sr: int, frame: int = 512, hop: int = 128) -> int:
    """Energy-envelope onset index (samples)."""
    e = _frame_energy(y, frame=frame, hop=hop)
    if e.size == 0:
        return 0
    # light smooth
    if e.size >= 3:
        e = np.convolve(e, np.ones(3) / 3.0, mode="same")
    thr = 0.1 * float(e.max()) + 1e-12
    idx = int(np.argmax(e > thr))
    return int(idx * hop)


def align_pair_from_onset(
    y_pred: np.ndarray,
    y_gt: np.ndarray,
    sr: int,
    max_seconds: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align by onset and crop to the same length (from onset)."""
    op = detect_onset_sample(y_pred, sr)
    og = detect_onset_sample(y_gt, sr)
    yp = y_pred[op:]
    yg = y_gt[og:]
    max_len = int(round(max_seconds * sr))
    n = min(len(yp), len(yg), max_len)
    if n <= 0:
        n = min(len(y_pred), len(y_gt), max(1, max_len))
        return y_pred[:n], y_gt[:n]
    return yp[:n], yg[:n]


def _stft_mag(y: np.ndarray, n_fft: int, win_length: int, hop_length: int) -> np.ndarray:
    window = np.hanning(win_length).astype(np.float64)
    if len(y) < win_length:
        y = np.pad(y, (0, win_length - len(y)))
    n_frames = 1 + max(0, (len(y) - win_length) // hop_length)
    spec = np.empty((n_fft // 2 + 1, n_frames), dtype=np.float64)
    for i in range(n_frames):
        start = i * hop_length
        frame = y[start : start + win_length] * window
        if len(frame) < win_length:
            frame = np.pad(frame, (0, win_length - len(frame)))
        spec[:, i] = np.abs(np.fft.rfft(frame, n=n_fft))
    return spec


def multi_resolution_stft_distance(
    y_pred: np.ndarray,
    y_gt: np.ndarray,
    sr: int,
    configs=MR_STFT_CONFIGS,
    eps: float = 1e-5,
) -> float:
    """
    Mean over resolutions of (spectral convergence + log-magnitude L1),
    as in 新增评估指标.md.
    """
    losses = []
    for cfg in configs:
        sp = _stft_mag(y_pred, **cfg)
        sg = _stft_mag(y_gt, **cfg)
        t = min(sp.shape[1], sg.shape[1])
        sp = sp[:, :t]
        sg = sg[:, :t]
        fro_g = np.linalg.norm(sg, ord="fro")
        sc = float(np.linalg.norm(sg - sp, ord="fro") / max(fro_g, eps))
        mag = float(np.mean(np.abs(np.log(sg + eps) - np.log(sp + eps))))
        losses.append(sc + mag)
    return float(np.mean(losses)) if losses else float("nan")


def log_mel_spectrogram_distance(
    y_pred: np.ndarray,
    y_gt: np.ndarray,
    sr: int,
    n_mels: int = 80,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    eps: float = 1e-5,
) -> float:
    """Mean absolute distance between log-mel spectrograms (LMSD)."""
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
        center=True,
    )
    with torch.no_grad():
        mp = mel_tf(torch.from_numpy(y_pred.astype(np.float32))).numpy()
        mg = mel_tf(torch.from_numpy(y_gt.astype(np.float32))).numpy()
    t = min(mp.shape[-1], mg.shape[-1])
    lp = np.log(mp[..., :t] + eps)
    lg = np.log(mg[..., :t] + eps)
    return float(np.mean(np.abs(lp - lg)))


def energy_decay_curve_error(
    y_pred: np.ndarray,
    y_gt: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    eps: float = 1e-8,
    smooth_win: int = 5,
    floor_db: float = -60.0,
) -> float:
    """
    Mean absolute error between normalized STFT energy decay curves (dB).
    Truncates to the region where either curve stays above floor_db.
    """
    sp = _stft_mag(y_pred, n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    sg = _stft_mag(y_gt, n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    t = min(sp.shape[1], sg.shape[1])
    ep = np.sum(sp[:, :t] ** 2, axis=0)
    eg = np.sum(sg[:, :t] ** 2, axis=0)
    if smooth_win > 1:
        k = np.ones(smooth_win, dtype=np.float64) / float(smooth_win)
        ep = np.convolve(ep, k, mode="same")
        eg = np.convolve(eg, k, mode="same")
    ep_db = 10.0 * np.log10(ep / (ep.max() + eps) + eps)
    eg_db = 10.0 * np.log10(eg / (eg.max() + eps) + eps)
    valid = (ep_db > floor_db) | (eg_db > floor_db)
    if not np.any(valid):
        valid = np.ones_like(ep_db, dtype=bool)
    return float(np.mean(np.abs(ep_db[valid] - eg_db[valid])))


def evaluate_audio_pair(
    gen_path: str,
    gt_path: str,
    sr: Optional[int] = None,
    k_peaks: int = 3,
) -> Dict[str, float]:
    """Per-sample dominant freq / peaks / LSD + LMSD / MR-STFT / EDC."""
    y_pred, sr = load_mono(gen_path, sr=sr)
    y_gt, _ = load_mono(gt_path, sr=sr)

    f_pred = dominant_frequency(y_pred, sr)
    f_gt = dominant_frequency(y_gt, sr)

    peaks_pred = top_k_peak_frequencies(y_pred, sr, k=k_peaks)
    peaks_gt = top_k_peak_frequencies(y_gt, sr, k=k_peaks)
    peak_err = peaks_pred - peaks_gt
    peak_sq_err = peak_err ** 2

    ya, yb = align_pair_from_onset(y_pred, y_gt, sr, max_seconds=2.0)

    return {
        "gen_dominant_freq_hz": f_pred,
        "gt_dominant_freq_hz": f_gt,
        "dominant_freq_abs_error_hz": float(abs(f_pred - f_gt)),
        "dominant_freq_sq_error_hz": float((f_pred - f_gt) ** 2),
        "peak_mae_hz": float(np.mean(np.abs(peak_err))),
        "peak_sq_error_hz": float(np.mean(peak_sq_err)),
        "peak_abs_errors_hz": np.abs(peak_err).tolist(),
        "lsd": log_spectral_distance(y_pred, y_gt, sr),
        "log_mel_distance": log_mel_spectrogram_distance(ya, yb, sr),
        "mr_stft_distance": multi_resolution_stft_distance(ya, yb, sr),
        "edc_error": energy_decay_curve_error(ya, yb, sr),
    }


def evaluate_directories(
    generated_dir: str,
    gt_dir: str,
    k_peaks: int = 3,
    sr: Optional[int] = None,
    limit: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Match wav files by filename between generated_dir and gt_dir.
    Returns per-sample DataFrame and dataset-level summary.
    """
    rows: List[dict] = []
    gen_dir = Path(generated_dir)
    gt_root = Path(gt_dir)

    fnames = sorted(f for f in os.listdir(generated_dir) if f.endswith(".wav"))
    if limit is not None:
        fnames = fnames[:limit]

    for fname in tqdm(fnames, desc="physics metrics"):
        gen_path = gen_dir / fname
        gt_path = gt_root / fname
        if not gt_path.exists():
            continue
        try:
            sample = evaluate_audio_pair(str(gen_path), str(gt_path), sr=sr, k_peaks=k_peaks)
            sample["filename"] = fname
            rows.append(sample)
        except Exception as exc:
            print(f"Skip {fname}: {exc}")

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {
            "num_samples": 0,
            "dominant_freq_mae_hz": float("nan"),
            "dominant_freq_rmse_hz": float("nan"),
            "peak_mae_hz": float("nan"),
            "peak_rmse_hz": float("nan"),
            "lsd": float("nan"),
            "log_mel_distance": float("nan"),
            "mr_stft_distance": float("nan"),
            "edc_error": float("nan"),
        }

    summary = {
        "num_samples": int(len(df)),
        "dominant_freq_mae_hz": float(df["dominant_freq_abs_error_hz"].mean()),
        "dominant_freq_rmse_hz": float(np.sqrt(df["dominant_freq_sq_error_hz"].mean())),
        "peak_mae_hz": float(df["peak_mae_hz"].mean()),
        "peak_rmse_hz": float(np.sqrt(df["peak_sq_error_hz"].mean())),
        "lsd": float(df["lsd"].mean()),
        "log_mel_distance": float(df["log_mel_distance"].mean()),
        "mr_stft_distance": float(df["mr_stft_distance"].mean()),
        "edc_error": float(df["edc_error"].mean()),
        "gen_dominant_freq_mean_hz": float(df["gen_dominant_freq_hz"].mean()),
        "gt_dominant_freq_mean_hz": float(df["gt_dominant_freq_hz"].mean()),
        "k_peaks": int(k_peaks),
        "freq_band_hz": [float(MIN_FREQ_HZ), float(MAX_FREQ_HZ)],
    }
    return df, summary


def extract_physical_core(summary: Dict) -> Dict[str, float]:
    return {
        short: float(summary.get(key, float("nan")))
        for short, key in PHYSICAL_METRIC_KEYS.items()
    }


def print_physical_core(summary: Dict, label: str = "") -> None:
    core = extract_physical_core(summary)
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}"
        f"LMSD={core['LMSD']:.4f}  "
        f"MR-STFT={core['MR_STFT']:.4f}  "
        f"EDC={core['EDC']:.4f}  "
        f"(legacy DomFreq_RMSE={core['DomFreq_RMSE']:.2f}Hz "
        f"Peak_RMSE={core['Peak_RMSE']:.2f}Hz LSD={core['LSD']:.4f})"
    )


def save_physics_results(
    df: pd.DataFrame,
    summary: Dict,
    output_dir: str,
    prefix: str = "",
) -> Dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{prefix}_" if prefix else ""
    per_sample = out / f"{tag}physics_per_sample.csv"
    summary_path = out / f"{tag}physics_summary.json"
    df.to_csv(per_sample, index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return {"per_sample_csv": str(per_sample), "summary_json": str(summary_path)}
