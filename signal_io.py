"""
signal_io.py
=============
Handles:
  1. Generating synthetic test signals (sine combinations, speech-like
     formant signals) -- no audio hardware/file needed, good for fast
     iteration and for the math demo.
  2. Loading/saving real .wav audio.
  3. BLOCK-WISE encryption/decryption, because the cipher in
     spectral_cipher.py operates on a fixed-size vector via an N x N
     matrix. Real audio has far more samples than is practical for a
     single dense matrix (an N x N matrix costs O(N^2) memory and
     O(N^2) time per multiply -- fine for N ~ 1024-4096, NOT fine for
     N = 5 million samples of a 2-minute clip).

     So: split the signal into fixed-size blocks of length N, generate
     ONE key-derived U of size N x N, and apply it block-by-block.
     (This is directly analogous to block ciphers like AES operating
     on fixed-size blocks rather than the whole message at once.)
"""

import numpy as np
import soundfile as sf

from spectral_cipher import encrypt_signal, decrypt_signal, generate_orthogonal_basis


# ---------------------------------------------------------------------
# Synthetic signal generation
# ---------------------------------------------------------------------

def generate_synthetic_signal(kind: str, n_samples: int, sample_rate: int = 16000) -> np.ndarray:
    """
    Generate a synthetic test signal.

    Parameters
    ----------
    kind : str
        One of "pure_tone", "multi_tone", "speech_like", "chirp".
    n_samples : int
        Number of samples to generate.
    sample_rate : int
        Samples per second (Hz).

    Returns
    -------
    np.ndarray, shape (n_samples,), dtype float64, normalized to [-1, 1]
    """
    t = np.arange(n_samples) / sample_rate

    if kind == "pure_tone":
        # Single 440 Hz tone (A4 musical note) -- simplest possible case
        x = np.sin(2 * np.pi * 440 * t)

    elif kind == "multi_tone":
        # Sum of a few tones -- like a simple chord / multi-frequency message
        freqs = [220, 440, 880, 1320]
        amps = [1.0, 0.7, 0.5, 0.3]
        x = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amps))

    elif kind == "speech_like":
        # Crude formant-style synthesis: a fundamental + formant peaks,
        # amplitude-modulated to mimic syllable-like envelope structure.
        # This is NOT real speech, just a more "message-like" complex
        # waveform than a pure tone, useful for visually convincing demo.
        f0 = 120  # fundamental (pitch)
        formants = [700, 1220, 2600]  # typical vowel formant frequencies
        x = np.sin(2 * np.pi * f0 * t)
        for k, fF in enumerate(formants):
            x += (0.6 / (k + 1)) * np.sin(2 * np.pi * fF * t)
        envelope = 0.5 * (1 + np.sin(2 * np.pi * 2.5 * t - np.pi / 2))  # syllable rate ~2.5 Hz
        x = x * envelope

    elif kind == "chirp":
        # Frequency sweep from 100 Hz to 3000 Hz -- good for visualizing
        # how spectral masking destroys frequency structure entirely.
        f0, f1 = 100, 3000
        k = (f1 - f0) / (n_samples / sample_rate)
        x = np.sin(2 * np.pi * (f0 * t + 0.5 * k * t ** 2))

    else:
        raise ValueError(f"Unknown synthetic signal kind: {kind}")

    # Normalize to [-1, 1]
    x = x / (np.max(np.abs(x)) + 1e-12)
    return x.astype(np.float64)


# ---------------------------------------------------------------------
# Real audio I/O
# ---------------------------------------------------------------------

def load_audio(filepath: str):
    """
    Load a .wav file. Returns (signal, sample_rate). Converts to mono
    float64 in [-1, 1] if needed.
    """
    data, sr = sf.read(filepath, dtype="float64")
    if data.ndim > 1:
        data = data.mean(axis=1)  # downmix to mono
    return data, sr


def save_audio(filepath: str, signal: np.ndarray, sample_rate: int):
    """
    Save a signal to .wav. Clips to [-1, 1] to avoid clipping artifacts
    if a wrong-key decryption produced out-of-range garbage values.
    """
    clipped = np.clip(signal, -1.0, 1.0)
    sf.write(filepath, clipped, sample_rate)


# ---------------------------------------------------------------------
# Block-wise cipher application
# ---------------------------------------------------------------------

def block_encrypt(x: np.ndarray, key: str, block_size: int = 1024) -> np.ndarray:
    """
    Apply the key-derived orthogonal cipher block-by-block across a
    (potentially long) signal.

    PERFORMANCE NOTE: U only depends on (key, block_size), not on which
    block we're processing -- so it is generated ONCE here and reused
    for every block, instead of recomputing an O(N^3) QR decomposition
    per block. For a 10s clip at 16kHz with block_size=1024 that's the
    difference between ~150 QR decompositions and just 1.

    Returns the encrypted signal, same length as input (zero-padded
    internally if signal length isn't a multiple of block_size).
    """
    n = len(x)
    n_blocks = int(np.ceil(n / block_size))
    padded_len = n_blocks * block_size
    x_padded = np.zeros(padded_len, dtype=np.float64)
    x_padded[:n] = x

    U = generate_orthogonal_basis(key, block_size)  # compute ONCE

    y_padded = np.empty_like(x_padded)
    for i in range(n_blocks):
        s, e = i * block_size, (i + 1) * block_size
        y_padded[s:e] = U @ x_padded[s:e]

    return y_padded


def block_decrypt(y: np.ndarray, key: str, block_size: int = 1024, original_length: int = None) -> np.ndarray:
    """
    Inverse of block_encrypt. If original_length is given, trims the
    output back down to that length (removing zero-padding added
    during encryption).

    Same performance fix as block_encrypt: U computed once, reused
    across all blocks via U.T (no repeated QR decomposition).
    """
    n = len(y)
    n_blocks = int(np.ceil(n / block_size))
    x_padded = np.empty(n_blocks * block_size, dtype=np.float64)

    U = generate_orthogonal_basis(key, block_size)  # compute ONCE
    Ut = U.T

    for i in range(n_blocks):
        s, e = i * block_size, (i + 1) * block_size
        x_padded[s:e] = Ut @ y[s:e]

    if original_length is not None:
        return x_padded[:original_length]
    return x_padded


if __name__ == "__main__":
    # Quick test: synthetic multi-tone signal through block cipher
    x = generate_synthetic_signal("multi_tone", n_samples=5000, sample_rate=16000)
    key = "test-key-123"

    y = block_encrypt(x, key, block_size=1024)
    x_rec = block_decrypt(y, key, block_size=1024, original_length=len(x))

    print(f"Input length: {len(x)}, Encrypted length: {len(y)}, Recovered length: {len(x_rec)}")
    print(f"Max reconstruction error: {np.max(np.abs(x - x_rec)):.2e}")
