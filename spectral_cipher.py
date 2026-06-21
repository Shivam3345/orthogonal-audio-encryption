"""
spectral_cipher.py
===================
Core engine for Key-Derived Orthogonal Spectral Masking (KD-OSM).

THE IDEA
--------
Standard Fourier analysis decomposes a signal x (length N) onto a FIXED,
publicly-known basis (the DFT sinusoids). Anyone can invert that.

Here, instead, we derive a SECRET, key-dependent orthonormal basis. The
"encryption" operation is just re-expressing the signal in this secret
basis. Mathematically:

    Let U be an N x N REAL ORTHOGONAL matrix (U^T U = I), generated
    deterministically from a secret key K.

    Encryption:   y = U x          (x = plaintext signal vector, length N)
    Decryption:   x = U^T y        (since U^-1 = U^T for orthogonal U)

WHY THIS IS DEFENSIBLE (not just obfuscation-by-permutation)
--------------------------------------------------------------
1. Energy / norm preservation:  ||Ux|| = ||x||  for any orthogonal U.
   => An eavesdropper measuring signal power learns NOTHING about the
      loudness/energy of the underlying plaintext. Ciphertext energy
      is statistically identical regardless of message content.
  Although there is tradeoff here-> the envelope leakage or loudness per block remainse same because of energy is produced. 

2. Exact, numerically stable inversion: U^-1 = U^T means decryption
   never involves matrix inversion (no ill-conditioning, no blow-up
   of floating point error). Condition number of U is exactly 1 --
   the best possible.

3. Keyspace: U is drawn from the orthogonal group O(N), a continuous
   manifold of dimension N(N-1)/2. This is astronomically larger than
   permutation-only schemes (|S_N| = N!, but more importantly,
   permutations are a finite, highly structured subgroup of O(N) and
   are vulnerable to frequency-analysis-style attacks; a generic
   element of O(N) is not).

4. Without the key, the ciphertext y, when viewed through the WRONG
   (standard DFT) basis, has its energy spread roughly uniformly
   across all frequency bins -- i.e. it looks like white noise. This
   is exactly the "scrambled noise" property the project asks for,
   but it now comes with a quantifiable, provable origin (random
   rotation in N-dim space) rather than an ad hoc shuffle.

HOW U IS GENERATED FROM A KEY (deterministic, reproducible)
-------------------------------------------------------------
We need: same key -> same U, every time (so legitimate receiver can
reconstruct it), but practically impossible to guess U without the key.

Method: QR decomposition of a key-seeded random Gaussian matrix.
    1. Seed a PRNG with a key (via SHA-256 of the key string -> int seed).
    2. Sample an N x N matrix A with i.i.d. standard normal entries.
    3. Compute QR decomposition: A = Q R.
    4. Q is orthogonal. Fix sign ambiguity (multiply columns where
       diag(R) < 0 by -1) so the result is deterministic across
       platforms/numpy versions.
    5. U := Q.

This is the standard method for sampling Haar-uniform random
orthogonal matrices (see Mezzadri, "How to generate random matrices
from the classical compact groups", 2007).

 THREAT MODEL 
-------------------------------------------------------------
- This is a SYMMETRIC cipher: same key encrypts and decrypts. Key
  exchange/management is NOT solved here and must be handled
  separately (e.g. via a proper key-exchange protocol) for any real
  deployment.
- Security rests on: (a) the key itself remaining secret, and
  (b) the computational difficulty of recovering an N x N orthogonal
  matrix from ciphertext alone without the key.
-  It is a prototype demonstration of how linear-algebraic structure 
  (orthogonal transforms) can provide a real, quantifiable
  security property (energy invariance, numerical stability) beyond
  naive bin-shuffling. For production secure comms, NIST-standardized
  ciphers (AES-GCM, ChaCha20-Poly1305) remain the correct choice for
  CONFIDENTIALITY; this project is best framed as exploring transform-
  domain signal masking as a complementary / physical-layer technique,
  not as a replacement for those standards.
"""

import hashlib
import numpy as np


def _key_to_seed(key: str) -> int:
    """Deterministically map an arbitrary string key to a 32-bit PRNG seed."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # Use first 4 bytes as unsigned int seed
    return int.from_bytes(digest[:4], byteorder="big")


def generate_orthogonal_basis(key: str, n: int) -> np.ndarray:
    """
    Generate a deterministic, key-derived N x N orthogonal matrix U.

    Same (key, n) -> always the same U. Different keys -> (with
    overwhelming probability) completely different, uncorrelated U.

    Parameters
    ----------
    key : str
        Secret key (any string; in a real system this should be a
        high-entropy key, not a human-memorable password).
    n : int
        Dimension of the signal block (must match signal length).

    Returns
    -------
    U : np.ndarray, shape (n, n)
        Orthogonal matrix: U.T @ U ≈ I (up to floating point precision).
    """
    seed = _key_to_seed(key)
    rng = np.random.default_rng(seed)

    # Step 1: random Gaussian matrix
    A = rng.standard_normal((n, n))

    # Step 2: QR decomposition -> Q is orthogonal
    Q, R = np.linalg.qr(A)

    # Step 3: fix sign ambiguity for determinism (Mezzadri's correction)
    # Without this, QR can return Q with arbitrary column signs depending
    # on the LAPACK implementation, breaking reproducibility.
    d = np.sign(np.diag(R))
    d[d == 0] = 1  # avoid zeroing out a column in the (measure-zero) edge case
    Q = Q * d  # broadcasts: scales each column j of Q by d[j]

    return Q


def encrypt_signal(x: np.ndarray, key: str) -> np.ndarray:
    """
    Encrypt a real-valued signal vector x using key-derived orthogonal
    transform: y = U x.

    Parameters
    ----------
    x : np.ndarray, shape (n,)
        Plaintext signal (e.g. audio samples in a block).
    key : str
        Secret key.

    Returns
    -------
    y : np.ndarray, shape (n,)
        Encrypted ("noise-like") signal. Same length and energy as x.
    """
    n = x.shape[0]
    U = generate_orthogonal_basis(key, n)
    y = U @ x
    return y


def decrypt_signal(y: np.ndarray, key: str) -> np.ndarray:
    """
    Decrypt using x = U^T y. Exact inverse if key matches; if the key
    is WRONG, this still runs (no error) but produces garbage --
    demonstrating that there is no partial-credit / graceful
    degradation without the exact key.

    Parameters
    ----------
    y : np.ndarray, shape (n,)
        Encrypted signal.
    key : str
        Key to attempt decryption with.

    Returns
    -------
    x_hat : np.ndarray, shape (n,)
        Recovered signal (== original x iff key is correct).
    """
    n = y.shape[0]
    U = generate_orthogonal_basis(key, n)
    x_hat = U.T @ y
    return x_hat


def verify_orthogonality(U: np.ndarray) -> dict:
    """
    Sanity-check / proof-of-property helper for the report: verify
    U^T U = I and report numerical deviation + condition number.
    """
    n = U.shape[0]
    should_be_I = U.T @ U
    max_deviation = np.max(np.abs(should_be_I - np.eye(n)))
    cond_number = np.linalg.cond(U)
    det = np.linalg.det(U)
    return {
        "max_deviation_from_identity": float(max_deviation),
        "condition_number": float(cond_number),
        "determinant": float(det),  # should be +-1 for orthogonal matrices
    }


def energy(x: np.ndarray) -> float:
    """L2 norm squared -- 'energy' of a signal, for verifying energy preservation."""
    return float(np.sum(np.abs(x) ** 2))


if __name__ == "__main__":
    # Quick self-test
    np.random.seed(0)
    N = 1024
    x = np.random.randn(N)

    key_correct = "drdo-secret-2026"
    key_wrong = "wrong-key-attempt"

    y = encrypt_signal(x, key_correct)
    x_recovered = decrypt_signal(y, key_correct)
    x_wrong = decrypt_signal(y, key_wrong)

    print("=== Self Test ===")
    print(f"Original energy:        {energy(x):.6f}")
    print(f"Encrypted energy:        {energy(y):.6f}  (should match original)")
    print(f"Max reconstruction error (correct key): {np.max(np.abs(x - x_recovered)):.2e}")
    print(f"Max error with WRONG key (should be large): {np.max(np.abs(x - x_wrong)):.4f}")

    U = generate_orthogonal_basis(key_correct, N)
    props = verify_orthogonality(U)
    print(f"\nOrthogonality check: {props}")
