# Key-Derived Orthogonal Spectral Masking (KD-OSM)

A defensive cryptography prototype for secure voice/signal communication,
built for DRDO internship application.

## What this is

Instead of encrypting by shuffling Fourier bins (which is breakable —
shuffle-space is far smaller than people assume, and the *basis itself*
is still public), this project derives a **secret orthonormal basis**
from a key, and encrypts by re-expressing the signal in that basis:

    Encryption:   y = U x        (U = key-derived N×N orthogonal matrix)
    Decryption:   x = Uᵗ y       (since U⁻¹ = Uᵗ for orthogonal matrices)

This gives provable properties — energy preservation (`‖Ux‖ = ‖x‖`),
exact/numerically stable inversion (condition number = 1), and a large
continuous keyspace (dimension of O(N) ≈ N(N−1)/2) — that a naive
permutation cipher cannot claim.

**What it is:** This is a transform-domain masking
technique exploring linear algebra structure for signal confidentiality,
not a real-world replacement for standard ciphers like AES-GCM. 

## Files

- `spectral_cipher.py` — Core cipher: key→orthogonal-matrix derivation,
  encrypt/decrypt, orthogonality verification. Heavily commented; read
  this first, it doubles as your math reference for the write-up.
- `signal_io.py` — Synthetic signal generation (tones, chirp,
  speech-like), real `.wav` loading/saving, and block-wise cipher
  application for signals longer than one block.
- `app.py` — Streamlit interactive demo (waveform plots, FFT plots,
  audio playback, wrong-key comparison, live security-property panel).



## Run the demo
```bash
streamlit run app.py
```

This opens in your browser (usually `http://localhost:8501`). From there:

1. Choose a synthetic test signal OR upload a `.wav` file.
2. Set an encryption key (any string).
3. Toggle "Use correct key" off to see what happens with a wrong key —
   this is the most important demo moment: show the panel that there's
   no partial/graceful decryption without the exact key.
4. Expand the "Security Properties" panel at the bottom for the
   numbers (condition number, energy match, keyspace size).

## Running the core modules standalone (no UI)

```bash
python3 spectral_cipher.py   # runs self-test: energy, error, orthogonality checks
python3 signal_io.py         # runs block-cipher self-test on a synthetic signal
```



## The project investigates:

• Orthogonal matrix generation via QR decomposition
• Energy-preserving signal transformations
• Audio block encryption/decryption
• Spectral scrambling
• Envelope leakage
• Known-plaintext attacks on fixed linear transforms
• Evaluation of per-block orthogonal variants

Important:
 This is a transform-domain masking
 technique exploring linear algebra structure for signal confidentiality,
 not a real-world replacement for standard ciphers modern authenticated cryptography
 such as AES-GCM or ChaCha20-Poly1305.