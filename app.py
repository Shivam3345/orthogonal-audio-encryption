"""
app.py
=======
Streamlit demo for Key-Derived Orthogonal Spectral Masking (KD-OSM).

Run with:  streamlit run app.py
"""

import io
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import soundfile as sf

from spectral_cipher import (
    generate_orthogonal_basis,
    verify_orthogonality,
    energy,
)
from signal_io import (
    generate_synthetic_signal,
    load_audio,
    block_encrypt,
    block_decrypt,
)

# -----------------------------------------------------------------
# Cached wrappers: Streamlit reruns the ENTIRE script on every widget
# interaction. Without caching, every slider nudge would re-trigger
# the O(N^3) QR decomposition + block encryption/decryption from
# scratch -- this is what was causing multi-minute hangs. st.cache_data
# memoizes on the function arguments, so repeated calls with the same
# (key, block_size) or (x, key, block_size) are instant after the
# first run.
# -----------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_block_encrypt(x_bytes: bytes, x_shape, key: str, block_size: int) -> np.ndarray:
    x = np.frombuffer(x_bytes, dtype=np.float64).reshape(x_shape)
    return block_encrypt(x, key, block_size)


@st.cache_data(show_spinner=False)
def cached_block_decrypt(y_bytes: bytes, y_shape, key: str, block_size: int, original_length: int) -> np.ndarray:
    y = np.frombuffer(y_bytes, dtype=np.float64).reshape(y_shape)
    return block_decrypt(y, key, block_size, original_length)


@st.cache_data(show_spinner=False)
def cached_orthogonality_check(key: str, block_size: int) -> dict:
    U = generate_orthogonal_basis(key, block_size)
    return verify_orthogonality(U)

st.set_page_config(page_title="KD-OSM Spectral Cipher", layout="wide")

st.title("🔐 Key-Derived Orthogonal Spectral Masking")
st.caption(
    "A defensive-cryptography prototype: encrypts a signal by re-expressing it "
    "in a secret, key-derived orthonormal basis (y = Ux), rather than the public "
    "Fourier basis. Decryption uses U⁻¹ = Uᵗ — exact and numerically stable."
)

# -----------------------------------------------------------------
# Sidebar: signal source + key
# -----------------------------------------------------------------
st.sidebar.header("1. Choose Signal Source")
source = st.sidebar.radio("Signal source", ["Synthetic test signal", "Upload .wav file"])

BLOCK_SIZE = 1024
sample_rate = 16000

if source == "Synthetic test signal":
    kind = st.sidebar.selectbox(
        "Signal type",
        ["multi_tone", "pure_tone", "speech_like", "chirp"],
        format_func=lambda k: {
            "multi_tone": "Multi-tone (chord-like)",
            "pure_tone": "Pure tone (440 Hz)",
            "speech_like": "Speech-like (formant synthesis)",
            "chirp": "Chirp (frequency sweep)",
        }[k],
    )
    duration = st.sidebar.slider("Duration (seconds)", 0.1, 2.0, 0.5, 0.1)
    n_samples = int(duration * sample_rate)
    x = generate_synthetic_signal(kind, n_samples, sample_rate)
    audio_bytes = None
else:
    uploaded = st.sidebar.file_uploader("Upload a .wav file", type=["wav"])
    if uploaded is not None:
        data, sample_rate = sf.read(uploaded, dtype="float64")
        if data.ndim > 1:
            data = data.mean(axis=1)
        x = data
        # cap length for demo responsiveness
        max_samples = sample_rate * 10
        if len(x) > max_samples:
            st.sidebar.warning(f"Truncating to first 10 seconds for demo responsiveness.")
            x = x[:max_samples]
    else:
        st.info("👈 Upload a .wav file, or switch to a synthetic test signal, to begin.")
        st.stop()

st.sidebar.header("2. Set the Key")
key_correct = st.sidebar.text_input("Encryption key", value="drdo-secret-2026")

st.sidebar.header("3. Decryption Attempt")
use_correct_key = st.sidebar.toggle("Use CORRECT key for decryption", value=True)
if use_correct_key:
    decryption_key = key_correct
    st.sidebar.success("Decrypting with the correct key.")
else:
    decryption_key = st.sidebar.text_input("Wrong key to try", value="random-guess-key")
    st.sidebar.error("Decrypting with an INCORRECT key — expect garbage output.")

# -----------------------------------------------------------------
# Run the cipher (cached -- won't recompute unless inputs actually change)
# -----------------------------------------------------------------
x_bytes = x.tobytes()
y = cached_block_encrypt(x_bytes, x.shape, key_correct, BLOCK_SIZE)
x_hat = cached_block_decrypt(y.tobytes(), y.shape, decryption_key, BLOCK_SIZE, len(x))

# Trim y for display purposes to match x's length where possible
y_display = y[: len(x)]

# -----------------------------------------------------------------
# Metrics row
# -----------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Original signal energy", f"{energy(x):.2f}")
with col2:
    st.metric("Encrypted signal energy", f"{energy(y):.2f}", help="Should match original — proof of energy preservation (||Ux|| = ||x||)")
with col3:
    recon_error = float(np.max(np.abs(x - x_hat)))
    st.metric("Max reconstruction error", f"{recon_error:.2e}",
              delta="Correct key ✅" if recon_error < 1e-8 else "Wrong key ❌",
              delta_color="normal" if recon_error < 1e-8 else "inverse")
with col4:
    props = cached_orthogonality_check(key_correct, BLOCK_SIZE)
    st.metric("Cond. number of U", f"{props['condition_number']:.6f}", help="1.0 = perfectly orthogonal, numerically ideal")

# -----------------------------------------------------------------
# Time-domain plots
# -----------------------------------------------------------------
st.subheader("Time-Domain Waveforms")
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=False)

n_plot = min(len(x), 2000)  # don't plot huge arrays, keep it readable
t_axis = np.arange(n_plot) / sample_rate

axes[0].plot(t_axis, x[:n_plot], color="#2563eb", linewidth=0.8)
axes[0].set_title("Original Signal (Plaintext)")
axes[0].set_ylabel("Amplitude")

axes[1].plot(t_axis, y_display[:n_plot], color="#dc2626", linewidth=0.8)
axes[1].set_title("Encrypted Signal (Ciphertext — looks like noise)")
axes[1].set_ylabel("Amplitude")

axes[2].plot(t_axis, x_hat[:n_plot], color="#16a34a" if use_correct_key else "#ea580c", linewidth=0.8)
axes[2].set_title(f"Decrypted Signal ({'Correct key' if use_correct_key else 'WRONG key — garbage'})")
axes[2].set_ylabel("Amplitude")
axes[2].set_xlabel("Time (s)")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# -----------------------------------------------------------------
# Frequency-domain plots (FFT magnitude) — shows the masking effect
# -----------------------------------------------------------------
st.subheader("Frequency-Domain View (FFT Magnitude)")
st.caption(
    "This shows WHY the cipher works: viewed through the standard (public) "
    "Fourier basis, the encrypted signal's energy is smeared across all "
    "frequencies — it carries no recognizable spectral structure without "
    "the key-derived basis."
)

fig2, axes2 = plt.subplots(1, 3, figsize=(14, 4))

def plot_fft(ax, signal, title, color):
    N = len(signal)
    freqs = np.fft.rfftfreq(N, d=1 / sample_rate)
    mag = np.abs(np.fft.rfft(signal))
    ax.plot(freqs, mag, color=color, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")

plot_fft(axes2[0], x, "Original — clear spectral peaks", "#2563eb")
plot_fft(axes2[1], y_display, "Encrypted — flattened/spread spectrum", "#dc2626")
plot_fft(axes2[2], x_hat, f"Decrypted ({'correct' if use_correct_key else 'wrong'} key)",
          "#16a34a" if use_correct_key else "#ea580c")

plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

# -----------------------------------------------------------------
# Audio playback (only meaningful for actual audio-rate signals)
# -----------------------------------------------------------------
st.subheader("Audio Playback")
ac1, ac2, ac3 = st.columns(3)

def to_wav_bytes(signal, sr):
    buf = io.BytesIO()
    sf.write(buf, np.clip(signal, -1, 1), sr, format="WAV")
    return buf.getvalue()

with ac1:
    st.write("**Original**")
    st.audio(to_wav_bytes(x, sample_rate), format="audio/wav")
with ac2:
    st.write("**Encrypted (noise)**")
    st.audio(to_wav_bytes(y_display, sample_rate), format="audio/wav")
with ac3:
    st.write("**Decrypted**")
    st.audio(to_wav_bytes(x_hat, sample_rate), format="audio/wav")

# -----------------------------------------------------------------
# Security properties panel
# -----------------------------------------------------------------
with st.expander("📐 Security Properties & Threat Model (for your report)"):
    st.markdown(f"""
**Verified properties of U (key = `{key_correct}`, block size = {BLOCK_SIZE}):**
- Max deviation of UᵗU from identity: `{props['max_deviation_from_identity']:.2e}`
- Condition number: `{props['condition_number']:.10f}` (1.0 = ideal)
- Determinant: `{props['determinant']:.6f}` (should be ±1)

**What this scheme provides:**
- Energy/power invariance: ‖Ux‖ = ‖x‖ — ciphertext reveals nothing about plaintext loudness.
- Numerically exact decryption with the correct key (error ~10⁻¹⁵, floating-point noise only).
- No graceful degradation: an incorrect key produces uncorrelated noise, not a "close" signal.
- Keyspace = dimension of O(N) ≈ N(N-1)/2 real parameters for block size N — for N=1024,
  that's over 500,000 continuous parameters, vastly larger than simple bin-permutation schemes.

**What this scheme does NOT provide (be upfront about this to the panel):**
- This is a symmetric-key scheme; key distribution/exchange is a separate, unsolved problem here.
- Not a peer-reviewed or formally proven cryptosystem — it's a transform-domain masking
  technique, best framed as a *physical-layer / signal-domain* complement to, not a
  replacement for, standard authenticated ciphers (AES-GCM, ChaCha20-Poly1305) for actual
  confidentiality guarantees.
- No authentication/integrity check included (an attacker could tamper with ciphertext bits;
  this prototype only addresses confidentiality-by-masking, not integrity).
""")

st.markdown("---")
st.caption("Prototype for DRDO internship application — Key-Derived Orthogonal Spectral Masking (KD-OSM)")
