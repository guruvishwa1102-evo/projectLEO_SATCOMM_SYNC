import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, hilbert, spectrogram

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Auto-download Real LEO Satellite Capture: AO-73 (FUNcube-1)
# ---------------------------------------------------------
WAV_PATH = "data/ao73.wav"
URLS = [
    "https://raw.githubusercontent.com/daniestevez/satellite-recordings/master/ao73.wav",
    "https://raw.githubusercontent.com/daniestevez/satellite-recordings/main/ao73.wav",
]

if not os.path.exists(WAV_PATH):
    print("Downloading real AO-73 (FUNcube-1) LEO satellite capture...")
    downloaded = False
    for url in URLS:
        try:
            urllib.request.urlretrieve(url, WAV_PATH)
            downloaded = True
            print(f"Saved: {WAV_PATH}")
            break
        except Exception as exc:
            print(f"Mirror failed ({url}): {exc}")
    if not downloaded:
        raise RuntimeError("Could not download ao73.wav. Check internet connection.")

fs, raw = wavfile.read(WAV_PATH)
if raw.ndim > 1:
    raw = raw[:, 0]
audio = raw.astype(np.float64)
audio = (audio - np.mean(audio)) / (np.max(np.abs(audio)) + 1e-12)
duration_s = len(audio) / fs
print(f"Loaded AO-73 capture: Fs = {fs} Hz | Duration = {duration_s:.2f} s | Samples = {len(audio)}")

# ---------------------------------------------------------
# 2. YOUR WORKSPACE: Real-Signal Front-End, BPSK EKF & Lock Metric
#    Fill in the 3 TODO blocks below!
# ---------------------------------------------------------
def passband_to_baseband_blind(audio_sig, fs_hz):
    # =========================================================
    # TODO 1: HILBERT I/Q + BLIND SQUARED-CARRIER ACQUISITION (3 lines)
    #   Line 1: iq = hilbert(audio_sig)   (real WAV -> complex analytic I/Q)
    #   Bandpass filter isolates the 300-3500 Hz USB receiver band (pre-filled)
    #   Line 2: sq = iq_usb ** 2          (squares BPSK -> strips data bits, tone at 2*fc)
    #   Line 3: f_coarse_hz = 0.5 * freqs[peak_idx]  (halve peak freq to get fc)
    # =========================================================
    iq = hilbert(audio_sig)

    b, a = butter(4, [300.0 / (fs_hz / 2.0), 3500.0 / (fs_hz / 2.0)], btype="band")
    iq_usb = filtfilt(b, a, iq.real) + 1j * filtfilt(b, a, iq.imag)

    # Use up to 4 seconds of strong signal for sharp blind FFT peak
    n_fft = min(len(iq_usb), int(4.0 * fs_hz))
    seg = iq_usb[:n_fft] * np.hanning(n_fft)
    sq = seg ** 2
    spec = np.abs(np.fft.fft(sq))
    freqs = np.fft.fftfreq(n_fft, d=1.0 / fs_hz)

    # Search 2*fc inside [1000 Hz, 6000 Hz] (i.e. fc in [500 Hz, 3000 Hz])
    band_mask = (freqs >= 1000.0) & (freqs <= 6000.0)
    band_indices = np.where(band_mask)[0]
    peak_idx = band_indices[int(np.argmax(spec[band_indices]))]
    f_coarse_hz = 0.5 * freqs[peak_idx]

    # Mix down to baseband using blind coarse estimate
    t = np.arange(len(iq_usb)) / fs_hz
    bb = iq_usb * np.exp(-1j * 2.0 * np.pi * f_coarse_hz * t)
    return iq_usb, bb, float(f_coarse_hz)


def gardner_symbol_sync(bb, fs_hz, baud_rate=1200.0):
    """Matched filter + carrier-independent Gardner timing recovery (Boilerplate)."""
    sps = fs_hz / baud_rate  # 48000 / 1200 = 40.0 samples/symbol
    # 1-symbol boxcar matched filter for NRZ BPSK
    mf = np.ones(int(round(sps))) / sps
    y = np.convolve(bb, mf, mode="same")
    y = y / (np.sqrt(np.mean(np.abs(y) ** 2)) + 1e-12)

    # Linear interpolation helper for fractional sample indices
    n_y = len(y)

    def sample_at(idx):
        i0 = int(idx)
        frac = idx - i0
        return (1.0 - frac) * y[i0] + frac * y[i0 + 1]

    syms = []
    mu = sps
    mu_prev = 0.0
    step = sps
    kp, ki = 0.06 * sps, 0.0004 * sps
    y_prev = sample_at(0.0)

    while mu < n_y - 2:
        y_mid = sample_at(0.5 * (mu_prev + mu))
        y_curr = sample_at(mu)
        syms.append(y_curr)

        # Gardner TED: immune to carrier phase/frequency rotation
        err = float(np.real((y_curr - y_prev) * np.conj(y_mid)))
        step = np.clip(step - ki * err, sps - 0.15, sps + 0.15)
        mu_prev = mu
        mu += step - kp * err
        y_prev = y_curr

    syms = np.array(syms, dtype=np.complex128)
    syms /= (np.sqrt(np.mean(np.abs(syms) ** 2)) + 1e-12)
    return syms


def bpsk_phase_detector(z):
    # =========================================================
    # TODO 2: BLIND BPSK PHASE DETECTOR (2 lines)
    #   Unlike QPSK (4 corners), BPSK only sits on the Real axis (+1 or -1).
    #   Line 1: s_hat = 1.0 if z.real >= 0.0 else -1.0
    #   Line 2: return float(np.angle(z * s_hat))   (s_hat is real, so conj(s_hat) == s_hat)
    # =========================================================
    s_hat = 1.0 if z.real >= 0.0 else -1.0
    return float(np.angle(z * s_hat))


def run_bpsk_pll_3rd(syms, bl_hz, ts_step):
    w0 = bl_hz * (6.0 / 5.0)
    k1, k2, k3 = 2.0 * w0, 2.0 * (w0 ** 2), w0 ** 3
    n = len(syms)
    z_out = np.zeros(n, dtype=np.complex128)
    f_est = np.zeros(n)
    phase, freq, acc = 0.0, 0.0, 0.0
    for k in range(n):
        z = syms[k] * np.exp(-1j * phase)
        z_out[k], f_est[k] = z, freq / (2.0 * np.pi)
        err = bpsk_phase_detector(z)
        acc += k3 * err * ts_step
        freq += (k2 * err + acc) * ts_step
        phase += (k1 * err + freq) * ts_step
    return z_out, f_est


def run_bpsk_adaptive_ekf(syms, ts_step):
    """Adaptive 3-State EKF with joint Orbit + Real Oscillator process noise."""
    n = len(syms)
    z_out = np.zeros(n, dtype=np.complex128)
    f_est = np.zeros(n)
    k_phi = np.zeros(n)

    # 1. VHF-matched initial uncertainty (max ~25 Hz offset, ~15 Hz/s rate)
    x = np.zeros(3)
    P = np.diag([np.pi ** 2, (2.0 * np.pi * 25.0) ** 2, (2.0 * np.pi * 15.0) ** 2])

    F = np.array([
        [1.0, ts_step, 0.5 * (ts_step ** 2)],
        [0.0, 1.0, ts_step],
        [0.0, 0.0, 1.0],
    ])
    H = np.array([[1.0, 0.0, 0.0]])
    I3 = np.eye(3)

    # 2. Combined Process Noise: smooth orbital jerk + real CubeSat/SDR oscillator wander
    S_j = 50.0
    Q_orbit = S_j * np.array([
        [(ts_step ** 5) / 20.0, (ts_step ** 4) / 8.0, (ts_step ** 3) / 6.0],
        [(ts_step ** 4) / 8.0,  (ts_step ** 3) / 3.0, (ts_step ** 2) / 2.0],
        [(ts_step ** 3) / 6.0,  (ts_step ** 2) / 2.0, ts_step],
    ])
    S_f = 15000.0
    Q_osc = S_f * np.array([
        [(ts_step ** 3) / 3.0, (ts_step ** 2) / 2.0, 0.0],
        [(ts_step ** 2) / 2.0, ts_step,              0.0],
        [0.0,                  0.0,                  0.0],
    ])
    Q = Q_orbit + Q_osc

    # 3. Physical VHF LEO Doppler-rate clamp (+/-45 Hz/s prevents blind runaway)
    max_rate_rad = 2.0 * np.pi * 45.0

    p_ref = float(np.median(np.abs(syms) ** 2))
    p_avg = p_ref
    alpha_pwr = 0.04
    in_fade = False

    for k in range(n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        z = syms[k] * np.exp(-1j * x_pred[0])
        z_out[k] = z
        f_est[k] = x_pred[1] / (2.0 * np.pi)

        p_inst = abs(syms[k]) ** 2
        p_avg = (1.0 - alpha_pwr) * p_avg + alpha_pwr * p_inst

        if not in_fade and p_avg < 0.25 * p_ref:
            in_fade = True
        elif in_fade and p_avg > 0.50 * p_ref:
            in_fade = False

        if in_fade:
            R_k = 1e6
        else:
            R_k = 0.12 * (p_ref / max(p_avg, 0.05 * p_ref))

        innov = bpsk_phase_detector(z)
        S = P_pred[0, 0] + R_k
        K = P_pred[:, 0] / S
        k_phi[k] = K[0]

        x = x_pred + K * innov
        x[2] = np.clip(x[2], -max_rate_rad, max_rate_rad)

        I_KH = I3 - np.outer(K, H[0])
        P = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * R_k

    return z_out, f_est, k_phi
    
def compute_real_lock_metrics(z_syms):
    # =========================================================
    # TODO 3: REAL-SIGNAL BPSK LOCK RATIO (dB) & RMS EVM (%) (2 lines)
    #   Line 1: iq_ratio_db = 10.0 * np.log10(np.mean(z_syms.real ** 2) / (np.mean(z_syms.imag ** 2) + 1e-12))
    #   Line 2: evm_pct = 100.0 * np.sqrt(np.mean(np.abs(z_syms - np.sign(z_syms.real)) ** 2))
    # =========================================================
    iq_ratio_db = 10.0 * np.log10(np.mean(z_syms.real ** 2) / (np.mean(z_syms.imag ** 2) + 1e-12))
    evm_pct = 100.0 * np.sqrt(np.mean(np.abs(z_syms - np.sign(z_syms.real)) ** 2))
    return float(iq_ratio_db), float(evm_pct)


# ---------------------------------------------------------
# 3. Execute Pipeline on Real AO-73 Space Signal (Boilerplate)
# ---------------------------------------------------------
BAUD_RATE = 1200.0
TS_SYM = 1.0 / BAUD_RATE

iq_usb, bb, f_coarse_hz = passband_to_baseband_blind(audio, fs)
syms_raw = gardner_symbol_sync(bb, fs, baud_rate=BAUD_RATE)
t_sym = np.arange(len(syms_raw)) * TS_SYM

# Run on raw real AO-73 telemetry (plus an optional 150 ms urban fade stress test mid-pass)
syms_test = syms_raw.copy()
fade_t0 = 0.45 * t_sym[-1]
fade_t1 = fade_t0 + 0.15
fade_mask = (t_sym >= fade_t0) & (t_sym <= fade_t1)
rng = np.random.default_rng(7)
noise_floor = 0.12 * (rng.standard_normal(np.sum(fade_mask)) + 1j * rng.standard_normal(np.sum(fade_mask)))
syms_test[fade_mask] = noise_floor

z_pll, f_pll = run_bpsk_pll_3rd(syms_test, bl_hz=25.0, ts_step=TS_SYM)
z_ekf, f_ekf, k_phi = run_bpsk_adaptive_ekf(syms_test, ts_step=TS_SYM)

# Evaluate strictly on real space symbols AFTER initial pull-in and outside the injected fade
eval_mask = (t_sym >= 0.35) & (t_sym >= fade_t1 + 0.05) & (np.abs(syms_raw) > 0.35)
iq_raw_db, evm_raw = compute_real_lock_metrics(syms_raw[eval_mask])
iq_pll_db, evm_pll = compute_real_lock_metrics(z_pll[eval_mask])
iq_ekf_db, evm_ekf = compute_real_lock_metrics(z_ekf[eval_mask])

print("\n=== Phase 4A: Real LEO Satellite Validation (FUNcube-1 / AO-73) ===")
print(f"Blind Stage-1 Coarse Carrier : {f_coarse_hz:.2f} Hz")
print(f"Recovered Symbols            : {len(syms_raw)} @ {BAUD_RATE:.0f} baud ({t_sym[-1]:.2f} s)")
print(f"Post-Fade Mean Residual Freq : {np.mean(f_ekf[eval_mask]):+.2f} Hz")
print("-" * 68)
print(f"{'Stage / Tracker':<26} | {'I/Q Lock Ratio (dB)':>19} | {'RMS EVM (%)':>12}")
print("-" * 68)
print(f"{'Raw Uncompensated (Real)':<26} | {iq_raw_db:19.2f} | {evm_raw:12.2f}")
print(f"{'Fixed 3rd-Order PLL':<26} | {iq_pll_db:19.2f} | {evm_pll:12.2f}")
print(f"{'Your Adaptive 3-State EKF':<26} | {iq_ekf_db:19.2f} | {evm_ekf:12.2f}")

# ---------------------------------------------------------
# 4. 4-Panel Real Space Satellite Proof Plot
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

# Panel A: Real Space RF Waterfall Spectrogram
f_spec, t_spec, Sxx = spectrogram(audio, fs=fs, nperseg=1024, noverlap=768)
band = (f_spec >= 300) & (f_spec <= 3200)
axes[0, 0].pcolormesh(t_spec, f_spec[band], 10 * np.log10(Sxx[band] + 1e-12), shading="gouraud", cmap="inferno")
axes[0, 0].axhline(f_coarse_hz, color="cyan", ls="--", lw=1.4, label=f"Blind Stage-1 ({f_coarse_hz:.1f} Hz)")
axes[0, 0].set_title("A) Real AO-73 Space Capture Waterfall (145 MHz -> USB)")
axes[0, 0].set_xlabel("Time (s)")
axes[0, 0].set_ylabel("Audio IF Frequency (Hz)")
axes[0, 0].legend(loc="upper right", fontsize=8.5)

# Panel B: Live Residual Carrier & Drift Tracked by EKF vs PLL
axes[0, 1].axvspan(fade_t0, fade_t1, color="gray", alpha=0.25, label="150 ms Fade Stress")
axes[0, 1].plot(t_sym, f_pll, color="tab:red", lw=1.3, ls="--", alpha=0.85, label="Fixed 3rd-PLL")
axes[0, 1].plot(t_sym, f_ekf, color="tab:green", lw=1.8, label="Your Adaptive EKF")
axes[0, 1].set_title("B) Real-Signal Residual Doppler & Drift Tracking")
axes[0, 1].set_xlabel("Time (s)")
axes[0, 1].set_ylabel("Tracked Residual Frequency (Hz)")
axes[0, 1].legend(loc="best", fontsize=8.5)
axes[0, 1].grid(True, alpha=0.3)

# Panel C: Raw Spinning Real-Space Symbols vs Locked EKF Constellation
axes[1, 0].scatter(syms_raw[eval_mask].real, syms_raw[eval_mask].imag, s=6, alpha=0.35, color="tab:gray")
axes[1, 0].axhline(0, color="k", lw=0.7)
axes[1, 0].axvline(0, color="k", lw=0.7)
axes[1, 0].set_title(f"C) Before Carrier EKF (Real AO-73 Ring)\nI/Q Lock = {iq_raw_db:.2f} dB")
axes[1, 0].set_xlabel("In-Phase (I)")
axes[1, 0].set_ylabel("Quadrature (Q)")
axes[1, 0].set_xlim(-2.0, 2.0)
axes[1, 0].set_ylim(-2.0, 2.0)
axes[1, 0].set_aspect("equal")
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].scatter(z_ekf[eval_mask].real, z_ekf[eval_mask].imag, s=6, alpha=0.45, color="tab:green")
axes[1, 1].axhline(0, color="k", lw=0.7)
axes[1, 1].axvline(0, color="k", lw=0.7)
axes[1, 1].set_title(f"D) After Your Adaptive EKF (Real Space BPSK Lock)\nI/Q Lock = {iq_ekf_db:.2f} dB | EVM = {evm_ekf:.1f}%")
axes[1, 1].set_xlabel("In-Phase (I)")
axes[1, 1].set_ylabel("Quadrature (Q)")
axes[1, 1].set_xlim(-2.0, 2.0)
axes[1, 1].set_ylim(-2.0, 2.0)
axes[1, 1].set_aspect("equal")
axes[1, 1].grid(True, alpha=0.3)

plt.savefig("results/phase4_real_ao73_validation.png", dpi=200)
plt.show()