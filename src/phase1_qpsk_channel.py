import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from skyfield.api import Loader, wgs84

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Load your ISS pass kinematics (same pass as Step 1)
# ---------------------------------------------------------
C_KM_S = 299792.458
F_S_BAND = 2.0e9

load = Loader("data")
tle_url = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
sat = load.tle_file(tle_url, filename="iss.tle", reload=False)[0]
ts = load.timescale()
ground = wgs84.latlon(11.0168, 76.9558, elevation_m=411)

t0 = ts.now()
t1 = ts.tt_jd(t0.tt + 7.0)
t_events, events = sat.find_events(ground, t0, t1, altitude_degrees=10.0)

best_pass, best_peak_el = None, 0.0
i = 0
while i + 2 < len(events):
    if events[i] == 0 and events[i + 1] == 1 and events[i + 2] == 2:
        t_rise, t_peak, t_set = t_events[i], t_events[i + 1], t_events[i + 2]
        alt, _, _ = (sat - ground).at(t_peak).altaz()
        if alt.degrees > best_peak_el:
            best_peak_el = alt.degrees
            best_pass = (t_rise, t_peak, t_set)
        i += 3
    else:
        i += 1

t_rise, t_peak, t_set = best_pass
duration_sec = int(round((t_set.tt - t_rise.tt) * 86400.0))
t_sec = np.arange(0, duration_sec + 1, 1.0)
t_array = ts.tt_jd(t_rise.tt + t_sec / 86400.0)

diff = (sat - ground).at(t_array)
_, _, _, _, _, range_rate = diff.frame_latlon_and_rates(ground)
fd_s_hz = -(range_rate.km_per_s / C_KM_S) * F_S_BAND

# Smoothly interpolate 1-second orbital samples up to baseband symbol rate
# CubicSpline keeps Doppler rate (1st derivative) and jerk (2nd derivative) continuous
fd_spline = CubicSpline(t_sec, fd_s_hz)

# Find the exact millisecond where Doppler shift crosses 0.000 Hz (zenith)
t_zero = brentq(fd_spline, t_sec[0], t_sec[-1])
peak_rate_hz_s = float(fd_spline(t_zero, 1))  # 1st derivative at t_zero

# ---------------------------------------------------------
# 2. Generate Baseband QPSK Signal (200,000 symbols/sec)
# ---------------------------------------------------------
rng = np.random.default_rng(42)  # Fixed seed for reproducible PhD experiments
Fs = 200_000.0                   # Must exceed 2 * 45.44 kHz (Nyquist rule)
Ts = 1.0 / Fs
N_sym = 8000                     # 40 milliseconds of live transmission
t_burst = np.arange(N_sym) * Ts
SNR_DB = 15.0                    # Clean link SNR so any failure is purely Doppler

# Random bits -> QPSK complex symbols (unit average power)
bits_i = rng.integers(0, 2, size=N_sym)
bits_q = rng.integers(0, 2, size=N_sym)
tx_syms = ((1 - 2 * bits_i) + 1j * (1 - 2 * bits_q)) / np.sqrt(2.0)

# Complex Additive White Gaussian Noise (AWGN)
snr_lin = 10.0 ** (SNR_DB / 10.0)
noise_std = np.sqrt(1.0 / (2.0 * snr_lin))
awgn = noise_std * (rng.standard_normal(N_sym) + 1j * rng.standard_normal(N_sym))


def compute_ber(rx_syms, b_i, b_q):
    """Hard-decision QPSK slicer: check sign of Real (I) and Imag (Q)."""
    est_i = (rx_syms.real < 0).astype(int)
    est_q = (rx_syms.imag < 0).astype(int)
    return 0.5 * (np.mean(est_i != b_i) + np.mean(est_q != b_q))


# ---------------------------------------------------------
# 3. Pass the QPSK burst through 3 real scenarios
# ---------------------------------------------------------
# Case A: Clean AWGN only (no satellite motion)
rx_clean = tx_syms + awgn
ber_clean = compute_ber(rx_clean, bits_i, bits_q)

# Case B: Horizon slice (t = 0 to 40 ms, huge +45 kHz shift)
fd_horizon = fd_spline(t_sec[0] + t_burst)
phi_horizon = 2.0 * np.pi * np.cumsum(fd_horizon) * Ts
rx_horizon = tx_syms * np.exp(1j * phi_horizon) + awgn
ber_horizon = compute_ber(rx_horizon, bits_i, bits_q)

# Case C: Zenith slice starting at EXACT 0.000 Hz shift (t_zero to t_zero + 40 ms)
fd_zenith = fd_spline(t_zero + t_burst)
phi_zenith = 2.0 * np.pi * np.cumsum(fd_zenith) * Ts
rx_zenith = tx_syms * np.exp(1j * phi_zenith) + awgn
ber_zenith = compute_ber(rx_zenith, bits_i, bits_q)

# Calculate how many milliseconds it takes for zenith Doppler rate to twist 45 deg
deg_rotated = np.degrees(np.abs(phi_zenith))
fail_idx = int(np.argmax(deg_rotated >= 45.0))
t_fail_ms = t_burst[fail_idx] * 1e3

print(f"Peak Elevation: {best_peak_el:.2f} deg | Zenith Rate: {peak_rate_hz_s:.1f} Hz/s")
print(f"[Case A] Clean AWGN (15 dB)   -> BER = {ber_clean:.5f}")
print(f"[Case B] Horizon (+{fd_horizon[0]/1e3:.2f} kHz) -> BER = {ber_horizon:.5f} (total collapse)")
print(f"[Case C] Zenith (0 Hz start!) -> BER = {ber_zenith:.5f} | Crosses 45 deg in {t_fail_ms:.1f} ms!")

# ---------------------------------------------------------
# 4. Trap 1 Proof: Correct Phase Integration vs Wrong (fd * t)
# ---------------------------------------------------------
phi_true_pass = 2.0 * np.pi * np.cumsum(fd_s_hz) * 1.0
f_inst_true = np.gradient(phi_true_pass, t_sec) / (2.0 * np.pi)

phi_bug_pass = 2.0 * np.pi * fd_s_hz * t_sec
f_inst_bug = np.gradient(phi_bug_pass, t_sec) / (2.0 * np.pi)

# ---------------------------------------------------------
# 5. Plot all 4 diagnostic panels (IEEE-clean layout)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

# Downsample scatter to 2000 points for crisp plotting
step = 4
t_ms = t_burst[::step] * 1e3

# Panel 1: Clean QPSK
axes[0, 0].scatter(rx_clean.real[::step], rx_clean.imag[::step], s=6, alpha=0.5, color="tab:blue")
axes[0, 0].axhline(0, color="gray", lw=0.8)
axes[0, 0].axvline(0, color="gray", lw=0.8)
axes[0, 0].set_title(f"A) Clean QPSK + AWGN (15 dB)\nBER = {ber_clean:.5f}")
axes[0, 0].set_xlabel("In-Phase (I)")
axes[0, 0].set_ylabel("Quadrature (Q)")
axes[0, 0].set_xlim(-1.6, 1.6)
axes[0, 0].set_ylim(-1.6, 1.6)
axes[0, 0].set_aspect("equal")
axes[0, 0].grid(True, alpha=0.3)

# Panel 2: Horizon Doppler
axes[0, 1].scatter(rx_horizon.real[::step], rx_horizon.imag[::step], s=6, alpha=0.4, color="tab:red")
axes[0, 1].axhline(0, color="gray", lw=0.8)
axes[0, 1].axvline(0, color="gray", lw=0.8)
axes[0, 1].set_title(f"B) Horizon Burst (+{fd_horizon[0]/1e3:.1f} kHz)\nBER = {ber_horizon:.4f} (Spinning Ring)")
axes[0, 1].set_xlabel("In-Phase (I)")
axes[0, 1].set_ylabel("Quadrature (Q)")
axes[0, 1].set_xlim(-1.6, 1.6)
axes[0, 1].set_ylim(-1.6, 1.6)
axes[0, 1].set_aspect("equal")
axes[0, 1].grid(True, alpha=0.3)

# Panel 3: Zenith Doppler Rate (colour = time in ms!)
sc = axes[1, 0].scatter(
    rx_zenith.real[::step], rx_zenith.imag[::step],
    c=t_ms, cmap="viridis", s=8, alpha=0.7
)
axes[1, 0].axhline(0, color="gray", lw=0.8)
axes[1, 0].axvline(0, color="gray", lw=0.8)
axes[1, 0].set_title(f"C) Zenith Burst (0 Hz Start, {peak_rate_hz_s:.0f} Hz/s)\nBER = {ber_zenith:.4f} | Fails at {t_fail_ms:.1f} ms")
axes[1, 0].set_xlabel("In-Phase (I)")
axes[1, 0].set_ylabel("Quadrature (Q)")
axes[1, 0].set_xlim(-1.6, 1.6)
axes[1, 0].set_ylim(-1.6, 1.6)
axes[1, 0].set_aspect("equal")
axes[1, 0].grid(True, alpha=0.3)
cbar = fig.colorbar(sc, ax=axes[1, 0], fraction=0.046, pad=0.04)
cbar.set_label("Time after 0 Hz crossing (ms)")

# Panel 4: Trap 1 comparison
axes[1, 1].plot(t_sec, f_inst_true / 1e3, label="Correct: cumsum(fd * Ts)", color="tab:green", lw=2.5)
axes[1, 1].plot(t_sec, f_inst_bug / 1e3, label="Bug: exp(j 2pi * fd * t)", color="tab:orange", lw=2, ls="--")
axes[1, 1].axhline(0, color="black", lw=0.8)
axes[1, 1].set_title("D) Trap 1 Proof: Phase Integration vs Naive (fd * t)")
axes[1, 1].set_xlabel("Pass Elapsed Time (seconds)")
axes[1, 1].set_ylabel("Actual Instantaneous Freq (kHz)")
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.savefig("results/phase1_qpsk_doppler.png", dpi=200)
plt.show()