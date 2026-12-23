import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from skyfield.api import Loader, wgs84

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Load exact ISS S-band zenith kinematics from Step 1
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

fd_spline = CubicSpline(t_sec, fd_s_hz)
t_zero = brentq(fd_spline, t_sec[0], t_sec[-1])
peak_rate_hz_s = float(fd_spline(t_zero, 1))

# ---------------------------------------------------------
# 2. Generate 1.0-second Zenith QPSK Burst (Fs = 50 kHz)
#    First 200 ms = known preamble (data-aided acquisition)
#    Next  800 ms = blind QPSK payload (decision-directed)
# ---------------------------------------------------------
rng = np.random.default_rng(42)
Fs = 50_000.0
Ts = 1.0 / Fs
T_total = 1.0
T_pre = 0.20

N_total = int(T_total * Fs)
N_pre = int(T_pre * Fs)
t_burst = np.arange(N_total) * Ts

bits_i = rng.integers(0, 2, size=N_total)
bits_q = rng.integers(0, 2, size=N_total)
tx_syms = ((1 - 2 * bits_i) + 1j * (1 - 2 * bits_q)) / np.sqrt(2.0)

# Exact time-varying Doppler phase at zenith (starting at 0 Hz)
fd_true = fd_spline(t_zero + t_burst)
phi_true = 2.0 * np.pi * np.cumsum(fd_true) * Ts

SNR_DB = 10.0
noise_std = np.sqrt(1.0 / (2.0 * (10.0 ** (SNR_DB / 10.0))))
awgn = noise_std * (rng.standard_normal(N_total) + 1j * rng.standard_normal(N_total))
rx_signal = tx_syms * np.exp(1j * phi_true) + awgn
start_idx=int(0.50*Fs)
end_idx=int(0.65*Fs)
rx_signal[start_idx:end_idx] = awgn[start_idx:end_idx]  # Simulate a deep fade (15 dB) during the zenith pass
# ---------------------------------------------------------
# 3. Build 2nd-Order and 3rd-Order Costas PLLs From Scratch
# ---------------------------------------------------------
INV_SQRT2 = 1.0 / np.sqrt(2.0)


def phase_detector(z, ref_sym, is_preamble):
    """Data-aided during preamble (+/-180 deg), QPSK slicer during data (+/-45 deg)."""
    if is_preamble:
        return np.angle(z * np.conj(ref_sym))
    s_hat = ((1.0 if z.real >= 0.0 else -1.0) + 1j * (1.0 if z.imag >= 0.0 else -1.0)) * INV_SQRT2
    return np.angle(z * np.conj(s_hat))


def run_pll_2nd(rx, tx_ref, n_pre, bl_hz, ts):
    """Standard 2nd-Order Type-2 Costas PLL (zeta = 0.707)."""
    zeta = 0.70710678
    wn = bl_hz / (0.5 * (zeta + 1.0 / (4.0 * zeta)))  # B_L = 0.5303 * wn
    k1 = 2.0 * zeta * wn
    k2 = wn ** 2

    n = len(rx)
    phi_est = np.zeros(n)
    freq_est_hz = np.zeros(n)
    z_out = np.zeros(n, dtype=np.complex128)

    phase, freq = 0.0, 0.0
    for k in range(n):
        z = rx[k] * np.exp(-1j * phase)
        z_out[k] = z
        phi_est[k] = phase
        freq_est_hz[k] = freq / (2.0 * np.pi)

        err = phase_detector(z, tx_ref[k], k < n_pre)
        freq += k2 * err * ts
        phase += (k1 * err + freq) * ts

    return z_out, phi_est, freq_est_hz


def run_pll_3rd(rx, tx_ref, n_pre, bl_hz, ts):
    """3rd-Order Type-3 Butterworth Costas PLL (zero steady-state ramp lag)."""
    w0 = bl_hz * (6.0 / 5.0)  # Exact Butterworth noise bandwidth: B_L = (5/6) * w0
    k1 = 2.0 * w0
    k2 = 2.0 * (w0 ** 2)
    k3 = w0 ** 3

    n = len(rx)
    phi_est = np.zeros(n)
    freq_est_hz = np.zeros(n)
    rate_est_hz_s = np.zeros(n)
    z_out = np.zeros(n, dtype=np.complex128)

    phase, freq, acc = 0.0, 0.0, 0.0
    for k in range(n):
        z = rx[k] * np.exp(-1j * phase)
        z_out[k] = z
        phi_est[k] = phase
        freq_est_hz[k] = freq / (2.0 * np.pi)
        rate_est_hz_s[k] = acc / (2.0 * np.pi)

        err = phase_detector(z, tx_ref[k], k < n_pre)
        acc += k3 * err * ts
        freq += (k2 * err + acc) * ts
        phase += (k1 * err + freq) * ts

    return z_out, phi_est, freq_est_hz, rate_est_hz_s


def compute_ber(z_data, b_i, b_q):
    est_i = (z_data.real < 0).astype(int)
    est_q = (z_data.imag < 0).astype(int)
    return 0.5 * (np.mean(est_i != b_i) + np.mean(est_q != b_q))


# Run the head-to-head showdown at identical B_L = 45 Hz
BL_HZ = 60.0
z2, phi2, f2 = run_pll_2nd(rx_signal, tx_syms, N_pre, BL_HZ, Ts)
z3, phi3, f3, rate3 = run_pll_3rd(rx_signal, tx_syms, N_pre, BL_HZ, Ts)

# Evaluate metrics strictly on the blind QPSK data segment (200 ms -> 1000 ms)
ber_2nd = compute_ber(z2[N_pre:], bits_i[N_pre:], bits_q[N_pre:])
ber_3rd = compute_ber(z3[N_pre:], bits_i[N_pre:], bits_q[N_pre:])

# Wrapped phase error in degrees
err_deg_2 = np.degrees(np.angle(np.exp(1j * (phi_true - phi2))))
err_deg_3 = np.degrees(np.angle(np.exp(1j * (phi_true - phi3))))

rms_f_err_2 = np.sqrt(np.mean((fd_true[N_pre:] - f2[N_pre:]) ** 2))
rms_f_err_3 = np.sqrt(np.mean((fd_true[N_pre:] - f3[N_pre:]) ** 2))
rms_p_err_3 = np.sqrt(np.mean(err_deg_3[N_pre:] ** 2))

print(f"=== Zenith Showdown (Rate = {peak_rate_hz_s:.1f} Hz/s | B_L = {BL_HZ:.0f} Hz | SNR = {SNR_DB:.0f} dB) ===")
print(f"[2nd-Order PLL] Data BER = {ber_2nd:.5f} | RMS Freq Error = {rms_f_err_2:.2f} Hz")
print(f"[3rd-Order PLL] Data BER = {ber_3rd:.5f} | RMS Freq Error = {rms_f_err_3:.2f} Hz | RMS Phase Error = {rms_p_err_3:.2f} deg")
print(f"[3rd-Order PLL] Learned Doppler Rate at t=0.8s: {rate3[int(0.8*Fs)]:.1f} Hz/s (True: {peak_rate_hz_s:.1f} Hz/s)")

# ---------------------------------------------------------
# 4. Plot 4-Panel Showdown (clean, unclipped titles)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
step = 20  # Downsample for crisp plotting

# Panel A: Frequency Tracking
axes[0, 0].plot(t_burst[::step] * 1e3, fd_true[::step], "k-", lw=2.5, label="True ISS Doppler")
axes[0, 0].plot(t_burst[::step] * 1e3, f2[::step], color="tab:red", lw=1.8, ls="--", label="2nd-Order PLL")
axes[0, 0].plot(t_burst[::step] * 1e3, f3[::step], color="tab:green", lw=1.8, label="3rd-Order PLL")
axes[0, 0].axvline(T_pre * 1e3, color="gray", ls=":", lw=1.5, label="Blind Data Start")
axes[0, 0].set_title("A) Frequency Tracking Through Zenith")
axes[0, 0].set_xlabel("Time (ms)")
axes[0, 0].set_ylabel("Frequency (Hz)")
axes[0, 0].legend(loc="lower left")
axes[0, 0].grid(True, alpha=0.3)

# Panel B: Phase Error (showing the +/-45 deg slip cliff)
axes[0, 1].plot(t_burst[::step] * 1e3, err_deg_2[::step], color="tab:red", lw=1.2, alpha=0.85, label="2nd-Order PLL")
axes[0, 1].plot(t_burst[::step] * 1e3, err_deg_3[::step], color="tab:green", lw=1.8, label="3rd-Order PLL")
axes[0, 1].axhline(45, color="black", ls="--", lw=1.0, label="+/-45 deg QPSK Limit")
axes[0, 1].axhline(-45, color="black", ls="--", lw=1.0)
axes[0, 1].axvline(T_pre * 1e3, color="gray", ls=":", lw=1.5)
axes[0, 1].set_title("B) Phase Tracking Error (2nd-Order Slips)")
axes[0, 1].set_xlabel("Time (ms)")
axes[0, 1].set_ylabel("Phase Error (degrees)")
axes[0, 1].set_ylim(-185, 185)
axes[0, 1].legend(loc="upper right")
axes[0, 1].grid(True, alpha=0.3)

# Panel C: 2nd-Order Recovered Constellation (Blind Data Only)
axes[1, 0].scatter(z2[N_pre::step].real, z2[N_pre::step].imag, s=6, alpha=0.45, color="tab:red")
axes[1, 0].axhline(0, color="gray", lw=0.8)
axes[1, 0].axvline(0, color="gray", lw=0.8)
axes[1, 0].set_title(f"C) 2nd-Order PLL Data Constellation\nBER = {ber_2nd:.5f} (Loss of Lock)")
axes[1, 0].set_xlabel("In-Phase (I)")
axes[1, 0].set_ylabel("Quadrature (Q)")
axes[1, 0].set_xlim(-1.6, 1.6)
axes[1, 0].set_ylim(-1.6, 1.6)
axes[1, 0].set_aspect("equal")
axes[1, 0].grid(True, alpha=0.3)

# Panel D: 3rd-Order Recovered Constellation (Blind Data Only)
axes[1, 1].scatter(z3[N_pre::step].real, z3[N_pre::step].imag, s=6, alpha=0.5, color="tab:green")
axes[1, 1].axhline(0, color="gray", lw=0.8)
axes[1, 1].axvline(0, color="gray", lw=0.8)
axes[1, 1].set_title(f"D) 3rd-Order PLL Data Constellation\nBER = {ber_3rd:.5f} (Tight Lock)")
axes[1, 1].set_xlabel("In-Phase (I)")
axes[1, 1].set_ylabel("Quadrature (Q)")
axes[1, 1].set_xlim(-1.6, 1.6)
axes[1, 1].set_ylim(-1.6, 1.6)
axes[1, 1].set_aspect("equal")
axes[1, 1].grid(True, alpha=0.3)

plt.savefig("results/phase2_pll_showdown.png", dpi=200)
plt.show()