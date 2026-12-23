import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from skyfield.api import Loader, wgs84

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Load exact ISS S-band zenith kinematics (Boilerplate)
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
# 2. Harsh NTN Signal: 6 dB SNR + 30 Hz CFO + 150 ms Fade
# ---------------------------------------------------------
rng = np.random.default_rng(42)
Fs = 4_000.0            # 5G NR slot/pilot tracking rate (0.25 ms step)
Ts = 1.0 / Fs
T_total = 1.20
T_pre = 0.20
FADE_START, FADE_END = 0.50, 0.65

N_total = int(T_total * Fs)
N_pre = int(T_pre * Fs)
t_burst = np.arange(N_total) * Ts

bits_i = rng.integers(0, 2, size=N_total)
bits_q = rng.integers(0, 2, size=N_total)
tx_syms = ((1 - 2 * bits_i) + 1j * (1 - 2 * bits_q)) / np.sqrt(2.0)

INIT_CFO_HZ = 30.0
fd_true = fd_spline(t_zero + t_burst) + INIT_CFO_HZ
phi_true = 2.0 * np.pi * np.cumsum(fd_true) * Ts

SNR_DB = 6.0
noise_var = 1.0 / (10.0 ** (SNR_DB / 10.0))
noise_std = np.sqrt(noise_var / 2.0)
awgn = noise_std * (rng.standard_normal(N_total) + 1j * rng.standard_normal(N_total))

rx_signal = tx_syms * np.exp(1j * phi_true) + awgn
start_idx = int(FADE_START * Fs)
end_idx = int(FADE_END * Fs)
rx_signal[start_idx:end_idx] = awgn[start_idx:end_idx]

# ---------------------------------------------------------
# 3. Phase Detector & Baseline 3rd-Order PLL (Boilerplate)
# ---------------------------------------------------------
INV_SQRT2 = 1.0 / np.sqrt(2.0)


def phase_detector(z, ref_sym, is_preamble):
    if is_preamble:
        return np.angle(z * np.conj(ref_sym))
    s_hat = ((1.0 if z.real >= 0.0 else -1.0) + 1j * (1.0 if z.imag >= 0.0 else -1.0)) * INV_SQRT2
    return np.angle(z * np.conj(s_hat))


def run_pll_3rd(rx, tx_ref, n_pre, bl_hz, ts):
    w0 = bl_hz * (6.0 / 5.0)
    k1, k2, k3 = 2.0 * w0, 2.0 * (w0 ** 2), w0 ** 3
    n = len(rx)
    phi_est, freq_est = np.zeros(n), np.zeros(n)
    z_out = np.zeros(n, dtype=np.complex128)
    phase, freq, acc = 0.0, 0.0, 0.0
    for k in range(n):
        z = rx[k] * np.exp(-1j * phase)
        z_out[k], phi_est[k], freq_est[k] = z, phase, freq / (2.0 * np.pi)
        err = phase_detector(z, tx_ref[k], k < n_pre)
        acc += k3 * err * ts
        freq += (k2 * err + acc) * ts
        phase += (k1 * err + freq) * ts
    return z_out, phi_est, freq_est


# ---------------------------------------------------------
# 4. YOUR WORKSPACE: Adaptive 3-State EKF
#    Fill in the 4 TODO blocks below!
# ---------------------------------------------------------
def run_adaptive_ekf(rx, tx_ref, n_pre, ts, known_noise_var):
    n = len(rx)
    phi_est = np.zeros(n)
    freq_est = np.zeros(n)
    k_phi_hist = np.zeros(n)
    z_out = np.zeros(n, dtype=np.complex128)

    # Initial state x = [phase, omega, omega_dot] and large initial uncertainty P
    x = np.zeros(3)
    P = np.diag([np.pi ** 2, (2.0 * np.pi * 100.0) ** 2, (2.0 * np.pi * 1500.0) ** 2])

    # Physics transition matrix F (projects angle, speed, acceleration 1 step ahead)
    F = np.array([
        [1.0, ts, 0.5 * (ts ** 2)],
        [0.0, 1.0, ts],
        [0.0, 0.0, 1.0],
    ])
    H = np.array([[1.0, 0.0, 0.0]])
    I3 = np.eye(3)

    # Process noise Q (allows Doppler rate to curve slowly across the pass)
    S_j = 500.0
    Q = S_j * np.array([
        [(ts ** 5) / 20.0, (ts ** 4) / 8.0, (ts ** 3) / 6.0],
        [(ts ** 4) / 8.0,  (ts ** 3) / 3.0, (ts ** 2) / 2.0],
        [(ts ** 3) / 6.0,  (ts ** 2) / 2.0, ts],
    ])

    # Running average of received signal power (used to detect blockages live)
    p_avg = 1.0 + known_noise_var
    alpha_pwr = 0.04

    for k in range(n):
        # =========================================================
        # TODO 1: PREDICT STEP (2 lines)
        #   Formula 1: x_pred = F * x          (use @ for matrix multiply)
        #   Formula 2: P_pred = F * P * F^T + Q (use @ and F.T)
        # =========================================================
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        # Derotate incoming symbol using predicted phase x_pred[0]
        z = rx[k] * np.exp(-1j * x_pred[0])
        z_out[k] = z
        phi_est[k] = x_pred[0]
        freq_est[k] = x_pred[1] / (2.0 * np.pi)

        # Estimate live SNR from incoming signal power
        p_avg = (1.0 - alpha_pwr) * p_avg + alpha_pwr * (abs(rx[k]) ** 2)
        snr_hat = max((p_avg - known_noise_var) / known_noise_var, 1e-4)

        # =========================================================
        # TODO 2: ADAPTIVE MEASUREMENT NOISE R_k (if / else)
        #   - If snr_hat < 0.5 (building blockage detected!):
        #       set R_k = 1e6  (forces Kalman gain -> 0 so filter coasts!)
        #   - Else (normal signal):
        #       set R_k = 1.0 / (2.0 * snr_hat)
        # =========================================================
        R_k = 1e6 if snr_hat < 0.5 else 1.0 / (2.0 * snr_hat)

        # Measure phase error (innovation)
        innov = phase_detector(z, tx_ref[k], k < n_pre)

        # =========================================================
        # TODO 3: KALMAN GAIN K (2 lines)
        #   Formula 1: S = P_pred[0, 0] + R_k     (total phase uncertainty)
        #   Formula 2: K = P_pred[:, 0] / S       (3-element adaptive gain vector)
        # =========================================================
        S = P_pred[0, 0] + R_k
        K = P_pred[:, 0] / S
        
        k_phi_hist[k] = K[0]

        # =========================================================
        # TODO 4: STATE UPDATE (1 line)
        #   Formula: x = x_pred + K * innov
        # =========================================================
        x = x_pred + K * innov

        # Stabilized Joseph-form covariance update (kept pre-filled for safety)
        I_KH = I3 - np.outer(K, H[0])
        P = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * R_k

    return z_out, phi_est, freq_est, k_phi_hist


# ---------------------------------------------------------
# 5. Run Comparison & Plot (Boilerplate)
# ---------------------------------------------------------
def compute_ber(z_data, b_i, b_q):
    est_i = (z_data.real < 0).astype(int)
    est_q = (z_data.imag < 0).astype(int)
    return 0.5 * (np.mean(est_i != b_i) + np.mean(est_q != b_q))


z_pll, phi_pll, f_pll = run_pll_3rd(rx_signal, tx_syms, N_pre, bl_hz=60.0, ts=Ts)
z_ekf, phi_ekf, f_ekf, k_phi = run_adaptive_ekf(rx_signal, tx_syms, N_pre, Ts, noise_var)

# Measure BER strictly AFTER the blockage ends (t >= 0.68 s)
post_mask = t_burst >= 0.68
z_ideal = rx_signal * np.exp(-1j * phi_true)

ber_ideal = compute_ber(z_ideal[post_mask], bits_i[post_mask], bits_q[post_mask])
ber_pll = compute_ber(z_pll[post_mask], bits_i[post_mask], bits_q[post_mask])
ber_ekf = compute_ber(z_ekf[post_mask], bits_i[post_mask], bits_q[post_mask])

err_pll = np.degrees(np.angle(np.exp(1j * (phi_true - phi_pll))))
err_ekf = np.degrees(np.angle(np.exp(1j * (phi_true - phi_ekf))))

print(f"=== Post-Blockage Results (SNR = {SNR_DB:.1f} dB | CFO = +{INIT_CFO_HZ:.0f} Hz) ===")
print(f"[Ideal Perfect Sync]   Post-Fade BER = {ber_ideal:.5f} (Theoretical Floor)")
print(f"[Fixed 3rd-Order PLL]  Post-Fade BER = {ber_pll:.5f}")
print(f"[Your Adaptive EKF]    Post-Fade BER = {ber_ekf:.5f}")

fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
t_ms = t_burst * 1e3

axes[0, 0].axvspan(FADE_START * 1e3, FADE_END * 1e3, color="gray", alpha=0.22, label="150 ms Blockage")
axes[0, 0].plot(t_ms, fd_true, "k-", lw=2.2, label="True ISS Doppler")
axes[0, 0].plot(t_ms, f_pll, color="tab:red", lw=1.5, ls="--", label="Fixed 3rd-PLL (60 Hz)")
axes[0, 0].plot(t_ms, f_ekf, color="tab:green", lw=1.8, label="Your Adaptive EKF")
axes[0, 0].set_title("A) Frequency Tracking Through Blockage")
axes[0, 0].set_xlabel("Time (ms)")
axes[0, 0].set_ylabel("Frequency (Hz)")
axes[0, 0].legend(loc="lower left", fontsize=8.5)
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].axvspan(FADE_START * 1e3, FADE_END * 1e3, color="gray", alpha=0.22)
axes[0, 1].plot(t_ms, err_pll, color="tab:red", lw=1.2, alpha=0.8, label="Fixed 3rd-PLL")
axes[0, 1].plot(t_ms, err_ekf, color="tab:green", lw=1.8, label="Your Adaptive EKF")
axes[0, 1].axhline(45, color="black", ls="--", lw=1.0, label="+/-45 deg Limit")
axes[0, 1].axhline(-45, color="black", ls="--", lw=1.0)
axes[0, 1].set_title("B) Phase Error: Coasting Through Shadow")
axes[0, 1].set_xlabel("Time (ms)")
axes[0, 1].set_ylabel("Phase Error (degrees)")
axes[0, 1].set_ylim(-185, 185)
axes[0, 1].legend(loc="upper right", fontsize=8.5)
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].axvspan(FADE_START * 1e3, FADE_END * 1e3, color="gray", alpha=0.22, label="Coast (K -> 0)")
axes[1, 0].semilogy(t_ms, np.maximum(k_phi, 1e-6), color="tab:blue", lw=2.0, label="Adaptive Gain K_phi")
axes[1, 0].set_title("C) Your EKF Self-Tuning Gain")
axes[1, 0].set_xlabel("Time (ms)")
axes[1, 0].set_ylabel("Kalman Phase Gain (log)")
axes[1, 0].legend(loc="lower left", fontsize=8.5)
axes[1, 0].grid(True, which="both", alpha=0.3)

axes[1, 1].scatter(z_ekf[post_mask].real, z_ekf[post_mask].imag, s=8, alpha=0.55, color="tab:green")
axes[1, 1].axhline(0, color="gray", lw=0.8)
axes[1, 1].axvline(0, color="gray", lw=0.8)
axes[1, 1].set_title(f"D) Your EKF Post-Fade Constellation\nEKF BER = {ber_ekf:.4f} vs Ideal = {ber_ideal:.4f}")
axes[1, 1].set_xlabel("In-Phase (I)")
axes[1, 1].set_ylabel("Quadrature (Q)")
axes[1, 1].set_xlim(-2.0, 2.0)
axes[1, 1].set_ylim(-2.0, 2.0)
axes[1, 1].set_aspect("equal")
axes[1, 1].grid(True, alpha=0.3)

plt.savefig("results/phase2_ekf_showdown.png", dpi=200)
plt.show()