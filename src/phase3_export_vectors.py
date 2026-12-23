import csv
import os
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from skyfield.api import Loader, wgs84

os.makedirs("data", exist_ok=True)

# ---------------------------------------------------------
# 1. Load ISS S-band kinematics (Boilerplate)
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

t_rise, _, t_set = best_pass
duration_sec = int(round((t_set.tt - t_rise.tt) * 86400.0))
t_sec = np.arange(0, duration_sec + 1, 1.0)
t_array = ts.tt_jd(t_rise.tt + t_sec / 86400.0)

diff = (sat - ground).at(t_array)
_, _, _, _, _, range_rate = diff.frame_latlon_and_rates(ground)
fd_s_hz = -(range_rate.km_per_s / C_KM_S) * F_S_BAND

fd_spline = CubicSpline(t_sec, fd_s_hz)
t_zero = brentq(fd_spline, t_sec[0], t_sec[-1])
FD_HORIZON_HZ = float(fd_s_hz[0])

# ---------------------------------------------------------
# 2. Golden Reference Algorithms (Python float64)
# ---------------------------------------------------------
INV_SQRT2 = 1.0 / np.sqrt(2.0)


def run_multilag_mm(rx, tx_ref, fs):
    z = rx * np.conj(tx_ref)
    n = len(z)
    M = n // 2
    m_idx = np.arange(1, M + 1, dtype=np.float64)
    denom = M * (4.0 * (M ** 2) - 6.0 * M * n + 3.0 * (n ** 2) - 1.0)
    w = 3.0 * ((n - m_idx) * (n - m_idx + 1.0) - M * (n - M)) / denom

    R = np.zeros(M + 1, dtype=np.complex128)
    R[0] = 1.0 + 0.0j
    for m in range(1, M + 1):
        R[m] = np.mean(z[m:] * np.conj(z[:-m]))

    delta_theta = np.angle(R[1:] * np.conj(R[:-1]))
    return float((fs / (2.0 * np.pi)) * np.sum(w * delta_theta))


def phase_detector(z, ref_sym, is_preamble):
    if is_preamble:
        return np.angle(z * np.conj(ref_sym))
    s_hat = ((1.0 if z.real >= 0.0 else -1.0) + 1j * (1.0 if z.imag >= 0.0 else -1.0)) * INV_SQRT2
    return np.angle(z * np.conj(s_hat))


def run_adaptive_ekf(rx, tx_ref, n_pre, ts_step, known_noise_var):
    n = len(rx)
    phi_est = np.zeros(n)
    freq_est = np.zeros(n)
    z_out = np.zeros(n, dtype=np.complex128)

    x = np.zeros(3)
    P = np.diag([np.pi ** 2, (2.0 * np.pi * 100.0) ** 2, (2.0 * np.pi * 1500.0) ** 2])

    F = np.array([
        [1.0, ts_step, 0.5 * (ts_step ** 2)],
        [0.0, 1.0, ts_step],
        [0.0, 0.0, 1.0],
    ])
    H = np.array([[1.0, 0.0, 0.0]])
    I3 = np.eye(3)

    S_j = 500.0
    Q = S_j * np.array([
        [(ts_step ** 5) / 20.0, (ts_step ** 4) / 8.0, (ts_step ** 3) / 6.0],
        [(ts_step ** 4) / 8.0,  (ts_step ** 3) / 3.0, (ts_step ** 2) / 2.0],
        [(ts_step ** 3) / 6.0,  (ts_step ** 2) / 2.0, ts_step],
    ])

    p_pre = float(np.mean(np.abs(rx[:n_pre]) ** 2))
    snr_ref = max((p_pre - known_noise_var) / known_noise_var, 0.2)
    p_avg = p_pre
    alpha_pwr = 0.04
    in_fade = False

    for k in range(n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        z = rx[k] * np.exp(-1j * x_pred[0])
        z_out[k] = z
        phi_est[k] = x_pred[0]
        freq_est[k] = x_pred[1] / (2.0 * np.pi)

        p_avg = (1.0 - alpha_pwr) * p_avg + alpha_pwr * (abs(rx[k]) ** 2)
        snr_hat = max((p_avg - known_noise_var) / known_noise_var, 1e-4)

        if not in_fade and snr_hat < 0.30 * snr_ref:
            in_fade = True
        elif in_fade and snr_hat > 0.60 * snr_ref:
            in_fade = False

        is_pre = k < n_pre
        if in_fade:
            R_k = 1e6
        else:
            R_k = (1.0 / (2.0 * snr_hat)) * (1.0 if is_pre else (1.0 + 1.0 / (2.0 * snr_hat)))

        innov = phase_detector(z, tx_ref[k], is_pre)
        S = P_pred[0, 0] + R_k
        K = P_pred[:, 0] / S

        x = x_pred + K * innov
        I_KH = I3 - np.outer(K, H[0])
        P = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * R_k

    return z_out, phi_est, freq_est


# ---------------------------------------------------------
# 3. Generate One Deterministic 6 dB Test Case
# ---------------------------------------------------------
rng = np.random.default_rng(42)
SNR_DB = 6.0
snr_lin = 10.0 ** (SNR_DB / 10.0)
noise_var = 1.0 / snr_lin
noise_std = np.sqrt(noise_var / 2.0)

# Stage 1 acquisition burst (256 samples @ 200 kHz)
Fs_acq = 200_000.0
Ts_acq = 1.0 / Fs_acq
N_PRE_ACQ = 256
t_acq = np.arange(N_PRE_ACQ) * Ts_acq
b_i_acq = rng.integers(0, 2, size=N_PRE_ACQ)
b_q_acq = rng.integers(0, 2, size=N_PRE_ACQ)
tx_acq = ((1 - 2 * b_i_acq) + 1j * (1 - 2 * b_q_acq)) / np.sqrt(2.0)

fd_zero_ref = float(fd_spline(t_zero))
fd_acq_true = FD_HORIZON_HZ + (fd_spline(t_zero + t_acq) - fd_zero_ref)
phi_acq = 2.0 * np.pi * np.cumsum(fd_acq_true) * Ts_acq + rng.uniform(-np.pi, np.pi)
rx_acq = tx_acq * np.exp(1j * phi_acq) + noise_std * (rng.standard_normal(N_PRE_ACQ) + 1j * rng.standard_normal(N_PRE_ACQ))

f_hat_mm = run_multilag_mm(rx_acq, tx_acq, Fs_acq)
f_res_hz = FD_HORIZON_HZ - f_hat_mm

# Stage 2 tracking burst (4400 samples @ 4 kHz, 150 ms blockage)
Fs_track = 4_000.0
Ts_track = 1.0 / Fs_track
N_TRACK = int(1.10 * Fs_track)
N_PRE_TRK = int(0.20 * Fs_track)
fade_start_idx = int(0.50 * Fs_track)
fade_end_idx = int(0.65 * Fs_track)
t_track = np.arange(N_TRACK) * Ts_track
post_mask = t_track >= 0.68

b_i = rng.integers(0, 2, size=N_TRACK)
b_q = rng.integers(0, 2, size=N_TRACK)
tx_track = ((1 - 2 * b_i) + 1j * (1 - 2 * b_q)) / np.sqrt(2.0)
awgn_track = noise_std * (rng.standard_normal(N_TRACK) + 1j * rng.standard_normal(N_TRACK))

fd_track = f_res_hz + (fd_spline(t_zero + t_track) - fd_zero_ref)
phi_track = 2.0 * np.pi * np.cumsum(fd_track) * Ts_track
rx_track = tx_track * np.exp(1j * phi_track) + awgn_track
rx_track[fade_start_idx:fade_end_idx] = awgn_track[fade_start_idx:fade_end_idx]

z_ekf, phi_ekf, freq_ekf = run_adaptive_ekf(rx_track, tx_track, N_PRE_TRK, Ts_track, noise_var)

# ---------------------------------------------------------
# 4. YOUR WORKSPACE: Golden Verification Metrics (2 TODOs)
# ---------------------------------------------------------
# TODO 1: Compute post-fade BER on z_ekf[post_mask] against b_i[post_mask] & b_q[post_mask]
#   Hint: est_i = (z_ekf[post_mask].real < 0).astype(int)
#         est_q = (z_ekf[post_mask].imag < 0).astype(int)
#         ber_golden = 0.5 * (np.mean(est_i != b_i[post_mask]) + np.mean(est_q != b_q[post_mask]))
est_i = (z_ekf[post_mask].real < 0).astype(int)
est_q = (z_ekf[post_mask].imag < 0).astype(int)
ber_golden = 0.5 * (np.mean(est_i != b_i[post_mask]) + np.mean(est_q != b_q[post_mask]))

# TODO 2: Compute wrapped post-fade RMS phase error in degrees
#   Hint: err_deg = np.degrees(np.angle(np.exp(1j * (phi_track[post_mask] - phi_ekf[post_mask]))))
#         rms_phase_deg = np.sqrt(np.mean(err_deg ** 2))
err_deg = np.degrees(np.angle(np.exp(1j * (phi_track[post_mask] - phi_ekf[post_mask]))))
rms_phase_deg = np.sqrt(np.mean(err_deg ** 2))

# ---------------------------------------------------------
# 5. Write CSV Files for C Testbench (Boilerplate)
# ---------------------------------------------------------
with open("data/golden_acq_input.csv", "w", newline="") as f:
    w = csv.writer(f)
    for k in range(N_PRE_ACQ):
        w.writerow([f"{rx_acq[k].real:.10f}", f"{rx_acq[k].imag:.10f}", f"{tx_acq[k].real:.10f}", f"{tx_acq[k].imag:.10f}"])

with open("data/golden_ekf_input.csv", "w", newline="") as f:
    w = csv.writer(f)
    for k in range(N_TRACK):
        w.writerow([
            f"{rx_track[k].real:.10f}",
            f"{rx_track[k].imag:.10f}",
            f"{tx_track[k].real:.10f}",
            f"{tx_track[k].imag:.10f}",
            1 if k < N_PRE_TRK else 0,
            int(b_i[k]),
            int(b_q[k]),
        ])

with open("data/golden_ekf_ref.csv", "w", newline="") as f:
    w = csv.writer(f)
    for k in range(N_TRACK):
        w.writerow([f"{phi_track[k]:.10f}", f"{phi_ekf[k]:.10f}", f"{freq_ekf[k]:.10f}"])

print("=== Phase 3A: Golden Test Vectors Exported ===")
print(f"Noise Variance (6 dB)   : {noise_var:.6f}")
print(f"True Horizon Shift      : {FD_HORIZON_HZ:.2f} Hz")
print(f"Golden M&M Estimate     : {f_hat_mm:.2f} Hz (Residual = {f_res_hz:+.2f} Hz)")
print(f"Golden EKF Post-Fade BER: {ber_golden:.5f}")
print(f"Golden RMS Phase Error  : {rms_phase_deg:.3f} deg")
print("Saved: data/golden_acq_input.csv, data/golden_ekf_input.csv, data/golden_ekf_ref.csv")