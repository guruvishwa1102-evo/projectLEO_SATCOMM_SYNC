import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import erfc
from skyfield.api import Loader, wgs84

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Load real ISS S-band orbit kinematics (Boilerplate)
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
PEAK_RATE_HZ_S = float(fd_spline(t_zero, 1))

# ---------------------------------------------------------
# 2. Verified Stage 1 & Stage 2 Blocks (Reused from Steps 2B/2C)
# ---------------------------------------------------------
INV_SQRT2 = 1.0 / np.sqrt(2.0)


def run_lag1_estimator(rx, tx_ref, fs):
    z = rx * np.conj(tx_ref)
    r1 = np.mean(z[1:] * np.conj(z[:-1]))
    return float((fs / (2.0 * np.pi)) * np.angle(r1))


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


def run_pll_3rd(rx, tx_ref, n_pre, bl_hz, ts_step):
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
        acc += k3 * err * ts_step
        freq += (k2 * err + acc) * ts_step
        phase += (k1 * err + freq) * ts_step
    return z_out, phi_est, freq_est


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

    # Baseline SNR from the known preamble -> chatter-free across 0 to 12 dB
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
            # Base phase variance + blind QPSK squaring-loss factor at low SNR
            R_k = (1.0 / (2.0 * snr_hat)) * (1.0 if is_pre else (1.0 + 1.0 / (2.0 * snr_hat)))

        innov = phase_detector(z, tx_ref[k], is_pre)
        S = P_pred[0, 0] + R_k
        K = P_pred[:, 0] / S

        x = x_pred + K * innov
        I_KH = I3 - np.outer(K, H[0])
        P = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * R_k

    return z_out, phi_est, freq_est


# ---------------------------------------------------------
# 3. YOUR WORKSPACE: End-to-End Handoff & Theoretical Floor
#    Fill in the 4 TODO blocks below (6 lines total)!
# ---------------------------------------------------------
def build_post_handoff_signal(
    fd_start_hz, f_hat_coarse, zenith_ramp_hz, ts_track, tx_track, awgn_track, fade_start_idx, fade_end_idx
):
    # =========================================================
    # TODO 1: STAGE 1 -> STAGE 2 FREQUENCY HANDOFF (2 lines)
    #   Formula 1: f_res_hz = fd_start_hz - f_hat_coarse
    #   Formula 2: fd_track = f_res_hz + zenith_ramp_hz
    # =========================================================
    f_res_hz = fd_start_hz - f_hat_coarse
    fd_track = f_res_hz + zenith_ramp_hz

    # =========================================================
    # TODO 2: PHASE INTEGRATION — TRAP 1 RULE (1 line)
    #   Formula: phi_track = 2 * pi * cumsum(fd_track) * ts_track
    #            (use np.pi and np.cumsum)
    # =========================================================
    phi_track = 2.0 * np.pi * np.cumsum(fd_track) * ts_track

    # =========================================================
    # TODO 3: APPLY CHANNEL + 150 ms BLOCKAGE (2 lines)
    #   Line 1: rx_track = tx_track * exp(1j * phi_track) + awgn_track
    #   Line 2: overwrite rx_track[fade_start_idx:fade_end_idx] with
    #           awgn_track[fade_start_idx:fade_end_idx]  (use =, not *=)
    # =========================================================
    rx_track = tx_track * np.exp(1j * phi_track) + awgn_track
    rx_track[fade_start_idx:fade_end_idx] = awgn_track[fade_start_idx:fade_end_idx]

    return rx_track, fd_track, phi_track


def qpsk_theory_ber(snr_lin):
    # =========================================================
    # TODO 4: THEORETICAL UNCODED QPSK BER (1 line)
    #   Formula: 0.5 * erfc(sqrt(snr_lin / 2.0))
    #            (erfc is already imported from scipy.special)
    # =========================================================
    return 0.5 * erfc(np.sqrt(snr_lin / 2.0))


# ---------------------------------------------------------
# 4. Monte Carlo Ablation Sweep: 0 to 12 dB (Boilerplate)
# ---------------------------------------------------------
def count_bit_errors(z_data, b_i, b_q):
    est_i = (z_data.real < 0).astype(int)
    est_q = (z_data.imag < 0).astype(int)
    return int(np.sum(est_i != b_i) + np.sum(est_q != b_q))


rng = np.random.default_rng(42)

# Stage 1 settings (200 kHz wide-band preamble burst, 1.28 ms)
Fs_acq = 200_000.0
Ts_acq = 1.0 / Fs_acq
N_PRE_ACQ = 256
t_acq = np.arange(N_PRE_ACQ) * Ts_acq
bits_i_acq = rng.integers(0, 2, size=N_PRE_ACQ)
bits_q_acq = rng.integers(0, 2, size=N_PRE_ACQ)
tx_pre_acq = ((1 - 2 * bits_i_acq) + 1j * (1 - 2 * bits_q_acq)) / np.sqrt(2.0)

# Stage 2 settings (4 kHz tracking slot rate, 1.10 s with 150 ms blockage)
Fs_track = 4_000.0
Ts_track = 1.0 / Fs_track
T_TOTAL = 1.10
T_PRE_TRK = 0.20
FADE_START, FADE_END = 0.50, 0.65

N_TRACK = int(T_TOTAL * Fs_track)
N_PRE_TRK = int(T_PRE_TRK * Fs_track)
fade_start_idx = int(FADE_START * Fs_track)
fade_end_idx = int(FADE_END * Fs_track)
t_track = np.arange(N_TRACK) * Ts_track
post_mask = t_track >= 0.68

# Precompute real ISS orbital ramps relative to 0 Hz crossing
fd_zero_ref = float(fd_spline(t_zero))
ramp_acq_hz = fd_spline(t_zero + t_acq) - fd_zero_ref
zenith_ramp_hz = fd_spline(t_zero + t_track) - fd_zero_ref

fd_acq_true = FD_HORIZON_HZ + ramp_acq_hz
phi_acq_base = 2.0 * np.pi * np.cumsum(fd_acq_true) * Ts_acq

snr_db_list = np.array([0, 2, 4, 6, 8, 10, 12], dtype=float)
N_TRIALS = 30

ber_theory = np.zeros(len(snr_db_list))
ber_lag1_ekf = np.zeros(len(snr_db_list))
ber_mm_pll = np.zeros(len(snr_db_list))
ber_mm_ekf = np.zeros(len(snr_db_list))

# Save one 6 dB snapshot for Panels A, B, and D
snap = {}

t_start_run = time.time()
print(f"=== End-to-End Receiver Sweep (Cold Start = +{FD_HORIZON_HZ/1e3:.2f} kHz | Ramp = {PEAK_RATE_HZ_S:.1f} Hz/s | {N_TRIALS} Trials/SNR) ===")
print(f"{'SNR (dB)':>8} | {'Theory BER':>10} | {'Lag1+EKF':>10} | {'M&M+PLL':>10} | {'M&M+EKF':>10} | {'Mean |f_res|':>12}")
print("-" * 74)

for idx, snr_db in enumerate(snr_db_list):
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_var = 1.0 / snr_lin
    noise_std = np.sqrt(noise_var / 2.0)

    errs_lag1_ekf = 0
    errs_mm_pll = 0
    errs_mm_ekf = 0
    total_bits = 0
    res_mm_abs = []

    for trial in range(N_TRIALS):
        # 1. Stage 1 blind acquisition burst (+45 kHz cold start)
        phi0 = rng.uniform(-np.pi, np.pi)
        awgn_acq = noise_std * (rng.standard_normal(N_PRE_ACQ) + 1j * rng.standard_normal(N_PRE_ACQ))
        rx_acq = tx_pre_acq * np.exp(1j * (phi_acq_base + phi0)) + awgn_acq

        f_hat_lag1 = run_lag1_estimator(rx_acq, tx_pre_acq, Fs_acq)
        f_hat_mm = run_multilag_mm(rx_acq, tx_pre_acq, Fs_acq)
        res_mm_abs.append(abs(FD_HORIZON_HZ - f_hat_mm))

        # 2. Shared random QPSK data & AWGN for Stage 2 fair comparison
        b_i = rng.integers(0, 2, size=N_TRACK)
        b_q = rng.integers(0, 2, size=N_TRACK)
        tx_track = ((1 - 2 * b_i) + 1j * (1 - 2 * b_q)) / np.sqrt(2.0)
        awgn_track = noise_std * (rng.standard_normal(N_TRACK) + 1j * rng.standard_normal(N_TRACK))

        # 3. Pipeline A: Lag-1 -> Adaptive EKF
        rx_l1, _, _ = build_post_handoff_signal(
            FD_HORIZON_HZ, f_hat_lag1, zenith_ramp_hz, Ts_track, tx_track, awgn_track, fade_start_idx, fade_end_idx
        )
        z_l1, _, _ = run_adaptive_ekf(rx_l1, tx_track, N_PRE_TRK, Ts_track, noise_var)

        # 4. Pipelines B & C: M&M -> Fixed PLL vs. M&M -> Adaptive EKF
        rx_mm, fd_mm_true, phi_mm_true = build_post_handoff_signal(
            FD_HORIZON_HZ, f_hat_mm, zenith_ramp_hz, Ts_track, tx_track, awgn_track, fade_start_idx, fade_end_idx
        )
        z_pll, phi_pll, f_pll = run_pll_3rd(rx_mm, tx_track, N_PRE_TRK, bl_hz=60.0, ts_step=Ts_track)
        z_ekf, phi_ekf, f_ekf = run_adaptive_ekf(rx_mm, tx_track, N_PRE_TRK, Ts_track, noise_var)

        # 5. Tally post-fade BER strictly after t = 0.68 s
        bi_post, bq_post = b_i[post_mask], b_q[post_mask]
        errs_lag1_ekf += count_bit_errors(z_l1[post_mask], bi_post, bq_post)
        errs_mm_pll += count_bit_errors(z_pll[post_mask], bi_post, bq_post)
        errs_mm_ekf += count_bit_errors(z_ekf[post_mask], bi_post, bq_post)
        total_bits += 2 * len(bi_post)

        if snr_db == 6.0 and trial == 0:
            snap = {
                "f_hat_mm": f_hat_mm,
                "f_res_mm": FD_HORIZON_HZ - f_hat_mm,
                "fd_true": fd_mm_true,
                "f_pll": f_pll,
                "f_ekf": f_ekf,
                "err_pll": np.degrees(np.angle(np.exp(1j * (phi_mm_true - phi_pll)))),
                "err_ekf": np.degrees(np.angle(np.exp(1j * (phi_mm_true - phi_ekf)))),
                "z_ekf_post": z_ekf[post_mask],
                "ber_snap": count_bit_errors(z_ekf[post_mask], bi_post, bq_post) / (2.0 * len(bi_post)),
            }

    ber_theory[idx] = float(qpsk_theory_ber(snr_lin))
    ber_lag1_ekf[idx] = errs_lag1_ekf / total_bits
    ber_mm_pll[idx] = errs_mm_pll / total_bits
    ber_mm_ekf[idx] = errs_mm_ekf / total_bits

    print(
        f"{snr_db:8.1f} | {ber_theory[idx]:10.5f} | {ber_lag1_ekf[idx]:10.5f} | "
        f"{ber_mm_pll[idx]:10.5f} | {ber_mm_ekf[idx]:10.5f} | {np.mean(res_mm_abs):9.2f} Hz",
        flush=True,
    )

print(f"\nCompleted in {time.time() - t_start_run:.1f} s.")

# ---------------------------------------------------------
# 5. Plot 4-Panel IEEE Ablation & Full-Receiver Summary
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), constrained_layout=True)
t_ms = t_track * 1e3

# Panel A: Live 6 dB Handoff Tracking Trace
axes[0, 0].axvspan(FADE_START * 1e3, FADE_END * 1e3, color="gray", alpha=0.22, label="150 ms Blockage")
axes[0, 0].plot(t_ms, snap["fd_true"], "k-", lw=2.2, label="True Residual Doppler")
axes[0, 0].plot(t_ms, snap["f_pll"], color="tab:red", lw=1.4, ls="--", label="M&M + Fixed 3rd-PLL")
axes[0, 0].plot(t_ms, snap["f_ekf"], color="tab:green", lw=1.9, label="M&M + Adaptive EKF")
axes[0, 0].set_title(f"A) 6 dB Handoff Trace (+{FD_HORIZON_HZ/1e3:.2f} kHz -> {snap['f_res_mm']:+.1f} Hz)")
axes[0, 0].set_xlabel("Time After Stage-1 Acquisition (ms)")
axes[0, 0].set_ylabel("Residual Frequency (Hz)")
axes[0, 0].legend(loc="lower left", fontsize=8.5)
axes[0, 0].grid(True, alpha=0.3)

# Panel B: Phase Error Through 150 ms Blockage (6 dB)
axes[0, 1].axvspan(FADE_START * 1e3, FADE_END * 1e3, color="gray", alpha=0.22)
axes[0, 1].plot(t_ms, snap["err_pll"], color="tab:red", lw=1.1, alpha=0.8, label="M&M + Fixed 3rd-PLL")
axes[0, 1].plot(t_ms, snap["err_ekf"], color="tab:green", lw=1.8, label="M&M + Adaptive EKF")
axes[0, 1].axhline(45, color="black", ls="--", lw=1.0, label="+/-45 deg QPSK Limit")
axes[0, 1].axhline(-45, color="black", ls="--", lw=1.0)
axes[0, 1].set_title("B) 6 dB Phase Error Through Blockage")
axes[0, 1].set_xlabel("Time After Stage-1 Acquisition (ms)")
axes[0, 1].set_ylabel("Phase Error (degrees)")
axes[0, 1].set_ylim(-185, 185)
axes[0, 1].legend(loc="upper left", fontsize=8.5)
axes[0, 1].grid(True, alpha=0.3)

# Panel C: Full Ablation BER vs. SNR Curve (IEEE Main Result)
plot_floor = 1e-5  # Visual floor in case 12 dB records 0 errors in 30 trials
axes[1, 0].semilogy(snr_db_list, np.maximum(ber_lag1_ekf, plot_floor), "o--", color="tab:orange", lw=1.8, ms=5, label="Lag-1 + Adaptive EKF")
axes[1, 0].semilogy(snr_db_list, np.maximum(ber_mm_pll, plot_floor), "s--", color="tab:red", lw=1.8, ms=5, label="M&M + Fixed 3rd-PLL (60 Hz)")
axes[1, 0].semilogy(snr_db_list, np.maximum(ber_mm_ekf, plot_floor), "^-", color="tab:green", lw=2.3, ms=6, label="M&M + Adaptive EKF (Full)")
axes[1, 0].semilogy(snr_db_list, np.maximum(ber_theory, plot_floor), "k:", lw=2.2, label="Theoretical QPSK Floor")
axes[1, 0].set_title(f"C) Post-Fade BER vs. SNR ({N_TRIALS} Trials/Point)")
axes[1, 0].set_xlabel("Symbol SNR, Es/N0 (dB)")
axes[1, 0].set_ylabel("Post-Fade Bit Error Rate (log)")
axes[1, 0].set_ylim(1e-5, 0.8)
axes[1, 0].legend(loc="lower left", fontsize=8.5)
axes[1, 0].grid(True, which="both", alpha=0.3)

# Panel D: Single-Shot Post-Fade QPSK Constellation (6 dB)
axes[1, 1].scatter(snap["z_ekf_post"].real, snap["z_ekf_post"].imag, s=8, alpha=0.55, color="tab:green")
axes[1, 1].axhline(0, color="gray", lw=0.8)
axes[1, 1].axvline(0, color="gray", lw=0.8)
axes[1, 1].set_title(f"D) Post-Fade Constellation at 6 dB\nSingle-Trial BER = {snap['ber_snap']:.4f}")
axes[1, 1].set_xlabel("In-Phase (I)")
axes[1, 1].set_ylabel("Quadrature (Q)")
axes[1, 1].set_xlim(-2.0, 2.0)
axes[1, 1].set_ylim(-2.0, 2.0)
axes[1, 1].set_aspect("equal")
axes[1, 1].grid(True, alpha=0.3)

plt.savefig("results/phase2_full_receiver_ber.png", dpi=200)
plt.show()