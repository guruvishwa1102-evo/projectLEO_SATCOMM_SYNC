import os
import numpy as np
import matplotlib.pyplot as plt
from skyfield.api import Loader, wgs84

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Pull real ISS S-band horizon Doppler shift (Boilerplate)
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

t_rise, _, _ = best_pass
diff_rise = (sat - ground).at(t_rise)
_, _, _, _, _, range_rate = diff_rise.frame_latlon_and_rates(ground)
FD_TRUE_HZ = float(-(range_rate.km_per_s / C_KM_S) * F_S_BAND)

# ---------------------------------------------------------
# 2. YOUR WORKSPACE: Estimators & CRLB
#    Fill in the 4 TODO blocks below!
# ---------------------------------------------------------
def strip_preamble(rx, tx_ref):
    # =========================================================
    # TODO 1: REMOVE KNOWN QPSK DATA (1 line)
    #   Formula: z = rx * conj(tx_ref)   (use np.conj)
    # =========================================================
    z = rx*np.conj(tx_ref)
    return z


def run_lag1_estimator(rx, tx_ref, fs):
    z = strip_preamble(rx, tx_ref)
    # =========================================================
    # TODO 2: SINGLE-LAG (m=1) FREQUENCY ESTIMATOR (2 lines)
    #   Formula 1: r1 = mean(z[1:] * conj(z[:-1]))
    #   Formula 2: f_est = (fs / (2 * pi)) * angle(r1)
    #              (use np.mean, np.conj, np.pi, np.angle)
    # =========================================================
    r1 = np.mean(z[1:] * np.conj(z[:-1]))
    f_est = (fs / (2 * np.pi)) * np.angle(r1)
    return float(f_est)


def run_multilag_mm(rx, tx_ref, fs):
    z = strip_preamble(rx, tx_ref)
    n = len(z)
    M = n // 2  # Optimal lag span for Mengali & Morelli

    # Pre-computed optimal M&M weights (sum to 1.0)
    m_idx = np.arange(1, M + 1, dtype=np.float64)
    denom = M * (4.0 * (M ** 2) - 6.0 * M * n + 3.0 * (n ** 2) - 1.0)
    w = 3.0 * ((n - m_idx) * (n - m_idx + 1.0) - M * (n - M)) / denom

    # R[0] = 1.0 is the zero-lag phase reference
    R = np.zeros(M + 1, dtype=np.complex128)
    R[0] = 1.0 + 0.0j

    # =========================================================
    # TODO 3: MULTI-LAG AUTOCORRELATION & WEIGHTED SUM (3 lines)
    #   Inside the loop:
    #     R[m] = mean(z[m:] * conj(z[:-m]))
    #   After the loop:
    #     delta_theta = angle(R[1:] * conj(R[:-1]))
    #     f_est = (fs / (2 * pi)) * sum(w * delta_theta)
    # =========================================================
    for m in range(1, M + 1):
        R[m] = np.mean(z[m:] * np.conj(z[:-m]))

    delta_theta = np.angle(R[1:] * np.conj(R[:-1]))
    f_est = (fs / (2 * np.pi)) * np.sum(w * delta_theta)
    return float(f_est)


def compute_crlb_rmse(snr_lin, n, fs):
    # =========================================================
    # TODO 4: CRAMER-RAO LOWER BOUND RMSE IN HZ (2 lines)
    #   Formula 1: crlb_var = (3 * fs^2) / (2 * pi^2 * snr_lin * n * (n^2 - 1))
    #   Formula 2: return sqrt(crlb_var)   (use np.sqrt)
    # =========================================================
    crlb_var = (3 * fs**2) / (2 * np.pi**2 * snr_lin * n * (n**2 - 1))
    return np.sqrt(crlb_var)


# ---------------------------------------------------------
# 3. Monte Carlo Benchmark Across SNR (Boilerplate)
# ---------------------------------------------------------
rng = np.random.default_rng(42)
Fs = 200_000.0               # 200 kHz sample rate -> +/-100 kHz range
Ts = 1.0 / Fs
N_PRE = 256                  # 1.28 ms known preamble burst
N_TRIALS = 200               # 200 random noise runs per SNR point
EKF_HANDOFF_HZ = 30.0        # Max residual offset your EKF expects

snr_db_list = np.array([-4, -2, 0, 2, 4, 6, 8, 10, 12, 15], dtype=float)
rmse_lag1 = np.zeros(len(snr_db_list))
rmse_mm = np.zeros(len(snr_db_list))
rmse_crlb = np.zeros(len(snr_db_list))

# Fixed known QPSK preamble sequence (unit power)
bits_i = rng.integers(0, 2, size=N_PRE)
bits_q = rng.integers(0, 2, size=N_PRE)
tx_pre = ((1 - 2 * bits_i) + 1j * (1 - 2 * bits_q)) / np.sqrt(2.0)
n_vec = np.arange(N_PRE)

# Save residual error samples at 6 dB for Panel B histogram
err_lag1_6db, err_mm_6db = None, None

for idx, snr_db in enumerate(snr_db_list):
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_std = np.sqrt(1.0 / (2.0 * snr_lin))

    e_lag1 = np.zeros(N_TRIALS)
    e_mm = np.zeros(N_TRIALS)

    for trial in range(N_TRIALS):
        phi0 = rng.uniform(-np.pi, np.pi)
        phase = 2.0 * np.pi * FD_TRUE_HZ * n_vec * Ts + phi0
        awgn = noise_std * (rng.standard_normal(N_PRE) + 1j * rng.standard_normal(N_PRE))
        rx = tx_pre * np.exp(1j * phase) + awgn

        e_lag1[trial] = run_lag1_estimator(rx, tx_pre, Fs) - FD_TRUE_HZ
        e_mm[trial] = run_multilag_mm(rx, tx_pre, Fs) - FD_TRUE_HZ

    rmse_lag1[idx] = np.sqrt(np.mean(e_lag1 ** 2))
    rmse_mm[idx] = np.sqrt(np.mean(e_mm ** 2))
    rmse_crlb[idx] = compute_crlb_rmse(snr_lin, N_PRE, Fs)

    if snr_db == 6.0:
        err_lag1_6db, err_mm_6db = e_lag1, e_mm

print(f"=== GNSS-Denied Cold Start (True ISS Horizon Shift = +{FD_TRUE_HZ/1e3:.2f} kHz | N = {N_PRE}) ===")
print(f"{'SNR (dB)':>8} | {'Lag-1 RMSE (Hz)':>16} | {'Multi-Lag M&M (Hz)':>18} | {'CRLB Floor (Hz)':>15}")
print("-" * 66)
for s, l1, mm, cb in zip(snr_db_list, rmse_lag1, rmse_mm, rmse_crlb):
    print(f"{s:8.1f} | {l1:16.2f} | {mm:18.2f} | {cb:15.2f}")

# ---------------------------------------------------------
# 4. Plot 2-Panel IEEE CRLB Benchmark (Boilerplate)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

# Panel A: RMSE vs SNR against CRLB
axes[0].semilogy(snr_db_list, rmse_lag1, "r--o", lw=1.8, ms=5, label="Single Lag (m=1)")
axes[0].semilogy(snr_db_list, rmse_mm, "g-s", lw=2.2, ms=5, label="Your Multi-Lag M&M")
axes[0].semilogy(snr_db_list, rmse_crlb, "k:", lw=2.2, label="Theoretical CRLB")
axes[0].axhline(EKF_HANDOFF_HZ, color="tab:blue", ls="-.", lw=1.5, label="EKF Handoff Limit (30 Hz)")
axes[0].set_title(f"A) Blind Acquisition RMSE (+{FD_TRUE_HZ/1e3:.2f} kHz Cold Start)")
axes[0].set_xlabel("SNR (dB)")
axes[0].set_ylabel("Frequency Estimation RMSE (Hz, log)")
axes[0].legend(loc="upper right", fontsize=8.5)
axes[0].grid(True, which="both", alpha=0.3)

# Panel B: Residual Error Histogram at 6 dB SNR
axes[1].hist(err_lag1_6db, bins=30, alpha=0.45, color="tab:red", label="Single Lag (m=1)")
axes[1].hist(err_mm_6db, bins=15, alpha=0.85, color="tab:green", label="Your Multi-Lag M&M")
axes[1].axvline(-EKF_HANDOFF_HZ, color="tab:blue", ls="-.", lw=1.4, label="+/-30 Hz EKF Window")
axes[1].axvline(EKF_HANDOFF_HZ, color="tab:blue", ls="-.", lw=1.4)
axes[1].set_title(f"B) Residual Error at 6 dB SNR ({N_TRIALS} Trials)")
axes[1].set_xlabel("Residual Frequency Error (Hz)")
axes[1].set_ylabel("Trial Count")
axes[1].set_xlim(-1200, 1200)
axes[1].legend(loc="upper right", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

plt.savefig("results/phase2_coarse_acq_crlb.png", dpi=200)
plt.show()