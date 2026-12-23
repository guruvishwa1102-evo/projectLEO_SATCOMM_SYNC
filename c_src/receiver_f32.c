#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}
#endif

#define N_ACQ       256
#define M_LAG       128
#define N_TRACK     4400
#define N_PRE_TRK   800
#define POST_START  2720   /* t >= 0.68 s at Fs = 4000 Hz */

#define PI          3.14159265358979323846f
#define INV_SQRT2   0.70710678118654752440f
#define FS_ACQ      200000.0f
#define FS_TRACK    4000.0f
#define TS_TRACK    (1.0f / FS_TRACK)
#define NOISE_VAR   0.25118864f   /* 10^(-6/10) */

/* ---------------------------------------------------------
 * 1. Stage 1: Multi-Lag M&M Coarse Estimator (float32)
 * --------------------------------------------------------- */
static float run_multilag_mm(const float *rx_re, const float *rx_im,
                             const float *tx_re, const float *tx_im) {
    float z_re[N_ACQ], z_im[N_ACQ];
    float R_re[M_LAG + 1], R_im[M_LAG + 1];

    /* =========================================================
     * TODO 1: STRIP KNOWN QPSK PREAMBLE: z = rx * conj(tx)
     *   Formula: (a + jb)(c - jd) = (a*c + b*d) + j(b*c - a*d)
     *   Write the 2 lines inside this loop using rx_re[n], rx_im[n],
     *   tx_re[n], and tx_im[n].
     * ========================================================= */
    for (int n = 0; n < N_ACQ; n++) {
        z_re[n] = rx_re[n] * tx_re[n] + rx_im[n] * tx_im[n];
        z_im[n] = rx_im[n] * tx_re[n] - rx_re[n] * tx_im[n];
    }

    R_re[0] = 1.0f;
    R_im[0] = 0.0f;
    for (int m = 1; m <= M_LAG; m++) {
        float sum_re = 0.0f, sum_im = 0.0f;
        int count = N_ACQ - m;
        for (int n = m; n < N_ACQ; n++) {
            sum_re += z_re[n] * z_re[n - m] + z_im[n] * z_im[n - m];
            sum_im += z_im[n] * z_re[n - m] - z_re[n] * z_im[n - m];
        }
        R_re[m] = sum_re / (float)count;
        R_im[m] = sum_im / (float)count;
    }

    double denom = (double)M_LAG * (4.0 * M_LAG * M_LAG - 6.0 * M_LAG * N_ACQ
                   + 3.0 * N_ACQ * N_ACQ - 1.0);
    float weighted_sum = 0.0f;
    for (int m = 1; m <= M_LAG; m++) {
        float w = (float)(3.0 * ((double)(N_ACQ - m) * (N_ACQ - m + 1)
                  - (double)M_LAG * (N_ACQ - M_LAG)) / denom);
        float d_re = R_re[m] * R_re[m - 1] + R_im[m] * R_im[m - 1];
        float d_im = R_im[m] * R_re[m - 1] - R_re[m] * R_im[m - 1];
        weighted_sum += w * atan2f(d_im, d_re);
    }
    return (FS_ACQ / (2.0f * PI)) * weighted_sum;
}

/* ---------------------------------------------------------
 * 2. Phase Detector & 3x3 Covariance Helpers (Boilerplate)
 * --------------------------------------------------------- */
static float phase_detector(float zr, float zi, float tr, float ti, int is_pre) {
    float sr, si;
    if (is_pre) {
        sr = tr;
        si = ti;
    } else {
        sr = (zr >= 0.0f ? 1.0f : -1.0f) * INV_SQRT2;
        si = (zi >= 0.0f ? 1.0f : -1.0f) * INV_SQRT2;
    }

    /* =========================================================
     * TODO 2: PHASE ERROR = angle(z * conj(s))
     *   Compute e_re and e_im for (zr + j*zi) * (sr - j*si),
     *   then return atan2f(e_im, e_re).
     * ========================================================= */
    float e_re = zr * sr + zi * si;
    float e_im = zi * sr - zr * si;
    return atan2f(e_im, e_re);
}

static void ekf_predict_cov(const float F[3][3], const float P[3][3],
                            const float Q[3][3], float P_pred[3][3]) {
    float FP[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            FP[i][j] = F[i][0] * P[0][j] + F[i][1] * P[1][j] + F[i][2] * P[2][j];
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            P_pred[i][j] = FP[i][0] * F[j][0] + FP[i][1] * F[j][1]
                         + FP[i][2] * F[j][2] + Q[i][j];
        }
    }
}

static void ekf_update_cov_joseph(const float P_pred[3][3], const float K[3],
                                  float R_k, float P[3][3]) {
    float I_KH[3][3];
    float T[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            I_KH[i][j] = (i == j ? 1.0f : 0.0f) - (j == 0 ? K[i] : 0.0f);
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            T[i][j] = I_KH[i][0] * P_pred[0][j]
                    + I_KH[i][1] * P_pred[1][j]
                    + I_KH[i][2] * P_pred[2][j];
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            P[i][j] = T[i][0] * I_KH[j][0] + T[i][1] * I_KH[j][1]
                    + T[i][2] * I_KH[j][2] + K[i] * K[j] * R_k;
        }
    }
}

/* ---------------------------------------------------------
 * 3. Stage 2: Adaptive 3-State EKF Tracker (float32)
 * --------------------------------------------------------- */
static void run_adaptive_ekf(const float *rx_re, const float *rx_im,
                             const float *tx_re, const float *tx_im,
                             const int *is_pre,
                             float *z_re, float *z_im, float *phi_est) {
    float ts = TS_TRACK;
    float ts2 = ts * ts, ts3 = ts2 * ts, ts4 = ts3 * ts, ts5 = ts4 * ts;

    float x[3] = {0.0f, 0.0f, 0.0f};
    float P[3][3] = {
        {PI * PI, 0.0f, 0.0f},
        {0.0f, (2.0f * PI * 100.0f) * (2.0f * PI * 100.0f), 0.0f},
        {0.0f, 0.0f, (2.0f * PI * 1500.0f) * (2.0f * PI * 1500.0f)}
    };
    float F[3][3] = {
        {1.0f, ts, 0.5f * ts2},
        {0.0f, 1.0f, ts},
        {0.0f, 0.0f, 1.0f}
    };
    float S_j = 500.0f;
    float Q[3][3] = {
        {S_j * ts5 / 20.0f, S_j * ts4 / 8.0f, S_j * ts3 / 6.0f},
        {S_j * ts4 / 8.0f,  S_j * ts3 / 3.0f, S_j * ts2 / 2.0f},
        {S_j * ts3 / 6.0f,  S_j * ts2 / 2.0f, S_j * ts}
    };

    float p_pre = 0.0f;
    for (int k = 0; k < N_PRE_TRK; k++) {
        p_pre += rx_re[k] * rx_re[k] + rx_im[k] * rx_im[k];
    }
    p_pre /= (float)N_PRE_TRK;

    float snr_ref = (p_pre - NOISE_VAR) / NOISE_VAR;
    if (snr_ref < 0.2f) snr_ref = 0.2f;

    float p_avg = p_pre;
    float alpha_pwr = 0.04f;
    int in_fade = 0;

    for (int k = 0; k < N_TRACK; k++) {
        float x_pred[3], P_pred[3][3], K[3];

        /* =========================================================
         * TODO 3: STATE PREDICT STEP (x_pred = F * x)
         *   Write the 3 scalar kinematic equations:
         *     x_pred[0] = x[0] + ts * x[1] + 0.5f * ts2 * x[2]
         *     x_pred[1] = x[1] + ts * x[2]
         *     x_pred[2] = x[2]
         * ========================================================= */
        x_pred[0] = x[0] + ts * x[1] + 0.5f * ts2 * x[2];
        x_pred[1] = x[1] + ts * x[2];
        x_pred[2] = x[2];

        ekf_predict_cov(F, P, Q, P_pred);

        /* Derotate incoming symbol: z = rx * exp(-j * x_pred[0]) */
        float c = cosf(x_pred[0]);
        float s = sinf(x_pred[0]);
        float zr = rx_re[k] * c + rx_im[k] * s;
        float zi = rx_im[k] * c - rx_re[k] * s;
        z_re[k] = zr;
        z_im[k] = zi;
        phi_est[k] = x_pred[0];

        /* Live SNR & hysteresis blockage detector */
        float p_inst = rx_re[k] * rx_re[k] + rx_im[k] * rx_im[k];
        p_avg = (1.0f - alpha_pwr) * p_avg + alpha_pwr * p_inst;
        float snr_hat = (p_avg - NOISE_VAR) / NOISE_VAR;
        if (snr_hat < 1e-4f) snr_hat = 1e-4f;

        if (!in_fade && snr_hat < 0.30f * snr_ref) in_fade = 1;
        else if (in_fade && snr_hat > 0.60f * snr_ref) in_fade = 0;

        float R_k;
        if (in_fade) {
            R_k = 1e6f;
        } else {
            float base_r = 1.0f / (2.0f * snr_hat);
            R_k = is_pre[k] ? base_r : base_r * (1.0f + base_r);
        }

        float innov = phase_detector(zr, zi, tx_re[k], tx_im[k], is_pre[k]);

        /* =========================================================
         * TODO 4: KALMAN GAIN K & STATE UPDATE x
         *   Formula 1: S = P_pred[0][0] + R_k
         *   Inside the 3-element loop (i = 0, 1, 2):
         *     K[i] = P_pred[i][0] / S
         *     x[i] = x_pred[i] + K[i] * innov
         * ========================================================= */
        float S = P_pred[0][0] + R_k;
        for (int i = 0; i < 3; i++) {
            K[i] = P_pred[i][0] / S;
            x[i] = x_pred[i] + K[i] * innov;
        }

        ekf_update_cov_joseph(P_pred, K, R_k, P);
    }
}

/* ---------------------------------------------------------
 * 4. Verification & Speed Testbench (Boilerplate)
 * --------------------------------------------------------- */
int main(void) {
    static float acq_rx_re[N_ACQ], acq_rx_im[N_ACQ], acq_tx_re[N_ACQ], acq_tx_im[N_ACQ];
    static float rx_re[N_TRACK], rx_im[N_TRACK], tx_re[N_TRACK], tx_im[N_TRACK];
    static int is_pre[N_TRACK], bi[N_TRACK], bq[N_TRACK];
    static float phi_true[N_TRACK], phi_py[N_TRACK], freq_py[N_TRACK];
    static float z_re[N_TRACK], z_im[N_TRACK], phi_c[N_TRACK];

    FILE *f_acq = fopen("data/golden_acq_input.csv", "r");
    FILE *f_ekf = fopen("data/golden_ekf_input.csv", "r");
    FILE *f_ref = fopen("data/golden_ekf_ref.csv", "r");
    if (!f_acq || !f_ekf || !f_ref) {
        printf("ERROR: Could not open CSV files. Run from C:\\coding\\projectFUN!\n");
        return 1;
    }

    for (int k = 0; k < N_ACQ; k++) {
        fscanf(f_acq, "%f,%f,%f,%f", &acq_rx_re[k], &acq_rx_im[k], &acq_tx_re[k], &acq_tx_im[k]);
    }
    for (int k = 0; k < N_TRACK; k++) {
        fscanf(f_ekf, "%f,%f,%f,%f,%d,%d,%d",
               &rx_re[k], &rx_im[k], &tx_re[k], &tx_im[k], &is_pre[k], &bi[k], &bq[k]);
        fscanf(f_ref, "%f,%f,%f", &phi_true[k], &phi_py[k], &freq_py[k]);
    }
    fclose(f_acq);
    fclose(f_ekf);
    fclose(f_ref);

    /* 1. Accuracy Verification */
    float f_hat_c = run_multilag_mm(acq_rx_re, acq_rx_im, acq_tx_re, acq_tx_im);
    run_adaptive_ekf(rx_re, rx_im, tx_re, tx_im, is_pre, z_re, z_im, phi_c);

    int bit_errs = 0, total_bits = 0;
    double sum_sq_err = 0.0, max_py_diff = 0.0;
    for (int k = POST_START; k < N_TRACK; k++) {
        int est_i = (z_re[k] < 0.0f) ? 1 : 0;
        int est_q = (z_im[k] < 0.0f) ? 1 : 0;
        if (est_i != bi[k]) bit_errs++;
        if (est_q != bq[k]) bit_errs++;
        total_bits += 2;

        float d_true = phi_true[k] - phi_c[k];
        float err_deg = atan2f(sinf(d_true), cosf(d_true)) * (180.0f / PI);
        sum_sq_err += (double)err_deg * (double)err_deg;

        float d_py = phi_py[k] - phi_c[k];
        float py_diff_deg = fabsf(atan2f(sinf(d_py), cosf(d_py)) * (180.0f / PI));
        if (py_diff_deg > max_py_diff) max_py_diff = py_diff_deg;
    }

    double ber_c = (double)bit_errs / (double)total_bits;
    double rms_phase_deg = sqrt(sum_sq_err / (double)(N_TRACK - POST_START));

    /* 2. Real-Time Speed Benchmark */
    const int N_BENCH_ACQ = 1000;
    volatile float sink = 0.0f;
    double t0 = now_sec();
    for (int r = 0; r < N_BENCH_ACQ; r++) {
        sink = run_multilag_mm(acq_rx_re, acq_rx_im, acq_tx_re, acq_tx_im);
    }
    double acq_us = ((now_sec() - t0) / N_BENCH_ACQ) * 1e6;

    const int N_BENCH_EKF = 200;
    t0 = now_sec();
    for (int r = 0; r < N_BENCH_EKF; r++) {
        run_adaptive_ekf(rx_re, rx_im, tx_re, tx_im, is_pre, z_re, z_im, phi_c);
    }
    double ekf_us_per_sample = ((now_sec() - t0) / (N_BENCH_EKF * N_TRACK)) * 1e6;
    (void)sink;

    printf("=== Phase 3B: Bare-Metal C (float32) vs Python (float64) ===\n");
    printf("C M&M Estimate         : %.2f Hz (Python: 44994.78 Hz)\n", f_hat_c);
    printf("C EKF Post-Fade BER    : %.5f  (Python: 0.02054)\n", ber_c);
    printf("C RMS Phase Error      : %.3f deg (Python: 1.170 deg)\n", rms_phase_deg);
    printf("Max Drift vs Python    : %.4f deg\n", max_py_diff);
    printf("------------------------------------------------------------\n");
    printf("M&M Burst Latency      : %.2f us  (for 256 samples / 1.28 ms burst)\n", acq_us);
    printf("EKF Time per Sample    : %.3f us  (Real-time budget: 250.0 us -> %.0fx margin)\n",
           ekf_us_per_sample, 250.0 / ekf_us_per_sample);

    return 0;
}