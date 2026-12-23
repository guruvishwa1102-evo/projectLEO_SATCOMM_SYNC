#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>   /* Used ONLY for one-time ROM init & final testbench verification */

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

#define N_ACQ          256
#define M_LAG          128
#define N_TRACK        4400
#define N_PRE_TRK      800
#define POST_START     2720

#define LUT_SIZE       1024
#define LUT_MASK       (LUT_SIZE - 1)
#define CORDIC_ITERS   16

#define PI_DBL         3.14159265358979323846
#define Q12_ONE        4096
#define Q15_MAX        32767
#define Q22_ONE        (1LL << 22)
#define Q24_ONE        (1LL << 24)

#define INV_SQRT2_Q12  2896          /* round(0.70710678 * 4096) */
#define NOISE_VAR_Q12  1029          /* round(0.25118864 * 4096) */
#define PI_Q24         52707179LL    /* round(pi * 2^24)         */
#define PI_2_Q24       26353589LL    /* round(pi/2 * 2^24)       */
#define TWO_PI_Q24     105414357LL   /* round(2*pi * 2^24)       */
#define RAD_TO_LUT_Q16 10680707LL    /* round((1024 / 2pi) * 2^16) */
#define FS_OVER_2PI_Q16 2086075567LL /* round((200000 / 2pi) * 2^16) */

/* Scaled kinematic transition constants in Q22 (x1 = w/100, x2 = w_dot/1000) */
#define F01_Q22        104858LL      /* 0.025      * 2^22 */
#define F02_Q22        131LL         /* 0.00003125 * 2^22 */
#define F12_Q22        10486LL       /* 0.0025     * 2^22 */

static inline int64_t rshift22(int64_t v) {
    return (v + (1LL << 21)) >> 22;
}

/* Precomputed ROM Lookup Tables (flashed into ASIC/MCU memory once) */
static int16_t sin_lut_q15[LUT_SIZE];
static int16_t cos_lut_q15[LUT_SIZE];
static int32_t cordic_atan_q24[CORDIC_ITERS];
static int32_t mm_w_q24[M_LAG + 1];

static void init_rom_tables(void) {
    for (int i = 0; i < LUT_SIZE; i++) {
        double ang = (2.0 * PI_DBL * i) / (double)LUT_SIZE;
        sin_lut_q15[i] = (int16_t)llround(sin(ang) * Q15_MAX);
        cos_lut_q15[i] = (int16_t)llround(cos(ang) * Q15_MAX);
    }
    for (int i = 0; i < CORDIC_ITERS; i++) {
        cordic_atan_q24[i] = (int32_t)llround(atan(pow(2.0, -i)) * (double)Q24_ONE);
    }
    double denom = (double)M_LAG * (4.0 * M_LAG * M_LAG - 6.0 * M_LAG * N_ACQ
                   + 3.0 * N_ACQ * N_ACQ - 1.0);
    mm_w_q24[0] = 0;
    for (int m = 1; m <= M_LAG; m++) {
        double w = 3.0 * ((double)(N_ACQ - m) * (N_ACQ - m + 1)
                 - (double)M_LAG * (N_ACQ - M_LAG)) / denom;
        mm_w_q24[m] = (int32_t)llround(w * (double)Q24_ONE);
    }
}

/* ---------------------------------------------------------
 * 1. Hardware CORDIC atan2(y, x) -> Q24 radians (ZERO math.h)
 * --------------------------------------------------------- */
static int32_t cordic_atan2_q24(int64_t y, int64_t x) {
    if (x == 0 && y == 0) return 0;

    x <<= 16;
    y <<= 16;

    int64_t z = 0;
    if (x < 0) {
        if (y >= 0) {
            int64_t tmp = y;
            y = -x;
            x = tmp;
            z = PI_2_Q24;
        } else {
            int64_t tmp = -y;
            y = x;
            x = tmp;
            z = -PI_2_Q24;
        }
    }

    for (int i = 0; i < CORDIC_ITERS; i++) {
        int64_t x_new, y_new;
        if (y >= 0) {
            x_new = x + (y >> i);
            y_new = y - (x >> i);
            z += cordic_atan_q24[i];
        } else {
            x_new = x - (y >> i);
            y_new = y + (x >> i);
            z -= cordic_atan_q24[i];
        }
        x = x_new;
        y = y_new;
    }
    return (int32_t)z;
}

/* ---------------------------------------------------------
 * 2. Stage 1: Fixed-Point Multi-Lag M&M Estimator (Q12/Q24)
 *    Returns estimated frequency in Q16 Hz (divide by 65536 for Hz)
 * --------------------------------------------------------- */
static int64_t run_multilag_mm_fxp(const int16_t *rx_re, const int16_t *rx_im,
                                   const int16_t *tx_re, const int16_t *tx_im) {
    int32_t z_re[N_ACQ], z_im[N_ACQ];
    int32_t R_re[M_LAG + 1], R_im[M_LAG + 1];

    for (int n = 0; n < N_ACQ; n++) {
        z_re[n] = (int32_t)(((int64_t)rx_re[n] * tx_re[n] + (int64_t)rx_im[n] * tx_im[n]) >> 12);
        z_im[n] = (int32_t)(((int64_t)rx_im[n] * tx_re[n] - (int64_t)rx_re[n] * tx_im[n]) >> 12);
    }

    R_re[0] = Q12_ONE;
    R_im[0] = 0;
    for (int m = 1; m <= M_LAG; m++) {
        int64_t sum_re = 0, sum_im = 0;
        int count = N_ACQ - m;
        for (int n = m; n < N_ACQ; n++) {
            sum_re += (int64_t)z_re[n] * z_re[n - m] + (int64_t)z_im[n] * z_im[n - m];
            sum_im += (int64_t)z_im[n] * z_re[n - m] - (int64_t)z_re[n] * z_im[n - m];
        }
        R_re[m] = (int32_t)((sum_re / count) >> 12);
        R_im[m] = (int32_t)((sum_im / count) >> 12);
    }

    int64_t weighted_theta_q24 = 0;
    for (int m = 1; m <= M_LAG; m++) {
        int64_t d_re = (int64_t)R_re[m] * R_re[m - 1] + (int64_t)R_im[m] * R_im[m - 1];
        int64_t d_im = (int64_t)R_im[m] * R_re[m - 1] - (int64_t)R_re[m] * R_im[m - 1];
        int32_t d_theta = cordic_atan2_q24(d_im, d_re);
        weighted_theta_q24 += ((int64_t)mm_w_q24[m] * d_theta) >> 24;
    }
    return (weighted_theta_q24 * FS_OVER_2PI_Q16) >> 24;
}

/* ---------------------------------------------------------
 * 3. Fixed-Point Phase Detector & Covariance Helpers (Q32)
 * --------------------------------------------------------- */
static int32_t phase_detector_fxp(int32_t zr, int32_t zi, int16_t tr, int16_t ti, int is_pre) {
    int32_t sr, si;
    if (is_pre) {
        sr = tr;
        si = ti;
    } else {
        sr = (zr >= 0) ? INV_SQRT2_Q12 : -INV_SQRT2_Q12;
        si = (zi >= 0) ? INV_SQRT2_Q12 : -INV_SQRT2_Q12;
    }
    int64_t e_re = (int64_t)zr * sr + (int64_t)zi * si;
    int64_t e_im = (int64_t)zi * sr - (int64_t)zr * si;
    return cordic_atan2_q24(e_im, e_re);
}

static void ekf_predict_cov_fxp(const int64_t F[3][3], const int64_t P[3][3],
                                const int64_t Q[3][3], int64_t P_pred[3][3]) {
    int64_t FP[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            FP[i][j] = rshift22(F[i][0] * P[0][j] + F[i][1] * P[1][j] + F[i][2] * P[2][j]);
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            P_pred[i][j] = rshift22(FP[i][0] * F[j][0] + FP[i][1] * F[j][1]
                                  + FP[i][2] * F[j][2]) + Q[i][j];
        }
    }
}

static void ekf_update_cov_joseph_fxp(const int64_t P_pred[3][3], const int64_t K[3],
                                      int64_t R_k, int64_t P[3][3]) {
    int64_t I_KH[3][3];
    int64_t T[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            I_KH[i][j] = ((i == j) ? Q22_ONE : 0LL) - ((j == 0) ? K[i] : 0LL);
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            T[i][j] = rshift22(I_KH[i][0] * P_pred[0][j]
                             + I_KH[i][1] * P_pred[1][j]
                             + I_KH[i][2] * P_pred[2][j]);
        }
    }
    for (int i = 0; i < 3; i++) {
        int64_t kr = rshift22(K[i] * R_k);   /* Multiply by R_k FIRST so tiny K[2] never underflows */
        for (int j = 0; j < 3; j++) {
            P[i][j] = rshift22(T[i][0] * I_KH[j][0] + T[i][1] * I_KH[j][1]
                             + T[i][2] * I_KH[j][2])
                    + rshift22(kr * K[j]);
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            int64_t avg = (P[i][j] + P[j][i]) >> 1;
            P[i][j] = avg;
            P[j][i] = avg;
        }
    }
}

/* ---------------------------------------------------------
 * 4. Stage 2: Pure-Integer Adaptive 3-State EKF Tracker
 * --------------------------------------------------------- */
static void run_adaptive_ekf_fxp(const int16_t *rx_re, const int16_t *rx_im,
                                 const int16_t *tx_re, const int16_t *tx_im,
                                 const int *is_pre,
                                 int32_t *z_re, int32_t *z_im, int32_t *phi_est_q24) {
    /* Scaled state x in Q24: [phase (rad), omega/100, omega_dot/1000] */
    int64_t x[3] = {0, 0, 0};

    /* Initial covariance P in Q32 */
    int64_t P[3][3] = {
        {42389628452LL, 0, 0},              /* pi^2                * 2^32 */
        {0, 169558513808LL, 0},             /* (2*pi*100/100)^2    * 2^32 */
        {0, 0, 381506656068LL}              /* (2*pi*1500/1000)^2  * 2^32 */
    };
    int64_t F[3][3] = {
        {Q22_ONE, F01_Q22, F02_Q22},
        {0,       Q22_ONE, F12_Q22},
        {0,       0,       Q22_ONE}
    };
    int64_t Q[3][3] = {
        {0, 0, 0},
        {0, 0, 1LL},
        {0, 1LL, 537LL}                     /* (500 * ts / 1e6)    * 2^32 */
    };

    /* Baseline preamble power in Q12 */
    int64_t p_sum = 0;
    for (int k = 0; k < N_PRE_TRK; k++) {
        p_sum += ((int64_t)rx_re[k] * rx_re[k] + (int64_t)rx_im[k] * rx_im[k]) >> 12;
    }
    int64_t p_pre = p_sum / N_PRE_TRK;
    int64_t snr_ref_q12 = ((p_pre - NOISE_VAR_Q12) << 12) / NOISE_VAR_Q12;
    if (snr_ref_q12 < 820) snr_ref_q12 = 820;   /* min 0.2 in Q12 */

    int64_t p_avg = p_pre;
    int in_fade = 0;

    for (int k = 0; k < N_TRACK; k++) {
        int64_t x_pred[3], P_pred[3][3], K[3];

        /* Fixed-point state predict step (x_pred = F * x) */
        x_pred[0] = x[0] + rshift22(F01_Q22 * x[1] + F02_Q22 * x[2]);
        x_pred[1] = x[1] + rshift22(F12_Q22 * x[2]);
        x_pred[2] = x[2];

        ekf_predict_cov_fxp(F, P, Q, P_pred);

        /* Map predicted phase (Q24 rad) to 1024-entry Sin/Cos LUT index */
        int32_t raw_idx = (int32_t)((x_pred[0] * RAD_TO_LUT_Q16 + (1LL << 39)) >> 40);
        uint32_t idx = (uint32_t)raw_idx & LUT_MASK;
        int32_t c = cos_lut_q15[idx];   /* Q15 */
        int32_t s = sin_lut_q15[idx];   /* Q15 */

        /* Fixed-point LUT derotation: z = rx * exp(-j * phi) */
        int32_t zr = (int32_t)(((int64_t)rx_re[k] * c + (int64_t)rx_im[k] * s) >> 15);
        int32_t zi = (int32_t)(((int64_t)rx_im[k] * c - (int64_t)rx_re[k] * s) >> 15);
        z_re[k] = zr;
        z_im[k] = zi;
        phi_est_q24[k] = (int32_t)x_pred[0];

        /* Pure-integer smoothed power & hysteresis blockage detector */
        int64_t p_inst = ((int64_t)rx_re[k] * rx_re[k] + (int64_t)rx_im[k] * rx_im[k]) >> 12;
        p_avg = (p_avg * 3932LL + p_inst * 164LL) >> 12;   /* alpha = 164/4096 = 0.04 */
        int64_t snr_hat_q12 = ((p_avg - NOISE_VAR_Q12) << 12) / NOISE_VAR_Q12;
        if (snr_hat_q12 < 1) snr_hat_q12 = 1;

        if (!in_fade && snr_hat_q12 < (snr_ref_q12 * 3) / 10) in_fade = 1;
        else if (in_fade && snr_hat_q12 > (snr_ref_q12 * 6) / 10) in_fade = 0;

        if (in_fade) {
            /* Inertial coasting: freeze updates cleanly with zero overflow risk */
            for (int i = 0; i < 3; i++) {
                x[i] = x_pred[i];
                for (int j = 0; j < 3; j++) P[i][j] = P_pred[i][j];
            }
        } else {
            /* Compute R_k in Q32 from live integer SNR */
            int64_t base_r_q16 = (1LL << 27) / snr_hat_q12;
            if (base_r_q16 > (4LL << 16)) base_r_q16 = (4LL << 16);
            int64_t R_q16 = is_pre[k]
                          ? base_r_q16
                          : (base_r_q16 + ((base_r_q16 * base_r_q16) >> 16));
            int64_t R_k = R_q16 << 16;   /* Q16 -> Q32 */

            int32_t innov = phase_detector_fxp(zr, zi, tx_re[k], tx_im[k], is_pre[k]);

            int64_t S = P_pred[0][0] + R_k;
            for (int i = 0; i < 3; i++) {
                K[i] = (P_pred[i][0] * Q22_ONE) / S;
                x[i] = x_pred[i] + rshift22(K[i] * innov);
            }

            ekf_update_cov_joseph_fxp(P_pred, K, R_k, P);
        }

        /* Wrap NCO phase state x[0] into [-pi, pi) so it never overflows */
        while (x[0] >  PI_Q24) x[0] -= TWO_PI_Q24;
        while (x[0] < -PI_Q24) x[0] += TWO_PI_Q24;
    }
}

/* ---------------------------------------------------------
 * 5. Verification & Quantization Loss Testbench (Boilerplate)
 * --------------------------------------------------------- */
int main(void) {
    static int16_t acq_rx_re[N_ACQ], acq_rx_im[N_ACQ], acq_tx_re[N_ACQ], acq_tx_im[N_ACQ];
    static int16_t rx_re[N_TRACK], rx_im[N_TRACK], tx_re[N_TRACK], tx_im[N_TRACK];
    static int is_pre[N_TRACK], bi[N_TRACK], bq[N_TRACK];
    static float phi_true[N_TRACK], phi_py[N_TRACK], freq_py[N_TRACK];
    static int32_t z_re[N_TRACK], z_im[N_TRACK], phi_fxp[N_TRACK];

    init_rom_tables();

    FILE *f_acq = fopen("data/golden_acq_input.csv", "r");
    FILE *f_ekf = fopen("data/golden_ekf_input.csv", "r");
    FILE *f_ref = fopen("data/golden_ekf_ref.csv", "r");
    if (!f_acq || !f_ekf || !f_ref) {
        printf("ERROR: Could not open CSV files. Run from C:\\coding\\projectFUN!\n");
        return 1;
    }

    /* Quantize incoming float CSV samples into 16-bit ADC Q12 integers */
    for (int k = 0; k < N_ACQ; k++) {
        float rr, ri, tr, ti;
        fscanf(f_acq, "%f,%f,%f,%f", &rr, &ri, &tr, &ti);
        acq_rx_re[k] = (int16_t)llround(rr * Q12_ONE);
        acq_rx_im[k] = (int16_t)llround(ri * Q12_ONE);
        acq_tx_re[k] = (int16_t)llround(tr * Q12_ONE);
        acq_tx_im[k] = (int16_t)llround(ti * Q12_ONE);
    }
    for (int k = 0; k < N_TRACK; k++) {
        float rr, ri, tr, ti;
        fscanf(f_ekf, "%f,%f,%f,%f,%d,%d,%d", &rr, &ri, &tr, &ti, &is_pre[k], &bi[k], &bq[k]);
        rx_re[k] = (int16_t)llround(rr * Q12_ONE);
        rx_im[k] = (int16_t)llround(ri * Q12_ONE);
        tx_re[k] = (int16_t)llround(tr * Q12_ONE);
        tx_im[k] = (int16_t)llround(ti * Q12_ONE);
        fscanf(f_ref, "%f,%f,%f", &phi_true[k], &phi_py[k], &freq_py[k]);
    }
    fclose(f_acq);
    fclose(f_ekf);
    fclose(f_ref);

    /* 1. Accuracy Verification */
    int64_t f_hat_q16 = run_multilag_mm_fxp(acq_rx_re, acq_rx_im, acq_tx_re, acq_tx_im);
    double f_hat_fxp = (double)f_hat_q16 / 65536.0;
    run_adaptive_ekf_fxp(rx_re, rx_im, tx_re, tx_im, is_pre, z_re, z_im, phi_fxp);

    int bit_errs = 0, total_bits = 0;
    double sum_sq_err = 0.0, max_py_diff = 0.0;
    for (int k = POST_START; k < N_TRACK; k++) {
        int est_i = (z_re[k] < 0) ? 1 : 0;
        int est_q = (z_im[k] < 0) ? 1 : 0;
        if (est_i != bi[k]) bit_errs++;
        if (est_q != bq[k]) bit_errs++;
        total_bits += 2;

        double phi_rad = (double)phi_fxp[k] / (double)Q24_ONE;
        double d_true = (double)phi_true[k] - phi_rad;
        double err_deg = atan2(sin(d_true), cos(d_true)) * (180.0 / PI_DBL);
        sum_sq_err += err_deg * err_deg;

        double d_py = (double)phi_py[k] - phi_rad;
        double py_diff_deg = fabs(atan2(sin(d_py), cos(d_py)) * (180.0 / PI_DBL));
        if (py_diff_deg > max_py_diff) max_py_diff = py_diff_deg;
    }

    double ber_fxp = (double)bit_errs / (double)total_bits;
    double rms_phase_deg = sqrt(sum_sq_err / (double)(N_TRACK - POST_START));

    /* 2. Real-Time Speed Benchmark */
    const int N_BENCH_ACQ = 1000;
    volatile int64_t sink = 0;
    double t0 = now_sec();
    for (int r = 0; r < N_BENCH_ACQ; r++) {
        sink = run_multilag_mm_fxp(acq_rx_re, acq_rx_im, acq_tx_re, acq_tx_im);
    }
    double acq_us = ((now_sec() - t0) / N_BENCH_ACQ) * 1e6;

    const int N_BENCH_EKF = 200;
    t0 = now_sec();
    for (int r = 0; r < N_BENCH_EKF; r++) {
        run_adaptive_ekf_fxp(rx_re, rx_im, tx_re, tx_im, is_pre, z_re, z_im, phi_fxp);
    }
    double ekf_us_per_sample = ((now_sec() - t0) / (N_BENCH_EKF * N_TRACK)) * 1e6;
    (void)sink;

    printf("=== Phase 3C: Pure-Integer Fixed-Point C (Zero float/math.h) ===\n");
    printf("FXP M&M Estimate       : %.2f Hz (Python: 44994.78 Hz | C f32: 44994.77 Hz)\n", f_hat_fxp);
    printf("FXP EKF Post-Fade BER  : %.5f  (Python: 0.02054    | C f32: 0.02054)\n", ber_fxp);
    printf("FXP RMS Phase Error    : %.3f deg (Python: 1.170 deg  | C f32: 1.156 deg)\n", rms_phase_deg);
    printf("Max Drift vs Python    : %.4f deg (C f32: 0.0979 deg)\n", max_py_diff);
    printf("-----------------------------------------------------------------\n");
    printf("FXP M&M Burst Latency  : %.2f us  (C f32: 86.45 us)\n", acq_us);
    printf("FXP EKF Time/Sample    : %.3f us  (C f32: 0.461 us | Budget: 250.0 us -> %.0fx margin)\n",
           ekf_us_per_sample, 250.0 / ekf_us_per_sample);

    return 0;
}