# GNSS-Denied LEO Satellite Carrier Synchronisation Receiver

**End-to-end baseband carrier acquisition and tracking engine for Low Earth Orbit (LEO) satellite links—validated across SGP4 orbital kinematics, CRLB/BER Monte Carlo sweeps, pure-integer fixed-point C (zero FPU / zero `<math.h>`), and real FUNcube-1 (AO-73) orbital RF telemetry.**

---

## Motivation

Unlike geostationary (GEO) satellites, LEO constellations fly at ~7.66 km/s, imposing extreme Doppler shifts and frequency acceleration on ground receivers:

* **Severe Horizon Shift:** On an 86.63° ISS pass over Coimbatore, S-band (2 GHz) links shift by **±45.44 kHz** (Ka-band at 20 GHz scales to **±454.42 kHz**).
* **Violent Zenith Acceleration:** Overhead Doppler rate reaches **−818.5 Hz/s** at S-band (**−8,183.4 Hz/s** at Ka-band), twisting an uncompensated QPSK constellation past its 45° failure limit in **17.5 ms**.
* **Failure of Classical Receivers:** Standard 2nd-order PLLs suffer permanent ramp phase lag and collapse at low handheld SNR; fixed-bandwidth 3rd-order PLLs suffer 90° cycle slips during 150 ms urban blockages; GNSS-aided pre-compensation fails under cold starts, jamming, spoofing, or GPS-less IoT hardware.

---

## System Architecture

```text
[Noisy RF / Baseband I/Q]
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1: Blind Multi-Lag M&M Coarse Acquisition          │
│ • ±100 kHz capture range (Fs = 200 kHz, N = 256 / 1.28ms)│
│ • Cancels >99.98% of +45 kHz shift down to ~10 Hz @ 6 dB │
│ • Operates right on the Cramér–Rao Lower Bound (CRLB)    │
└──────────────────────────────────────────────────────────┘
           │  Residual CFO (< ±30 Hz)
           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 2: Adaptive 3-State Extended Kalman Filter (EKF)   │
│ • Tracks x = [Phase, Frequency, Doppler Rate]^T          │
│ • Joseph-form covariance update for numerical stability  │
│ • Hysteresis SNR detector triggers inertial coasting     │
│   (K_k -> 0) through 150 ms urban blockages              │
│ • Joint Q = Q_orbit + Q_osc handles real hardware jitter │
└──────────────────────────────────────────────────────────┘
           │
           ▼
[Phase-Locked Symbols -> Demodulator -> Recovered Bits]
```

---

## Repository Structure

```text
leo-doppler-ekf-receiver/
├── src/
│   ├── phase2_coarse_acq.py       # Stage 1 Multi-Lag M&M vs. Lag-1 & CRLB
│   ├── phase2_full_receiver.py    # End-to-end M&M + Adaptive EKF BER sweep (0–12 dB)
│   ├── phase3_export_vectors.py   # Deterministic 6 dB golden test vector generator
│   └── phase4_real_sat.py         # Real FUNcube-1 (AO-73) 145 MHz space validation
├── c_src/
│   ├── receiver_f32.c             # Bare-metal C99 float32 receiver & timing benchmark
│   └── receiver_fxp.c             # Pure-integer C99 port (Q12/Q24/Q32 + LUT + CORDIC)
├── results/
│   ├── phase2_coarse_acq_crlb.png
│   ├── phase2_full_receiver_ber.png
│   └── phase4_real_ao73_validation.png
├── docs/
│   └── ieee_technical_report.tex  # IEEE two-column conference paper source
├── requirements.txt
└── .gitignore
```

---

## Verified Experimental Results

### Phase 1 & 2C — Blind Acquisition vs. CRLB (`+45.01 kHz` Cold Start, `N = 256`)

| SNR (dB) | Single-Lag (`m = 1`) RMSE | Multi-Lag M&M RMSE | Theoretical CRLB |
| :---: | :---: | :---: | :---: |
| −4.0 | 3,689.91 Hz | **29.41 Hz** | 30.17 Hz |
| 0.0 | 1,512.86 Hz | **18.76 Hz** | 19.04 Hz |
| 6.0 | 363.28 Hz | **10.37 Hz** | 9.54 Hz |
| 10.0 | 138.40 Hz | **6.37 Hz** | 6.02 Hz |
| 15.0 | 48.75 Hz | **3.34 Hz** | 3.39 Hz |

At 6 dB SNR, Multi-Lag M&M achieves a **35× RMSE reduction** over single-lag autocorrelation and places 100% of Monte Carlo trials inside the ±30 Hz EKF capture window.

![Blind Coarse Acquisition CRLB](results/phase2_coarse_acq_crlb.png)

---

### Phase 2D — End-to-End Post-Fade BER Ablation (`+45.01 kHz`, `−744.0 Hz/s`, `150 ms` Fade)

| Symbol SNR (dB) | Theoretical QPSK | Lag-1 + EKF | M&M + Fixed 3rd-PLL | **M&M + Adaptive EKF** | Mean `\|f_res\|` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0 | 0.15866 | 0.48580 | 0.50338 | **0.41425** | 18.42 Hz |
| 4.0 | 0.05650 | 0.10683 | 0.51566 | **0.09549** | 9.39 Hz |
| 6.0 | 0.02301 | 0.02344 | 0.57480 | **0.02309** | 5.91 Hz |
| 8.0 | 0.00600 | 0.00611 | 0.44624 | **0.00578** | 4.06 Hz |
| 10.0 | 0.00078 | 0.00091 | 0.49385 | **0.00080** | 4.38 Hz |
| 12.0 | 0.00003 | 0.00004 | 0.49828 | **0.00004** | 4.67 Hz |

From **6 dB to 12 dB**, the complete GNSS-denied receiver tracks the theoretical QPSK BER floor while the fixed-bandwidth 3rd-order PLL collapses (`BER ≈ 0.50`) at every SNR due to blockage-induced cycle slips.

![End-to-End Receiver BER Ablation](results/phase2_full_receiver_ber.png)

---

### Phase 3 — Bare-Metal & Pure-Integer Fixed-Point C Verification (`6 dB` Golden Vector)

Compiled with GCC 6.3.0 (`-std=c99 -O2`). The fixed-point port removes **all floating-point arithmetic and `<math.h>` trig calls** at runtime, replacing them with `Q12` I/Q samples, a 1,024-entry `Q15` sin/cos ROM LUT (4 KB), 16-iteration `Q24` CORDIC `atan2`, and `Q32` Joseph-form covariance updates.

| Metric (`+45.01 kHz` Cold Start, `150 ms` Fade) | Python (`float64`) | C (`float32`) | **Pure-Integer C (Fixed-Point)** |
| :--- | :---: | :---: | :---: |
| **Runtime Math Engine** | 64-bit FPU + NumPy | 32-bit FPU + `<math.h>` | Integer ALU + 4 KB LUT + CORDIC |
| **Stage 1 M&M Estimate** | 44,994.78 Hz | 44,994.77 Hz | **44,994.55 Hz** (−0.23 Hz) |
| **Post-Fade BER (`3,360` bits)** | 0.02054 | 0.02054 | **0.02024** |
| **Post-Fade RMS Phase Error** | 1.170° | 1.156° | **1.211°** (+0.041°) |
| **Max Phase Drift vs. Python** | 0.0000° | 0.0979° | **0.7484°** |
| **Stage 1 Burst Latency (`1.28 ms` burst)** | — | 86.45 µs | **89.40 µs** (14.3× margin) |
| **Stage 2 EKF Latency (`250 µs` budget)** | — | 0.461 µs (542×) | **0.343 µs (730× margin)** |

> **Fixed-Point Engineering Note:** Initial `Q34` scaling (`x2 = omega_dot / 10000`) caused `(K[i] * K[j]) >> 22` to underflow `K[2]` to zero inside the Joseph update, collapsing `P[2][2]` (`BER = 0.49940`, `RMS = 103.8°`). Rescaling to `Q32` (`x1 = omega/100`, `x2 = omega_dot/1000`), pre-multiplying `K[i] * R_k` before `K[j]`, and applying unbiased rounding (`rshift22`) restored full stability.

---

### Phase 4A — Real Space RF Validation: FUNcube-1 (AO-73, NORAD 39444)

Validated against a real 145 MHz VHF USB capture (`ao73.wav`, `Fs = 48 kHz`, `5.58 s`, `6,705` recovered `1200 baud` BPSK symbols via Hilbert I/Q conversion, blind squared-carrier acquisition at `1,103.88 Hz`, and Gardner timing recovery) with an injected `150 ms` fade stress test.

| Tracker Configuration | I/Q Lock Ratio (dB) | RMS EVM (%) | Notes |
| :--- | :---: | :---: | :--- |
| Raw Uncompensated Space Signal | 0.06 | 86.06 | Spinning BPSK ring |
| Fixed 3rd-Order PLL (`B_L = 25 Hz`) | 7.17 | 47.08 | Tracks ripple, vulnerable to fades |
| Adaptive EKF (S-band priors — untuned) | −0.07 | 86.81 | Blind startup acceleration runaway |
| Adaptive EKF (VHF priors + `±45 Hz/s` clamp, `Q_orbit` only) | 3.23 | 67.35 | Locks ramp, too narrow for ~3–4 Hz oscillator wobble |
| **Adaptive EKF (Joint `Q_orbit + Q_osc` + rate clamp)** | **9.70** | **37.59** | **+2.53 dB over Fixed 3rd-PLL; clean BPSK separation** |

![Real AO-73 Space Validation](results/phase4_real_ao73_validation.png)

---

## Quick Start

### 1. Python Simulations (Phases 2–4)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt

python src/phase2_coarse_acq.py
python src/phase2_full_receiver.py
python src/phase3_export_vectors.py
python src/phase4_real_sat.py
```

### 2. Bare-Metal & Fixed-Point C Benchmarks (Phase 3)

Run `python src/phase3_export_vectors.py` first to generate the deterministic CSV vectors inside `data/`, then compile and run:

```bash
# 32-bit Floating-Point C
gcc -std=c99 -O2 c_src/receiver_f32.c -o c_src/receiver_f32 -lm
./c_src/receiver_f32

# Pure-Integer Fixed-Point C (Zero float / Zero math.h)
gcc -std=c99 -O2 c_src/receiver_fxp.c -o c_src/receiver_fxp -lm
./c_src/receiver_fxp
```

*(On Windows PowerShell with MinGW, output to `.exe` and execute `.\c_src\receiver_fxp.exe`.)*

---

## Author

**Guruvishwa G** — B.E. Electronics and Communication Engineering, Sri Krishna College of Engineering and Technology (SKCET), Coimbatore, India.