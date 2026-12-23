import os
import numpy as np
import matplotlib.pyplot as plt
from skyfield.api import Loader, wgs84

# Ensure folders exist so the script never throws FileNotFoundError
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Physical Constants & 5G NTN Carrier Bands
C_KM_S = 299792.458  # Speed of light (km/s)
F_S_BAND = 2.0e9     # 2 GHz (3GPP NTN S-band)
F_KA_BAND = 20.0e9   # 20 GHz (3GPP NTN Ka-band)

# 2. Download live ISS TLE from CelesTrak into data/iss.tle
load = Loader("data")
tle_url = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
satellites = load.tle_file(tle_url, filename="iss.tle", reload=False)
sat = satellites[0]
print(f"Loaded: {sat.name} | TLE Epoch: {sat.epoch.utc_jpl()}")

# 3. Ground station coordinates (Coimbatore: 11.0168 N, 76.9558 E, 411 m alt)
ts = load.timescale()
ground = wgs84.latlon(11.0168, 76.9558, elevation_m=411)

# 4. Search the next 7 days for all passes rising above 10 degrees elevation
t0 = ts.now()
t1 = ts.tt_jd(t0.tt + 7.0)
t_events, events = sat.find_events(ground, t0, t1, altitude_degrees=10.0)

# Pick the highest-elevation pass (closest to overhead zenith = worst Doppler rate)
best_pass = None
best_peak_el = 0.0
i = 0
while i + 2 < len(events):
    # Skyfield event codes: 0 = rise, 1 = culminate (peak), 2 = set
    if events[i] == 0 and events[i + 1] == 1 and events[i + 2] == 2:
        t_rise, t_peak, t_set = t_events[i], t_events[i + 1], t_events[i + 2]
        alt, _, _ = (sat - ground).at(t_peak).altaz()
        if alt.degrees > best_peak_el:
            best_peak_el = alt.degrees
            best_pass = (t_rise, t_peak, t_set)
        i += 3
    else:
        i += 1

if best_pass is None:
    raise RuntimeError("No complete pass above 10 deg found in the next 7 days.")

t_rise, t_peak, t_set = best_pass
print(f"Best Pass Peak Elevation: {best_peak_el:.2f} deg at {t_peak.utc_iso()}")

# 5. Sample the pass every 1 second from rise to set
duration_sec = int(round((t_set.tt - t_rise.tt) * 86400.0))
t_sec = np.arange(0, duration_sec + 1, 1.0)
t_array = ts.tt_jd(t_rise.tt + t_sec / 86400.0)

# 6. Propagate 3D vector from ground station to satellite
difference = (sat - ground).at(t_array)
alt, az, _ = difference.altaz()
elevation_deg = alt.degrees

# Extract slant range (km) and radial velocity / range rate (km/s)
_, _, slant_range, _, _, range_rate = difference.frame_latlon_and_rates(ground)
v_radial_km_s = range_rate.km_per_s

# 7. Compute Doppler Shift (Hz) and Doppler Rate df/dt (Hz/s)
fd_s_hz = -(v_radial_km_s / C_KM_S) * F_S_BAND
fd_ka_hz = -(v_radial_km_s / C_KM_S) * F_KA_BAND

fdot_s_hz_s = np.gradient(fd_s_hz, t_sec)
fdot_ka_hz_s = np.gradient(fd_ka_hz, t_sec)

# Centre time axis at t = 0 for Time of Closest Approach (peak elevation)
tca_idx = int(np.argmax(elevation_deg))
t_rel = t_sec - t_sec[tca_idx]

print(
    f"S-Band  (2 GHz)  -> Max Shift: +/-{np.max(np.abs(fd_s_hz))/1e3:.2f} kHz | "
    f"Peak Rate: {np.min(fdot_s_hz_s):.1f} Hz/s"
)
print(
    f"Ka-Band (20 GHz) -> Max Shift: +/-{np.max(np.abs(fd_ka_hz))/1e3:.2f} kHz | "
    f"Peak Rate: {np.min(fdot_ka_hz_s):.1f} Hz/s"
)

# 8. Save and display the 3-panel kinematics figure
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

axes[0].plot(t_rel, elevation_deg, color="tab:blue", linewidth=2)
axes[0].set_ylabel("Elevation (deg)")
axes[0].set_title(f"LEO Pass Kinematics ({sat.name}) | Peak El = {best_peak_el:.1f} deg")
axes[0].grid(True, alpha=0.3)

axes[1].plot(t_rel, fd_s_hz / 1e3, label="S-Band (2 GHz)", color="tab:green", linewidth=2)
axes[1].plot(t_rel, fd_ka_hz / 1e3, label="Ka-Band (20 GHz)", color="tab:orange", linewidth=2, linestyle="--")
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_ylabel("Doppler Shift (kHz)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(t_rel, fdot_s_hz_s, label="S-Band (2 GHz)", color="tab:red", linewidth=2)
axes[2].plot(t_rel, fdot_ka_hz_s / 10.0, label="Ka-Band / 10 (scaled)", color="tab:purple", linewidth=2, linestyle="--")
axes[2].set_ylabel("Doppler Rate (Hz/s)")
axes[2].set_xlabel("Time Relative to Closest Approach (seconds)")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/phase1_orbit_doppler.png", dpi=200)
plt.show()