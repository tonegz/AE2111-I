"""
Micrometeoroid flux at Mercury's orbit, scaled from the Grün et al. (1985)
interplanetary flux model at 1 AU.

    F_Mercury(m) = 5.5 * F_Grun(m)

F_Grun is the CUMULATIVE flux of particles with mass >= m (grams) onto a
spinning flat plate at 1 AU, in m^-2 s^-1 (Grün et al. 1985, Icarus 62, 244).
The factor 5.5 ~ (0.387 AU)^-1.8 accounts for higher dust density (r^-1.3)
and higher impact speed (r^-0.5) at Mercury's mean heliocentric distance.

Output: number of impacts per m^2 (and per user-defined area) in 5 years.
"""

import numpy as np
import matplotlib.pyplot as plt

# --- Parameters -------------------------------------------------------------
SCALE_FACTOR = 5.5                      # 1 AU -> Mercury (0.387 AU)
YEARS = 5.0
SECONDS = YEARS * 365.25 * 86400.0      # exposure time [s]
AREA_M2 = 1.0                           # exposed area [m^2]; change as needed

M_MIN, M_MAX = 1e-12, 1e0               # mass range [g]
N_POINTS = 121                          # 10 points per decade


# --- Grün et al. (1985) cumulative flux at 1 AU ----------------------------
def grun_flux(m):
    """Cumulative flux of particles with mass >= m [g], in m^-2 s^-1, at 1 AU."""
    m = np.asarray(m, dtype=float)
    c4, c5, c6, c7 = 2.2e3, 15.0, 1.3e-9, 1.0e11
    c8, c9, c10 = 1.0e27, 1.3e-16, 1.0e6
    g4, g5, g6, g7, g8, g9 = 0.306, -4.38, 2.0, 4.0, -0.36, -0.85

    term1 = (c4 * m**g4 + c5) ** g5
    term2 = c6 * (m + c7 * m**g6 + c8 * m**g7) ** g8
    term3 = c9 * (m + c10 * m**g6) ** g9
    return term1 + term2 + term3


# --- Compute ----------------------------------------------------------------
masses = np.logspace(np.log10(M_MIN), np.log10(M_MAX), N_POINTS)   # [g]

flux_1au = grun_flux(masses)                        # m^-2 s^-1
flux_mercury = SCALE_FACTOR * flux_1au              # m^-2 s^-1
impacts_per_m2 = flux_mercury * SECONDS             # m^-2 per 5 yr
impacts_area = impacts_per_m2 * AREA_M2             # per AREA_M2 per 5 yr

# --- Print a table at whole decades ------------------------------------------
print(f"Cumulative micrometeoroid impacts (mass >= m) at Mercury orbit")
print(f"Scale factor {SCALE_FACTOR} x Grün (1985), exposure {YEARS:g} yr, "
      f"area {AREA_M2:g} m^2\n")
print(f"{'mass [g]':>10} {'F_1AU [m^-2 s^-1]':>18} {'F_Merc [m^-2 s^-1]':>19} "
      f"{'N per m^2 / 5 yr':>17} {'N per area / 5 yr':>18}")
for e in range(-12, 1):
    m = 10.0**e
    f1 = grun_flux(m)
    fm = SCALE_FACTOR * f1
    n = fm * SECONDS
    print(f"{m:10.0e} {f1:18.3e} {fm:19.3e} {n:17.3e} {n * AREA_M2:18.3e}")

# --- Save full table to CSV --------------------------------------------------
np.savetxt(
    "mercury_flux_5yr.csv",
    np.column_stack([masses, flux_1au, flux_mercury, impacts_per_m2, impacts_area]),
    delimiter=",",
    header="mass_g,flux_1AU_m-2s-1,flux_Mercury_m-2s-1,"
           "impacts_per_m2_5yr,impacts_per_area_5yr",
    comments="",
)

# --- Plot --------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(masses, impacts_per_m2, lw=2, label="Mercury (5.5 × Grün)")
ax.loglog(masses, flux_1au * SECONDS, lw=1.5, ls="--", color="gray",
          label="1 AU (Grün 1985)")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_xlabel("Particle mass m [g]")
ax.set_ylabel(r"Cumulative impacts (mass $\geq$ m) per m$^2$ in 5 years")
ax.set_title("Micrometeoroid fluence over 5 years")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("mercury_flux_5yr.png", dpi=150)
plt.show()
