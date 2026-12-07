"""Read an H-AMR ray-tracing spectrum file, plot nuL_nu, and write it as a text table.

Run folders are named  <simulation>_dump<N>_job<J>, e.g. XRB_LowEdd_MAD_dump22200_job4040924.

Usage:
    python3 plot_spectrum.py XRB_LowEdd_MAD_dump22200_job4040924   # the folder name itself
    python3 plot_spectrum.py --list                         # show the available runs
    python3 plot_spectrum.py --run MAD                      # any part of a folder name that matches one run
    python3 plot_spectrum.py --run SANE_dump22200
    python3 plot_spectrum.py --run job4040924 --angles 0 22.5   # one viewing-angle range [deg]

If --run matches several folders, they are listed and nothing is plotted: add more of the name.
--run also accepts a full path to a run folder.

Output (in the current folder): spectrum_<run>_<angles>.png and .txt
The .txt columns: E [keV], nu [Hz], nuL_nu total, direct, scattered [erg/s], N photons in bin.
File format: see the notebook analysing_hamr_raytracing_output.ipynb.
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ERG_PER_MEC2 = 8.187105e-7      # electron rest energy [erg]
HZ_PER_MEC2  = 1.235590e20      # electron rest energy as a frequency [Hz]
KEV_PER_MEC2 = 510.999

import glob, re

DATA = os.path.dirname(os.path.abspath(__file__))   # run folders sit next to this script
runs = sorted(d for d in os.listdir(DATA) if glob.glob(f"{DATA}/{d}/raytrace/spectrum_part_*"))

p = argparse.ArgumentParser(description="Plot the spectrum of an H-AMR ray-tracing run.")
p.add_argument("name", nargs="?", help="run folder name, e.g. XRB_LowEdd_MAD_dump22200_job4040924 (or a path)")
p.add_argument("--run", help="part of a run folder name (e.g. MAD, SANE_dump22200, job4040924)")
p.add_argument("--dump", type=int, help="dump number (default: taken from the folder name)")
p.add_argument("--angles", type=float, nargs=2, default=(0, 180), metavar=("DEG_MIN", "DEG_MAX"),
               help="viewing-angle range from the spin axis in degrees (default: 0 180 = all)")
p.add_argument("--list", action="store_true", help="list the available runs and exit")
a = p.parse_args()
a.run = a.name or a.run

def show(names):
    for d in names:
        rec = " + photon list" if glob.glob(f"{DATA}/{d}/raytrace/record_part_*") else ""
        print(f"  {d}   (spectrum{rec})")

if a.list or not a.run:
    print(f"Runs in {DATA}:"); show(runs)
    if not a.list: print("\nChoose one with --run <part of the name>")
    raise SystemExit

if os.path.isdir(a.run):
    a.run_dir = os.path.abspath(a.run).rstrip("/")
else:
    hits = [d for d in runs if a.run.lower() in d.lower()]
    if len(hits) != 1:
        print(f"--run {a.run!r} matches {len(hits)} runs" + (":" if hits else ". Available:"))
        show(hits or runs)
        raise SystemExit("Give more of the name." if hits else "")
    a.run_dir = f"{DATA}/{hits[0]}"
if a.dump is None:
    m = re.search(r"dump(\d+)", os.path.basename(a.run_dir))
    files = glob.glob(f"{a.run_dir}/raytrace/spectrum_part_*")
    a.dump = int(m.group(1)) if m else int(files[0].rsplit("_", 1)[1])

fn = f"{a.run_dir}/raytrace/spectrum_part_{a.dump}"
h = np.fromfile(fn, dtype=np.float32, count=20)
n_th, n_ph, n_E, n_col = (int(v) for v in h[:4])
lnE0, dlnE = h[4], h[5]
s = np.fromfile(fn, dtype=np.float64, offset=20 * 4).reshape(n_th, n_ph, n_E, n_col)

E = np.exp(lnE0 + dlnE * np.arange(n_E))                    # [m_e c^2]
edges = np.linspace(0, np.pi, n_th + 1)
omega = 2 * np.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
i0, i1 = round(a.angles[0] / 180 * n_th), round(a.angles[1] / 180 * n_th)
scale = 4 * np.pi / omega[i0:i1].sum()                      # isotropic-equivalent (=1 for all angles)
sel = lambda col: s[i0:i1, :, :, col].sum(axis=(0, 1)) * ERG_PER_MEC2 / dlnE * scale
tot, direct, scat = sel(1), sel(12), sel(15)
nphot = s[i0:i1, :, :, 11].sum(axis=(0, 1))

run = os.path.basename(os.path.normpath(a.run_dir))
tag = f"{run}_{a.angles[0]:g}-{a.angles[1]:g}deg"
np.savetxt(f"spectrum_{tag}.txt", np.column_stack([E * KEV_PER_MEC2, E * HZ_PER_MEC2, tot, direct, scat, nphot]),
           fmt="%.6e", header=f"{fn}  angles {a.angles[0]:g}-{a.angles[1]:g} deg  (isotropic-equivalent nuL_nu)\n"
                              "E_keV nu_Hz nuLnu_total nuLnu_direct nuLnu_scattered N_photons")
print(f"{tag}: L = {tot.sum() * dlnE:.3e} erg/s")

plt.figure(figsize=(8, 5))
for y, c, l in [(tot, "k", "total"), (direct, "tab:red", "direct (synchrotron)"), (scat, "tab:green", "scattered (Compton)")]:
    plt.loglog(E * KEV_PER_MEC2, y, color=c, lw=2 if l == "total" else 1.2, label=l)
plt.ylim(tot.max() * 1e-6, tot.max() * 3); plt.xlim(1e-7, 1e4)
plt.xlabel("photon energy  [keV]"); plt.ylabel(r"$\nu L_\nu$  [erg/s]")
plt.title(f"{run}, dump {a.dump}, viewing angle {a.angles[0]:g}–{a.angles[1]:g}°")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f"spectrum_{tag}.png", dpi=130)
