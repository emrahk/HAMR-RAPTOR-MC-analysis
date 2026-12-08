"""Turn an H-AMR ray-tracing spectrum into an XSPEC PHA + RSP pair with ftflx2xsp.

Idealised instrument: perfect energy resolution (diagonal response), constant
effective area (default 5000 cm^2), given exposure (default 10 ks).

Steps
 1. hamr_spectrum.py reads spectrum_part_<dump> (any known HAMR layout, verified by sum rules)
    and gives nuL_nu of the chosen column (default SEE = total) for the viewing-angle range.
    The nuL_nu table (all energy columns) and a plot are written, headed by layout, commit and column map.
 2. nuL_nu [erg/s per ln E] -> photon flux per bin at distance d:
        F_i = nuLnu_i * dlnE / (E_i * keV) / (4 pi d^2)          [ph/cm^2/s]
    expected counts C_i = F_i * A * T; by default a Poisson draw of C_i.
 3. ftflx2xsp writes a PHA (RATE = flux, EXPOSURE = 1 s) and a unit diagonal RSP (1 cm^2).
 4. astropy fixes them up: RSP MATRIX = A; PHA gets EXPOSURE = T, RESPFILE, and an integer
    COUNTS column (POISSERR = T), or with --noiseless a RATE [counts/s] column with sqrt(C)/T errors.
    The PHA header records run, layout, column used, commit, te_factor, distance and angles.
    The RSP depends only on area and energy grid, so it is named ideal_<A>cm2_<n>ch_<range>keV.rsp
    and shared by all spectra with that grid (RESPFILE must fit in 68 characters).

Needs HEASoft initialised (heainit) in the shell that runs this, and astropy (mcpython).

Usage (writes to HAMR_RT/Analysis/<dump>/<MAD|SANE>/):
    python spec2pha.py /path/to/RT_DATA/XRB_LowEdd_MAD_dump22200_job4040924
    python spec2pha.py <run_dir> --angles 0 22.5 --dist-kpc 5 --exposure 2e4 --area 5000
    python spec2pha.py <run_dir> --column SEEP_SYNC      # synchrotron-emitted photons only (24-col runs)
"""
import argparse, os, re, shutil, subprocess
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hamr_spectrum import read_spectrum, nulnu, LAYOUTS, ENERGY_COLS, KEV_PER_MEC2

KEV = 1.602176634e-9            # erg
KPC = 3.0856775814913673e21     # cm

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("run_dir", help="run folder, e.g. .../RT_DATA/XRB_LowEdd_MAD_dump22200_job4040924")
p.add_argument("--angles", type=float, nargs=2, default=(0, 180), metavar=("DEG_MIN", "DEG_MAX"),
               help="viewing-angle range in degrees (default 0 180 = all angles)")
p.add_argument("--column", default="SEE", help="spectrum column to convert (default SEE = total; e.g. SEE0, SEES, SEEP_SYNC)")
p.add_argument("--layout", choices=list(LAYOUTS), help="force a file layout instead of detecting it")
p.add_argument("--dist-kpc", type=float, default=8.0, help="source distance [kpc] (default 8)")
p.add_argument("--area", type=float, default=5000.0, help="effective area [cm^2] (default 5000)")
p.add_argument("--exposure", type=float, default=1e4, help="exposure [s] (default 1e4)")
p.add_argument("--emin", type=float, default=0.1, help="lowest channel energy [keV] (default 0.1)")
p.add_argument("--emax", type=float, default=1000.0, help="highest channel energy [keV] (default 1000)")
p.add_argument("--noiseless", action="store_true", help="expected counts as RATE, no Poisson draw")
p.add_argument("--seed", type=int, default=1, help="random seed for the Poisson draw")
p.add_argument("--outdir", help="output folder (default HAMR_RT/Analysis/<dump>/<MAD|SANE>)")
a = p.parse_args()

if not shutil.which("ftflx2xsp"):
    raise SystemExit("ftflx2xsp not found: run heainit first.")
env = dict(os.environ, HEADASPROMPT="/dev/null")   # ftools must not ask on /dev/tty
def ftool(*args):
    print("  $", " ".join(args))
    subprocess.run(args, check=True, env=env, stdin=subprocess.DEVNULL, cwd=outdir)

spec = read_spectrum(a.run_dir, a.layout)
if a.column not in ENERGY_COLS:
    raise SystemExit(f"--column {a.column}: not an energy column of layout {spec.layout}: "
                     f"{[c for c in spec.columns if c in ENERGY_COLS]}")
spec.col(a.column)
run_dir, run = spec.run_dir, spec.run
dump = re.search(r"dump(\d+)", run).group(1)
state = re.search(r"_(MAD|SANE)_", run).group(1)
hamr_rt = os.path.dirname(os.path.dirname(run_dir))       # .../HAMR_RT  (run_dir = HAMR_RT/RT_DATA/<run>)
outdir = a.outdir or os.path.join(hamr_rt, "Analysis", dump, state)
os.makedirs(outdir, exist_ok=True)

# 1. spectrum from the reader; nuL_nu table of all energy columns + plot, for this angle range
ang = f"{a.angles[0]:g}-{a.angles[1]:g}deg"
short = re.sub(r"_dump\d+_", "_", run)                    # dump is in the output folder name already
info = spec.describe()
cols = [c for c in spec.columns if c in ENERGY_COLS]
E = spec.E_keV
table = np.column_stack([E] + [nulnu(spec, c, a.angles)[1] for c in cols] + [nulnu(spec, "SNPH", a.angles)[1]])
np.savetxt(os.path.join(outdir, f"spectrum_{short}_{ang}.txt"), table, fmt="%.6e",
           header="\n".join(info + [f"angles {ang}; isotropic-equivalent nuL_nu [erg/s]",
                                     "E_keV " + " ".join(f"nuLnu_{c}" for c in cols) + " N_superphotons"]))
plt.figure(figsize=(8, 5))
for c, y in zip(cols, table[:, 1:-1].T):
    if y.any():
        plt.loglog(E, y, lw=2 if c == "SEE" else 1.2, label=c)
top = table[:, 1 + cols.index("SEE")].max()
plt.ylim(top * 1e-6, top * 3); plt.xlim(1e-7, 1e4)
plt.xlabel("photon energy  [keV]"); plt.ylabel(r"$\nu L_\nu$  [erg/s]")
plt.title(f"{run}, {ang}, layout {spec.layout}", fontsize=9)
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(outdir, f"spectrum_{short}_{ang}.png"), dpi=130); plt.close()
E, nuLnu = nulnu(spec, a.column, a.angles)
nmc = nulnu(spec, "SNPH", a.angles)[1]

# 2. photon flux per bin and counts
dlnE = np.log(E[1] / E[0])
edges = E[0] * np.exp(dlnE * (np.arange(E.size + 1) - 0.5))   # one array, so hi[i] == lo[i+1] exactly
lo, hi = edges[:-1], edges[1:]
k = (lo >= a.emin) & (hi <= a.emax)
E, lo, hi, nuLnu, nmc = E[k], lo[k], hi[k], nuLnu[k], nmc[k]
d = a.dist_kpc * KPC
F = nuLnu * dlnE / (E * KEV) / (4 * np.pi * d**2)          # ph/cm^2/s in each bin
C = F * a.area * a.exposure                                 # expected counts
N = C if a.noiseless else np.random.default_rng(a.seed).poisson(C).astype(float)
Fobs = N / (a.area * a.exposure)
Ferr = np.sqrt(np.maximum(N, 1)) / (a.area * a.exposure)

tag = (f"{short}_{ang}_{a.dist_kpc:g}kpc_{a.exposure/1e3:g}ks_{a.area:g}cm2"
       + ("" if a.column == "SEE" else f"_{a.column}") + ("_noiseless" if a.noiseless else ""))
txt, pha = tag + "_flx2xsp.txt", tag + ".pha"
rsp = f"ideal_{a.area:g}cm2_{lo.size}ch_{lo[0]:.3g}-{hi[-1]:.4g}keV.rsp"
P = lambda f: os.path.join(outdir, f)
np.savetxt(P(txt), np.column_stack([lo, hi, Fobs, Ferr]), fmt="%.8e")   # ftflx2xsp takes no comment lines
with open(P(txt.replace(".txt", ".info")), "w") as f:
    f.write("\n".join(info) + f"\ncolumn used {a.column}; {ang} d={a.dist_kpc} kpc A={a.area} cm2 T={a.exposure} s "
            f"seed={a.seed} noiseless={a.noiseless}\ncolumns of {txt}: E_lo_keV E_hi_keV flux_ph/cm2/s err\n")

# 3. ftflx2xsp: unit diagonal response, RATE = flux
ftool("ftflx2xsp", f"infile={txt}", f"phafile={pha}", f"rspfile={rsp}", "xunit=keV", "yunit=ph/cm^2/s",
      "first=1", "clobber=yes")

# 4. effective area into the response, exposure and counts into the spectrum.
#    Both tables are rebuilt with fixed-length columns (ftflx2xsp writes MATRIX as variable-length).
def rebuild(hdu, cols, **keys):
    new = fits.BinTableHDU.from_columns(cols, header=hdu.header)   # keeps EXTNAME, HDUCLAS*, ...
    for key, val in dict(TELESCOP="IDEAL", INSTRUME="IDEAL", FILTER="NONE", **keys).items():
        new.header[key] = val
    return new

with fits.open(P(rsp)) as h:
    m, eb = h["MATRIX"], h["EBOUNDS"]
    if len(m.data) != lo.size: raise SystemExit(f"ftflx2xsp made {len(m.data)} channels, expected {lo.size}")
    one = np.ones(lo.size, dtype=np.int16)
    mat = rebuild(m, [fits.Column("ENERG_LO", "D", "keV", array=m.data["ENERG_LO"]),
                      fits.Column("ENERG_HI", "D", "keV", array=m.data["ENERG_HI"]),
                      fits.Column("N_GRP", "I", array=one),
                      fits.Column("F_CHAN", "I", array=np.arange(1, lo.size + 1, dtype=np.int16)),
                      fits.Column("N_CHAN", "I", array=one),
                      fits.Column("MATRIX", "E", "cm**2", array=np.full(lo.size, a.area, dtype=np.float32))],
                  HDUCLAS3="FULL")
    ebn = rebuild(eb, eb.columns)
    for hdu, col in ((mat, 4), (ebn, 1)):                          # channel numbering 1..n
        hdu.header[f"TLMIN{col}"], hdu.header[f"TLMAX{col}"] = 1, lo.size
    fits.HDUList([h[0].copy(), mat, ebn]).writeto(P(rsp), overwrite=True)

with fits.open(P(pha)) as h:
    sp = h["SPECTRUM"]
    chan = fits.Column("CHANNEL", "J", array=sp.data["CHANNEL"])
    if a.noiseless:                  # RATE [counts/s], errors sqrt(C)/T
        cols = [chan, fits.Column("RATE", "E", "counts/s", array=N / a.exposure),
                fits.Column("STAT_ERR", "E", "counts/s", array=np.sqrt(np.maximum(N, 1)) / a.exposure)]
        keys = dict(POISSERR=False, HDUCLAS3="RATE")
    else:                            # integer Poisson counts
        cols = [chan, fits.Column("COUNTS", "J", "counts", array=N.astype(np.int32))]
        keys = dict(POISSERR=True, HDUCLAS3="COUNT")
    new = rebuild(sp, cols, EXPOSURE=a.exposure, RESPFILE=rsp, ANCRFILE="none", BACKFILE="none",
                  AREASCAL=1.0, BACKSCAL=1.0, **keys)
    new.header.comments["EXPOSURE"] = "Exposure time [s]"
    new.header["TLMIN1"], new.header["TLMAX1"] = 1, lo.size
    m = spec.meta
    for key, val, com in [("OBJECT", short, "HAMR run (dump in folder name)"),
                          ("HAMRRUN", run, "RT_DATA run folder"),
                          ("HAMRLAY", spec.layout, "spectrum file layout (hamr_spectrum.py)"),
                          ("HAMRCOL", a.column, "spectrum column converted"),
                          ("HAMRNCOL", spec.header["NSPECT"], "columns in spectrum file"),
                          ("HAMRCOMM", (m["commit"] or "unknown")[:40], "HAMR source commit"),
                          ("TEFACTOR", spec.header.get("te_factor", "unknown"), "te_factor from file header"),
                          ("ANGMIN", a.angles[0], "viewing angle min [deg]"),
                          ("ANGMAX", a.angles[1], "viewing angle max [deg]"),
                          ("DIST_KPC", a.dist_kpc, "assumed distance [kpc]")]:
        new.header[key] = (val, com)
    for line in info:
        new.header.add_history(line)
    fits.HDUList([h[0].copy(), new]).writeto(P(pha), overwrite=True)

band = (lo >= 2) & (hi <= 10)
print(f"\n{tag}\n  {k.sum()} channels {lo[0]:.3g}-{hi[-1]:.4g} keV;  total counts {N.sum():.4g}"
      f"  (expected {C.sum():.4g});  2-10 keV flux {np.sum(F[band]*E[band]*KEV):.3e} erg/cm2/s"
      f"\n  min MC photons per bin {nmc.min():.0f} (MC rel. error <= {1/np.sqrt(max(nmc.min(),1)):.2%})"
      f"\n  in {outdir}:\n    {pha}\n    {rsp}")
