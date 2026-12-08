"""Read H-AMR ray-tracing spectrum files (raytrace/spectrum_part_<dump>) from any HAMR branch.

File layout (all branches so far): 20 x float32 header, then float64 array
(N_TH, N_PHI, N_E, NSPECT) in C order, little-endian. What the NSPECT columns and the
header slots mean depends on the branch, so it is looked up in LAYOUTS:
  legacy17 : older builds, 17 columns (e.g. XRB_LowEdd_MAD_dump22200_job4040924)
  dev24    : RHAMR_DEV builds with RAD_MC off, 24 columns incl. emission process
             (see the Notion page "Reading and plotting H-AMR MC spectra")
The layout is guessed from NSPECT and then *verified* with sum rules the columns must obey
(SEE = SEE0 + SEES; for dev24 also SEE = sum of the process columns). Unknown NSPECT, a failed
check, or RAD_MC != 0 in the run's config.h stops with an error; pass layout=... to force one.
Run metadata (SOURCE_COMMIT, RAD_MC, TE_FACTOR from config.h) is collected when present.
Reading code and solid-angle weighting follow atakan_scripts/plot_spectrum.py.

    from hamr_spectrum import read_spectrum, nulnu
    sp = read_spectrum("/path/RT_DATA/XRB_LowEdd_SANE_dump22200_job4303462")
    E_keV, y = nulnu(sp, "SEE", angles=(0, 180))     # isotropic-equivalent nuL_nu [erg/s]
    print(sp.describe())

Command line:  python hamr_spectrum.py <run folder or spectrum file> [--layout dev24]
"""
import glob, os, re
import numpy as np

ERG_PER_MEC2 = 8.187105e-7      # electron rest energy [erg]
KEV_PER_MEC2 = 510.999

_COLS17 = ["SNE", "SEE", "STABS", "STSCATT", "SX1", "SX2", "SX3", "SW0", "SB", "STHETA",
           "SNSCATT", "SNPH", "SEE0", "SEE02", "SEE2", "SEES", "SEES2"]
_HDR = ["N_THBINS", "N_PHIBINS", "N_EBINS", "NSPECT", "lE0", "dlE",
        "photons_created_1e6", "photons_dumped_1e6", "photons_scattered_1e6", "scatterings_1e6",
        "mdot_edd", "L_HAMR_edd"]

LAYOUTS = {
    "legacy17": dict(
        ncol=17, columns=_COLS17,
        # slots 12-13 hold different quantities than in dev24 (e.g. 1.37 and 3.46e12); meaning unknown
        header=_HDR + ["hdr12_unknown", "hdr13_unknown", "mass_density_scale"]),
    "dev24": dict(
        ncol=24, columns=_COLS17 + ["SEEP_SYNC", "SEEP_FF", "SEEP_BF", "SEEP_BF_FEK",
                                    "SEEP_LINES", "SEEP_PAINTED", "SEEP_FEKA"],
        header=_HDR + ["te_factor", "t_code", "mass_density_scale"]),
}
DESCRIPTION = {
    "SNE": "sum weight (photon number rate)", "SEE": "sum weight*E, all photons (total spectrum)",
    "STABS": "sum weight*tau_abs (raw)", "STSCATT": "sum weight*tau_scatt (raw)",
    "SX1": "mean emission x1", "SX2": "mean emission x2", "SX3": "mean emission x3",
    "SW0": "mean weight at creation", "SB": "mean B at creation", "STHETA": "mean Theta_e at creation",
    "SNSCATT": "sum number of scatterings", "SNPH": "number of superphotons in bin",
    "SEE0": "sum weight*E, unscattered", "SEE02": "sum (weight*E)^2, unscattered",
    "SEE2": "sum (weight*E)^2, all", "SEES": "sum weight*E, scattered", "SEES2": "sum (weight*E)^2, scattered",
    "SEEP_SYNC": "sum weight*E, synchrotron-emitted", "SEEP_FF": "sum weight*E, free-free-emitted",
    "SEEP_BF": "sum weight*E, bound-free", "SEEP_BF_FEK": "sum weight*E, bound-free Fe K",
    "SEEP_LINES": "sum weight*E, lines", "SEEP_PAINTED": "sum weight*E, painted",
    "SEEP_FEKA": "sum weight*E, Fe K-alpha",
}
ENERGY_COLS = {"SEE", "SEE0", "SEES"} | {c for c in DESCRIPTION if c.startswith("SEEP_")}  # sum w*E: -> erg/s


class Spectrum:
    """Spectrum file contents: data (N_TH, N_PHI, N_E, NSPECT), header dict, layout, column map, run metadata."""

    def col(self, name):
        if name not in self.columns:
            raise KeyError(f"column {name!r} not in layout {self.layout}: {list(self.columns)}")
        return self.columns[name]

    def describe(self):
        """Text lines: layout, provenance, checks, column map (for output headers)."""
        h, m = self.header, self.meta
        out = [f"file {self.file}",
               f"layout {self.layout} ({self.layout_source}); bins theta={h['N_THBINS']} phi={h['N_PHIBINS']} "
               f"E={h['N_EBINS']} columns={h['NSPECT']}",
               f"commit {m['commit'] or 'unknown'}; config.h {'RAD_MC=%s TE_FACTOR=%s' % (m['RAD_MC'], m['TE_FACTOR']) if m['config'] else 'missing'}",
               "checks " + "; ".join(f"{k}={v:.6f}" for k, v in self.checks.items())]
        out += [f"col {i:2d} {c:13s} {DESCRIPTION[c]}" for c, i in self.columns.items()]
        return out


def _find_file(path):
    if os.path.isfile(path):
        return path
    files = sorted(glob.glob(os.path.join(path, "raytrace", "spectrum_part_*")))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one raytrace/spectrum_part_* in {path}, found {len(files)}")
    return files[0]


def _run_meta(run_dir):
    meta = dict(commit=None, config=False, RAD_MC=None, TE_FACTOR=None)
    f = os.path.join(run_dir, "SOURCE_COMMIT")
    if os.path.isfile(f):
        meta["commit"] = open(f).read().strip()
    f = os.path.join(run_dir, "config.h")
    if os.path.isfile(f):
        meta["config"] = True
        txt = open(f, errors="replace").read()
        for key in ("RAD_MC", "TE_FACTOR"):
            m = re.search(rf"^\s*#define\s+{key}\s+\(?\s*([-+0-9.eE]+)", txt, re.M)
            meta[key] = m.group(1) if m else None
    return meta


def read_spectrum(path, layout=None, tol=1e-4):
    """Read a run folder (or a spectrum_part_* file). layout=None: detect from NSPECT and verify."""
    fn = _find_file(path)
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(fn))) if os.path.basename(
        os.path.dirname(fn)) == "raytrace" else os.path.dirname(os.path.abspath(fn))

    h = np.fromfile(fn, dtype="<f4", count=20)                      # header: float32
    n_th, n_ph, n_E, n_col = (int(v) for v in h[:4])
    expected = 80 + 8 * n_th * n_ph * n_E * n_col
    if os.path.getsize(fn) != expected:
        raise ValueError(f"{fn}: size {os.path.getsize(fn)} != {expected} from header {h[:4]}; not this format")

    source = "given"
    if layout is None:
        hits = [k for k, v in LAYOUTS.items() if v["ncol"] == n_col]
        if len(hits) != 1:
            raise ValueError(f"{fn}: NSPECT={n_col} matches layouts {hits}; known: "
                             f"{ {k: v['ncol'] for k, v in LAYOUTS.items()} }. Add a layout or pass layout=.")
        layout, source = hits[0], "detected from NSPECT, checks passed"
    L = LAYOUTS[layout]
    if L["ncol"] != n_col:
        raise ValueError(f"{fn}: NSPECT={n_col} but layout {layout} has {L['ncol']} columns")

    meta = _run_meta(run_dir)
    if meta["RAD_MC"] not in (None, "0"):
        raise ValueError(f"{run_dir}: config.h has RAD_MC={meta['RAD_MC']}; RAD_MC builds change header and "
                         "normalization and no layout describes them yet")

    data = np.fromfile(fn, dtype="<f8", offset=80).reshape(n_th, n_ph, n_E, n_col)   # data: float64
    sp = Spectrum()
    sp.file, sp.run_dir, sp.run = fn, run_dir, os.path.basename(run_dir)
    sp.layout, sp.layout_source, sp.data, sp.meta = layout, source, data, meta
    sp.columns = {c: i for i, c in enumerate(L["columns"])}
    sp.header = {k: (int(v) if i < 4 else float(v)) for i, (k, v) in enumerate(zip(L["header"], h))}
    sp.dlnE = float(h[5])
    sp.E_mec2 = np.exp(h[4] + h[5] * np.arange(n_E))                  # bin centres [m_e c^2]
    sp.E_keV = sp.E_mec2 * KEV_PER_MEC2

    # sum rules the columns must obey if the layout is right
    S = data.sum(axis=(0, 1))
    tot = S[:, sp.col("SEE")].sum()
    sp.checks = {"(SEE0+SEES)/SEE": (S[:, sp.col("SEE0")].sum() + S[:, sp.col("SEES")].sum()) / tot}
    proc = [i for c, i in sp.columns.items() if c.startswith("SEEP_")]
    if proc:
        sp.checks["sum(SEEP)/SEE"] = S[:, proc].sum() / tot
    bad = {k: v for k, v in sp.checks.items() if not abs(v - 1) < tol}
    if bad:
        raise ValueError(f"{fn}: layout {layout} fails sum rules {bad}; the columns mean something else")
    return sp


def theta_slice(sp, angles):
    """Theta-bin index range and 4pi/Omega factor for a viewing-angle range [deg] (from plot_spectrum.py)."""
    n_th = sp.header["N_THBINS"]
    edges = np.linspace(0, np.pi, n_th + 1)
    omega = 2 * np.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    i0, i1 = round(angles[0] / 180 * n_th), round(angles[1] / 180 * n_th)
    return i0, i1, 4 * np.pi / omega[i0:i1].sum()


def nulnu(sp, column="SEE", angles=(0, 180)):
    """(E_keV, y): isotropic-equivalent nuL_nu [erg/s] for an energy column; other columns are just summed."""
    i0, i1, scale = theta_slice(sp, angles)
    y = sp.data[i0:i1, :, :, sp.col(column)].sum(axis=(0, 1))
    if column in ENERGY_COLS:
        y = y * ERG_PER_MEC2 / sp.dlnE * scale
    return sp.E_keV, y


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("path", help="run folder or spectrum_part_* file")
    p.add_argument("--layout", choices=list(LAYOUTS), help="force a layout instead of detecting it")
    a = p.parse_args()
    sp = read_spectrum(a.path, a.layout)
    print("\n".join(sp.describe()))
    print("\nall-sky luminosities [erg/s]:")
    for c in sp.columns:
        if c in ENERGY_COLS:
            print(f"  L_{c:13s} {nulnu(sp, c)[1].sum() * sp.dlnE:.4e}")
    print("header:", {k: v for k, v in sp.header.items() if k not in _HDR[:6]})
