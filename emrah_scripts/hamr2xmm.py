"""Simulate an XMM-Newton EPIC-pn spectrum (XSPEC fakeit, with background) from a HAMR ray-tracing run.

Usage (run heainit first, in mcpython):
    python hamr2xmm.py <run folder> exposure=30 distance=8 nh=0.5 filter=med

Parameters (key=value; defaults in brackets):
    exposure  [30]      exposure time, ks
    distance  [8]       source distance, kpc
    nh        [0.5]     absorption column, 1e22 cm^-2 (tbabs)
    filter    [med]     thin, med or thick (pn full frame only)
    radius    [30]      source extraction radius, arcsec
    bkg       [yes]     include background (ESA blank-sky events)
    angles    [0,180]   viewing-angle range, degrees
    column    [SEE]     spectrum column (SEE total, SEE0, SEES, SEEP_SYNC, ...)
    layout    []        force spectrum-file layout (default: detect)
    abund     [wilm]    tbabs abundance table
    seed      [1]       XSPEC random seed
    outdir    []        default HAMR_RT/Analysis/<dump>/<MAD|SANE>/xmm_pn

Responses: XMM AO-26 pn ARF/RMF per filter (HAMR_RT/instruments/xmm/ao26; ARF from SAS arfgen
incl. encircled energy for an unrecorded region). Background: ESA ghosted blank-sky events for pn
full frame (instruments/xmm/blanksky/pn{t,m,k}ffg_*.fits); the 90" on-axis background spectrum is
made with make_pn_bkg.py on first use. Only the medium-filter blank-sky file is downloaded so far.
Pile-up check: UHB pn full-frame limit 2 counts/s (lower by 2-3 for soft spectra).
"""
import os, subprocess, sys
import numpy as np
import hamr_fakeit as hf

FILTERS = {"thin": "t", "med": "m", "thick": "k"}


def main():
    a = hf.parse_args(sys.argv[1:], dict(exposure=30.0, distance=8.0, nh=0.5, filter="med", radius=30.0,
                                         bkg=True, angles="0,180", column="SEE", layout="", abund="wilm",
                                         seed=1, outdir=""), __doc__)
    if a["filter"] not in FILTERS: raise SystemExit(f"filter must be one of {list(FILTERS)}")
    hf.need_heasoft()
    f = a["filter"]
    spec, outdir, job, ang, inst = hf.setup(a, "xmm_pn")
    rmf = hf.copy_response(f"{inst}/xmm/ao26/pn-{f}-5.rmf", outdir, f"pn_{f}.rmf")
    arf = hf.copy_response(f"{inst}/xmm/ao26/pn-{f}-5.arf", outdir, f"pn_{f}.arf")
    bkg = None
    if a["bkg"]:
        bs = f"{inst}/xmm/blanksky"
        cache = f"{bs}/pn_{f}_ff_bkg_r90.pha"
        if not os.path.exists(cache):
            ev, ex = f"{bs}/pn{FILTERS[f]}ffg_events.fits", f"{bs}/pn{FILTERS[f]}ffg_expn.fits"
            if not (os.path.exists(ev) and os.path.exists(ex)):
                raise SystemExit(f"no blank-sky files for filter={f} in {bs}; download pn{FILTERS[f]}ffg_events.fits "
                                 "and _expn.fits (see instruments/README.md) or use bkg=no")
            subprocess.run([sys.executable, os.path.join(hf.HERE, "make_pn_bkg.py"), ev, ex, cache], check=True)
        bkg = hf.copy_response(cache, outdir, f"pn_{f}_blanksky.pha")
    tab = hf.table_model(spec, a, outdir, job, ang)
    col = "" if a["column"] == "SEE" else f"_{a['column']}"
    stem = f"{job}_{ang}{col}_pn{f}_{a['exposure']:g}ks_{a['distance']:g}kpc_nh{a['nh']:g}"
    backscal = np.pi * (a["radius"] / 0.05) ** 2           # DET units (0.05")^2, as the background
    res = hf.simulate(a, spec, outdir, stem, tab, rmf, arf, bkg, backscal, "XMM", "EPN",
                      dict(FILTER=f, SRC_RAD=(a["radius"], "source radius [arcsec]"),
                           SUBMODE=("PrimeFullWindow", "pn full frame")))
    brate = hf.bkg_rate_in_region(os.path.join(outdir, bkg), os.path.join(outdir, rmf), backscal) if bkg else 0.0
    r = res["model_full"]
    level = "below" if r < 0.7 else "near (soft spectra: limit 2-3x lower)" if r < 2 else "ABOVE"
    hf.report(a, spec, outdir, res, brate,
              [f"pile-up check: {r:.3e} c/s, {level} the UHB full-frame limit of 2 c/s"
               " (fakeit does not simulate pile-up)"])


if __name__ == "__main__":
    main()
