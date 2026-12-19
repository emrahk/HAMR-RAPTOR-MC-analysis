"""Simulate a Chandra ACIS spectrum (XSPEC fakeit, with background) from a HAMR ray-tracing run.

Usage (run heainit first, in mcpython):
    python hamr2chandra.py <run folder> exposure=30 distance=8 nh=0.5 ccdtype=acis-s

Parameters (key=value; defaults in brackets):
    exposure  [30]      exposure time, ks
    distance  [8]       source distance, kpc
    nh        [0.5]     absorption column, 1e22 cm^-2 (tbabs)
    ccdtype   [acis-s]  acis-s (S3 aimpoint) or acis-i (I3 aimpoint)
    subarray  [none]    none, 1/2, 1/4, 1/8: sets the frame time (pile-up check and pileup model)
    nchips    [6]       chips read out (frame time only; subarray runs usually use 1-2)
    pileup    [no]      yes: simulate with the XSPEC pileup model (Davis 2001) in front of the
                        source model; fit such spectra with pileup*tbabs*atable{...}
    alpha     [0.5]     pileup grade-migration parameter
    psffrac   [0.95]    pileup: fraction of the PSF in the central piled-up region
    radius    [2.0]     source extraction radius, arcsec
    bkg       [yes]     include background (blank-sky, CIAO CALDB)
    angles    [0,180]   viewing-angle range, degrees
    column    [SEE]     spectrum column (SEE total, SEE0, SEES, SEEP_SYNC, ...)
    layout    []        force spectrum-file layout (default: detect)
    abund     [wilm]    tbabs abundance table
    seed      [1]       XSPEC random seed
    outdir    []        default HAMR_RT/Analysis/<dump>/<MAD|SANE>/chandra

Responses: Chandra Cycle 29 aimpoint ARF/RMF (HAMR_RT/instruments/chandra/CY29). The ARFs are
"2-pi" ARFs (whole PSF), so a small extraction radius slightly overestimates source counts.
Background: CIAO CALDB ACIS blank-sky events from 2012 on (VFAINT, CTI-corrected), status==0,
grades 0,2,3,4,6, whole chip, cached as instruments/chandra/bkg/<ccd>_blanksky2012.pha. It is not
rescaled to the current particle background.
Output names carry _sub<N> for a subarray and _pu when pile-up is simulated.
Frame time: Chandra POG estimate 41.12*nchips + 2.84*rows - 32.99 ms.
"""
import os, sys
import numpy as np
from astropy.io import fits
import hamr_fakeit as hf

CIAO_CALDB = os.environ.get("CIAO_CALDB", os.path.expanduser("~/miniforge3/envs/ciao-4.19/CALDB"))
SETUP = {"acis-s": dict(tag="aciss", chip=7, bkgfile="acis7sD2012-01-01bkgrnd_ctiN0002.fits"),
         "acis-i": dict(tag="acisi", chip=3, bkgfile="acis3iD2012-01-01bkgrnd_ctiN0002.fits")}
ROWS = {"none": 1024, "1/2": 512, "1/4": 256, "1/8": 128}
PIX = 0.492  # arcsec per ACIS pixel


def acis_bkg(caldb_file, out):
    """Whole-chip blank-sky background PHA (channels 1-1024, BACKSCAL in ACIS pixels^2)."""
    with fits.open(caldb_file, memmap=True) as h:
        e, H = h[1].data, h[1].header
        st = np.asarray(e["status"])
        clean = ~st.any(axis=1) if st.ndim == 2 else (st == 0)          # status is a 32-bit array
        ok = clean & np.isin(e["grade"], [0, 2, 3, 4, 6]) & (e["pi"] >= 1) & (e["pi"] <= 1024)
        counts = np.bincount(e["pi"][ok] - 1, minlength=1024).astype(np.int32)
        chipx, chipy = e["chipx"], e["chipy"]
        area = float((int(chipx.max()) - int(chipx.min()) + 1) * (int(chipy.max()) - int(chipy.min()) + 1))
        exposure = H["EXPOSURE"]
    cols = [fits.Column("CHANNEL", "J", array=np.arange(1, 1025, dtype=np.int32)),
            fits.Column("COUNTS", "J", "counts", array=counts)]
    s = fits.BinTableHDU.from_columns(cols)
    for k, v in dict(EXTNAME="SPECTRUM", TELESCOP="CHANDRA", INSTRUME="ACIS", FILTER="NONE",
                     HDUCLASS="OGIP", HDUCLAS1="SPECTRUM", HDUVERS="1.2.1", HDUCLAS2="BKG",
                     HDUCLAS3="COUNT", CHANTYPE="PI", DETCHANS=1024, TLMIN1=1, TLMAX1=1024, POISSERR=True,
                     EXPOSURE=float(exposure), BACKSCAL=area, AREASCAL=1.0, CORRSCAL=1.0,
                     RESPFILE="none", ANCRFILE="none", BACKFILE="none", CORRFILE="none").items():
        s.header[k] = v
    s.header.add_history(f"from {os.path.basename(caldb_file)}: status==0, grade 0,2,3,4,6, whole chip")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    s.writeto(out, overwrite=True)


def main():
    a = hf.parse_args(sys.argv[1:], dict(exposure=30.0, distance=8.0, nh=0.5, ccdtype="acis-s",
                                         subarray="none", nchips=6, pileup=False, alpha=0.5, psffrac=0.95, radius=2.0, bkg=True, angles="0,180",
                                         column="SEE", layout="", abund="wilm", seed=1, outdir=""), __doc__)
    if a["ccdtype"] not in SETUP: raise SystemExit(f"ccdtype must be one of {list(SETUP)}")
    if a["subarray"] not in ROWS: raise SystemExit(f"subarray must be one of {list(ROWS)}")
    hf.need_heasoft()
    s = SETUP[a["ccdtype"]]
    spec, outdir, job, ang, inst = hf.setup(a, "chandra")
    rmf = hf.copy_response(f"{inst}/chandra/CY29/{s['tag']}_aimpt_cy29.rmf", outdir, f"{s['tag']}_cy29.rmf")
    arf = hf.copy_response(f"{inst}/chandra/CY29/{s['tag']}_aimpt_cy29.arf", outdir, f"{s['tag']}_cy29.arf")
    bkg = None
    if a["bkg"]:
        cache = f"{inst}/chandra/bkg/{s['tag']}_blanksky2012.pha"
        if not os.path.exists(cache):
            src = f"{CIAO_CALDB}/data/chandra/acis/bkgrnd/{s['bkgfile']}"
            if not os.path.exists(src):
                raise SystemExit(f"{src} not found: is CIAO's CALDB installed (conda env ciao-4.19)?")
            acis_bkg(src, cache)
        bkg = hf.copy_response(cache, outdir, f"{s['tag']}_blanksky.pha")
    tab = hf.table_model(spec, a, outdir, job, ang)
    col = "" if a["column"] == "SEE" else f"_{a['column']}"
    sub = "" if a["subarray"] == "none" else "_sub" + a["subarray"].split("/")[1]
    pu = "_pu" if a["pileup"] else ""
    stem = f"{job}_{ang}{col}_{s['tag']}{sub}{pu}_{a['exposure']:g}ks_{a['distance']:g}kpc_nh{a['nh']:g}"
    backscal = np.pi * (a["radius"] / PIX) ** 2
    frame = (41.12 * a["nchips"] + 2.84 * ROWS[a["subarray"]] - 32.99) / 1e3
    # XSPEC pileup: fr_time max_ph g0 alpha psffrac nregions fracexpo
    prefix = ("pileup", [round(frame, 4), 5, 1, a["alpha"], a["psffrac"], 1, 1]) if a["pileup"] else None
    keys = dict(SRC_RAD=(a["radius"], "source radius [arcsec]"), CCDTYPE=(a["ccdtype"], "aimpoint"),
                SUBARRAY=(a["subarray"], "subarray"), NCHIPS=(a["nchips"], "chips read out"),
                FRAMETIM=(round(frame, 4), "frame time [s], POG formula"),
                PILEUP=(a["pileup"], "XSPEC pileup model used in simulation"))
    if a["pileup"]:
        keys.update(PU_ALPHA=(a["alpha"], "pileup grade-migration alpha"),
                    PU_PSFFR=(a["psffrac"], "pileup psffrac"))
    res = hf.simulate(a, spec, outdir, stem, tab, rmf, arf, bkg, backscal, "CHANDRA", "ACIS", keys, prefix)
    brate = hf.bkg_rate_in_region(os.path.join(outdir, bkg), os.path.join(outdir, rmf), backscal) if bkg else 0.0
    cpf = res["model_full"] * frame
    level = "negligible" if cpf < 0.02 else "mild" if cpf < 0.1 else "significant" if cpf < 0.3 else "severe"
    note = (f"simulated with pileup (fr_time {frame:.4g}, alpha {a['alpha']:g}, psffrac {a['psffrac']:g}); "
            "fit with pileup*tbabs*atable" if a["pileup"] else "pile-up NOT simulated (pileup=no)")
    hf.report(a, spec, outdir, res, brate,
              [f"pile-up check: {res['model_full']:.3e} c/s x frame {frame:.2f} s = {cpf:.3f} counts/frame ({level})",
               note])


if __name__ == "__main__":
    main()
