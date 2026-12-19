"""Shared code for hamr2chandra.py and hamr2xmm.py: HAMR spectrum -> XSPEC fakeit spectrum with background.

Steps
 1. hamr_spectrum.read_spectrum reads the run (any known layout); nulnu() gives nuL_nu of the
    chosen column for the viewing-angle range.
 2. Photon flux per bin at D_REF = 10 kpc -> XSPEC additive table model (ftflx2tab), so
    atable norm = (D_REF / distance)^2. Model: tbabs(nH) * atable{hamr}.
 3. A template source PHA (zero counts) carries EXPOSURE, BACKSCAL = source-region area,
    RESPFILE/ANCRFILE and BACKFILE. fakeit is run on it (fakeit would otherwise copy the
    background's BACKSCAL into the source spectrum).
 4. The fake source and background spectra are renamed to .pha, given HAMR keywords
    (run, layout, column, commit, distance, nH, angles, seed) and grouped with ftgrouppha.

Requires HEASoft (heainit) for ftflx2tab, xspec and ftgrouppha; runs in mcpython (astropy).
Instrument files live in HAMR_RT/instruments (see the README there).
"""
import os, re, shutil, subprocess, sys
import numpy as np
from astropy.io import fits
from hamr_spectrum import read_spectrum, nulnu, ENERGY_COLS, LAYOUTS

KEV = 1.602176634e-9            # erg
KPC = 3.0856775814913673e21     # cm
D_REF = 10.0                    # kpc, distance of the table model at norm = 1
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- command line
def parse_args(argv, defaults, doc):
    """'<run_dir> key=value ...' (ftools style). Types follow the defaults; help/-h prints doc."""
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(doc); raise SystemExit(0)
    run, args = None, dict(defaults)
    for tok in argv:
        if "=" not in tok:
            if run is not None:
                raise SystemExit(f"two run folders given: {run!r} and {tok!r}")
            run = tok; continue
        k, v = tok.split("=", 1)
        k = k.strip().lower()
        if k not in args:
            raise SystemExit(f"unknown parameter {k!r}; known: {', '.join(args)}")
        d = defaults[k]
        args[k] = (float(v) if isinstance(d, float) else int(v) if isinstance(d, int) and not isinstance(d, bool)
                   else v.lower() in ("y", "yes", "true", "1") if isinstance(d, bool) else v)
    if run is None:
        raise SystemExit("no HAMR run folder given")
    args["run"] = run
    a = [float(x) for x in str(args["angles"]).split(",")]
    if len(a) != 2: raise SystemExit("angles=MIN,MAX in degrees, e.g. angles=0,180")
    args["angles"] = tuple(a)
    return args


def need_heasoft():
    for tool in ("ftflx2tab", "xspec", "ftgrouppha"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found: run heainit first (not in a CIAO terminal).")


ENV = dict(os.environ, HEADASPROMPT="/dev/null")


def ftool(cwd, *args):
    subprocess.run(args, check=True, env=ENV, stdin=subprocess.DEVNULL, cwd=cwd,
                   stdout=subprocess.DEVNULL)


def run_xspec(cwd, lines):
    """Run xspec with the given commands; return its output; stop on XSPEC errors."""
    r = subprocess.run(["xspec"], input="\n".join(lines + ["exit"]) + "\n", text=True,
                       capture_output=True, env=ENV, cwd=cwd)
    out = r.stdout + r.stderr
    bad = [l for l in out.splitlines() if re.search(r"\*\*\*XSPEC Error|^Error|cannot read", l)]
    if bad:
        raise SystemExit("XSPEC failed:\n  " + "\n  ".join(bad) + f"\n(commands: {lines})")
    return out


# ---------------------------------------------------------------- HAMR spectrum
def setup(args, inst_dirname):
    """Read the run, decide output folder and file stem."""
    spec = read_spectrum(args["run"], args["layout"] or None)
    col = args["column"]
    if col not in ENERGY_COLS or col not in spec.columns:
        raise SystemExit(f"column={col}: energy columns of layout {spec.layout}: "
                         f"{[c for c in spec.columns if c in ENERGY_COLS]}")
    run = spec.run
    dump = re.search(r"dump(\d+)", run).group(1)
    state = re.search(r"_(MAD|SANE)_", run).group(1)
    hamr_rt = os.path.dirname(os.path.dirname(spec.run_dir))
    outdir = args["outdir"] or os.path.join(hamr_rt, "Analysis", dump, state, inst_dirname)
    os.makedirs(outdir, exist_ok=True)
    job = (re.search(r"(job\d+)", run) or re.search(r"(.*)", run)).group(1)
    ang = f"{args['angles'][0]:g}-{args['angles'][1]:g}deg"
    return spec, outdir, job, ang, os.path.join(hamr_rt, "instruments")


def table_model(spec, args, outdir, job, ang, emin=0.01, emax=200.0):
    """XSPEC additive table model of the HAMR spectrum at D_REF; returns its file name."""
    col = args["column"]
    name = f"{job}_{ang}_{col}_hamr.mod"
    E, y = nulnu(spec, col, args["angles"])
    edges = E[0] * np.exp(spec.dlnE * (np.arange(E.size + 1) - 0.5))
    lo, hi = edges[:-1], edges[1:]
    k = (lo >= emin) & (hi <= emax)
    F = y[k] * spec.dlnE / (E[k] * KEV) / (4 * np.pi * (D_REF * KPC) ** 2)   # ph/cm^2/s per bin
    txt = name.replace(".mod", ".txt")
    np.savetxt(os.path.join(outdir, txt), np.column_stack([lo[k], hi[k], F]), fmt="%.10e")
    ftool(outdir, "ftflx2tab", f"infile={txt}", "modelname=hamr", f"outfile={name}", "nspec=1",
          "additive=yes", "redshift=no", "xunit=keV", "yunit=ph/cm^2/s", "clobber=yes")
    return name


# ---------------------------------------------------------------- spectra
def template(path, nchan, first, exposure, backscal, rmf, arf, bkg, telescop, instrume, extra=None):
    """Zero-count source PHA carrying the keywords fakeit should use."""
    cols = [fits.Column("CHANNEL", "J", array=np.arange(first, first + nchan, dtype=np.int32)),
            fits.Column("COUNTS", "J", "counts", array=np.zeros(nchan, dtype=np.int32))]
    h = fits.BinTableHDU.from_columns(cols)
    keys = dict(EXTNAME="SPECTRUM", TELESCOP=telescop, INSTRUME=instrume, FILTER="NONE",
                HDUCLASS="OGIP", HDUCLAS1="SPECTRUM", HDUVERS="1.2.1", HDUCLAS2="TOTAL", HDUCLAS3="COUNT",
                CHANTYPE="PI", DETCHANS=nchan, TLMIN1=first, TLMAX1=first + nchan - 1, POISSERR=True,
                SYS_ERR=0, GROUPING=0, QUALITY=0, EXPOSURE=float(exposure), BACKSCAL=float(backscal),
                AREASCAL=1.0, CORRSCAL=1.0, RESPFILE=rmf, ANCRFILE=arf, BACKFILE=bkg or "none",
                CORRFILE="none")
    keys.update(extra or {})
    for k, v in keys.items():
        h.header[k] = v
    h.writeto(path, overwrite=True)


def simulate(args, spec, outdir, stem, tab, rmf, arf, bkg, src_backscal, telescop, instrume, extra_keys,
             prefix=None):
    """fakeit on a template; returns dict of rates parsed from XSPEC.

    prefix = (component, [parameter values]) puts a component in front of tbabs*atable for the
    simulation only (e.g. the Chandra pileup model); rates without it are reported as well.
    """
    for f in (rmf, arf, bkg):
        if f and len(f) > 68:
            raise SystemExit(f"{f}: longer than 68 characters (FITS keyword limit)")
    if len(stem) + 8 > 68:
        raise SystemExit(f"{stem}: file name too long for the BACKFILE keyword")
    with fits.open(os.path.join(outdir, rmf)) as r:
        eb = r["EBOUNDS"].data
        nchan, first = len(eb), int(eb["CHANNEL"][0])
    T = args["exposure"] * 1e3
    norm = (D_REF / args["distance"]) ** 2
    tmpl = f"{stem}_tmpl.pha"
    template(os.path.join(outdir, tmpl), nchan, first, T, src_backscal, rmf, arf, bkg, telescop, instrume,
             {"FILTER": extra_keys.get("FILTER", "NONE")})
    base = f"tbabs*atable{{{tab}}} & {args['nh']} & {norm:.8g}"
    sim_model = []
    if prefix:
        comp, pars = prefix
        sim_model = [f"model {comp}*" + base.replace(" & ", " & " + " & ".join(f"{p:g}" for p in pars) + " & ", 1)]
    out = run_xspec(outdir, [
        f"abund {args['abund']}", "xsect vern", f"xset seed {args['seed']}", "chatter 10",
        f"data {tmpl}",
        f"model {base}",
        "show rates",                                   # 1: full band, without prefix
        "ignore **-0.5 8.0-**", "show rates",           # 2: 0.5-8 keV, without prefix
        "notice all"] + sim_model + [
        "show rates",                                   # 3: full band, simulated model
        f"fakeit & y & & {stem}.fak & {T:.6g} & /",
        "ignore **-0.5 8.0-**", "show rates"])          # 4: 0.5-8 keV, simulated model and data
    os.remove(os.path.join(outdir, tmpl))

    def grab(pat):
        return [float(x) for x in re.findall(pat, out)]
    model_rates = grab(r"Model predicted rate:\s*([0-9.Ee+-]+)")
    net = grab(r"Net count rate \(cts/s\) for Spectrum:1\s+([0-9.Ee+-]+)")
    totals = grab(r"Spectral data counts:\s*([0-9.Ee+-]+)")
    if len(model_rates) != 4:
        raise SystemExit(f"could not read the model rates from XSPEC output (got {model_rates})")

    # rename .fak -> .pha, fix BACKFILE, add HAMR keywords
    src, sbkg = f"{stem}.pha", f"{stem}_bkg.pha"
    os.replace(os.path.join(outdir, f"{stem}.fak"), os.path.join(outdir, src))
    has_bkg = os.path.exists(os.path.join(outdir, f"{stem}_bkg.fak"))
    if has_bkg:
        os.replace(os.path.join(outdir, f"{stem}_bkg.fak"), os.path.join(outdir, sbkg))
    m = spec.meta
    keys = dict(HAMRRUN=(spec.run, "RT_DATA run folder"), HAMRLAY=(spec.layout, "spectrum file layout"),
                HAMRCOL=(args["column"], "spectrum column simulated"),
                HAMRCOMM=((m["commit"] or "unknown")[:40], "HAMR source commit"),
                TEFACTOR=(spec.header.get("te_factor", "unknown"), "te_factor from file header"),
                ANGMIN=(args["angles"][0], "viewing angle min [deg]"),
                ANGMAX=(args["angles"][1], "viewing angle max [deg]"),
                DIST_KPC=(args["distance"], "source distance [kpc]"),
                NH_22=(args["nh"], "tbabs column [1e22 cm-2]"), ABUND=(args["abund"], "tbabs abundances"),
                SIMSEED=(args["seed"], "xspec random seed"), HAMRTAB=(tab, "XSPEC table model used"),
                SIMNORM=(norm, "atable norm = (10 kpc / distance)^2"))
    keys.update({k: v for k, v in extra_keys.items()})
    with fits.open(os.path.join(outdir, src), mode="update") as h:
        H = h[1].header
        H["BACKFILE"] = sbkg if has_bkg else "none"
        for k, v in keys.items():
            H[k] = v
        for line in spec.describe()[:4]:
            H.add_history(line)
    ftool(outdir, "ftgrouppha", f"infile={src}", f"outfile={stem}_grp.pha", "grouptype=opt",
          f"respfile={rmf}", "clobber=yes")

    return dict(model_full=model_rates[0], model_band=model_rates[1],
                sim_full=model_rates[2], sim_band=model_rates[3],
                net_band=net[-1] if net else np.nan, total_band=totals[-1] if totals else np.nan,
                src=src, bkg=sbkg if has_bkg else None, grp=f"{stem}_grp.pha", T=T)


def bkg_rate_in_region(bkg_path, rmf_path, src_backscal, emin=0.5, emax=8.0):
    """Expected background rate [c/s] in the source region, emin-emax keV, from the background PHA."""
    with fits.open(bkg_path) as b, fits.open(rmf_path) as r:
        h, d = b[1].header, b[1].data
        eb = r["EBOUNDS"].data
        e = dict(zip(eb["CHANNEL"], 0.5 * (eb["E_MIN"] + eb["E_MAX"])))
        en = np.array([e.get(c, -1) for c in d["CHANNEL"]])
        band = (en >= emin) & (en < emax)
        return d["COUNTS"][band].sum() / h["EXPOSURE"] * src_backscal / h["BACKSCAL"]


def copy_response(src, outdir, short):
    dst = os.path.join(outdir, short)
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
        shutil.copy2(src, dst)
    return short


def report(args, spec, outdir, res, bkg_rate_band, extra_lines):
    T = res["T"]
    src_counts = res["model_band"] * T
    bkg_counts = bkg_rate_band * T
    print(f"\n{spec.run}  layout {spec.layout}  column {args['column']}  angles {args['angles']}")
    print(f"  d = {args['distance']:g} kpc, nH = {args['nh']:g}e22, exposure {args['exposure']:g} ks")
    print(f"  expected 0.5-8 keV: source {src_counts:.0f} counts ({res['model_band']:.3e} c/s), "
          f"background in source region {bkg_counts:.0f} counts")
    if not np.isclose(res["sim_band"], res["model_band"], rtol=1e-6):
        print(f"  with pile-up 0.5-8 keV: source {res['sim_band'] * T:.0f} counts ({res['sim_band']:.3e} c/s)")
    print(f"  simulated 0.5-8 keV: {res['total_band']:.0f} counts total, net rate {res['net_band']:.3e} c/s")
    for l in extra_lines:
        print("  " + l)
    print(f"  in {outdir}:\n    {res['src']}\n    {res['bkg']}\n    {res['grp']}")
