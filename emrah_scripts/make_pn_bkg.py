"""Make an XMM EPIC-pn background spectrum (PHA) from the ESA blank-sky event files, without SAS.

Input: ghosted blank-sky events (e.g. pnmffg_events.fits, pn full frame, medium filter;
Carter & Read 2007, built with SAS 9.0) and their non-vignetted exposure map (pnmffg_expn.fits,
DETX/DETY, 80 DET units = 4" per pixel). Events in a circle (DET coordinates, default on-axis)
with FLAG == 0 and PATTERN <= 4 are binned into the 4096 pn spectral channels (5 eV each,
channel = PI // 5), matching the pn RMFs in HAMR_RT/instruments/xmm.

Normalisation: the exposure map gives exposure x area inside the circle, so chip gaps and
uneven exposure are handled. EXPOSURE = largest map value in the circle, and
BACKSCAL = sum(map * pixel area) / EXPOSURE in (0.05")^2 DET units, the SAS convention.
A source spectrum with BACKSCAL = its own area in the same units is then correctly scaled.

Usage:
    python make_pn_bkg.py <events.fits> <expmap.fits> <out.pha> [--radius 90] [--center 100 -100]
"""
import argparse
import numpy as np
from astropy.io import fits

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("events"); p.add_argument("expmap"); p.add_argument("out")
p.add_argument("--radius", type=float, default=90.0, help="circle radius [arcsec] (default 90)")
p.add_argument("--center", type=float, nargs=2, default=(100.0, -100.0), metavar=("DETX", "DETY"),
               help="circle centre in DET units (0.05 arcsec); default on-axis (100, -100)")
a = p.parse_args()

R = a.radius / 0.05                                   # DET units
cx, cy = a.center

with fits.open(a.events, memmap=True) as h:
    ev, hdr = h["EVENTS"].data, h["EVENTS"].header
    x, y = ev["DETX"].astype(float), ev["DETY"].astype(float)
    sel = ((x - cx)**2 + (y - cy)**2 <= R**2) & (ev["FLAG"] == 0) & (ev["PATTERN"] <= 4)
    pi = ev["PI"][sel]
    filt = hdr.get("FILTER"); submode = hdr.get("SUBMODE")
chan = np.clip(pi // 5, 0, 4095)
counts = np.bincount(chan, minlength=4096).astype(np.int32)

with fits.open(a.expmap) as m:
    img, mh = m[0].data.astype(float), m[0].header
ny, nx = img.shape
px = mh["CRVAL1"] + (np.arange(nx) + 1 - mh["CRPIX1"]) * mh["CDELT1"]   # pixel centres, DET units
py = mh["CRVAL2"] + (np.arange(ny) + 1 - mh["CRPIX2"]) * mh["CDELT2"]
# supersample each 80-unit pixel 8x8 so small circles are measured accurately
ss = 8
off = (np.arange(ss) + 0.5) / ss - 0.5
frac = np.zeros_like(img)
for ox in off:
    for oy in off:
        frac += ((px[None, :] + ox * mh["CDELT1"] - cx)**2 + (py[:, None] + oy * mh["CDELT2"] - cy)**2 <= R**2)
frac /= ss * ss
pix_area = abs(mh["CDELT1"] * mh["CDELT2"])                              # DET units^2
exp_area = np.sum(img * frac) * pix_area                                 # s * DET units^2
exposure = img[frac > 0].max()
backscal = exp_area / exposure
geom = np.pi * R**2

cols = [fits.Column("CHANNEL", "J", array=np.arange(4096, dtype=np.int32)),
        fits.Column("COUNTS", "J", "counts", array=counts)]
sp = fits.BinTableHDU.from_columns(cols)
H = sp.header
for k, v in dict(EXTNAME="SPECTRUM", TELESCOP="XMM", INSTRUME="EPN", FILTER=filt, SUBMODE=submode,
                 HDUCLASS="OGIP", HDUCLAS1="SPECTRUM", HDUVERS="1.2.1", HDUCLAS2="BKG", HDUCLAS3="COUNT",
                 CHANTYPE="PI", DETCHANS=4096, TLMIN1=0, TLMAX1=4095, POISSERR=True, SYS_ERR=0,
                 EXPOSURE=float(exposure), BACKSCAL=float(backscal), AREASCAL=1.0, CORRSCAL=1.0,
                 RESPFILE="none", ANCRFILE="none", BACKFILE="none", CORRFILE="none", GROUPING=0, QUALITY=0).items():
    H[k] = v
H["REGION"] = (f"circle({cx:g},{cy:g},{R:g}) DET", "extraction region")
H["SELECT"] = ("FLAG==0 && PATTERN<=4", "event selection")
H.add_history(f"blank-sky events {a.events}; exposure map {a.expmap}")
H.add_history(f"exposure-weighted area {backscal:.4g} of geometric {geom:.4g} DET units^2")
sp.writeto(a.out, overwrite=True)

E = np.arange(4096) * 0.005
band = (E >= 0.5) & (E < 8)
print(f"{a.out}: {counts.sum()} counts ({counts[band].sum()} in 0.5-8 keV), EXPOSURE {exposure:.0f} s, "
      f"BACKSCAL {backscal:.4g} ({backscal/geom:.3f} of the geometric circle)")
print(f"0.5-8 keV background: {counts[band].sum()/exposure/(backscal*0.05**2):.3e} counts/s/arcsec^2")
