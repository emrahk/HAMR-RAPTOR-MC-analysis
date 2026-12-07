# Spectra: reading and plotting H-AMR ray-tracing output

Code to read the output of the H-AMR ray-tracing (Monte Carlo radiative transfer) module and plot spectra.

## Where the data is

On healab, in `/data3/atakans/HAMR_RAYTRACE/`. Each run folder is named `<simulation>_dump<N>_job<J>`:

| Folder | Simulation | Files |
|---|---|---|
| `XRB_LowEdd_MAD_dump22200_job4040924` | XRB_LowEdd_MAD, dump 22200 | spectrum + photon list |
| `XRB_LowEdd_SANE_dump22200_job4256138` | XRB_LowEdd_SANE, dump 22200 | spectrum |

Each folder holds `raytrace/spectrum_part_<dump>` (and `raytrace/record_part_<dump>` if the photon list was saved),
plus the `config.h`, run script and job log the run was made with. `job<J>` is the TOSUN Slurm job number.

## Quick spectrum: `plot_spectrum.py`

Needs only `numpy` and `matplotlib` (`/usr/bin/python3` on healab works).

```bash
python3 plot_spectrum.py                                          # list the available runs
python3 plot_spectrum.py XRB_LowEdd_MAD_dump22200_job4040924      # all viewing angles
python3 plot_spectrum.py XRB_LowEdd_SANE_dump22200_job4256138 --angles 78.75 101.25   # edge-on only
python3 plot_spectrum.py --run MAD                                # any unique part of the name
```

It writes to the current folder:
- `spectrum_<run>_<angles>deg.png`: the νL_ν plot (total, direct, scattered)
- `spectrum_<run>_<angles>deg.txt`: the same spectrum as a table with columns
  `E [keV]  ν [Hz]  νL_ν total  νL_ν direct  νL_ν scattered [erg/s]  N photons in bin`

For a single viewing-angle range, νL_ν is the isotropic equivalent (scaled by 4π/Ω).
The script looks for run folders in its own folder, so keep it next to them.

## Full walkthrough: `analysing_hamr_raytracing_output.ipynb`

Explains both file formats (spectrum: 20-number header, then 32 angles × 400 energies × 17 columns;
photon list: 22 numbers per observed photon) and makes example plots: total spectrum, spectrum by viewing angle,
brightness against angle, where the observed light was emitted, and emission by radius.
It looks for the run folder next to the notebook, so download both into the same folder
(or run it in `/data3/atakans/HAMR_RAYTRACE` on healab). Change `run_dir` in the first code cell to pick another run.

## Notes

- Photon counts were reduced to fit the GPU, so the highest-energy bins are noisy; the photon-count column
  of the text table shows how many simulated photons each bin holds.
- Energies in the files are in units of m_e c²; the code converts them to keV / Hz and erg/s.
