# HAMR MC visualisation and analysis codes
Data: the RT_DATA folder inside HAMR_RT. Its full path differs per person and is
listed under additionalDirectories in .claude/settings.local.json. Never copy data into this repo.
Contents:
- One subfolder per HAMR run, named <root>_<MAD|SANE>_dump<N>_job<ID>,
  e.g. XRB_LowEdd_MAD_dump22200_job4040924.
  <root> describes the setup (LowEdd = Low Eddington ratio run); MAD/SANE = magnetic flux state;
  dump<N> = HAMR snapshot number (higher = later); job<ID> = cluster job ID, not physical.
- Inside each run, raytrace/ holds:
  - spectrum_part_<dump number>: the spectrum. Format: binary;
  - record_part_<dump number>: information other than spectrum. Not present for every run; check before using.
- Outputs (PHA files, fits, plots) go to HAMR_RT/Analysis/<dump number>/<MAD|SANE>/, never next to the raw files
#HEASoft: run `heainit` (or source $HEADAS/headas-init.sh) before any ftools/XSPEC call. CALDB is set up.
Python env: mcpython. Plotting with matplotlib.
Existing readers: in atakan_scripts — never modify or overwrite them;
copying pieces of their code into our own scripts in emrah_scripts/ is fine.
Rules: new code goes in emrah_scripts/ with a short docstring; test on one file before batch runs;
never overwrite raw data; commit message states what was asked.
