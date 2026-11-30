"""Compute the full-phase modern Earth reflected-light benchmark with rfast."""

from pathlib import Path
import matplotlib.pyplot as plt
import subprocess, sys, shutil
import numpy as np
from astropy.io import ascii

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RFAST_DIR = ROOT / "rfast_forward_model"

sys.path.insert(0, str(RFAST_DIR))
from rfast_routines      import gen_spec_grid
from rfast_routines      import kernel
from rfast_routines      import kernel_convol

WAVELENGTH_RANGE = (0.2, 2.0)  # µm
RESOLVING_POWER = 140
CLOUD_FRACTIONS = (0.0, 0.5, 1.0)

def make_plots():

    # Run after spectra are created
    figure = plt.figure(figsize=(9, 4.5), layout="constrained")
    ax1 = figure.add_subplot(111)

    if RESOLVING_POWER != 500:
        lamlow = np.array([float(WAVELENGTH_RANGE[0])])
        lamhigh = np.array([float(WAVELENGTH_RANGE[1])])
        respower = np.array([RESOLVING_POWER])
        lam_lr, dlam_lr = gen_spec_grid(lamlow, lamhigh, respower)
        
    for name, cf, color in zip(['No', '50p', 'full'], CLOUD_FRACTIONS, ["#28668c", "black", "#ae521f"]):

        rfastspec = 'modern_earth_'+name+'clouds.raw'
        rfastspec = RFAST_DIR / rfastspec
        rspec = ascii.read(rfastspec, data_start=1) 
        rwav = rspec['col2']
        rflux = rspec['col4']

        kern = kernel(lam_lr, np.array(rwav))
        flr = kernel_convol(kern, np.array(rflux))

        ax1.plot(lam_lr, flr, color=color, label=str(cf*100)+'% Clouds')

    ax1.set_ylabel('Albedo', size=20)
    ax1.set_xlabel(r'Wavelength [$\mu$m]', size=20)
    ax1.legend(fontsize=18)

    ax1.tick_params(length=6, width=1, labelsize=16)
    for s in ax1.spines.values():
        s.set_linewidth(1.5)

    output = RESULTS_DIR / "rfast_benchmark.png"
    figure.savefig(output, dpi=200)
    print(f"Saved {output}")

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    # TODO: implement the rfast benchmark and write outputs to RESULTS_DIR
    # (e.g. results/rfast_benchmark.txt and results/rfast_benchmark.png).

    # Run Rfast for No clouds, 100% clouds, 50% clouds
    subprocess.run(
        [sys.executable, "rfast_genspec.py", "rfast_inputs_NoClouds.scr"], 
        cwd=RFAST_DIR, 
        check=True)

    subprocess.run(
            [sys.executable, "rfast_genspec.py", "rfast_inputs_100pClouds.scr"], 
            cwd=RFAST_DIR, 
            check=True)

    subprocess.run(
            [sys.executable, "rfast_genspec.py", "rfast_inputs_50pClouds.scr"], 
            cwd=RFAST_DIR, 
            check=True)

    # Make plot
    make_plots()

    # Move Spectra to results folder
    for name in ['full', '50p', 'No']:
        oldname = "modern_earth_"+name+"clouds.raw"
        newname = "rfast_spectra_"+name+"clouds.raw"
        shutil.move(RFAST_DIR / oldname, RESULTS_DIR / newname)  



if __name__ == "__main__":
    main()
