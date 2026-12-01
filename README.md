# Benchmark

The goal of this benchmark is to compare reflected light spectra of a modern Earth-like planet computed with `PICASO`, `rfast` and `BARBIE`. The model setup, as described in the "Retrievals Masterlist" document is detailed below.

| Ref. Case | Geom. Albedo | Surf. Refl. | Atm. Scatt. | Radius | Atm. T-P | H₂O VMR | CO₂ VMR | CH₄ VMR | O₂ VMR | O₃ VMR | Clouds |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Modern | 0.25 | Lambertian | Rayleigh | 1 Earth | 294 K, 1 bar, isothermal | 3.00E-03 | 4.00E-04 | 2.00E-06 | 2.10E-01 | 7.00E-07 | 50% water/ice blend |

Here, we run and compare three calculations, one each with 0%, 50% and 100% cloud cover.

# Environment setup

```sh
conda env create -f environment.yaml
conda activate hwo_benchmark

python -m pip install --no-deps --no-build-isolation \
  "picaso @ https://github.com/Nicholaswogan/picaso/archive/3b7fa0c8e0ab9a7460a0d11d911196b8f9a92db7.zip"
```

# Required data

To run the benchmark you will need to download the data folder in our shared google driver `Characterization DRM Materials/hwo_reflected_light_benchmark_data/data`. Next place the contents of the download into `data/`.

# Running the benchmark

Ensure the `hwo_benchmark` conda environment is active then run `main.py` from the root of the repo. To run both the PICASSO and Rfast benchmark cases:

```sh
python main.py
```

Or, to run the cases separately:

```sh
python main.py picaso
python main.py rfast
```

The results are then put into the `results/` directory.
