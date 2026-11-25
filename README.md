# Benchmark

The goal of this benchmark is to compare reflected light spectra of a modern Earth-like planet computed with `PICASO`, `rfast` and `BARBIE`. The model setup, as described in the "Retrieval Masterlists" document is detailed below.

| Ref. Case | Geom. Albedo | Surf. Refl. | Atm. Scatt. | Radius | Atm. T-P | H₂O VMR | CO₂ VMR | CH₄ VMR | O₂ VMR | O₃ VMR | Clouds |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Modern | 0.25 | Lambertian | Rayleigh | 1 Earth | 294 K, 1 bar, isothermal | 3.00E-03 | 4.00E-04 | 2.00E-06 | 2.10E-01 | 7.00E-07 | 50% water/ice blend |

# Environment setup

```sh
conda env create -f environment.yaml
conda activate hwo_benchmark

python -m pip install --no-deps --no-build-isolation \
  "picaso @ https://github.com/Nicholaswogan/picaso/archive/3b7fa0c8e0ab9a7460a0d11d911196b8f9a92db7.zip"
```
