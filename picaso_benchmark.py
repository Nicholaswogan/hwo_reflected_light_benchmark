"""Compute the full-phase modern Earth reflected-light benchmark with PICASO."""

from pathlib import Path

import numpy as np
from picaso.experimental import Atmosphere, Clouds, Planet, Radtran, Star, Surface, utils
from scipy.interpolate import interp1d


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OPACITY_FILE = DATA_DIR / "opacities_photochem_0.2_2.0_R15000_v2_tiny.h5"
WAVELENGTH_RANGE = (0.2, 2.0)  # µm
RESOLVING_POWER = 140
CLOUD_FRACTIONS = (0.0, 0.5, 1.0)
TOP_PRESSURE = 1e-8  # bar
TRACE_GASES = ("O2", "H2O", "CO2", "CH4", "O3", "CO")
REQUIRED_INPUTS = (
    *TRACE_GASES, "T", "As", "log10_pc", "log10_dpc", "log10_tauc", "fc",
    "log10_Rp", "log10_Mp", "log10P_surf",
)


def build_atmosphere(gases, temperature, surface_pressure):
    pressure = np.geomspace(TOP_PRESSURE, surface_pressure, 50)
    gases = {**gases, "N2": 1.0 - sum(gases.values())}
    mixing_ratios = np.repeat(np.array(list(gases.values()))[:, None], pressure.size, axis=1)
    return Atmosphere(
        species_names=list(gases),
        pressures=pressure,
        temperatures=np.full(pressure.size, temperature),
        mixing_ratios=mixing_ratios,
        reference_pressure=pressure[-1],
    )


def water_ice_cloud_optics(wavelength_range):
    """Average rfast's liquid-water and ice optics at their wavelength knots."""
    tables = DATA_DIR / "hires_opacities"
    # Match the first rows and columns retained by rfast's table readers.
    water = np.loadtxt(tables / "strato_cum.mie", skiprows=26, usecols=(0, 9, 10, 6))
    ice = np.loadtxt(tables / "baum_cirrus_de100.mie", skiprows=2, usecols=(0, 1, 2, 3))
    lower, upper = wavelength_range
    reference = 0.55  # µm
    wavelength = np.unique(np.r_[lower, upper, reference, water[:, 0], ice[:, 0]])
    wavelength = wavelength[(lower <= wavelength) & (wavelength <= upper)]

    blend = np.zeros((wavelength.size, 3))
    for table in (water, ice):
        interpolate = interp1d(
            table[:, 0], table[:, 1:], axis=0, assume_sorted=True, fill_value="extrapolate"
        )
        optics = interpolate(wavelength)
        optics[:, 2] /= interpolate(reference)[2]
        blend += 0.5 * optics

    single_scattering_albedo, asymmetry, extinction = blend.T
    # Linear interpolation can round an albedo of exactly one slightly upward.
    single_scattering_albedo = np.clip(single_scattering_albedo, 0.0, 1.0)
    return wavelength, single_scattering_albedo, asymmetry, extinction


def build_clouds(atmosphere, wavelength_range, top, thickness, tau, coverage):
    """Distribute the optical depth at 0.55 µm across a smooth pressure slab."""
    profile = atmosphere._atm
    edges = profile.level_pressures
    if top >= edges[-1] or top + thickness <= edges[0]:
        raise ValueError("The cloud slab must overlap the atmosphere when fc is positive.")

    # Integrate the reference script's smooth slab between pressure levels.
    width = np.hypot(0.05 * thickness, 1e-12)
    z = (edges - top - thickness) / width
    separation = thickness / width
    integral = np.where(
        z < -0.5 * separation,
        np.logaddexp(0.0, z + separation) - np.logaddexp(0.0, z),
        separation + np.logaddexp(0.0, -z - separation) - np.logaddexp(0.0, -z),
    )
    weights = np.maximum(np.diff(width * integral), 0.0)
    total_weight = weights.sum()
    if total_weight <= 0.0:
        raise ValueError("The cloud slab is too thin to resolve on the pressure grid.")
    weights /= total_weight

    wavelength, single_scattering_albedo, asymmetry, extinction = water_ice_cloud_optics(wavelength_range)
    optical_depth = tau * extinction[:, None] * weights[None, :]
    return Clouds(
        wavelength=wavelength,
        pressure=profile.layer_pressures,
        opd=optical_depth,
        w0=np.broadcast_to(single_scattering_albedo[:, None], optical_depth.shape).copy(),
        g0=np.broadcast_to(asymmetry[:, None], optical_depth.shape).copy(),
        do_holes=coverage < 1.0,
        fthin_cld=0.0,
        fhole=1.0 - coverage,
    )


def spectrum(inputs: dict, rad: Radtran) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return native wavelength centers (µm), albedo, and reflected Fp/Fs.

    Trace abundances are linear volume mixing ratios with N2 as the balance.
    T is in kelvin, and As and fc are linear fractions. The three pressure
    parameters are base-10 logs in bar. log10_tauc is the log of the cloudy
    column optical depth at 0.55 µm. log10_Rp and log10_Mp use Earth units.
    The orbit is fixed at 1 AU and the star at 1 solar radius. The phase and
    wavelength grid come from rad.
    """
    missing = [key for key in REQUIRED_INPUTS if key not in inputs]
    if missing:
        raise KeyError(f"Missing spectrum inputs: {', '.join(missing)}")

    values = {key: float(inputs[key]) for key in REQUIRED_INPUTS}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Spectrum inputs must be finite.")
    gases = {key: values[key] for key in TRACE_GASES if values[key] != 0.0}
    if any(value < 0.0 for value in gases.values()) or sum(gases.values()) > 1.0:
        raise ValueError("Gas VMRs must be nonnegative and sum to at most one.")
    unavailable = gases.keys() - rad.opacities.molecular_name_to_index.keys()
    if unavailable:
        raise ValueError(f"Missing molecular opacities for {', '.join(sorted(unavailable))}.")

    temperature = values["T"]
    surface_pressure = 10.0 ** values["log10P_surf"]
    surface_albedo = values["As"]
    coverage = values["fc"]
    if temperature <= 0.0 or surface_pressure <= TOP_PRESSURE:
        raise ValueError(f"T must be positive and surface pressure must exceed {TOP_PRESSURE:g} bar.")
    if not 0.0 <= surface_albedo <= 1.0 or not 0.0 <= coverage <= 1.0:
        raise ValueError("As and fc must each be between zero and one.")

    atmosphere = build_atmosphere(gases, temperature, surface_pressure)
    planet = Planet(radius=10.0 ** values["log10_Rp"], mass=10.0 ** values["log10_Mp"], semimajor=1.0)
    clouds = None
    if coverage > 0.0:
        wavelength = rad.opacities.wavelength
        clouds = build_clouds(
            atmosphere,
            (min(WAVELENGTH_RANGE[0], wavelength[0]), max(WAVELENGTH_RANGE[1], wavelength[-1])),
            top=10.0 ** values["log10_pc"],
            thickness=10.0 ** values["log10_dpc"],
            tau=10.0 ** values["log10_tauc"],
            coverage=coverage,
        )
    # PICASO uses the radius-to-orbit ratio for reflected Fp/Fs.
    result = rad.spectrum(
        atm=atmosphere,
        planet=planet,
        clouds=clouds,
        surface=Surface(hard_surface=True, reflectance=surface_albedo),
        star=Star(radius=1.0),
        calculation="reflected",
    )
    # Radtran reuses the result buffers on subsequent calls.
    return result.wavelength_um.copy(), result.albedo.copy(), result.fpfs.copy()


def write_spectra(inputs, bin_edges, albedos):
    descriptions = {
        **{gas: f"{gas} volume mixing ratio" for gas in TRACE_GASES},
        "T": "isothermal atmospheric temperature in kelvin",
        "As": "Lambertian surface albedo",
        "log10_pc": "base-10 logarithm of cloud-top pressure in bar",
        "log10_dpc": "base-10 logarithm of cloud pressure thickness in bar",
        "log10_tauc": "base-10 logarithm of cloudy-column optical depth at 0.55 microns",
        "log10_Rp": "base-10 logarithm of planet radius in Earth radii",
        "log10_Mp": "base-10 logarithm of planet mass in Earth masses",
        "log10P_surf": "base-10 logarithm of surface pressure in bar",
    }
    header = [
        "Spectrum of a modern Earth-like planet with PICASO.",
        f"The setup has {len(REQUIRED_INPUTS)} input parameters as follows.",
    ]
    for key in REQUIRED_INPUTS:
        if key == "fc":
            fractions = ", ".join(f"{fraction:g}" for fraction in CLOUD_FRACTIONS)
            header.append(f"- fc = {fractions} (cloud coverage fraction, varied across the three cases)")
        else:
            header.append(f"- {key} = {inputs[key]:.12g} ({descriptions[key]})")
    header.extend((
        "",
        "Other relevant inputs:",
        f"- N2 is used as a filler gas.",
        f"- Opacity file {OPACITY_FILE.name}.",
        f"- Phase = 0 (full phase)",
        f"- Spectral resolution ~ {RESOLVING_POWER}.",
        "",
    ))

    columns = (
        "lambda_start_um", "lambda_end_um",
        *(f"albedo_fc_{fraction:g}" for fraction in CLOUD_FRACTIONS),
    )
    width = 20
    header.append(" ".join(f"{column:>{width}}" for column in columns))
    output = RESULTS_DIR / "picaso_benchmark.txt"
    np.savetxt(
        output,
        np.column_stack((bin_edges[:-1], bin_edges[1:], *albedos)),
        fmt="  " + " ".join([f"%{width}.12e"] * len(columns)),
        header="\n".join(header),
        encoding="utf-8",
    )
    print(f"Saved {output}")


def plot_spectra(bin_edges, albedos, surface_albedo):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 4.5), layout="constrained")
    ax = figure.subplots()
    for fraction, albedo, color in zip(CLOUD_FRACTIONS, albedos, ("#28668c", "black", "#ae521f")):
        ax.stairs(albedo, bin_edges, baseline=None, color=color, linewidth=1.1,
                  label=f"{fraction:.0%} clouds")
    ax.set(
        xlim=WAVELENGTH_RANGE,
        ylim=(0, max(0.4, 1.05 * albedos.max())),
        xlabel="Wavelength (µm)",
        ylabel="Geometric albedo (full phase)",
    )
    ax.legend(loc="upper right")
    output = RESULTS_DIR / "picaso_benchmark.png"
    figure.savefig(output, dpi=200)
    print(f"Saved {output}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    modern_earth = {
        "O2": 0.21,
        "H2O": 3e-3,
        "CO2": 4e-4,
        "CH4": 2e-6,
        "O3": 7e-7,
        "CO": 0.0,
        "T": 294.0,
        "As": 0.05,
        "log10_pc": np.log10(0.6),
        "log10_dpc": np.log10(0.1),
        "log10_tauc": 1.0,
        "log10_Rp": 0.0,
        "log10_Mp": 0.0,
        "log10P_surf": 0.0,
    }
    rad = Radtran(opacity_filename=OPACITY_FILE, phase_kwargs={"phase_angle": 0.0})
    native_edges = utils.wavelength_edges_from_bin_edges(rad.opacities.bin_edges)
    bin_edges = utils.grid_near_resolution(*WAVELENGTH_RANGE, RESOLVING_POWER)
    albedos = []
    for fraction in CLOUD_FRACTIONS:
        _, albedo, _ = spectrum({**modern_earth, "fc": fraction}, rad)
        albedos.append(utils.rebin(native_edges, albedo, bin_edges))
    albedos = np.array(albedos)
    write_spectra(modern_earth, bin_edges, albedos)
    plot_spectra(bin_edges, albedos, modern_earth["As"])


if __name__ == "__main__":
    main()
