# measure.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .cosmology import Cosmology
from .power_spectrum import PowerSpectrum
from .models import get_model


@dataclass
class HMFMeasurement:
    """
    Generic 1D binned measurement.

    Attributes
    ----------
    bin_centers : ndarray
    values      : ndarray  # measured quantity per unit x
    edges       : ndarray
    counts      : ndarray  # unweighted counts per bin
    quantity    : str      # free-form label, e.g. 'dn_dlog10M', 'f_nu'
    x_axis      : str      # 'log10M', 'lnnu', etc.
    """
    bin_centers: np.ndarray
    values: np.ndarray
    errors: np.ndarray
    edges: np.ndarray
    counts: np.ndarray
    quantity: str
    x_axis: str


def _region_volume(
    cosmo: Cosmology,
    z: float,
    mass_region: float,
    overdensity: float = 0.0,
) -> float:
    """
    V = M_region / [ rho_m0 * (1 + overdensity) ]. in comoving Mpc^3 units.
    """
    rho_m = cosmo.rho_m0  # Msun / Mpc^3
    return mass_region / (rho_m * (1.0 + overdensity))



def measure_1d(
    x: Sequence[float] | np.ndarray,
    z: float,
    cosmo: Cosmology,
    mass_region: float,
    overdensity: float = 0.0,
    x_edges: np.ndarray | None = None,
    weights: Sequence[float] | np.ndarray | None = None,
    quantity: str = "generic",
    x_axis: str = "x",
) -> HMFMeasurement:
    """
    Generic 1D measurement:

        y(x) = (1 / V) * [sum_i weights_i in bin] / Δx

    If weights=None, uses weights_i = 1 ⇒ y(x) = dn/dx.

    Parameters
    ----------
    x : array_like
        Halo proxy values, e.g. log10M or lnnu.
    z, cosmo, mass_region, overdensity
        Used only to get the region volume.
    x_edges : array_like, optional
        Bin edges in x. If None, a default range is built from data.
    weights : array_like, optional
        Per-halo weights. If None, all weights = 1.
    quantity, x_axis : str
        Metadata labels only.

    Returns
    -------
    HMFMeasurement
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("x is empty; cannot measure.")

    if x_edges is None:
        xmin = x.min()
        xmax = x.max()
        x_edges = np.linspace(xmin, xmax, 41)  # default 40 bins
    else:
        x_edges = np.asarray(x_edges, dtype=float)

    if weights is None:
        weights = np.ones_like(x)
    else:
        weights = np.asarray(weights, dtype=float)

    # Weighted sum per bin
    sum_w, edges = np.histogram(x, bins=x_edges, weights=weights)
    # Unweighted counts for reference
    counts, _ = np.histogram(x, bins=x_edges)

    centers = 0.5 * (edges[1:] + edges[:-1])
    dx = np.diff(edges)

    V = _region_volume(
        cosmo=cosmo,
        z=z,
        mass_region=mass_region,
        overdensity=overdensity,
    )

    values = np.zeros_like(sum_w, dtype=float)
    mask = (dx > 0)
    values[mask] = (sum_w[mask] / V) / dx[mask]
    errors = values[mask] / np.sqrt(counts[mask])  # Poisson errors on counts

    return HMFMeasurement(
        bin_centers=centers,
        values=values,
        errors=errors, 
        edges=edges,
        counts=counts,
        quantity=quantity,
        x_axis=x_axis,
    )


def measure_hmf_log10M(
    m_halo: Sequence[float] | np.ndarray,
    z: float,
    cosmo: Cosmology,
    powerspec: PowerSpectrum,
    mass_region: float,
    overdensity: float = 0.0,
    logM_edges: np.ndarray | None = None,
) -> HMFMeasurement:
    """
    Convenience wrapper for dn/dlog10M.

    Returns y(log10M) = dn/dlog10M [Mpc^-3 dex^-1].
    """
    m_halo = np.asarray(m_halo, dtype=float)
    if m_halo.size == 0:
        raise ValueError("m_halo is empty; cannot measure HMF.")

    logM = np.log10(m_halo)
    return measure_1d(
        x=logM,
        z=z,
        cosmo=cosmo,
        mass_region=mass_region,
        overdensity=overdensity,
        x_edges=logM_edges,
        weights=None,  # number-weighted
        quantity="dn_dlog10M",
        x_axis="log10M",
    )


def measure_hmf_lnnu(
    m_halo: Sequence[float] | np.ndarray,
    z: float,
    cosmo: Cosmology,
    powerspec: PowerSpectrum,
    mass_region: float,
    overdensity: float = 0.0,
    lnnu_edges: np.ndarray | None = None,
) -> HMFMeasurement:
    """
    Convenience wrapper to measure f(ν) in ln ν space.

    Convention:
    ν = δ_c / σ(M,z),  x = ln ν

    f(ν) = (1 / ρ̄_m(z)) * dρ_halo / d ln ν

    Implementation:
    weights_i = M_i / ρ̄_m(z),
    then generic measure_1d gives f(ν).

    Returns
    -------
    HMFMeasurement
        quantity='f_nu', x_axis='lnnu'
    """
    m_halo = np.asarray(m_halo, dtype=float)
    if m_halo.size == 0:
        raise ValueError("m_halo is empty; cannot measure f(nu).")

    # use the function in halo model to get nu(M,z)
    ModelClass = get_model("Zheng25")
    hmf_model = ModelClass(cosmo=cosmo, powerspec=powerspec)
    lnnu = np.log(hmf_model.nu(m_halo, z=z, overdensity=overdensity, mass_region=mass_region))

    rho_m = cosmo.rho_m0 * (1 + overdensity)
    weights = m_halo / rho_m  # so values = f(ν)

    return measure_1d(
        x=lnnu,
        z=z,
        cosmo=cosmo,
        mass_region=mass_region,
        overdensity=overdensity,
        x_edges=lnnu_edges,
        weights=weights,
        quantity="f_nu",
        x_axis="lnnu",
    )