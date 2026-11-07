
import numpy as np
import lightkurve as lk

from astropy.timeseries import BoxLeastSquares


def analyse_kepler_transit(
    target,
    period_min=0.5,
    period_max=20.0,
    n_periods=6000,
    n_products=3
):
    """
    Retrieve Kepler light curves and perform BLS analysis.

    This is an exploratory transit-search implementation,
    not an independent planet-validation pipeline.
    """

    target = str(target).strip()

    if not target:
        raise ValueError("A Kepler target is required.")

    if not (0.1 <= period_min < period_max <= 100):
        raise ValueError("Invalid orbital-period search range.")

    if not (1000 <= n_periods <= 15000):
        raise ValueError("Invalid period-grid size.")

    if not (1 <= n_products <= 8):
        raise ValueError("Invalid light-curve product limit.")

    # --------------------------------------------------------
    # RETRIEVE KEPLER PHOTOMETRY
    # --------------------------------------------------------

    search = lk.search_lightcurve(
        target,
        mission="Kepler",
        cadence="long",
        author="Kepler"
    )

    if len(search) == 0:
        raise RuntimeError(
            "No matching Kepler long-cadence "
            "light curves were found in MAST."
        )

    collection = search[:n_products].download_all()

    if collection is None or len(collection) == 0:
        raise RuntimeError(
            "MAST light-curve download returned no data."
        )

    lc = collection.stitch().remove_nans().normalize()

    # Remove long-timescale trends while retaining
    # relatively short-duration transit features.
    flat = lc.flatten(
        window_length=401,
        break_tolerance=5
    )

    time = np.asarray(
        flat.time.value,
        dtype=float
    )

    flux = np.asarray(
        flat.flux.value,
        dtype=float
    )

    flux_err = np.asarray(
        flat.flux_err.value,
        dtype=float
    )

    valid = (
        np.isfinite(time)
        & np.isfinite(flux)
        & np.isfinite(flux_err)
        & (flux_err > 0)
    )

    time = time[valid]
    flux = flux[valid]
    flux_err = flux_err[valid]

    if len(time) < 500:
        raise RuntimeError(
            "Insufficient valid photometric observations."
        )

    # --------------------------------------------------------
    # BOX LEAST SQUARES
    # --------------------------------------------------------

    periods = np.linspace(
        period_min,
        period_max,
        n_periods
    )

    # Trial transit durations must remain shorter
    # than the minimum searched orbital period.
    max_duration = min(
        0.15,
        0.15 * period_min
    )

    min_duration = min(
        0.02,
        max_duration / 3
    )

    durations = np.linspace(
        min_duration,
        max_duration,
        12
    )

    bls = BoxLeastSquares(
        time,
        flux,
        dy=flux_err
    )

    power = bls.power(
        periods,
        durations,
        objective="snr"
    )

    power_values = np.asarray(
        power.power,
        dtype=float
    )

    if not np.isfinite(power_values).any():
        raise RuntimeError(
            "BLS produced no finite periodogram values."
        )

    best = int(np.nanargmax(power_values))

    best_period = float(power.period[best])
    best_duration = float(power.duration[best])
    best_epoch = float(power.transit_time[best])
    best_depth = float(power.depth[best])

    depth_error = float(
        power.depth_err[best]
    )

    bls_snr = float(power_values[best])

    # --------------------------------------------------------
    # PHASE FOLDING
    # --------------------------------------------------------

    phase = (
        (time - best_epoch + best_period / 2)
        % best_period
    ) - best_period / 2

    # Binned phase-folded curve for clarity.
    bins = np.linspace(
        -best_period / 2,
        best_period / 2,
        101
    )

    centers = 0.5 * (
        bins[:-1] + bins[1:]
    )

    indices = np.digitize(phase, bins)

    binned_flux = np.array([
        np.nanmedian(flux[indices == i])
        if np.any(indices == i)
        else np.nan
        for i in range(1, len(bins))
    ])

    return {
        "target": target,
        "available_products": len(search),
        "downloaded_products": len(collection),
        "observations": len(time),

        "period_days": best_period,
        "duration_days": best_duration,
        "epoch_bkjd": best_epoch,
        "depth_ppm": best_depth * 1e6,
        "depth_error_ppm": depth_error * 1e6,
        "bls_snr": bls_snr,

        "time": time,
        "flux": flux,
        "flux_err": flux_err,

        "trial_periods": periods,
        "periodogram_power": power_values,

        "phase": phase,
        "phase_centers": centers,
        "binned_flux": binned_flux
    }
