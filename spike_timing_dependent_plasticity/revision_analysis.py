"""Audit Figure 6 fits and analytic approximation without refitting the model.

This revision analysis deliberately distinguishes digitized plotted points from
independent biological replicates. It reports descriptive fit errors on the
same data used to choose the recorded parameters; it does not manufacture a
sample size, confidence interval, p-value, or held-out validation claim.

The entry point uses ordinary Ray CPU tasks. Use --address local --output DIR
to run on one machine, or --address auto to connect to an existing cluster.
Managed jobs may instead supply MILO_RAY_ARTIFACT_ROOT for the output directory.
No optimization or change to the original model, data, or recorded parameters
is performed. Figure files are standalone revision drafts, not replacements
for the manuscript artwork.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
# Import under the package name even when this file is executed directly.
# Ray workers reconstruct imported modules by name: an unqualified sibling
# import such as ``import fit_stdp`` is not discoverable in their repo-root
# working directory. The preferred entry point is ``python -m
# spike_timing_dependent_plasticity.revision_analysis``.
if not __package__:
    sys.path.insert(0, str(HERE.parent))
from spike_timing_dependent_plasticity import analytic, fit_stdp

SOURCE_COMMIT = "ccba6d82683220ce580ab37b93c18eb63d3a5014"


def error_metrics(observed: np.ndarray, predicted: np.ndarray,
                  weights: np.ndarray | None = None) -> dict[str, float | None]:
    """Descriptive errors; R-squared compares with the corresponding mean.

    R-squared here means 1 - SSE/SST, not squared Pearson correlation. It may
    be negative. Weighted SST uses the weighted observed mean. RMSE and MAE
    have units of percentage points of weight change for the Figure 6 fits.
    """
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.ndim != 1 or observed.shape != predicted.shape or not observed.size:
        raise ValueError("observed and predicted must be equal nonempty vectors")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(predicted)):
        raise ValueError("observed and predicted must be finite")
    if weights is None:
        weights = np.ones_like(observed)
    else:
        weights = np.asarray(weights, dtype=float)
    if weights.shape != observed.shape or np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite positive values matching observations")
    residual = predicted - observed
    total_weight = float(np.sum(weights))
    mean = float(np.sum(weights * observed) / total_weight)
    sse = float(np.sum(weights * residual**2))
    sst = float(np.sum(weights * (observed - mean)**2))
    return {
        "sse": sse,
        "sst_about_corresponding_mean": sst,
        "r_squared": None if sst == 0 else float(1 - sse / sst),
        "rmse_percentage_points": float(np.sqrt(sse / total_weight)),
        "mae_percentage_points": float(np.sum(weights * np.abs(residual)) / total_weight),
        "mean_residual_percentage_points": float(np.sum(weights * residual) / total_weight),
        "maximum_absolute_residual_percentage_points": float(np.max(np.abs(residual))),
    }


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_recorded_fit(dataset: str) -> dict[str, Any]:
    """Evaluate each published parameter vector once at every observed delay.

    The two weighting metrics reuse identical predictions. They are an audit
    of residual weighting, not a fresh fit under an alternative objective.
    """
    data = fit_stdp.load_dataset(dataset)
    spec = fit_stdp.DATASET_SPECS[dataset]
    config_path = HERE / "configs" / f"{spec['stem']}.json"
    config = json.loads(config_path.read_text())
    params = {name: float(config["parameters"][name]) for name in fit_stdp.PARAMETER_NAMES}
    if params != fit_stdp.EMBEDDED_BEST_CONFIGS[dataset]:
        raise ValueError("Recorded JSON and embedded parameter configurations disagree")
    evaluation = fit_stdp.evaluate_config(data, params, weighting="legacy")
    x = np.asarray(data["delays_ms"])
    y = np.asarray(data["delta_weight_percent"])
    prediction = np.asarray(evaluation["predicted_percent"])
    weights = np.asarray(evaluation["variance_weights"])
    windows = (x[None, :] > x[:, None] - 5) & (x[None, :] < x[:, None] + 5)
    window_variance = np.asarray([np.var(y[window]) for window in windows])
    floor = 1e-12
    manuscript_weights = fit_stdp.manuscript_variance_weights(x, y, variance_floor=floor)
    weighted = error_metrics(y, prediction, weights)
    if not np.isclose(weighted["sse"], evaluation["objective"], rtol=1e-12):
        raise AssertionError("Legacy objective and descriptive weighted SSE disagree")
    report = {
        "panel": spec["panel"],
        "dataset": dataset,
        "source_label": spec["label"],
        "data_file": str(Path("data") / spec["filename"]),
        "data_sha256": _hash(HERE / "data" / spec["filename"]),
        "configuration_sha256": _hash(config_path),
        "data_transform": spec["transform"],
        "n_digitized_points": int(len(x)),
        "n_distinct_digitized_delays": int(len(np.unique(x))),
        "n_independent_biological_replicates": None,
        "parameters": params,
        "n_optimized_model_parameters": len(params),
        "normalization": {
            "definition": "prediction = unscaled_model * sum(observed) / sum(unscaled_model)",
            "scale": float(evaluation["normalization_scale"]),
            "observed_sum": float(np.sum(y)),
            "predicted_sum": float(np.sum(prediction)),
            "is_additional_independently_optimized_parameter": False,
            "uses_fitting_data": True,
        },
        "unweighted": error_metrics(y, prediction),
        "legacy_weighted": weighted,
        "legacy_weighting": {
            "definition": "sort (delay, value); use first occurrence of each delay; variance with ddof=0 over slice max(0,i-5):min(n,i+5), exclusive end; weight=1/variance",
            "minimum_weight": float(np.min(weights)),
            "maximum_weight": float(np.max(weights)),
            "maximum_fraction_of_total_weight": float(np.max(weights) / np.sum(weights)),
            "variance_is_known_pointwise_measurement_error": False,
        },
        "strict_5ms_weighting_audit_at_unchanged_parameters": {
            "variance_floor": floor,
            "minimum_window_point_count": int(np.min(np.sum(windows, axis=1))),
            "maximum_window_point_count": int(np.max(np.sum(windows, axis=1))),
            "n_zero_variance_windows": int(np.count_nonzero(window_variance == 0)),
            "n_windows_using_floor": int(np.count_nonzero(window_variance < floor)),
            "metrics": error_metrics(y, prediction, manuscript_weights),
            "warning": "Sensitivity audit only. These parameters were selected with legacy index windows, not with the strict 5 ms weighting. Zero-variance windows make results depend on an arbitrary floor.",
        },
        "statistical_scope": {
            "assessment": "in-sample descriptive goodness of fit; no fresh parameter optimization",
            "biological_sampling_unit": "unavailable in the digitized x,y files",
            "independent_validation": False,
            "p_value": None,
            "confidence_interval": None,
            "reason": "Digitized x,y points do not retain subject/cell/experiment identifiers, replicate structure, or digitization uncertainty. No independent-replicate test or biological confidence interval is justified from these files alone.",
        },
        "observations": {
            "delay_ms": x.tolist(),
            "observed_percent": y.tolist(),
            "predicted_percent": prediction.tolist(),
            "legacy_objective_weight": weights.tolist(),
            "strict_5ms_variance": window_variance.tolist(),
        },
    }
    # A smooth display line is evaluated separately; no new normalization or
    # parameters are estimated using the display grid.
    curve_x, curve_y = fit_stdp._curve(data, params, evaluation["normalization_scale"])
    report["curve"] = {"delay_ms": curve_x.tolist(), "predicted_percent": curve_y.tolist()}
    return report


def evaluate_analytic_approximation() -> dict[str, Any]:
    """Compare Figure 6h analytical approximation with its numerical model.

    Delay grid points are deterministic evaluation locations, not replicates.
    The smooth sigmoid simulation and step-gate approximation differ by design.
    """
    params = {
        "transmission_delay_ms": 5.0, "decay_rate": 0.1,
        "plasticity_threshold": 0.02, "learning_rate": 0.01,
        "initial_weight": 0.5, "dt_ms": 0.1, "gate_gain": 200.0,
    }
    data = analytic.generate_comparison(np.arange(-50.0, 50.0, 1.0), **params)
    return {
        "panel": "Fig. 6h", "parameters": params,
        "n_deterministic_grid_points": len(data["delay_ms"]),
        "comparison": "small-learning-rate step-gate analytic approximation vs smooth-gate Euler simulation",
        "metrics_against_numerical_simulation": error_metrics(data["simulation_percent"], data["analytic_percent"]),
        "is_fit_to_experimental_data": False,
        "statistical_test": None,
        "arrays": {key: values.tolist() for key, values in data.items()},
    }


def _write_csv(path: Path, columns: dict[str, Sequence[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def _plots(output: Path, fits: list[dict[str, Any]], approximation: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    for index, fit in enumerate(fits):
        obs, curve = fit["observations"], fit["curve"]
        ax = axes[0, index]
        ax.scatter(obs["delay_ms"], obs["observed_percent"], s=17, color="#0072B2", label="Digitized points")
        ax.plot(curve["delay_ms"], curve["predicted_percent"], color="#D55E00", label="Recorded model fit")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set(title=f"{fit['panel']}: {fit['source_label']}", ylabel="Weight change (%)")
        ax.legend(fontsize=7, frameon=False)
        metrics = fit["unweighted"]
        ax.set_title(
            f"{fit['panel']}: {fit['source_label']}\n"
            f"R² = {metrics['r_squared']:.3f}; RMSE = {metrics['rmse_percentage_points']:.2f} percentage points",
            fontsize=9,
        )
        ax = axes[1, index]
        residual = np.asarray(obs["predicted_percent"]) - np.asarray(obs["observed_percent"])
        ax.scatter(obs["delay_ms"], residual, s=17, color="#0072B2")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set(xlabel="Pre-post interval (ms)", ylabel="Model − data (percentage points)")
    fig.suptitle("Figure 6 fit audit: same-data fit quality, not independent validation", fontsize=10)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output / f"figure6_fit_audit.{suffix}", dpi=180)
    plt.close(fig)
    data = {key: np.asarray(values) for key, values in approximation["arrays"].items()}
    fig, ax = plt.subplots(figsize=(4.5, 3.2), layout="constrained")
    analytic.plot_comparison(data, ax=ax)
    ax.set_title("Figure 6h: deterministic approximation check")
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output / f"figure6h_approximation_audit.{suffix}", dpi=180)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        help="Directory for JSON, CSV, and plot files. Required unless a managed job supplies an artifact root.",
    )
    parser.add_argument(
        "--address", default="auto",
        help="Ray address: 'auto' connects to an existing cluster (default); 'local' starts Ray on this machine; a cluster address is also accepted.",
    )
    parser.add_argument(
        "--plot-from-results", type=Path,
        help="Replot a saved figure6_analysis.json without Ray or scientific simulations.",
    )
    args = parser.parse_args(argv)
    if args.plot_from_results is not None:
        payload = json.loads(args.plot_from_results.read_text())
        output = args.output or args.plot_from_results.parent
        output.mkdir(parents=True, exist_ok=True)
        _plots(output, payload["fits"], payload["analytic_approximation"])
        rendering = {
            "operation": "render saved numerical results only; no simulation or fitting",
            "input_json_sha256": _hash(args.plot_from_results),
            "renderer_code_sha256": _hash(Path(__file__).resolve()),
        }
        (output / "rendering_provenance.json").write_text(json.dumps(rendering, indent=2) + "\n")
        print(json.dumps({"status": "replotted", "output": str(output)}), flush=True)
        return 0
    if args.output is None:
        artifact_root = os.environ.get("MILO_RAY_ARTIFACT_ROOT")
        if not artifact_root:
            parser.error("Specify --output DIR, or supply MILO_RAY_ARTIFACT_ROOT in a managed job.")
        output = Path(artifact_root) / "figure6_revision_analysis"
    else:
        output = args.output
    output.mkdir(parents=True, exist_ok=True)
    import ray
    ray.init(address=args.address, ignore_reinit_error=True)
    # ``python -m`` executes this entry point as __main__. Register functions
    # from the importable module instead, so Ray workers import their own copy
    # and resolve HERE inside their own runtime working-directory snapshot.
    # Otherwise cloudpickle captures the driver's absolute source directory,
    # which is not necessarily present on a different worker node.
    from spike_timing_dependent_plasticity import revision_analysis as analysis_module
    evaluate_task = ray.remote(num_cpus=1)(analysis_module.evaluate_recorded_fit)
    approximate_task = ray.remote(num_cpus=1)(analysis_module.evaluate_analytic_approximation)
    futures = [evaluate_task.remote(name) for name in ("bi2002", "woodin2003")]
    futures.append(approximate_task.remote())
    results = ray.get(futures)
    fits, approximation = results[:2], results[2]
    provenance = {
        "upstream_source_commit": SOURCE_COMMIT,
        "analysis": "recorded-config evaluation; no fresh fitting",
        "code_sha256": {name: _hash(HERE / name) for name in ("revision_analysis.py", "fit_stdp.py", "model.py", "analytic.py")},
        "software": {"numpy": np.__version__, "ray": ray.__version__},
    }
    payload = {"provenance": provenance, "fits": fits, "analytic_approximation": approximation}
    (output / "figure6_analysis.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    summary = []
    for fit in fits:
        stem = fit_stdp.DATASET_SPECS[fit["dataset"]]["stem"]
        _write_csv(output / f"{stem}_observations.csv", fit["observations"])
        _write_csv(output / f"{stem}_curve.csv", fit["curve"])
        summary.append({
            "panel": fit["panel"], "digitized_points": fit["n_digitized_points"],
            "unweighted_r_squared": fit["unweighted"]["r_squared"],
            "unweighted_rmse_percentage_points": fit["unweighted"]["rmse_percentage_points"],
            "legacy_weighted_r_squared": fit["legacy_weighted"]["r_squared"],
            "legacy_weighted_rmse_percentage_points": fit["legacy_weighted"]["rmse_percentage_points"],
            "normalization_scale": fit["normalization"]["scale"],
        })
    _write_csv(output / "figure6_fit_summary.csv", {key: [row[key] for row in summary] for key in summary[0]})
    _write_csv(output / "figure6h_approximation.csv", approximation["arrays"])
    _plots(output, fits, approximation)
    print(json.dumps({"status": "complete", "output": str(output), "fits": summary}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
