"""Explicit callers of existing implementations; requires separately obtained inputs.

No training or parameter fitting is performed by this example. Running a model
is a separate, user-initiated operation. --help never loads scientific inputs.
"""
import argparse
import json
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for command in ("sandia", "reduced-native"):
        p = sub.add_parser(command)
        p.add_argument("--workspace", type=Path, required=True)
        p.add_argument("--trace", required=True)
        p.add_argument("--origin-point", type=int, required=True)
        p.add_argument("--steps", type=int, choices=[1, 2, 4, 8], required=True)
        p.add_argument("--output", type=Path, required=True)
        if command == "sandia":
            p.add_argument("--seed", type=int, choices=[0, 42, 123], required=True)
            p.add_argument("--checkpoint", type=Path)
        else:
            p.add_argument("--parameters", type=Path, required=True)
    p = sub.add_parser("reduced-fixed")
    p.add_argument("--dataset", choices=["self", "glazkov"], required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--origins", type=Path, required=True)
    p.add_argument("--parameters", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("hydraulic")
    p.add_argument("--workbook", type=Path, required=True)
    p.add_argument("--parameters", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    return root


def electrical_parameters(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    theta = value["parameters"]
    if len(theta) != 3:
        raise ValueError("parameters must contain [reference_voltage_V, resistance_ohm, capacity_Ah].")
    return theta


def main(argv=None):
    args = parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Existing output is preserved; choose a new output path.")
    import numpy as np
    import pandas as pd
    from vrfb_release import baselines

    if args.command in ("sandia", "reduced-native"):
        base = args.workspace / "data/sandia"
        observations = pd.read_csv(base / "SANDIA_OBSERVATIONS.csv")
        g = observations.loc[observations.trace == args.trace].sort_values("point").reset_index(drop=True)
        origin = args.origin_point
        if len(g) == 0 or origin < 2 or origin + args.steps >= len(g):
            raise ValueError("Require a valid prepared trace, two historical observations and complete query timestamps.")
        if not np.array_equal(g.point.to_numpy(), np.arange(len(g))):
            raise ValueError("Prepared point indices must be consecutive within the selected trace.")
        query = g.t_s.iloc[origin:origin + args.steps + 1].to_numpy(float)
        if not np.all(np.isfinite(query)) or not np.all(np.diff(query) > 0):
            raise ValueError("Query timestamps must be finite and strictly increasing.")
        current = float(g.current_causal_A.iloc[origin])
        if not np.isfinite(current):
            raise ValueError("A finite current must be available at the forecast origin.")
        if args.command == "sandia":
            import torch
            from vrfb_release.component_engine import AdaPALM
            from vrfb_release.sandia import predict_query_grid
            configuration = json.loads((base / "CONFIGURATION.json").read_text(encoding="utf-8"))
            normalization = json.loads((base / "NORMALIZATION.json").read_text(encoding="utf-8"))
            checkpoint = args.checkpoint or args.workspace / "runs/sandia" / f"seed_{args.seed}" / "checkpoint.pt"
            model = AdaPALM(configuration, normalization)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
            history = np.asarray([
                [g.voltage_V.iloc[k], g.current_causal_A.iloc[k], np.log1p(g.t_s.iloc[k + 1] - g.t_s.iloc[k])]
                for k in [origin - 1, origin]
            ], dtype=float)
            if not np.isfinite(history).all():
                raise ValueError("Historical voltage/current/query-interval inputs must be finite.")
            # Only historical measured responses and supplied timestamps enter the predictor.
            prediction = predict_query_grid(model, history, query, current, normalization)
        else:
            prediction, _ = baselines.reduced_native(
                electrical_parameters(args.parameters), float(g.voltage_V.iloc[origin]),
                current, query[1:] - query[0], temperature_K=298.15)
        result = pd.DataFrame({"trace": args.trace, "origin_point": origin,
                               "step": np.arange(1, args.steps + 1),
                               "query_time_s": query[1:], "predicted_voltage_V": prediction})
    elif args.command == "reduced-fixed":
        observations = pd.read_csv(args.observations)
        origins = pd.read_csv(args.origins).origin_id.to_numpy(np.int64)
        if args.steps < 1 or len(origins) == 0 or np.any(origins < 0) or np.any(origins + args.steps >= len(observations)):
            raise ValueError("Every supplied origin must support the requested forecast. Preserve the registered segment boundaries.")
        dt, cells = (1, 1) if args.dataset == "self" else (2, 10)
        prediction = baselines.reduced_fixed(
            electrical_parameters(args.parameters), origins, args.steps,
            observations.voltage.to_numpy(float), observations.current.to_numpy(float),
            dt_s=dt, series_cells=cells, temperature_K=298.15)
        result = pd.DataFrame({"origin_id": np.repeat(origins, args.steps),
                               "step": np.tile(np.arange(1, args.steps + 1), len(origins)),
                               "predicted_voltage_V": prediction.ravel()})
    else:
        coefficients = json.loads(args.parameters.read_text(encoding="utf-8"))
        measured = baselines.hydraulic_measurements(args.workbook)
        blocks = []
        for configuration, g in measured.groupby("configuration", sort=False):
            test = baselines.hydraulic_split(g.Q_mL_min.to_numpy()) == "test"
            block = g.loc[test].copy()
            estimates = baselines.hydraulic_predict(block.Q_mL_min.to_numpy(), coefficients[configuration])
            block["pressure_linear_Pa"] = estimates["linear"]
            block["pressure_quadratic_Pa"] = estimates["quadratic"]
            blocks.append(block)
        result = pd.concat(blocks, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(json.dumps({"output": str(args.output), "rows": len(result),
                      "training_or_fitting_performed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
