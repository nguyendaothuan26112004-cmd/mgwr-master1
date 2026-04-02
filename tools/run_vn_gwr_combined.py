import argparse
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combined VN workflow: base GWR + prediction split (from two notebook styles)."
    )
    parser.add_argument("--features", default="data/features.csv", help="Path to features CSV.")
    parser.add_argument(
        "--shape",
        default="data/Census2019_All_of_Vietnam.shp",
        help="Path to VN polygon shapefile.",
    )
    parser.add_argument("--y-col", default="pop", help="Dependent variable column.")
    parser.add_argument(
        "--x-cols",
        nargs="+",
        default=["elevation_avg", "nightlights_avg", "built_v_avg", "dens"],
        help="Explanatory variable columns.",
    )
    parser.add_argument("--lon-col", default="lon", help="Longitude column in features.")
    parser.add_argument("--lat-col", default="lat", help="Latitude column in features.")
    parser.add_argument("--id-col", default="id", help="ID column in features.")
    parser.add_argument("--shape-id-col", default="OBJECTID", help="ID column in shapefile.")
    parser.add_argument("--n", type=int, default=0, help="Use first N rows only (0 = all).")
    parser.add_argument("--test-size", type=int, default=100, help="Prediction holdout size.")
    parser.add_argument("--seed", type=int, default=908, help="Random seed for split.")
    parser.add_argument(
        "--criterion",
        default="AICc",
        choices=["AICc", "AIC", "BIC", "CV"],
        help="Bandwidth criterion.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Output directory.")
    return parser.parse_args()


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(args.features)
    g = gpd.read_file(args.shape)

    require_columns(
        f,
        [args.id_col, args.y_col, args.lon_col, args.lat_col] + args.x_cols,
        "features",
    )
    require_columns(g, [args.shape_id_col], "shape")

    merged = g.merge(f, left_on=args.shape_id_col, right_on=args.id_col, how="inner")
    if merged.empty:
        raise ValueError("Merge between shapefile and features returned 0 rows.")

    model_cols = [args.y_col, args.lon_col, args.lat_col] + args.x_cols
    merged = merged.dropna(subset=model_cols).copy()

    if args.n and args.n > 0:
        merged = merged.iloc[: args.n].copy()

    n = len(merged)
    if n <= args.test_size + 20:
        raise ValueError("Not enough rows after filtering for requested test size.")

    coords = list(zip(merged[args.lon_col].to_numpy(), merged[args.lat_col].to_numpy()))
    y = merged[args.y_col].to_numpy(dtype=float).reshape((-1, 1))
    X = merged[args.x_cols].to_numpy(dtype=float)

    # Part A: Base GWR (style of GWR_Georgia_example)
    base_selector = Sel_BW(coords, y, X, spherical=True)
    base_bw = base_selector.search(criterion=args.criterion)
    base_model = GWR(coords, y, X, bw=base_bw, fixed=False, kernel="bisquare", spherical=True)
    base_results = base_model.fit()

    local_coef_cols = ["gwr_intercept"] + [f"gwr_{c}" for c in args.x_cols]
    coef_df = pd.DataFrame(base_results.params, index=merged.index, columns=local_coef_cols)
    merged = merged.join(coef_df)
    merged["localR2"] = base_results.localR2.flatten()

    local_out = out_dir / "vn_gwr_local.gpkg"
    merged.to_file(local_out, layer="vn_gwr_local", driver="GPKG")

    # Part B: Prediction workflow (style of GWR_prediction_example)
    np.random.seed(args.seed)
    sample = np.random.choice(range(n), args.test_size, replace=False)
    mask = np.ones(n, dtype=bool)
    mask[sample] = False

    cal_coords = np.array(coords)[mask]
    cal_y = y[mask]
    cal_X = X[mask]
    pred_coords = np.array(coords)[~mask]
    pred_y = y[~mask]
    pred_X = X[~mask]
    pred_meta = merged.loc[~mask, [args.shape_id_col, args.id_col, args.lon_col, args.lat_col]].copy()

    pred_selector = Sel_BW(cal_coords, cal_y, cal_X, spherical=True)
    pred_bw = pred_selector.search(criterion=args.criterion)
    pred_model = GWR(cal_coords, cal_y, cal_X, bw=pred_bw, fixed=False, kernel="bisquare", spherical=True)
    pred_train_results = pred_model.fit()
    pred_results = pred_model.predict(
        pred_coords,
        pred_X,
        pred_train_results.scale,
        pred_train_results.resid_response,
    )

    gwr_pred = pred_results.predictions.flatten()
    final_pred = gwr_pred.copy()
    residual = pred_y.flatten() - final_pred
    local_r2 = pred_results.localR2.flatten()

    pred_corr = float(np.corrcoef(gwr_pred, pred_y.flatten())[0, 1])

    pred_df = pred_meta.reset_index(drop=True)
    pred_df["x"] = pred_df[args.lon_col]
    pred_df["y"] = pred_df[args.lat_col]
    pred_df["y_true"] = pred_y.flatten()
    pred_df["gwr_pred"] = gwr_pred
    pred_df["final_pred"] = final_pred
    pred_df["residual"] = residual
    pred_df["local_r2"] = local_r2
    pred_df = pred_df[[
        args.shape_id_col,
        args.id_col,
        "x",
        "y",
        args.lon_col,
        args.lat_col,
        "y_true",
        "gwr_pred",
        "final_pred",
        "residual",
        "local_r2",
    ]]
    pred_df.to_csv(out_dir / "vn_gwr_prediction.csv", index=False)

    # Full-dataset predictions from the base GWR fit (all rows, not holdout only).
    all_df = merged[[args.shape_id_col, args.id_col, args.lon_col, args.lat_col]].copy()
    all_df["x"] = all_df[args.lon_col]
    all_df["y"] = all_df[args.lat_col]
    all_df["y_true"] = y.flatten()
    all_df["gwr_pred"] = base_results.predy.flatten()
    all_df["final_pred"] = all_df["gwr_pred"]
    all_df["residual"] = all_df["y_true"] - all_df["final_pred"]
    all_df["local_r2"] = base_results.localR2.flatten()
    all_df = all_df[[
        args.shape_id_col,
        args.id_col,
        "x",
        "y",
        args.lon_col,
        args.lat_col,
        "y_true",
        "gwr_pred",
        "final_pred",
        "residual",
        "local_r2",
    ]]
    all_out = out_dir / "vn_gwr_prediction_all.csv"
    all_df.to_csv(all_out, index=False)

    print("=== PART A: BASE GWR ===")
    print(f"rows={n}")
    print(f"bw={base_bw}")
    print(f"params_shape={base_results.params.shape}")
    print(f"AIC={float(base_results.aic)}")
    print(f"R2={float(base_results.R2)}")
    print(f"local_output={local_out}")

    print("=== PART B: PREDICTION ===")
    print(f"train_rows={cal_X.shape[0]}")
    print(f"test_rows={pred_X.shape[0]}")
    print(f"pred_bw={pred_bw}")
    print(f"train_R2={float(pred_train_results.R2)}")
    print(f"pred_corr={pred_corr}")
    print(f"prediction_output={out_dir / 'vn_gwr_prediction.csv'}")
    print(f"prediction_all_output={all_out}")


if __name__ == "__main__":
    main()
