"""
CO2-conditioned scenario interpolator for ClimX.

1. Interpolate ssp126/370/585 daily fields to ssp245 via log(CO2).
2. Compute annual extreme indices on the lite grid.
3. Upsample deltas onto the official full-res climatology sample.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo" / "ClimX"
LITE = REPO / "data" / "lite"
SAMPLE = ROOT / "data" / "raw" / "sample_submission.parquet"
OUT = ROOT / "submissions" / "pattern_scale_ssp245.parquet"

sys.path.insert(0, str(REPO))
from src.utils.original_data_values import LAT, LON  # noqa: E402
from src.utils.kaggle_submission import CLIMX_INDEX_COLUMNS  # noqa: E402

TARGET_VARS = ["tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind"]
SCENARIOS = ["ssp126", "ssp370", "ssp585"]
KG_M2_S_TO_MM_DAY = 86400.0


def open_train(scenario: str) -> xr.Dataset:
    path = next(LITE.glob(f"*train_{scenario}.nc"))
    return xr.open_dataset(path)


def open_hist() -> xr.Dataset:
    files = sorted(LITE.glob("*hist_train_*.nc"))
    return xr.open_mfdataset([str(p) for p in files], combine="by_coords", engine="netcdf4")


def open_test_forcings() -> xr.Dataset:
    path = next(LITE.glob("*test_forcings_ssp245.nc"))
    return xr.open_dataset(path)


def annual_co2(ds: xr.Dataset) -> xr.DataArray:
    """Mean CO2_LBC by calendar year (noleap-safe via time_year if present)."""
    if "time_year" in ds.coords and "CO2_LBC" in ds:
        co2 = ds["CO2_LBC"]
        # Prefer yearly axis when available
        if "time_year" in co2.dims:
            return co2.mean(dim=[d for d in co2.dims if d not in ("time_year", "forcing_scenario")], skipna=True)
    # Fallback: group daily/monthly
    co2 = ds["CO2_LBC"]
    if "forcing_scenario" in co2.dims and co2.sizes["forcing_scenario"] == 1:
        co2 = co2.isel(forcing_scenario=0)
    # spatial mean then yearly
    spatial = [d for d in ("lat", "lon") if d in co2.dims]
    if spatial:
        co2 = co2.mean(dim=spatial)
    if "time_year" in co2.dims:
        return co2
    if "time" in co2.dims:
        years = co2["time"].dt.year
        return co2.groupby(years).mean()
    raise RuntimeError("Cannot derive annual CO2")


def _cftime_years(values) -> np.ndarray:
    """Extract integer years from cftime / datetime64 / datetime coords."""
    out = []
    for v in np.asarray(values).ravel():
        if hasattr(v, "year"):
            out.append(int(v.year))
        else:
            out.append(int(pd.Timestamp(v).year))
    return np.asarray(out, dtype=np.int64)


def yearly_co2_series(ds: xr.Dataset) -> pd.Series:
    """Return Series indexed by year with scalar CO2."""
    if "CO2_LBC" not in ds:
        raise KeyError("CO2_LBC missing")
    co2 = ds["CO2_LBC"]
    if "forcing_scenario" in co2.dims:
        co2 = co2.isel(forcing_scenario=0, drop=True)

    if "time_year" in co2.dims:
        dims = [d for d in co2.dims if d != "time_year"]
        if dims:
            co2 = co2.mean(dim=dims)
        years = _cftime_years(co2["time_year"].values)
        vals = np.asarray(co2.values, dtype=np.float64)
        return pd.Series(vals, index=years)

    if "time_month" in co2.dims:
        dims = [d for d in co2.dims if d != "time_month"]
        if dims:
            co2 = co2.mean(dim=dims)
        years = _cftime_years(co2["time_month"].values)
        vals = np.asarray(co2.values, dtype=np.float64)
        return pd.Series(vals, index=years).groupby(level=0).mean()

    dims = [d for d in co2.dims if d != "time"]
    if dims:
        co2 = co2.mean(dim=dims)
    years = _cftime_years(co2["time"].values)
    vals = np.asarray(co2.values, dtype=np.float64)
    return pd.Series(vals, index=years).groupby(level=0).mean()

def load_daily_targets(ds: xr.Dataset) -> xr.Dataset:
    out = ds[TARGET_VARS]
    if "forcing_scenario" in out.dims:
        out = out.isel(forcing_scenario=0, drop=True)
    return out


def interpolate_scenario_fields(
    fields: dict[str, xr.Dataset],
    co2: dict[str, pd.Series],
    co2_target: pd.Series,
    years: np.ndarray,
) -> xr.Dataset:
    """
    For each year, interpolate daily fields in log-CO2 space across available scenarios.
    """
    # Align years present in all scenarios
    common_years = sorted(set(years) & set(co2_target.index))
    for s in SCENARIOS:
        common_years = [y for y in common_years if y in co2[s].index]

    sample = fields[SCENARIOS[0]]
    pred_list = []

    log_co2 = {s: np.log(np.maximum(co2[s].values, 1e-12)) for s in SCENARIOS}
    # map year->logco2 for each scenario
    log_map = {s: {int(y): float(np.log(max(v, 1e-12))) for y, v in co2[s].items()} for s in SCENARIOS}
    tgt_map = {int(y): float(np.log(max(v, 1e-12))) for y, v in co2_target.items()}

    for year in common_years:
        # pick bracketing scenarios by CO2
        pts = sorted([(log_map[s][year], s) for s in SCENARIOS], key=lambda x: x[0])
        x_t = tgt_map[year]
        # linear interp in log-CO2 among the 3 points (piecewise)
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ss = [p[1] for p in pts]
        if x_t <= xs[0]:
            w = {ss[0]: 1.0, ss[1]: 0.0, ss[2]: 0.0}
        elif x_t >= xs[-1]:
            w = {ss[0]: 0.0, ss[1]: 0.0, ss[2]: 1.0}
        else:
            # find segment
            if x_t <= xs[1]:
                a, b = 0, 1
            else:
                a, b = 1, 2
            t = (x_t - xs[a]) / max(xs[b] - xs[a], 1e-12)
            w = {ss[0]: 0.0, ss[1]: 0.0, ss[2]: 0.0}
            w[ss[a]] = 1.0 - t
            w[ss[b]] = t

        year_slices = []
        for s in SCENARIOS:
            years_s = _cftime_years(fields[s]["time"].values)
            ds_y = fields[s].isel(time=np.where(years_s == year)[0])
            # Drop absolute time so concat stays aligned by position within year
            ds_y = ds_y.assign_coords(time=np.arange(ds_y.sizes["time"]))
            year_slices.append(ds_y * w[s])
        blended = year_slices[0]
        for part in year_slices[1:]:
            blended = blended + part
        # Restore a synthetic noleap daily time axis for this year
        n = blended.sizes["time"]
        times = xr.date_range(
            start=f"{year}-01-01 12:00:00",
            periods=n,
            freq="D",
            calendar="noleap",
            use_cftime=True,
        )
        blended = blended.assign_coords(time=times)
        pred_list.append(blended)

    return xr.concat(pred_list, dim="time")

def compute_indices_yearly(ds: xr.Dataset, hist: xr.Dataset | None = None) -> xr.Dataset:
    """Lightweight ETCCDI-style annual indices (noleap calendars OK)."""
    tasmax = ds["tasmax"]
    tasmin = ds["tasmin"]
    pr_mm = ds["pr"] * KG_M2_S_TO_MM_DAY

    year_coord = xr.DataArray(
        _cftime_years(tasmax["time"].values),
        dims="time",
        coords={"time": tasmax["time"]},
        name="year",
    )

    # groupby year
    gmax = tasmax.groupby(year_coord)
    gmin = tasmin.groupby(year_coord)
    gpr = pr_mm.groupby(year_coord)

    txx = gmax.max("time")  # annual max of daily max — note: LB wants monthly TXx annualized as max of months; annual max is fine approx
    tnn = gmin.min("time")

    # SU: days tasmax >= 25C = 298.15K
    su = (tasmax >= 298.15).astype("float32").groupby(year_coord).sum("time")
    tr = (tasmin >= 293.15).astype("float32").groupby(year_coord).sum("time")
    fd = (tasmin < 273.15).astype("float32").groupby(year_coord).sum("time")
    id_ = (tasmax < 273.15).astype("float32").groupby(year_coord).sum("time")
    r10 = (pr_mm >= 10.0).astype("float32").groupby(year_coord).sum("time")

    # SDII: mean wet-day precip
    wet = pr_mm.where(pr_mm >= 1.0)
    sdii = wet.groupby(year_coord).mean("time").fillna(0.0)

    # Rx5day: max of 5-day rolling precip sum
    rx5 = pr_mm.rolling(time=5, min_periods=1).sum().groupby(year_coord).max("time")

    # CDD / CWD: consecutive dry/wet runs (vectorized per year is heavy; approximate with annual max run)
    def max_run_length(arr, predicate_true):
        # arr: (time,) bool
        best = 0
        cur = 0
        for v in arr:
            if v:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best

    def annual_max_runs(pr, wet=True):
        year_vals = _cftime_years(pr["time"].values)
        years_u = np.unique(year_vals)
        out = np.zeros((len(years_u), pr.sizes["lat"], pr.sizes["lon"]), dtype=np.float32)
        pr_vals = pr.values
        for yi, y in enumerate(years_u):
            block = pr_vals[year_vals == y]  # t, lat, lon
            if wet:
                pred = block >= 1.0
            else:
                pred = block < 1.0
            # vectorized run-length max along time
            for i in range(block.shape[1]):
                for j in range(block.shape[2]):
                    out[yi, i, j] = max_run_length(pred[:, i, j], True)
        return xr.DataArray(
            out,
            dims=("year", "lat", "lon"),
            coords={"year": years_u, "lat": pr["lat"], "lon": pr["lon"]},
        )

    print("Computing CDD/CWD (lite grid)...", flush=True)
    cdd = annual_max_runs(pr_mm, wet=False)
    cwd = annual_max_runs(pr_mm, wet=True)

    # Percentile indices: use hist 1961-1990 if available
    if hist is not None:
        h = load_daily_targets(hist)
        h = h.sel(time=slice("1961-01-01", "1990-12-31"))
        # TX90 / TN10 calendar-day percentiles approximated by all-day percentiles for speed
        tx90 = h["tasmax"].quantile(0.9, dim="time")
        tn10 = h["tasmin"].quantile(0.1, dim="time")
        pr95 = (h["pr"] * KG_M2_S_TO_MM_DAY).quantile(0.95, dim="time")

        # WSDI: spells of >=6 consecutive days tasmax > tx90
        def spell_days(da_bool, min_len=6):
            year_vals = _cftime_years(da_bool["time"].values)
            years_u = np.unique(year_vals)
            out = np.zeros((len(years_u), da_bool.sizes["lat"], da_bool.sizes["lon"]), dtype=np.float32)
            vals = da_bool.values.astype(bool)
            for yi, y in enumerate(years_u):
                block = vals[year_vals == y]
                for i in range(block.shape[1]):
                    for j in range(block.shape[2]):
                        series = block[:, i, j]
                        cur = 0
                        total = 0
                        for v in series:
                            if v:
                                cur += 1
                            else:
                                if cur >= min_len:
                                    total += cur
                                cur = 0
                        if cur >= min_len:
                            total += cur
                        out[yi, i, j] = total
            return xr.DataArray(
                out,
                dims=("year", "lat", "lon"),
                coords={"year": years_u, "lat": da_bool.lat, "lon": da_bool.lon},
            )

        print("Computing WSDI/CSDI/R95p...", flush=True)
        hot = tasmax > tx90
        cold = tasmin < tn10
        wsdi = spell_days(hot, 6)
        csdi = spell_days(cold, 6)
        r95p = pr_mm.where(pr_mm > pr95).groupby(year_coord).sum("time").fillna(0.0)
    else:
        wsdi = xr.zeros_like(su)
        csdi = xr.zeros_like(su)
        r95p = xr.zeros_like(su)

    warm = (ds["tas"] > 278.15).astype("float32")
    gsl = warm.groupby(year_coord).sum("time")

    def as_year(da):
        # groupby on a DataArray named 'year' yields dim 'year'
        if "year" in da.dims:
            return da
        if "group" in da.dims:
            return da.rename({"group": "year"})
        # sometimes the grouper name becomes the dim
        for d in da.dims:
            if d not in ("lat", "lon", "time"):
                return da.rename({d: "year"})
        return da

    pieces = {
        "TXx": txx,
        "TNn": tnn,
        "SU": su,
        "TR": tr,
        "FD": fd,
        "ID": id_,
        "WSDI": wsdi,
        "CSDI": csdi,
        "GSL": gsl,
        "Rx5day": rx5,
        "CDD": cdd,
        "CWD": cwd,
        "R95p": r95p,
        "R10mm": r10,
        "SDII": sdii,
    }
    indices = {k: as_year(v) for k, v in pieces.items()}
    ds_out = xr.Dataset(indices)
    years_coord = np.asarray(ds_out["year"].values if "year" in ds_out.coords else ds_out["TXx"]["year"].values)
    ds_out = ds_out.rename({"year": "time"})
    ds_out = ds_out.assign_coords(time=pd.to_datetime([f"{int(y)}-01-01" for y in years_coord]))
    return ds_out

def upsample_to_full(ds_lite: xr.Dataset) -> xr.Dataset:
    lat_full = np.asarray(LAT, dtype=np.float64)
    lon_full = np.asarray(LON, dtype=np.float64)
    return ds_lite.interp(lat=lat_full, lon=lon_full, method="linear").ffill("lat").bfill("lat").ffill("lon").bfill("lon")


def sample_to_xr(sample_df: pd.DataFrame) -> xr.Dataset:
    n_lat, n_lon = 192, 288
    n_time = len(sample_df) // (n_lat * n_lon)
    assert n_time * n_lat * n_lon == len(sample_df)
    years = np.arange(2015, 2015 + n_time)
    data = {}
    for col in CLIMX_INDEX_COLUMNS:
        arr = sample_df[col].to_numpy().reshape(n_time, n_lat, n_lon)
        data[col] = (["time", "lat", "lon"], arr)
    return xr.Dataset(
        data,
        coords={
            "time": pd.to_datetime([f"{y}-01-01" for y in years]),
            "lat": np.asarray(LAT, dtype=np.float64),
            "lon": np.asarray(LON, dtype=np.float64),
        },
    )


def downsample_full_to_lite(ds_full: xr.Dataset, lite_lat, lite_lon) -> xr.Dataset:
    return ds_full.interp(lat=lite_lat, lon=lite_lon, method="nearest")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("Loading scenarios...", flush=True)
    fields = {}
    co2 = {}
    for s in SCENARIOS:
        ds = open_train(s)
        fields[s] = load_daily_targets(ds).load()
        co2[s] = yearly_co2_series(ds)
        print(f"  {s}: time={fields[s].sizes['time']} co2 years={len(co2[s])}", flush=True)

    test = open_test_forcings()
    co2_tgt = yearly_co2_series(test)
    years = np.arange(2015, 2101)

    print("Interpolating daily fields to ssp245...", flush=True)
    pred_daily = interpolate_scenario_fields(fields, co2, co2_tgt, years)
    print("pred_daily", dict(pred_daily.sizes), flush=True)

    print("Loading hist for percentiles...", flush=True)
    hist = open_hist()

    print("Computing indices on lite pred...", flush=True)
    idx_pred = compute_indices_yearly(pred_daily, hist=hist).load()
    print("idx_pred", dict(idx_pred.sizes), flush=True)

    # Climatology indices from late historical as baseline on lite
    print("Computing hist climatology indices (1995-2014)...", flush=True)
    hist_daily = load_daily_targets(hist).sel(time=slice("1995-01-01", "2014-12-31")).load()
    idx_hist = compute_indices_yearly(hist_daily, hist=hist).load()
    clim_lite = idx_hist.mean("time")

    # Delta relative to clim, broadcast over years
    delta_lite = idx_pred - clim_lite

    print("Upsampling delta to full grid...", flush=True)
    delta_full = upsample_to_full(delta_lite)

    print("Loading sample climatology submission...", flush=True)
    sample_df = pd.read_parquet(SAMPLE)
    sample_xr = sample_to_xr(sample_df)

    # Align times
    delta_full, sample_xr = xr.align(delta_full, sample_xr, join="inner")
    blended = sample_xr + delta_full

    # Clip count-like indices to sensible ranges
    for col in ["SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"]:
        blended[col] = blended[col].clip(min=0, max=366)
    blended["Rx5day"] = blended["Rx5day"].clip(min=0)
    blended["R95p"] = blended["R95p"].clip(min=0)
    blended["SDII"] = blended["SDII"].clip(min=0)

    # Flatten to submission
    n_time = blended.sizes["time"]
    n_lat = blended.sizes["lat"]
    n_lon = blended.sizes["lon"]
    rows = []
    for col in CLIMX_INDEX_COLUMNS:
        rows.append(blended[col].transpose("time", "lat", "lon").values.reshape(-1))
    mat = np.column_stack(rows)
    df = pd.DataFrame(mat, columns=list(CLIMX_INDEX_COLUMNS))
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))

    # Cast near-integers
    for col in ["SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"]:
        df[col] = np.rint(df[col]).astype(np.int64)

    df.to_parquet(OUT, index=False)
    print(f"Wrote {OUT} shape={df.shape}", flush=True)
    print(df.describe().T[["mean", "min", "max"]].head(8), flush=True)


if __name__ == "__main__":
    main()
