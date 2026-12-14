import os, glob, time, shutil, zlib, base64, warnings
import multiprocessing as mp
import numpy as np, pandas as pd, xarray as xr, h5py
warnings.filterwarnings('ignore')

# ----------------------------- CONFIG -----------------------------
ON_KAGGLE     = os.path.isdir('/kaggle/working')
OUT_DIR       = r'C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\climx-main-track\submissions'
LITE_DIR      = r'C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\climx-main-track\repo\ClimX\data\lite'          # None = search /kaggle/input; if nothing is found, download the lite data from Hugging Face
FULL_DIR      = None          # extra folder searched (with /kaggle/input) for full-res .nc files, e.g. when running locally
FULL_HIST_NC  = None          # full-res hist_train_1932_2014.nc; None = search FULL_DIR and /kaggle/input, else download from Hugging Face
CACHE_DIR     = r'C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\climx-main-track\work\fullres_cache'
WORK_DIR      = r'C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\climx-main-track\work'  # scratch space for the raw downloads (needs ~34 GB free)
DELETE_RAW    = True          # delete downloaded raw .nc files once they have been converted
N_MEMBERS     = 54            # ensemble members; 54 = every reference year used once per target year (1 = fully deterministic)
N_WORKERS     = 1  # Windows-safe (notebook used fork pools)
RIDGE_ALPHA   = 10.0          # regularization for the global model (chosen on the SSP3-7.0 holdout)
REF_YEARS     = np.arange(1961, 2015)   # pool of reference years for daily weather
BASE_PERIOD   = (1961, 1990)  # base period for percentiles (WSDI, CSDI, R95p), same as the official code
FULL_VARS     = ['tas', 'tasmax', 'tasmin', 'pr']   # variables emitted at full resolution (the ones the indices need)
RUN_LITE_VALIDATION = True    # quick SSP3-7.0 holdout on the lite grid with an approximate AR6 land mask
RUN_FULL_VALIDATION = False   # exact leaderboard metric at 192x288 on SSP3-7.0 (downloads the 33 GB full SSP3-7.0 file once)
VAL_SCENARIO  = 'ssp370'
SAVE_DAILY_NC = False         # True: save the last member's daily SSP2-4.5 output (evidence for the reproducibility check)
SAVE_DAILY_YEARS = 5          # years written when SAVE_DAILY_NC is True (~210 MB per full-res year; all 86 years = 18 GB)

TARGETS   = ['tas', 'tasmax', 'tasmin', 'pr', 'huss', 'psl', 'sfcWind']
GHG       = ['CO2_LBC', 'N2O_LBC', 'CH4_LBC', 'CFC11eq_LBC', 'CF2CL2_LBC']
AER       = ['BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI']
POSITIVE  = ['pr', 'huss', 'sfcWind']          # variables that use a multiplicative delta
INDEX_COLS= ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
HF_REPO   = 'isp-uv-es/ClimX'
assert {'tas', 'tasmax', 'tasmin', 'pr'} <= set(FULL_VARS)

def locate_lite():
    """Return the directory with the ClimX lite .nc files, downloading them if none is found."""
    roots = [LITE_DIR] if LITE_DIR else ['/kaggle/input', '.', './data']
    for r in roots:
        if r and os.path.isdir(r):
            fs = glob.glob(os.path.join(r, '**', '*subsampled_16_test_forcings_ssp245*.nc'), recursive=True)
            if fs: return os.path.dirname(fs[0])
    # Fallback: download ClimX-lite (~800MB) from Hugging Face (Internet must be enabled in the Kaggle notebook)
    import urllib.request
    dst = './climx_lite'; os.makedirs(dst, exist_ok=True)
    base = f'https://huggingface.co/datasets/{HF_REPO}/resolve/main/lite/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_'
    for f in ['hist_train_1850_1931', 'hist_train_1932_2014', 'train_ssp126', 'train_ssp370', 'train_ssp585', 'test_forcings_ssp245']:
        p = os.path.join(dst, f'NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_{f}.nc')
        if not os.path.exists(p):
            print('downloading', f); urllib.request.urlretrieve(base + f + '.nc', p)
    return dst

root = locate_lite()
fs = sorted(glob.glob(os.path.join(root, '*.nc')))
hist_paths  = [f for f in fs if 'hist_train' in f]
train_paths = {s: [f for f in fs if f.endswith(f'train_{s}.nc')][0] for s in ['ssp126', 'ssp370', 'ssp585']}
test_path   = [f for f in fs if 'test_forcings_ssp245' in f][0]
print(root)
for f in fs: print('  ', os.path.basename(f))

MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])

def _attr(a):
    return a.decode() if isinstance(a, bytes) else str(a)

def noleap_decode(units, values):
    """Decode CF time values on the noleap calendar into (year, doy 0..364) without cftime."""
    unit, ref = _attr(units).split(' since ')
    date, clock = (ref.split(' ') + ['00:00:00'])[:2]
    y, m, d = (int(x) for x in date.split('-'))
    hh, mm, ss = (float(x) for x in clock.split(':'))
    scale = {'days': 1.0, 'hours': 1 / 24, 'minutes': 1 / 1440, 'seconds': 1 / 86400}[unit.strip()]
    days = y * 365 + MONTH_START[m - 1] + (d - 1) + (hh + mm / 60 + ss / 3600) / 24 + np.asarray(values) * scale
    days = np.floor(days + 1e-6).astype(np.int64)      # tolerance against float round-off
    return days // 365, days % 365

def noleap_year_doy(var):
    """Same as noleap_decode for an xarray variable opened with decode_times=False."""
    return noleap_decode(var.attrs['units'], var.values)

def load_scenario(paths, with_targets=True):
    """Load one lite scenario: daily targets (optional), calendar info and annual forcing features."""
    paths = paths if isinstance(paths, list) else [paths]
    # decode_times=False + manual noleap decoding: the Kaggle image does not ship cftime.
    # Files are opened one by one because their time axes use different reference dates.
    dss = [xr.open_dataset(p, decode_times=False).isel(forcing_scenario=0) for p in paths]
    ds = dss[0]                                             # forcings are identical across split files
    D = {'lat': ds.lat.values, 'lon': ds.lon.values}
    yd = [noleap_year_doy(x['time']) for x in dss]
    D['year'] = np.concatenate([a for a, _ in yd]); D['doy'] = np.concatenate([b for _, b in yd])
    D['time'] = ds['time'].values if len(dss) == 1 else None
    D['time_attrs'] = dict(ds['time'].attrs)
    order = np.argsort(D['year'] * 365 + D['doy'], kind='stable'); D['year'], D['doy'] = D['year'][order], D['doy'][order]
    if with_targets:
        for v in TARGETS: D[v] = np.concatenate([x[v].values for x in dss]).astype(np.float32)[order]
    yrs, _ = noleap_year_doy(ds['time_year'])
    myr, _ = noleap_year_doy(ds['time_month'])
    w = np.cos(np.deg2rad(ds.lat.values))[:, None] * np.ones((1, ds.lon.size)); w /= w.sum()
    F = {'year': yrs}
    for g in GHG: F[g] = ds[g].values.astype(np.float64)
    for a in AER:                                           # aerosols: annual global mean
        m = (ds[a].values * w).sum((-1, -2))
        F[a] = np.array([m[myr == y].mean() for y in yrs])
    D['F'] = F
    return D

t0 = time.time()
H  = load_scenario(hist_paths)
SS = {s: load_scenario(p) for s, p in train_paths.items()}
TE = load_scenario(test_path, with_targets=False)
for n, D in [('hist', H)] + list(SS.items()) + [('ssp245', TE)]:   # sanity check of the calendar decoding
    nd = np.bincount(D['year'] - D['year'][0])                      # the last year may be truncated (hist 2014 has 364 days)
    assert np.all(nd[:-1] == 365) and nd[-1] <= 365 and np.all(np.diff(D['F']['year']) == 1), n
print(f'loaded in {time.time()-t0:.1f}s | hist {H["year"][0]}-{H["year"][-1]}, grid={H["tas"].shape[1:]}, test {TE["year"][0]}-{TE["year"][-1]}')

CODEC = {   # var: (stored dtype, offset, scale); stored = (x - offset) / scale
    'tas': ('int16', 273.15, 0.01), 'tasmax': ('int16', 273.15, 0.01), 'tasmin': ('int16', 273.15, 0.01),
    'pr': ('float16', 0.0, 1 / 86400), 'huss': ('float16', 0.0, 1.0),
    'psl': ('int16', 100000.0, 1.0), 'sfcWind': ('float16', 0.0, 1.0)}

def encode(v, x):
    dt, o, s = CODEC[v]; y = (np.asarray(x, np.float64) - o) / s
    return np.clip(np.round(y), -32768, 32767).astype(dt) if dt == 'int16' else y.astype(dt)

def decode(v, y):
    dt, o, s = CODEC[v]
    return y.astype(np.float32) * np.float32(s) + np.float32(o)

def find_file(pattern, exclude='subsampled'):
    """First full-res file matching pattern under FULL_DIR or /kaggle/input."""
    for r in [FULL_DIR, '/kaggle/input']:
        if r and os.path.isdir(r):
            hits = [f for f in glob.glob(os.path.join(r, '**', pattern), recursive=True) if exclude not in f]
            if hits: return hits[0]
    return None

def hf_download_full(name):
    """Download one full-resolution ClimX file from Hugging Face into WORK_DIR (Internet required)."""
    os.makedirs(WORK_DIR, exist_ok=True)
    free = shutil.disk_usage(WORK_DIR).free / 1e9
    print(f'downloading full/{name} ({free:.0f} GB free in {WORK_DIR}) ...')
    if free < 35: print('WARNING: less than 35 GB free, the download may fail')
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    p = hf_hub_download(HF_REPO, f'full/NorESM2-MM_r1i1p1f1_with_forcing_{name}.nc', repo_type='dataset', local_dir=WORK_DIR)
    print(f'  done in {(time.time()-t0)/60:.1f} min')
    return p

def cache_ready(d):
    return d is not None and os.path.exists(os.path.join(d, 'meta.npz')) and \
        all(os.path.exists(os.path.join(d, f'{v}.npy')) for v in FULL_VARS)

def build_cache(nc_path, cache_dir, years, variables):
    """Convert the full-res historical file into int16/float16 memmaps for the given years."""
    os.makedirs(cache_dir, exist_ok=True)
    with h5py.File(nc_path, 'r') as h:
        yr, doy = noleap_decode(h['time'].attrs['units'], h['time'][:])
        sel = np.where(np.isin(yr, years))[0]; i0, i1 = int(sel[0]), int(sel[-1]) + 1
        assert len(sel) == i1 - i0, 'requested years must be contiguous'
        lat, lon = h['lat'][:], h['lon'][:]
        for v in variables:
            dst = os.path.join(cache_dir, f'{v}.npy')
            if os.path.exists(dst): continue
            t0 = time.time(); tmp = dst + '.part.npy'
            mm = np.lib.format.open_memmap(tmp, mode='w+', dtype=CODEC[v][0], shape=(i1 - i0, len(lat), len(lon)))
            for s in range(i0, i1, 365):
                e = min(s + 365, i1); mm[s - i0:e - i0] = encode(v, h[v][0, s:e])
            mm.flush(); del mm; os.replace(tmp, dst)
            print(f'  cached {v} ({time.time()-t0:.0f}s)')
    np.savez(os.path.join(cache_dir, 'meta.npz'), year=yr[i0:i1], doy=doy[i0:i1], lat=lat, lon=lon)

def setup_cache():
    if cache_ready(CACHE_DIR): return CACHE_DIR
    found = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/fullres_cache/meta.npz', recursive=True)]
    found = [d for d in found if cache_ready(d)]
    if found: return found[0]
    cache_dir = CACHE_DIR or os.path.join(OUT_DIR, 'fullres_cache')
    if cache_ready(cache_dir): return cache_dir
    nc = FULL_HIST_NC or find_file('*with_forcing_hist_train_1932_2014.nc')
    downloaded = nc is None
    if downloaded: nc = hf_download_full('hist_train_1932_2014')
    build_cache(nc, cache_dir, np.arange(min(REF_YEARS.min(), BASE_PERIOD[0]), REF_YEARS.max() + 1), FULL_VARS)
    if downloaded and DELETE_RAW: os.remove(nc)
    return cache_dir

t0 = time.time()
CACHE = setup_cache()
meta = np.load(os.path.join(CACHE, 'meta.npz'))
R = {v: np.load(os.path.join(CACHE, f'{v}.npy'), mmap_mode='r') for v in FULL_VARS}
R_YEAR, R_DOY, FLAT, FLON = meta['year'], meta['doy'], meta['lat'], meta['lon']
REF_ROWS = {int(y): (int(np.argmax(R_YEAR == y)), int((R_YEAR == y).sum())) for y in np.unique(R_YEAR)}
assert set(REF_YEARS) <= set(REF_ROWS) and np.all(np.diff(FLAT) > 0) and np.all(np.diff(FLON) > 0)
print(f'cache {CACHE}: {R_YEAR[0]}-{R_YEAR[-1]}, grid {len(FLAT)}x{len(FLON)} ({time.time()-t0:.0f}s)')

K0 = 273.15
def _runs_max(mask):
    """Length of the longest run of True values along time."""
    cur = np.zeros(mask.shape[1:], np.int32); best = cur.copy()
    for t in range(mask.shape[0]):
        cur = np.where(mask[t], cur + 1, 0); best = np.maximum(best, cur)
    return best

def _windowed_run_count(mask, w):           # number of days in runs of at least w days
    cur = np.zeros(mask.shape[1:], np.int32); tot = np.zeros_like(cur)
    for t in range(mask.shape[0]):
        nxt = np.where(mask[t], cur + 1, 0)
        tot += np.where((cur >= w) & (nxt == 0), cur, 0); cur = nxt
    return tot + np.where(cur >= w, cur, 0)

def _gsl(tas, mid=181):                       # growing season length (xclim, mid_date = July 1)
    T = tas.shape[0]
    def first_run(m, w, start):
        cur = np.zeros(m.shape[1:], np.int32); res = np.full(m.shape[1:], -1, np.int32)
        for t in range(start, T):
            cur = np.where(m[t], cur + 1, 0)
            res = np.where((cur >= w) & (res < 0), t - w + 1, res)
        return res
    s = first_run(tas > K0 + 5, 6, 0); e = first_run(tas < K0 + 5, 6, mid)
    e = np.where(e < 0, T, e)
    return np.where(s < 0, 0, np.where(e > s, e - s, 0))

def compute_year(tx, tn, tg, pr, thr, prev_tail=None):
    """Compute the 15 indices for one year. prev_tail holds the last 4 days of the previous year for Rx5day."""
    D = tx.shape[0]; o = {}
    o['TXx'] = tx.max(0); o['TNn'] = tn.min(0)
    o['SU'] = (tx > K0 + 25).sum(0); o['TR'] = (tn > K0 + 20).sum(0)
    o['FD'] = (tn < K0).sum(0);      o['ID'] = (tx < K0).sum(0)
    o['WSDI'] = _windowed_run_count(tx > thr['tx90'][:D], 6)
    o['CSDI'] = _windowed_run_count(tn < thr['tn10'][:D], 6)
    o['GSL'] = _gsl(tg)
    p = pr if prev_tail is None else np.concatenate([prev_tail, pr], 0)
    cs = np.cumsum(np.concatenate([np.zeros((1,) + p.shape[1:]), p], 0), 0)
    o['Rx5day'] = (cs[5:] - cs[:-5]).max(0)
    o['CDD'] = _runs_max(pr < 1); o['CWD'] = _runs_max(pr >= 1)
    o['R95p'] = np.where(pr > thr['pr95'][:D], pr, 0).sum(0)
    o['R10mm'] = (pr >= 10).sum(0)
    wet = pr >= 1; n = wet.sum(0)
    o['SDII'] = np.where(n > 0, np.where(wet, pr, 0).sum(0) / np.maximum(n, 1), 0)
    return {k: np.asarray(v, np.float32) for k, v in o.items()}

def compute_indices(dd, years, thr):
    """Compute the annual indices from daily fields; returns (years, {index: (Y, lat, lon)})."""
    pr = dd['pr'] * 86400.0; res = {}; prev = None
    for y in np.unique(years):
        s = years == y
        r = compute_year(dd['tasmax'][s], dd['tasmin'][s], dd['tas'][s], pr[s], thr, prev)
        prev = pr[s][-4:]
        for k, v in r.items(): res.setdefault(k, []).append(v)
    return np.unique(years), {k: np.stack(v) for k, v in res.items()}

def _doy_windows(doy, window=5):
    h = window // 2
    return [np.where(np.isin(doy, [(d + k) % 365 for k in range(-h, h + 1)]))[0] for d in range(365)]

def percentile_doy(x, doy, years, q, base=BASE_PERIOD, window=5):
    """Day-of-year percentile thresholds over the base period, using a centred window (lite arrays)."""
    sel = (years >= base[0]) & (years <= base[1]); xb = x[sel]
    out = np.empty((365,) + x.shape[1:], np.float32)
    for d, idx in enumerate(_doy_windows(doy[sel], window)):
        out[d] = np.quantile(xb[idx], q / 100, axis=0, method='median_unbiased')
    return out

def percentile_doy_cache(v, q, mult=1.0, window=5):
    """Same as percentile_doy for a cached full-res variable, decoding only the base-period rows."""
    sel = np.where((R_YEAR >= BASE_PERIOD[0]) & (R_YEAR <= BASE_PERIOD[1]))[0]
    xb = np.asarray(R[v][sel[0]:sel[-1] + 1]); out = np.empty((365,) + xb.shape[1:], np.float32)
    for d, idx in enumerate(_doy_windows(R_DOY[sel], window)):
        out[d] = np.quantile(decode(v, xb[idx]) * mult, q / 100, axis=0, method='median_unbiased')
    return out

thr_lite = {'tx90': percentile_doy(H['tasmax'], H['doy'], H['year'], 90),
            'tn10': percentile_doy(H['tasmin'], H['doy'], H['year'], 10),
            'pr95': percentile_doy(H['pr'] * 86400.0, H['doy'], H['year'], 95)}

t0 = time.time(); thr_path = os.path.join(OUT_DIR, 'fullres_thresholds.npz')
thr_src = [p for p in [os.path.join(CACHE, 'thresholds.npz'), thr_path] if os.path.exists(p)]
if thr_src:
    thr = dict(np.load(thr_src[0]))
else:
    thr = {'tx90': percentile_doy_cache('tasmax', 90), 'tn10': percentile_doy_cache('tasmin', 10),
           'pr95': percentile_doy_cache('pr', 95, mult=86400.0)}
    try: np.savez(os.path.join(CACHE, 'thresholds.npz'), **thr)
    except OSError: np.savez(thr_path, **thr)              # the cache may live in a read-only input
print(f'thresholds ready: lite {thr_lite["tx90"].shape}, full {thr["tx90"].shape} ({time.time()-t0:.0f}s)')

MID = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])          # mid-month day of year
MOD = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])   # doy -> month

def gmst(D):
    """Annual area-weighted global mean of tas."""
    w = np.cos(np.deg2rad(D['lat']))[:, None] * np.ones((1, len(D['lon']))); w /= w.sum()
    g = (D['tas'] * w).sum((1, 2)); uy = np.unique(D['year'])
    return uy, np.array([g[D['year'] == y].mean() for y in uy])

def ema(x, tau):
    """Exponential moving average with time scale tau (years), mimicking ocean lag."""
    out = np.empty_like(x); s = x[0]
    for i, v in enumerate(x): s = s + (v - s) / tau; out[i] = s
    return out

def forcing_features(F, taus=(5, 30)):
    """Annual forcing features (GHGs + global-mean aerosols) plus their EMAs."""
    base = np.stack([np.log(F['CO2_LBC'] / F['CO2_LBC'][0]), np.sqrt(F['CH4_LBC']), np.sqrt(F['N2O_LBC']),
                     F['CFC11eq_LBC'], F['CF2CL2_LBC']] + [F[a] for a in AER], 1)
    return np.concatenate([base] + [np.apply_along_axis(ema, 0, base, t) for t in taus], 1)

def concat_F(A, B): return {k: np.concatenate([A[k], B[k]]) for k in A}

def smooth_series(x, k=9):
    p = k // 2; return np.convolve(np.pad(x, p, mode='reflect'), np.ones(k) / k, 'valid')

class GlobalModel:
    """Ridge regression from forcing features to annual GMST."""
    def __init__(self, alpha): self.alpha = alpha
    def fit(self, Xs, ys):
        X, y = np.concatenate(Xs), np.concatenate(ys)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd; self.ym = y.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (y - self.ym)); return self
    def predict(self, X): return ((X - self.mu) / self.sd) @ self.w + self.ym

def year_month_mean(x, years, doy):
    """Monthly means per year, shape (Y, 12, lat, lon)."""
    uy = np.unique(years); out = np.zeros((len(uy), 12) + x.shape[1:])
    for i, y in enumerate(uy):
        s = years == y; xm, mm = x[s], MOD[doy[s]]
        for m in range(12): out[i, m] = xm[mm == m].mean(0)
    return out

class PatternScaling:
    """Per cell, month and variable: monthly mean = a + b*GMST (log space for positive variables)."""
    def fit(self, Ds, Gs):
        self.coef = {}
        for v in TARGETS:
            Y = np.concatenate([year_month_mean(D[v], D['year'], D['doy']) for D in Ds])
            if v in POSITIVE: Y = np.log(np.maximum(Y, 1e-12))
            g = np.concatenate(Gs); gc = g - g.mean()
            b = np.tensordot(gc, Y - Y.mean(0), (0, 0)) / (gc @ gc); a = Y.mean(0) - b * g.mean()
            self.coef[v] = (a, b)
        return self
    def daily_clim(self, v, G):
        """Daily climatology of variable v at GMST G, linearly interpolated between mid-months."""
        a, b = self.coef[v]; mm = a + b * G
        d = np.arange(365); x = np.concatenate([MID - 365, MID, MID + 365]); y = np.concatenate([mm, mm, mm], 0)
        j = np.searchsorted(x, d); t = ((d - x[j - 1]) / (x[j] - x[j - 1]))[:, None, None]
        out = y[j - 1] * (1 - t) + y[j] * t
        return np.exp(out) if v in POSITIVE else out

def forced_delta(ps, v, G_new, G_ref, nd):
    """Lite-grid forced change between two GMST levels: additive, or log-ratio for positive variables."""
    c_new = ps.daily_clim(v, G_new)[:nd]; c_ref = ps.daily_clim(v, G_ref)[:nd]
    if v in POSITIVE: return np.log(np.clip(c_new / np.maximum(c_ref, 1e-12), 0.2, 5.0))
    return c_new - c_ref

def apply_delta(v, base, delta):
    return base * np.exp(delta) if v in POSITIVE else base + delta

def fit_all(scenarios):
    """Fit the global model and pattern scaling on historical + the given SSP scenarios (lite data)."""
    hy, hg = gmst(H); Xh = forcing_features(H['F'])
    Xs, ys, Gs = [Xh], [hg], [smooth_series(hg)]
    for s in scenarios:
        _, g = gmst(SS[s]); X = forcing_features(concat_F(H['F'], SS[s]['F']))[len(hy):]
        Xs.append(X); ys.append(g); Gs.append(smooth_series(np.concatenate([hg, g]))[len(hy):])
    gm = GlobalModel(RIDGE_ALPHA).fit(Xs, ys)
    ps = PatternScaling().fit([H] + [SS[s] for s in scenarios], Gs)
    return gm, ps

def predict_gmst(gm, D):
    return gm.predict(forcing_features(concat_F(H['F'], D['F']))[len(hy):])

hy, hg = gmst(H); REF_G = dict(zip(hy, smooth_series(hg)))

def interp_matrix(src, dst, period=None):
    """Linear-interpolation weights (len(dst), len(src)); clamped at the ends, or periodic when period is set."""
    n = len(src); W = np.zeros((len(dst), n), np.float32)
    if period: ext, idx = np.r_[src[-1] - period, src, src[0] + period], np.r_[n - 1, np.arange(n), 0]
    else:      ext, idx = np.asarray(src, float), np.arange(n)
    for i, x in enumerate(np.clip(dst, ext[0], ext[-1])):
        j = int(np.clip(np.searchsorted(ext, x), 1, len(ext) - 1)); t = (x - ext[j - 1]) / (ext[j] - ext[j - 1])
        W[i, idx[j - 1]] += 1 - t; W[i, idx[j]] += t
    return W

A_LAT = interp_matrix(H['lat'], FLAT)
A_LON = interp_matrix(H['lon'], FLON, period=360.0).T.copy()
def to_full(x):
    """Bilinear interpolation (D, 12, 18) lite -> (D, 192, 288) full."""
    return np.matmul(np.matmul(A_LAT, x.astype(np.float32)), A_LON)

def ref_year_for(i, member, stride=7):
    return REF_YEARS[(i + member * stride) % len(REF_YEARS)]

def emulate_year(ps, G, r, nd):
    """Delta mapping for one target year (GMST G) from reference year r: the 7 daily variables.

    FULL_VARS are produced on the 192x288 grid from the full-res cache; the other variables on the lite grid.
    """
    out = {}; s0, n = REF_ROWS[int(r)]; sel = H['year'] == r
    for v in TARGETS:
        if v in FULL_VARS:
            base = decode(v, R[v][s0:s0 + n])
        else:
            base = H[v][sel]
        if base.shape[0] < nd: base = np.concatenate([base, base[-(nd - base.shape[0]):]], 0)
        delta = forced_delta(ps, v, G, REF_G[r], nd)
        out[v] = apply_delta(v, base[:nd], to_full(delta) if v in FULL_VARS else delta).astype(np.float32)
    out['tasmax'] = np.maximum(out['tasmax'], out['tas']); out['tasmin'] = np.minimum(out['tasmin'], out['tas'])
    return out

def emulate_member(ps, years_out, G_out, member):
    """Yield (year, daily dict) for one ensemble member."""
    for i, y in enumerate(np.unique(years_out)):
        yield y, emulate_year(ps, G_out[i], ref_year_for(i, member), int((years_out == y).sum()))

def _member_indices_sum(task):
    """Worker: sum of the full-res indices over a list of members."""
    ps, years_out, G_out, members = task
    acc = None
    for k in members:
        prev = None; per = []
        for y, dd in emulate_member(ps, years_out, G_out, k):
            pr = dd['pr'] * 86400.0
            per.append(compute_year(dd['tasmax'], dd['tasmin'], dd['tas'], pr, thr, prev)); prev = pr[-4:]
        cur = {q: np.stack([p[q] for p in per]).astype(np.float64) for q in INDEX_COLS}
        acc = cur if acc is None else {q: acc[q] + cur[q] for q in INDEX_COLS}
    return acc

def ensemble_indices_full(ps, years_out, G_out, n_members, n_workers=N_WORKERS):
    """Average the full-res indices over n_members emulated daily runs (members run in parallel processes)."""
    chunks = [list(c) for c in np.array_split(np.arange(n_members), min(n_workers, n_members)) if len(c)]
    tasks = [(ps, years_out, G_out, c) for c in chunks]
    if len(tasks) == 1:
        parts = [_member_indices_sum(tasks[0])]
    else:
        with mp.get_context('fork').Pool(len(tasks)) as pool: parts = pool.map(_member_indices_sum, tasks)
    return np.unique(years_out), {q: (sum(p[q] for p in parts) / n_members).astype(np.float32) for q in INDEX_COLS}

def ensemble_indices_lite(ps, years_out, G_out, n_members):
    """Lite-grid version (fast), used for the quick validation only."""
    acc = None
    for k in range(n_members):
        dd = {v: [] for v in ['tas', 'tasmax', 'tasmin', 'pr']}
        for i, y in enumerate(np.unique(years_out)):
            nd = int((years_out == y).sum()); r = ref_year_for(i, k); sel = H['year'] == r
            for v in dd:
                base = H[v][sel]
                if base.shape[0] < nd: base = np.concatenate([base, base[-(nd - base.shape[0]):]], 0)
                dd[v].append(apply_delta(v, base[:nd], forced_delta(ps, v, G_out[i], REF_G[r], nd)))
        dd = {v: np.concatenate(x).astype(np.float32) for v, x in dd.items()}
        dd['tasmax'] = np.maximum(dd['tasmax'], dd['tas']); dd['tasmin'] = np.minimum(dd['tasmin'], dd['tas'])
        _, ik = compute_indices(dd, years_out, thr_lite)
        acc = ik if acc is None else {q: acc[q] + ik[q] for q in acc}
    return {q: acc[q] / n_members for q in acc}

AR6_MASK_B64 = 'eNrt22t32kYQgOFdF13q1lWdJiqt2gaMpARc9///vDqOsSW02vvOjMS838VhnrNH4jDw9MRxHMdxHMeh9l/62Id92Id92Id92Id9rs1HzMU+ep8lCOH60BfC9qEuhO9DW4iCD2UhETsvH7pCIj2Q5XXX4iM8fWgKCZFcyOHCJ3EVPsLXh94pEiK5kOC0QGyhB2IKjuM4juNW3a/TGIV92Id92Id9Anp8/FcR+5x12EeLwz4GHRifX15ajs/jIPbR6cD4KIAWosM+Whz2MeiwjxaHfQw67KPFgfWpBi1EB9SHIpBB53QC8VEcoIo+zjcePB9noD9HNd9K7HNC9amI+5xOyD5VsE+T0OfEPhqd44mAT0XW54jiEwak8mmS+ByPVHwqVJ+jprMP0EeNOZ8q0KdZu0/FPkl9mr+GrdCnYh+9T8U+mgeYPdCMT7N+n4p99D5ViE+zBh/BPiE+VYhPcwU+FYbPV4tg7z93o34eFOLTrMXnjn0ceOL5NAv3UfOwz8jnjn1mun0ppU+zZJ9b9kH3aZbrc8s+NjzBPr+P++MiqzfzxTXBPrg8i/YR7IPN8+7z0yTiPoJ98HmW6gP1vdhCfQT70OBZpI9gHyo80XxqMB9Bxcf+RerngHyEWJpP/drYZ3tRJB+xVp9tFB9onbIsw3zqQXqfbQQfBJ4Qn3qcwWcb7IPB8wbk7FPXjj7bhfmUAT61KpOPAqjve6o+ZTkCcvCpZ1qVT1mOgcJ5PH16kj6lyUe4+9TOPj1Rn3KcwkfA+fTkfMpyCoTh09P0Kc0+wsunnvHpOq1PT8tnylP+eJGI7dO9EC3CJ5TH3ad7bTvD8wZEwSeY59Lnk7HuLfI+ZTiP+ORY180A9ZdA+D5FOE+QT6fmoeJTFEUwjwjhGQL1EyBsn6KYAkH7dHR9imIK5M4T6tOpeIa1c8HwjIA8eEQgT2fgwfd5F/LhWatPUUyAvHhEIE9n4EHyKYoJkB9PqM++N4TiUxQTIE8eEcSz3y/Ep0Dx2Yf4tJA8WZaPEwl8FDpqn8NzZp8Wkifz5PH32c/4HM5h+Sh5Mk8e4cmz36t9DsMMPi2MT5Zd+ojkPnulz2Ga1qeF48k8eS59Ppraa1L4HFpgoBmezJPnrY+WEfeZ4/E+P7g+bVqfLFP55AvyaYF4vJ9f2D5RgTbjZn1y9tH75MvxaVF8cgyfh9lggDYOPjkpHxggJ5+clM8DPZ+clA8A0MbRJ1+MT4vjk1PySQ60cffJKfk8EPTJKfkkBvLyySn5JAXa+PnYCr2O/8HUbxf9M9NnQ7tJWD52QB8sW6FPvgyfXWwea598GT47NB8LoHsCPjs0HzPQ/XPoPv5AN6p+cMjG53uYPr5CN4A+eqHUPrt4PMl8dETJfeaEnud100nqM0sE4KMW+j6yC09iHzURiI9K6H1sW570PgoiIJ+d/phY8YD4XBJB+UyEJtObdMB8RkJwPhdCN+6B+QyIIH1GQml95GvePmciWJ8dkI+M4fNCBOyzA/GR0gh0b9kafaQ0A12xj7Tpen0k+4TzWPv8jVUiH8k+MXjYh31CeK7TR7JPJJ5r9JHsE43n7GOxLMDA8dthROSRbgsVQi6ePjKpT2qjOEuwiDzSb29JwYWyTyykKL9fdfCRkD4BRnH/3WTtI8F9HI1Euix8JI6PDZIASe8jMX1mjAR8cz4S3WdgJHCLxiPFaovCs2KfEZJkH60R+3Acx3HX2P925cak'
AR6_MASK = (np.frombuffer(zlib.decompress(base64.b64decode(AR6_MASK_B64)), np.uint8).astype(np.int16) - 1).reshape(192, 288)

def region_nnse(true, pred, lat, mask, eps=1e-6):
    """Official region-wise nNSE (rnNSE.py); returns (score, per-index scores)."""
    cw = np.cos(np.deg2rad(lat))[:, None] * np.ones(mask.shape); regions = np.unique(mask[mask >= 0]); per = {}
    for k in INDEX_COLS:
        gt, p = true[k].astype(np.float64), pred[k].astype(np.float64)
        var = gt.var(0); valid = var > eps
        r2 = 1 - ((gt - p) ** 2).mean(0) / np.maximum(var, eps); nn = r2 / (2 - r2)
        vals = [float((nn * cw)[(mask == rc) & valid].sum() / cw[(mask == rc) & valid].sum())
                for rc in regions if ((mask == rc) & valid).any()]
        per[k] = float(np.mean(vals))
    return float(np.mean(list(per.values()))), per

def coarsen_mask(mask, f=16, min_land=0.5):
    """Majority AR6 region of each f x f block (-1 when less than min_land of the block is land)."""
    b = mask.reshape(mask.shape[0] // f, f, mask.shape[1] // f, f).transpose(0, 2, 1, 3).reshape(mask.shape[0] // f, mask.shape[1] // f, -1)
    out = np.full(b.shape[:2], -1, np.int16)
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            land = b[i, j][b[i, j] >= 0]
            if len(land) >= min_land * b.shape[2]: out[i, j] = np.bincount(land).argmax()
    return out

def upsample_nearest(idx, lat_src, lon_src, lat_dst, lon_dst):
    ii = np.abs(lat_dst[:, None] - lat_src[None, :]).argmin(1); jj = np.abs(lon_dst[:, None] - lon_src[None, :]).argmin(1)
    return {k: a[:, ii][:, :, jj] for k, a in idx.items()}

def true_indices_full(name):
    """True full-res indices of a training scenario, cached as truth_<name>.npz."""
    cached = [p for p in glob.glob(f'/kaggle/input/**/truth_{name}.npz', recursive=True)] + \
             [p for p in [os.path.join(CACHE, f'truth_{name}.npz'), os.path.join(OUT_DIR, f'truth_{name}.npz')] if os.path.exists(p)]
    if cached: return dict(np.load(cached[0]))
    nc = find_file(f'*with_forcing_train_{name}.nc'); downloaded = nc is None
    if downloaded: nc = hf_download_full(f'train_{name}')
    res = {}; prev = None; t0 = time.time()
    with h5py.File(nc, 'r') as h:
        yr, _ = noleap_decode(h['time'].attrs['units'], h['time'][:])
        for y in np.unique(yr):
            s = np.where(yr == y)[0]; sl = slice(s[0], s[-1] + 1)
            tx, tn, tg = (h[v][0, sl] for v in ['tasmax', 'tasmin', 'tas']); pr = h['pr'][0, sl] * 86400.0
            for k, v in compute_year(tx, tn, tg, pr, thr, prev).items(): res.setdefault(k, []).append(v)
            prev = pr[-4:]
    res = {k: np.stack(v) for k, v in res.items()}
    out = os.path.join(CACHE, f'truth_{name}.npz')
    try: np.savez(out, **res)
    except OSError: np.savez(os.path.join(OUT_DIR, f'truth_{name}.npz'), **res)
    if downloaded and DELETE_RAW: os.remove(nc)
    print(f'true indices for {name}: {time.time()-t0:.0f}s')
    return res

val_rows = {}
if RUN_LITE_VALIDATION or RUN_FULL_VALIDATION:
    gm_v, ps_v = fit_all([s for s in SS if s != VAL_SCENARIO])
    V = SS[VAL_SCENARIO]; Gv = predict_gmst(gm_v, V); _, gv_true = gmst(V)
    print(f'GMST RMSE on {VAL_SCENARIO}: {np.sqrt(np.mean((Gv - gv_true) ** 2)):.3f} K')
    t0 = time.time(); _, true_lite = compute_indices(V, V['year'], thr_lite)
    pred_lite = ensemble_indices_lite(ps_v, V['year'], Gv, N_MEMBERS)
    s, per = region_nnse(true_lite, pred_lite, V['lat'], coarsen_mask(AR6_MASK)); val_rows['lite grid (approx. mask)'] = per
    print(f'[lite]  delta mapping, {N_MEMBERS} members: rnNSE = {s:+.3f}  ({time.time()-t0:.0f}s)')

if RUN_FULL_VALIDATION:
    true_full = true_indices_full(VAL_SCENARIO)
    s, per = region_nnse(true_full, upsample_nearest(pred_lite, V['lat'], V['lon'], FLAT, FLON), FLAT, AR6_MASK)
    val_rows['full: lite pipeline, upsampled'] = per
    print(f'[full]  old lite pipeline, nearest upsample: rnNSE = {s:+.3f}')
    t0 = time.time(); _, pred_full = ensemble_indices_full(ps_v, V['year'], Gv, N_MEMBERS)
    s, per = region_nnse(true_full, pred_full, FLAT, AR6_MASK); val_rows['full: full-res delta mapping'] = per
    print(f'[full]  full-res delta mapping, {N_MEMBERS} members: rnNSE = {s:+.3f}  ({time.time()-t0:.0f}s)')
if val_rows:
    try: display(pd.DataFrame(val_rows).round(3))
    except NameError: print(pd.DataFrame(val_rows).round(3))

gm, ps = fit_all(list(SS.keys()))
G_test = predict_gmst(gm, TE)
print('Predicted GMST change 2015→2100 (SSP2-4.5): %.2f K' % (G_test[-10:].mean() - G_test[:10].mean()))

t0 = time.time()
years_out, idx_pred = ensemble_indices_full(ps, TE['year'], G_test, N_MEMBERS)
print(f'indices: {len(years_out)} years x {idx_pred["TXx"].shape[1:]} grid, {N_MEMBERS} members ({(time.time()-t0)/60:.1f} min)')

if SAVE_DAILY_NC:   # save the daily output of the last member as evidence that the emulator produces daily variables first
    import netCDF4                                    # written year by year: the full-res file is several GB
    with netCDF4.Dataset(f'{OUT_DIR}/daily_pred_ssp245.nc', 'w') as nc:
        for dim, n in [('time', None), ('lat', len(FLAT)), ('lon', len(FLON)), ('lat_lite', len(TE['lat'])), ('lon_lite', len(TE['lon']))]:
            nc.createDimension(dim, n)
        for name, val in [('lat', FLAT), ('lon', FLON), ('lat_lite', TE['lat']), ('lon_lite', TE['lon'])]:
            nc.createVariable(name, 'f8', (name,))[:] = val
        tv = nc.createVariable('time', 'i8', ('time',)); tv.setncatts(TE['time_attrs'])
        tv[:] = TE['time'][TE['year'] < TE['year'][0] + SAVE_DAILY_YEARS]
        out = {v: nc.createVariable(v, 'f4', ('time', 'lat', 'lon') if v in FULL_VARS else ('time', 'lat_lite', 'lon_lite'),
                                    zlib=True, complevel=1) for v in TARGETS}
        t = 0
        for y, dd in emulate_member(ps, TE['year'], G_test, N_MEMBERS - 1):
            if y >= TE['year'][0] + SAVE_DAILY_YEARS: break
            n = dd['tas'].shape[0]
            for v in TARGETS: out[v][t:t + n] = dd[v]
            t += n

assert len(FLAT) == 192 and len(FLON) == 288 and np.allclose(FLAT, np.linspace(-90, 90, 192)) and np.allclose(FLON, np.arange(288) * 1.25)
sub = pd.DataFrame({k: idx_pred[k].reshape(-1).astype(np.float32) for k in INDEX_COLS})
sub.insert(0, 'row_id', np.arange(len(sub), dtype=np.int64))

assert len(sub) == len(years_out) * 192 * 288, len(sub)
assert np.isfinite(sub[INDEX_COLS].to_numpy()).all()
path = f'{OUT_DIR}/submission.parquet'
sub.to_parquet(path, index=False, compression='zstd')
print(sub.shape, f'{os.path.getsize(path)/1e6:.1f} MB ->', path)
sub.head()