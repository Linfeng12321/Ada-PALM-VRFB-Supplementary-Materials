"""Native data preparation. Source files are supplied separately by their lawful user."""
from pathlib import Path
import json, hashlib, re, shutil
import numpy as np, pandas as pd, openpyxl

def _workspace(root):
    root = Path(root).resolve()
    for name in ['data/processed', 'configs', 'configs/initial_states']:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root

def _fresh(p):
    if Path(p).exists():
        raise FileExistsError('Use a fresh workspace; existing processed inputs are never replaced.')

def prepare_glazkov(source, root):
    R = _workspace(root)
    src = Path(source)
    _fresh(R / 'data/processed/glazkov.npz')

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    def put(p, obj):
        (R / p).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    text = src.read_text(encoding='utf-8-sig')
    rows = []
    cycle = step = None
    block = -1
    for line in text.splitlines():
        m = re.fullmatch('Cycle (\\d+)', line.strip())
        if m:
            cycle = int(m[1])
            continue
        m = re.fullmatch('Step (\\d+)', line.strip())
        if m:
            step = int(m[1])
            block += 1
            continue
        toks = line.split()
        if len(toks) == 3:
            try:
                (t, v, i) = map(float, toks)
            except ValueError:
                continue
            assert cycle is not None and step is not None
            rows.append((t, v, i, cycle, step, block))
    g = pd.DataFrame(rows, columns=['time', 'voltage', 'current', 'cycle', 'step', 'block'])
    assert len(g) > 1000
    cycles = sorted(map(int, g.cycle.unique()))
    n = len(cycles)
    cuts = (int(n * 0.6), int(n * 0.8))
    spmap = {c: 'train' if k < cuts[0] else 'validation' if k < cuts[1] else 'test' for (k, c) in enumerate(cycles)}
    g['split'] = g.cycle.map(spmap)
    dt = g.time.diff()
    breaks = (g.block.diff() != 0) | (dt != 2)
    g['segment_id'] = breaks.cumsum() - 1
    segments = []
    for (sid, gg) in g.groupby('segment_id', sort=True):
        (a, b) = (int(gg.index[0]), int(gg.index[-1]))
        segments.append({'segment_id': int(sid), 'split': gg.split.iloc[0], 'row_first_0': a, 'row_last_0': b, 'n': len(gg), 'cycle': int(gg.cycle.iloc[0]), 'type': int(gg.step.iloc[0]), 'time_first_s': float(gg.time.iloc[0]), 'time_last_s': float(gg.time.iloc[-1]), 'rpm': 0.0, 'dt_s': 2.0})
    gg = np.c_[g.voltage, g.current, np.zeros(len(g))]
    tr = np.flatnonzero(g.split == 'train')
    mu = gg[tr].mean(0)
    sd = gg[tr].std(0)
    pref = float(np.median(np.abs(gg[tr, 0] * gg[tr, 1])))
    norm = {'mean': mu.tolist(), 'std_original': sd.tolist(), 'std_safe': np.where(sd < 1e-12, 1, sd).tolist(), 'P_ref_W': pref, 'fit_rows_sha256': sha(tr.astype('int64').tobytes())}
    put('data/processed/glazkov_normalization.json', norm)
    np.savez_compressed(R / 'data/processed/glazkov.npz', time=g.time.to_numpy(), voltage=g.voltage.to_numpy(), current=g.current.to_numpy(), rpm=np.zeros(len(g)), cycle=g.cycle.to_numpy(), phase=g.step.to_numpy(), segment_id=g.segment_id.to_numpy(), split=g.split.to_numpy(dtype='U10'), train_rows=tr, validation_rows=np.flatnonzero(g.split == 'validation'), test_rows=np.flatnonzero(g.split == 'test'))
    pd.DataFrame(segments).to_csv(R / 'data/processed/glazkov_segments.csv', index=False)
    put('data/processed/glazkov_source.json', {'path': str(src), 'sha256': sha(src.read_bytes()), 'source': 'Glazkov et al. 2020 DOI 10.1016/j.dib.2020.105840, mmc2 raw Fig.2/3', 'role': 'PUBLIC_SOURCE_LOCAL_COPY; original measured voltage/current; not plotted image reconstruction', 'native_dt_s': 2, 'cycles': cycles, 'split_cycle_counts': {'train': cuts[0], 'validation': cuts[1] - cuts[0], 'test': n - cuts[1]}, 'blocks': int(g.block.nunique()), 'source_rows': len(g), 'time_resets': 'Explicit per-step clock. No joining across steps or cycles.'})
    return {'dataset': 'glazkov', 'rows': len(g), 'segments': len(segments), 'source_SHA256': sha(src.read_bytes())}

def prepare_montiel(raw_directory, root, source_manifest):
    R = _workspace(root)
    _fresh(R / 'data/processed/montiel2025.npz')
    meta = json.loads(Path(source_manifest).read_text(encoding='utf-8'))
    parts = []
    log = []
    for k in range(1, 5):
        f = next((x for x in meta['files'] if x['filename'] == f'Experiment {k}.csv'))
        p = Path(raw_directory) / f'Experiment {k}.csv'
        if not p.exists():
            raise FileNotFoundError('Obtain the original version-2 experiment CSVs from the cited repository; no raw data are bundled.')
        assert hashlib.sha256(p.read_bytes()).hexdigest() == f['content_details']['sha256_hash']
        a = pd.read_csv(p, sep=';')
        assert a.shape[1] == 8
        a['experiment'] = k
        a['split'] = 'train' if k < 3 else 'validation' if k == 3 else 'test'
        parts.append(a)
        log.append({'experiment': k, 'path': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'n': len(a), 'columns': list(a.columns), 'first': a.head(3).to_dict('records'), 'last': a.tail(1).to_dict('records'), 'missing': a.isna().sum().to_dict()})
    data = pd.concat(parts, ignore_index=True)
    fields = ['Voltage (V)', 'Pos. T (oC)', 'Neg. T (oC)', 'Current (A)', 'Pos. Q (l/min)', 'Neg. Q (l/min)']
    x = data[fields].to_numpy(float)
    assert np.isfinite(x).all()
    tt = data['Time (s)'].to_numpy(float)
    experiment = data.experiment.to_numpy()
    split = data.split.to_numpy(dtype='U10')
    change = np.r_[True, (np.diff(tt) != 1) | (np.diff(experiment) != 0)]
    sid = np.cumsum(change) - 1
    segments = []
    for segment in np.unique(sid):
        ids = np.flatnonzero(sid == segment)
        (a, b) = (int(ids[0]), int(ids[-1]))
        segments.append({'segment_id': int(segment), 'first': a, 'last': b, 'n': len(ids), 'experiment': int(experiment[a]), 'split': str(split[a]), 'time_first': tt[a], 'time_last': tt[b]})
    train = np.flatnonzero(split == 'train')
    mu = x[train].mean(0)
    sd = x[train].std(0)
    safe = np.where(sd < 1e-12, 1.0, sd)
    pref = float(np.median(np.abs(x[train, 0] * x[train, 3])))
    assert pref > 0
    np.savez_compressed(R / 'data/processed/montiel2025.npz', x=x, time=tt, experiment=experiment, split=split, segment_id=sid, mean=mu, std=safe, pref=pref)
    pd.DataFrame(segments).to_csv(R / 'data/processed/montiel2025_segments.csv', index=False)
    counts = {sp: {str(H): int(sum((max(0, s['n'] - 60 - H + 1) for s in segments if s['split'] == sp))) for H in [60, 120, 300, 600]} for sp in ['train', 'validation', 'test']}
    (R / 'data/processed/MONTIEL_PROVENANCE.json').write_text(json.dumps({'dataset': 'Montiel_Ibanez_2025_external', 'doi': '10.17632/fgz5md6dzs.2', 'version': 2, 'licence': 'CC BY-NC-ND 4.0; raw/point artifacts and native trajectory projects local only by default', 'raw_hashes': {z['path']: z['sha256'] for z in log}, 'fields': fields, 'measured_targets': ['stack voltage', 'positive electrolyte temperature', 'negative electrolyte temperature'], 'temperature_position': 'electrolyte side only; not documented as inlet/outlet', 'prescribed_or_recorded_drivers': ['recorded current', 'recorded positive flow', 'recorded negative flow'], 'pressure': 'not provided', 'split': 'experiments1+2 train,3 validation,4 test; never joined across experiments or clock gaps', 'time_step_s': 1, 'W_steps': 60, 'normalization_fit': 'experiments1+2 only', 'mean': mu.tolist(), 'sd': sd.tolist(), 'safe_sd': safe.tolist(), 'P_ref_W': pref, 'eligible_origins': counts, 'preprocessing': 'semicolon delimiter; no interpolation, smoothing or target replacement; native measurements retained'}, indent=2), encoding='utf-8')
    (R / 'data/processed/EXTERNAL_RAW_INSPECTION.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'experiments': len(log), 'rows': len(data), 'source_hashes_verified': True}), flush=True)
    return {'dataset': 'montiel', 'rows': len(data), 'segments': len(segments), 'origins': counts}

def prepare_self(source, root):
    R = _workspace(root)
    source = Path(source)
    dest = R / 'data/processed'
    _fresh(dest / 'data.npz')
    h = hashlib.sha256(source.read_bytes()).hexdigest()
    if h != 'ccec939ee48ecb0b730820e983bc32e43407e752033b385f3a0a7fb19340a937':
        raise ValueError('This entry reproduces the specific authorized platform export; other data require a separately declared protocol.')
    c = {'W': 60, 'Hlong': 120}
    raw = pd.read_excel(source, engine='openpyxl')
    fields = ['Total Time(s)', 'Voltage(V)', 'Current(A)', 'Flowrate(rpm)', 'Cycle', 'Type']
    assert not raw[fields].isna().any().any()
    t = raw[fields[0]].to_numpy(float)
    v = raw[fields[1]].to_numpy(float)
    i = raw[fields[2]].to_numpy(float)
    rpm = raw[fields[3]].to_numpy(float)
    assert np.all(np.isfinite(np.c_[t, v, i, rpm]))
    assert set(rpm) == {37.0, 55.5}
    low = np.flatnonzero(rpm == 37.0)
    cut = int(len(low) * 0.75)
    train = low[:cut]
    validation = low[cut:]
    test = np.flatnonzero(rpm == 55.5)
    split = np.empty(len(raw), dtype='U10')
    split[train] = 'train'
    split[validation] = 'validation'
    split[test] = 'test'
    changes = (np.diff(t) != 1) | (np.diff(rpm) != 0) | (raw.Cycle.to_numpy()[1:] != raw.Cycle.to_numpy()[:-1]) | (raw.Type.to_numpy()[1:] != raw.Type.to_numpy()[:-1]) | (split[1:] != split[:-1])
    cuts = np.r_[0, np.flatnonzero(changes) + 1, len(raw)]
    sid = np.empty(len(raw), dtype=np.int64)
    segments = []
    W = c['W']
    HL = c['Hlong']
    for (k, (begin, end)) in enumerate(zip(cuts[:-1], cuts[1:])):
        sid[begin:end] = k
        segments.append({'segment_id': k, 'split': str(split[begin]), 'row_first_0': int(begin), 'row_last_0': int(end - 1), 'n': int(end - begin), 'time_first_s': t[begin], 'time_last_s': t[end - 1], 'rpm': rpm[begin], 'cycle': int(raw.Cycle.iloc[begin]), 'type': int(raw.Type.iloc[begin]), 'single_step_windows': max(0, int(end - begin - W)), 'rollout_origins': max(0, int(end - begin - W - HL + 1))})
    origin = {}
    windows = {}
    for sp in ['train', 'validation', 'test']:
        origin[sp] = np.concatenate([np.arange(s['row_first_0'] + W - 1, s['row_last_0'] - HL + 1, dtype=np.int64) for s in segments if s['split'] == sp and s['n'] >= W + HL])
        windows[sp] = np.concatenate([np.arange(s['row_first_0'], s['row_last_0'] - W + 1, dtype=np.int64) for s in segments if s['split'] == sp and s['n'] > W])
        pd.DataFrame({'origin_id': origin[sp], 'segment_id': sid[origin[sp]], 'origin_time_s': t[origin[sp]], 'first_target_row': origin[sp] + 1, 'last_target_row': origin[sp] + HL, 'split': sp}).to_csv(dest / ('origins_' + sp + '.csv'), index=False)
    X = np.c_[v, i, rpm]
    mu = X[train].mean(0)
    std = X[train].std(0)
    safe = np.where(std < 1e-12, 1.0, std)
    pref = float(np.median(np.abs(i[train] * v[train])))
    pd.DataFrame(segments).to_csv(dest / 'segments.csv', index=False)
    np.savez_compressed(dest / 'data.npz', time=t, voltage=v, current=i, rpm=rpm, segment_id=sid, split=split, train_rows=train, validation_rows=validation, test_rows=test, **{'origins_' + sp: z for (sp, z) in origin.items()}, **{'windows_' + sp: z for (sp, z) in windows.items()})
    normalization = {'mean': mu.tolist(), 'std_original': std.tolist(), 'std_safe': safe.tolist(), 'P_ref_W': pref, 'fit_rows_sha256': hashlib.sha256(train.tobytes()).hexdigest()}
    for path in [R / 'configs/normalization.json', dest / 'self_normalization.json']:
        path.write_text(json.dumps(normalization, indent=2), encoding='utf-8')
    shutil.copy2(dest / 'data.npz', dest / 'self.npz')
    shutil.copy2(dest / 'segments.csv', dest / 'self_segments.csv')
    return {'dataset': 'self', 'rows': len(raw), 'segments': len(segments), 'source_SHA256': h}

def prepare_sandia(source, root, common):
    R = _workspace(root)
    B = R / 'data/sandia'
    B.mkdir(parents=True, exist_ok=True)
    _fresh(B / 'SANDIA_TRAINING_WINDOWS.npz')
    P = Path(source)
    wb = openpyxl.load_workbook(P, read_only=True, data_only=True)
    records = []
    aud = []
    cols = {'C_10-Batch cell data': [(0, 1, None, 2, 'charge'), (4, 5, None, 6, 'discharge')], 'C_20-Batch cell data': [(0, 2, 3, 4, 'charge'), (7, 11, 10, 12, 'discharge')], 'C_30-Batch cell data': [(0, 2, 3, 4, 'charge'), (9, 11, 12, 13, 'discharge')]}
    for (sheet, maps) in cols.items():
        rows = list(wb[sheet].iter_rows(values_only=True))
        rate = sheet.split('-')[0]
        for (tc, qc, ic, vc, mode) in maps:
            rr = []
            for (rn, row) in enumerate(rows[2:], 3):
                if all((isinstance(row[c], (int, float)) for c in [tc, qc, vc])):
                    rr.append(dict(sheet=sheet, rate=rate, phase=mode, row_1=rn, t_s=float(row[tc]), capacity_Ah=float(row[qc]), voltage_V=float(row[vc]), current_recorded_A=float(row[ic]) if ic is not None and isinstance(row[ic], (int, float)) else np.nan))
            a = pd.DataFrame(rr)
            a['trace'] = rate + '_' + mode
            a['point'] = np.arange(len(a))
            a['elapsed_s'] = a.t_s - a.t_s.iloc[0]
            a['dt_prev_s'] = a.t_s.diff()
            a['current_causal_A'] = a.current_recorded_A
            if ic is None:
                a['current_causal_A'] = (1 if mode == 'charge' else -1) * a.capacity_Ah.diff().abs() * 3600 / a.dt_prev_s
            a['current_source'] = 'recorded at origin' if ic is not None else 'completed backward capacity difference; available only at interval endpoint'
            a['split'] = {'C_10': 'calibration', 'C_20': 'validation', 'C_30': 'test'}[rate]
            records += a.to_dict('records')
            dt = a.dt_prev_s.dropna()
            aud.append(dict(trace=a.trace.iloc[0], n=len(a), time_column_1=tc + 1, current_column_1=ic + 1 if ic is not None else 'not recorded', dt_min_s=float(dt.min()), dt_median_s=float(dt.median()), dt_max_s=float(dt.max()), duplicate_times=int((dt == 0).sum()), negative_dt=int((dt < 0).sum()), current_min_A=float(a.current_causal_A.min()), current_max_A=float(a.current_causal_A.max()), duration_s=float(a.elapsed_s.iloc[-1]), capacity_span_Ah=float(np.ptp(a.capacity_Ah))))
    obs = pd.DataFrame(records)
    obs.to_csv(B / 'SANDIA_OBSERVATIONS.csv', index=False)
    # Preserve the original two-stage observation-CSV readback before normalization.
    obs = pd.read_csv(B / 'SANDIA_OBSERVATIONS.csv')
    traces = {k: g.sort_values('point').reset_index(drop=True) for (k, g) in obs.groupby('trace')}
    normrows = obs[(obs.split == 'calibration') & obs.current_causal_A.notna()]
    n = {'mean': [normrows.voltage_V.mean(), normrows.current_causal_A.mean(), 0.0], 'std_safe': [normrows.voltage_V.std(ddof=0), normrows.current_causal_A.std(ddof=0), 1.0], 'P_ref_W': float(np.max(np.abs(normrows.voltage_V * normrows.current_causal_A))), 'features': ['V', 'I', 'log1p(query_dt_seconds/1second)'], 'normalization_fit': 'C10 finite-current records only; time channel deterministic dimensionless log, no fitted scaling'}
    cfg = dict(common, W=2, H=8, Hlong=8, train_stride=1, dataset='sandia_time_query_conditioned', actual_training_windows=394, actual_validation_windows=236)
    windows = {}
    durations = []
    for sp in ['calibration', 'validation', 'test']:
        xs = []
        ys = []
        ii = []
        ids = []
        for (trace, g) in traces.items():
            if g.iloc[0].split != sp:
                continue
            for ori in range(2, len(g) - 1):
                hist = []
                for k in [ori - 1, ori]:
                    hist.append([g.iloc[k].voltage_V, g.iloc[k].current_causal_A, np.log1p(g.iloc[k + 1].t_s - g.iloc[k].t_s)])
                xs.append((np.array(hist) - n['mean']) / n['std_safe'])
                ys.append((g.iloc[ori + 1].voltage_V - n['mean'][0]) / n['std_safe'][0])
                ii.append(g.iloc[ori].current_causal_A)
                ids.append((trace, ori))
                durations.append(dict(split=sp, trace=trace, origin_point=ori, history_duration_s=float(g.iloc[ori].t_s - g.iloc[ori - 1].t_s), next_query_duration_s=float(g.iloc[ori + 1].t_s - g.iloc[ori].t_s), complete8=ori + 8 < len(g)))
        windows[sp] = (np.asarray(xs, dtype='float32'), np.asarray(ys, dtype='float32'), np.asarray(ii, dtype='float32'))
    np.savez_compressed(B / 'SANDIA_TRAINING_WINDOWS.npz', **{sp + '_' + k: v[j] for (sp, v) in windows.items() for (j, k) in enumerate(['x', 'y', 'current'])})
    (B / 'NORMALIZATION.json').write_text(json.dumps(n, indent=2), encoding='utf-8')
    (B / 'CONFIGURATION.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    pd.DataFrame(durations).to_csv(B / 'TIME_QUERY_AND_HISTORY_AUDIT.csv', index=False)
    return {'dataset': 'sandia', 'windows': {k: len(v[0]) for (k, v) in windows.items()}, 'raw_SHA256': hashlib.sha256(P.read_bytes()).hexdigest()}
