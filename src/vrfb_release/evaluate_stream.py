from pathlib import Path
import json, time, hashlib, sys
import numpy as np, pandas as pd, torch
from .research_engine import R, Data, make_model, predict, predictor_arrays, setup, sha, dump
from .evaluate import export_long
from .streaming_metrics import Accumulator, scalar, curve

def run(dataset, kind, seed, split):
    setup(max(0, seed))
    d = Data(dataset)
    Hmax = 600 if dataset == 'self' else 300
    HM = Hmax // d.dt
    out = R / 'predictions' / dataset / kind / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / f'{split}_SUCCESS.json').exists():
        return json.loads((out / f'{split}_SUCCESS.json').read_text())
    cp = R / f'runs/main/{dataset}/{kind}/seed_{seed}/checkpoint.pt'
    m = None
    cphash = 'NOT_APPLICABLE'
    if kind != 'Persistence':
        m = make_model(d, kind, seed)
        m.load_state_dict(torch.load(cp, map_location='cpu'))
        cphash = sha(cp)
    orig = d.origins(split, 60)
    available = np.zeros(len(orig), dtype='int16')
    remaining = d.end[orig] - orig
    for sec in [60, 120, 300, 600]:
        if sec <= Hmax:
            available[remaining >= sec // d.dt] = sec // d.dt
    pred = np.lib.format.open_memmap(out / f'{split}_predictions.npy', mode='w+', dtype='float64' if kind == 'Persistence' else 'float32', shape=(len(orig), HM))
    pred[:] = np.nan
    stats = {h: Accumulator(h) for h in sorted(set(available))}
    strata = {}
    origin_rows = []
    start = time.time()
    for H in sorted(stats):
        ids = np.flatnonzero(available == H)
        for a in range(0, len(ids), 512):
            ix = ids[a:a + 512]
            oo = orig[ix]
            if m is None:
                pp = np.repeat(d.raw['voltage'][oo, None], H, axis=1)
            else:
                (hist, drivers) = predictor_arrays(d, oo, int(H))
                pp = predict(m, hist, drivers, int(H))
            pred[ix, :H] = pp
            indices = oo[:, None] + np.arange(1, H + 1)
            yy = d.raw['voltage'][indices]
            ii = d.raw['current'][indices]
            stats[H].add(yy, pp, ii)
            if H == HM:
                e = pp.astype('float64') - yy
                for (k, o) in enumerate(oo):
                    origin_rows.append({'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'origin_id': int(o), 'sequence_id': int(d.raw['segment_id'][o]), 'cycle': int(d.cycle[o]), 'current_A': float(d.raw['current'][o]), 'condition_rpm': float(d.raw['rpm'][o]) if dataset == 'self' else None, 'horizon_s': Hmax, 'RMSE': float(np.sqrt((e[k] ** 2).mean())), 'tail_RMSE': float(np.sqrt((e[k, -max(1, H // 4):] ** 2).mean())), 'max_abs_error': float(np.abs(e[k]).max()), 'max_error_step': int(np.abs(e[k]).argmax() + 1), 'first_error_V': float(e[k, 0]), 'last_error_V': float(e[k, -1]), 'measured_dV': float(yy[k, -1] - yy[k, 0])})
                for sec in [60, 120, 300, 600]:
                    if sec > Hmax:
                        continue
                    h = sec // d.dt
                    y0 = yy[:, :h]
                    p0 = pp[:, :h]
                    i0 = ii[:, :h]
                    for (label, mask) in [('pooled', np.ones(i0.shape, dtype=bool)), ('charge', i0 > 1e-08), ('discharge', i0 < -1e-08), ('near_zero', np.abs(i0) <= 1e-08)]:
                        if not mask.any():
                            continue
                        key = (sec, label)
                        if key not in strata:
                            strata[key] = Accumulator(1)
                        strata[key].add(y0[mask, None], p0[mask, None], i0[mask, None])
    pred.flush()
    np.savez_compressed(out / f'{split}_prediction_index.npz', origin_id=orig, available_steps=available)
    protocol = sha(R / 'configs/FROZEN_PROTOCOL.yaml')
    export_long(out / f'{split}_predictions.parquet', d, orig, pred, available, kind, seed, protocol)
    rows = []
    curves = []
    stratrows = []
    for scope in ['common', 'all_eligible']:
        for sec in [60, 120, 300, 600]:
            h = sec // d.dt
            meta = {'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'scope': scope, 'horizon_s': sec, 'steps': h, 'dt_s': d.dt, 'common_max_horizon_s': Hmax, 'units': 'V', 'residual_scope': 'electrical IV only', 'protocol_hash': protocol, 'checkpoint_hash': cphash}
            ids = np.flatnonzero(available == HM if scope == 'common' else available >= h) if sec <= Hmax else np.empty(0, dtype='int64')
            if not len(ids):
                rows.append(dict(meta, status='NO_COMPLETE_NATIVE_TRAJECTORY', n_requested_origins=0, n_completed_origins=0, n_valid_origins=0, N_requested=0, N_valid=0, completion_rate=None))
                continue
            groups = [v for (H, v) in stats.items() if (H == HM if scope == 'common' else H >= h)]
            mat = sum((v.a[:h] for v in groups), np.zeros((h, 9)))
            mini = np.min(np.stack([v.minimum[:h] for v in groups]), axis=0)
            maxi = np.max(np.stack([v.maximum[:h] for v in groups]), axis=0)
            vals = scalar(mat, mini, maxi)
            cv = curve(mat)
            vals['Long_Cphys_AUC'] = float(np.mean([z['Cphys'] for z in cv]))
            rows.append(dict(meta, status='COMPLETE', n_requested_origins=len(ids), n_completed_origins=len(ids), n_valid_origins=len(ids), N_requested=len(ids) * h, N_valid=vals['N'], completion_rate=1.0, origin_set_hash=hashlib.sha256(orig[ids].tobytes()).hexdigest(), **vals))
            if scope == 'common' and sec == Hmax:
                for z in cv:
                    z.update({'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'elapsed_s': z['h'] * d.dt})
                    curves.append(z)
    for ((sec, label), v) in strata.items():
        stratrows.append({'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'scope': 'common', 'horizon_s': sec, 'current_regime': label, **scalar(v.a, v.minimum, v.maximum)})
    pd.DataFrame(rows).to_csv(out / f'{split}_metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(out / f'{split}_curves.csv', index=False)
    pd.DataFrame(stratrows).to_csv(out / f'{split}_current_strata.csv', index=False)
    pd.DataFrame(origin_rows).to_csv(out / f'{split}_origin_errors.csv', index=False)
    if m is not None:
        assert sha(cp) == cphash
    result = {'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'origins': len(orig), 'longest_common_origins': int((available == HM).sum()), 'forecast_pairs': int(available.sum()), 'model_failed_pairs': 0, 'seconds': time.time() - start, 'prediction_index_sha256': sha(out / f'{split}_prediction_index.npz'), 'prediction_npy_sha256': sha(out / f'{split}_predictions.npy'), 'prediction_parquet_sha256': sha(out / f'{split}_predictions.parquet'), 'checkpoint_hash': cphash, 'protocol_hash': protocol, 'implementation': 'bounded-memory primary sums over 2D prediction chunks; independent verifier uses Parquet bincount'}
    dump(out / f'{split}_SUCCESS.json', result)
    print(json.dumps(result), flush=True)
    return result
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split', default='test')
    v = ap.parse_args()
    run(v.dataset, v.model, v.seed, v.split)
