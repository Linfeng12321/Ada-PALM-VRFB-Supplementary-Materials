from pathlib import Path
import sys, json, time, hashlib, csv
import numpy as np, pandas as pd, torch, pyarrow as pa, pyarrow.parquet as pq
from .research_engine import R, Data, make_model, predict, predictor_arrays, setup, sha, dump
EPS = 1e-12

def quantities(y, p, current):
    e = p - y
    r = current * p
    N = y.size
    SST = float(((y - y.mean()) ** 2).sum())
    SSE = float((e ** 2).sum())
    den = float(np.abs(r).mean()) + EPS
    std = float(r.std(ddof=0))
    return {'N': N, 'MAE': float(np.abs(e).mean()), 'RMSE': float(np.sqrt(SSE / N)), 'R2': float(1 - SSE / SST) if SST > 1e-24 else None, 'SSE': SSE, 'SST': SST, 'bias_V': float(e.mean()), 'Lbal_W': float(np.abs(r).mean()), 'Cphys': float(1 / (1 + std / den)), 'residual_mean_W': float(r.mean()), 'residual_std_W': std, 'power_denominator_W': den, 'Vpred_min': float(p.min()), 'Vpred_max': float(p.max())}

def prefix_curve(y, p, current):
    e = p - y
    r = current * p
    n = np.arange(1, p.shape[1] + 1) * len(p)
    ss = (e ** 2).sum(0)
    sa = np.abs(e).sum(0)
    sy = y.sum(0)
    sy2 = (y ** 2).sum(0)
    sr = r.sum(0)
    sr2 = (r ** 2).sum(0)
    sar = np.abs(r).sum(0)
    out = []
    for j in range(p.shape[1]):
        q = j + 1
        nn = int(n[j])
        rs = float(sr[:q].sum() / nn)
        variance = max(0, float(sr2[:q].sum() / nn - rs ** 2))
        c = 1 / (1 + np.sqrt(variance) / (float(sar[:q].sum() / nn) + EPS))
        sse = float(ss[:q].sum())
        sst = float(sy2[:q].sum() - sy[:q].sum() ** 2 / nn)
        out.append({'h': q, 'n_origins': len(p), 'N': nn, 'MAE': float(sa[:q].sum() / nn), 'RMSE': float(np.sqrt(sse / nn)), 'R2': 1 - sse / sst if sst > 1e-24 else None, 'Cphys': c, 'prefix_SSE': sse, 'prefix_SST': sst, 'prefix_sum_y': float(sy[:q].sum()), 'prefix_sum_y2': float(sy2[:q].sum()), 'prefix_sum_residual': float(sr[:q].sum()), 'prefix_sum_residual2': float(sr2[:q].sum()), 'prefix_sum_abs_residual': float(sar[:q].sum()), 'step_N': len(p), 'step_SSE': float(ss[j]), 'step_SAE': float(sa[j]), 'step_sum_y': float(sy[j]), 'step_sum_y2': float(sy2[j]), 'step_RMSE': float(np.sqrt(ss[j] / len(p))), 'step_MAE': float(sa[j] / len(p))})
    return out

def export_long(path, d, origins, pred, avail, model, seed, protocol_hash):
    writer = None
    for a in range(0, len(origins), 256):
        ori = origins[a:a + 256]
        pp = pred[a:a + len(ori)]
        mask = np.arange(pred.shape[1])[None, :] < avail[a:a + len(ori), None]
        (k, h) = np.where(mask)
        o = ori[k]
        idx = o + h + 1
        columns = {'origin_id': o, 'origin_time': d.raw['time'][o], 'sequence_id': d.raw['segment_id'][o], 'cycle_id': d.cycle[o], 'condition_id': d.raw['rpm'][o] if d.name == 'self' else d.phase[o], 'forecast_step': h + 1, 'target_row': idx, 'target_time': d.raw['time'][idx], 'elapsed_s': (h + 1) * d.dt, 'y_true': d.raw['voltage'][idx], 'y_pred': pp[k, h].astype('float64'), 'I_A': d.raw['current'][idx], 'valid': np.isfinite(pp[k, h])}
        if d.name == 'self':
            columns['pump_rpm'] = d.raw['rpm'][idx]
        t = pa.table(columns)
        for (key, value) in [('dataset', d.name), ('route', 'independent_joint'), ('model_id', model), ('seed', str(seed)), ('protocol_hash', protocol_hash), ('variable', 'voltage'), ('units', 'V'), ('reference_source', 'raw_measured_voltage'), ('input_source', 'recorded_profile_conditioned')]:
            t = t.append_column(key, pa.DictionaryArray.from_arrays(pa.array(np.zeros(len(k), dtype='int8')), pa.array([value])))
        if writer is None:
            writer = pq.ParquetWriter(path, t.schema, compression='zstd')
        writer.write_table(t, row_group_size=200000)
    if writer:
        writer.close()

def evaluate(dataset, kind, seed, split, overwrite=False):
    setup(seed if seed >= 0 else 0)
    d = Data(dataset)
    Hmax = 600 if dataset == 'self' else 300
    HM = Hmax // d.dt
    out = R / 'predictions' / dataset / kind / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    done = out / f'{split}_SUCCESS.json'
    if done.exists() and (not overwrite):
        return json.loads(done.read_text())
    cp = R / f'runs/main/{dataset}/{kind}/seed_{seed}/checkpoint.pt'
    if kind != 'Persistence':
        m = make_model(d, kind, seed)
        m.load_state_dict(torch.load(cp, map_location='cpu'))
        cphash = sha(cp)
    else:
        m = None
        cphash = 'NOT_APPLICABLE'
    orig = d.origins(split, 60)
    end = d.end[orig] - orig
    avail = np.zeros(len(orig), dtype='int32')
    for secs in [60, 120, 300, 600]:
        if secs <= Hmax:
            avail[end >= secs // d.dt] = secs // d.dt
    assert (avail > 0).all()
    pred = np.lib.format.open_memmap(out / f'{split}_predictions.npy', mode='w+', dtype='float64' if kind == 'Persistence' else 'float32', shape=(len(orig), HM))
    pred[:] = np.nan
    start = time.time()
    for hh in sorted(set(avail)):
        ids = np.flatnonzero(avail == hh)
        for a in range(0, len(ids), 512):
            ix = ids[a:a + 512]
            oo = orig[ix]
            if m is None:
                pred[ix, :hh] = d.raw['voltage'][oo, None]
            else:
                (hist, drv) = predictor_arrays(d, oo, int(hh))
                pred[ix, :hh] = predict(m, hist, drv, int(hh))
    np.savez_compressed(out / f'{split}_predictions.npz', origin_id=orig, available_steps=avail, y_pred=pred)
    protocol_hash = sha(R / 'configs/FROZEN_PROTOCOL.yaml')
    export_long(out / f'{split}_predictions.parquet', d, orig, pred, avail, kind, seed, protocol_hash)
    rows = []
    curves = []
    strata = []
    perorigin = []
    common = avail == HM
    for scope in ['common', 'all_eligible']:
        for sec in [60, 120, 300, 600]:
            h = sec // d.dt
            meta = {'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'scope': scope, 'horizon_s': sec, 'steps': h, 'dt_s': d.dt, 'common_max_horizon_s': Hmax, 'units': 'V', 'residual_scope': 'electrical IV only', 'protocol_hash': protocol_hash, 'checkpoint_hash': cphash}
            ids = np.flatnonzero(common if scope == 'common' else avail >= h) if sec <= Hmax else np.empty(0, dtype='int64')
            if not len(ids):
                rows.append(dict(meta, status='NO_COMPLETE_NATIVE_TRAJECTORY', n_requested_origins=0, n_completed_origins=0, n_valid_origins=0, N_requested=0, N_valid=0, completion_rate=None))
                continue
            oo = orig[ids]
            idx = oo[:, None] + np.arange(1, h + 1)
            yy = d.raw['voltage'][idx]
            pp = pred[ids, :h].astype('float64')
            ii = d.raw['current'][idx]
            valid = np.isfinite(pp).all(1)
            ny = int(valid.sum())
            result = dict(meta, status='COMPLETE' if valid.all() else 'PARTIAL_MODEL_FAILURE', n_requested_origins=len(oo), n_completed_origins=len(oo), n_valid_origins=ny, N_requested=len(oo) * h, N_valid=ny * h, completion_rate=ny / len(oo), origin_set_hash=hashlib.sha256(oo.tobytes()).hexdigest())
            if ny:
                z = quantities(yy[valid], pp[valid], ii[valid])
                cv = prefix_curve(yy[valid], pp[valid], ii[valid])
                z['Long_Cphys_AUC'] = float(np.mean([v['Cphys'] for v in cv]))
                result.update(z)
            rows.append(result)
            if scope == 'common' and sec == Hmax:
                for rr in cv:
                    rr.update({k: meta[k] for k in ['dataset', 'model', 'seed', 'split']})
                    rr['elapsed_s'] = rr['h'] * d.dt
                    curves.append(rr)
                ee = pp - yy
                for k in range(len(oo)):
                    er = ee[k]
                    perorigin.append({'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'origin_id': int(oo[k]), 'sequence_id': int(d.raw['segment_id'][oo[k]]), 'cycle': int(d.cycle[oo[k]]), 'current_A': float(d.raw['current'][oo[k]]), 'condition_rpm': float(d.raw['rpm'][oo[k]]) if dataset == 'self' else None, 'horizon_s': sec, 'RMSE': float(np.sqrt((er ** 2).mean())), 'tail_RMSE': float(np.sqrt((er[-max(1, h // 4):] ** 2).mean())), 'max_abs_error': float(np.abs(er).max()), 'max_error_step': int(np.abs(er).argmax() + 1), 'first_error_V': float(er[0]), 'last_error_V': float(er[-1]), 'measured_dV': float(yy[k, -1] - yy[k, 0])})
            if scope == 'common':
                for (label, mask) in [('pooled', np.ones(ii.shape, dtype=bool)), ('charge', ii > 1e-08), ('discharge', ii < -1e-08), ('near_zero', np.abs(ii) <= 1e-08)]:
                    mask &= np.isfinite(pp)
                    if mask.any():
                        strata.append(dict(meta, current_regime=label, **quantities(yy[mask], pp[mask], ii[mask])))
    pd.DataFrame(rows).to_csv(out / f'{split}_metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(out / f'{split}_curves.csv', index=False)
    pd.DataFrame(strata).to_csv(out / f'{split}_current_strata.csv', index=False)
    pd.DataFrame(perorigin).to_csv(out / f'{split}_origin_errors.csv', index=False)
    if kind != 'Persistence':
        assert sha(cp) == cphash
    result = {'dataset': dataset, 'model': kind, 'seed': seed, 'split': split, 'origins': len(orig), 'longest_common_origins': int(common.sum()), 'forecast_pairs': int(avail.sum()), 'model_failed_pairs': int(np.sum(~np.isfinite(pred) & (np.arange(HM)[None, :] < avail[:, None]))), 'seconds': time.time() - start, 'prediction_npz_sha256': sha(out / f'{split}_predictions.npz'), 'prediction_parquet_sha256': sha(out / f'{split}_predictions.parquet'), 'checkpoint_hash': cphash, 'protocol_hash': protocol_hash}
    dump(done, result)
    print(json.dumps(result), flush=True)
    return result
if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--dataset', required=True)
    a.add_argument('--model', required=True)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--split', default='test')
    a.add_argument('--overwrite', action='store_true')
    v = a.parse_args()
    evaluate(v.dataset, v.model, v.seed, v.split, v.overwrite)
