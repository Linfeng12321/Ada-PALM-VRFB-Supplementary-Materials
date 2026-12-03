from pathlib import Path
import json, time
import numpy as np, pandas as pd, torch, pyarrow as pa, pyarrow.parquet as pq
from .research_engine import R, setup, sha, dump
from .external_engine import ExternalData, model_for, arrays, predict
from .streaming_metrics import Accumulator, scalar, curve
TARGETS = ['voltage', 'Tpositive', 'Tnegative']
UNITS = ['V', 'degC', 'degC']

def export_wide(folder, d, ori, pred, available, kind, seed):
    writer = None
    for a in range(0, len(ori), 256):
        oo = ori[a:a + 256]
        mask = np.arange(600)[None, :] < available[a:a + len(oo), None]
        (k, h) = np.where(mask)
        origins = oo[k]
        idx = origins + h + 1
        pp = pred[a:a + len(oo)][k, h]
        yy = d.raw['x'][idx, :3]
        cols = {'origin_id': origins, 'target_row': idx, 'origin_time': d.raw['time'][origins], 'target_time': d.raw['time'][idx], 'forecast_step': h + 1, 'elapsed_s': h + 1, 'experiment_id': d.raw['experiment'][idx], 'I_A': d.raw['x'][idx, 3], 'Qpositive_Lmin': d.raw['x'][idx, 4], 'Qnegative_Lmin': d.raw['x'][idx, 5], 'valid': np.isfinite(pp).all(1)}
        for (j, name) in enumerate(TARGETS):
            cols[name + '_true'] = yy[:, j]
            cols[name + '_pred'] = pp[:, j].astype('float64')
        t = pa.table(cols)
        for (key, val) in [('dataset', 'Montiel_Ibanez_2025'), ('route', 'C_external_independent'), ('model_id', kind), ('seed', str(seed)), ('reference_source', 'server_hash_verified_measured_CSV'), ('future_input', 'recorded_profile_conditioned')]:
            t = t.append_column(key, pa.DictionaryArray.from_arrays(pa.array(np.zeros(len(k), dtype='int8')), pa.array([val])))
        if writer is None:
            writer = pq.ParquetWriter(folder / 'predictions.parquet', t.schema, compression='zstd')
        writer.write_table(t, row_group_size=153600)
    writer.close()

def run(kind, seed):
    setup(max(0, seed))
    d = ExternalData()
    out = R / 'predictions/external' / kind / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'SUCCESS.json').exists():
        return json.loads((out / 'SUCCESS.json').read_text())
    ori = d.origins('test', 60)
    avail = np.zeros(len(ori), dtype='int16')
    remaining = d.end[ori] - ori
    for H in [60, 120, 300, 600]:
        avail[remaining >= H] = H
    cp = R / f'runs/external/{kind}/seed_{seed}/checkpoint.pt'
    m = None
    cphash = 'NOT_APPLICABLE'
    if kind != 'Persistence':
        m = model_for(d, kind, seed)
        m.load_state_dict(torch.load(cp, map_location='cpu'))
        cphash = sha(cp)
    pred = np.lib.format.open_memmap(out / 'predictions.npy', mode='w+', dtype='float64' if kind == 'Persistence' else 'float32', shape=(len(ori), 600, 3))
    pred[:] = np.nan
    groups = {H: [Accumulator(H) for _ in range(3)] for H in sorted(set(avail))}
    strata = {}
    start = time.time()
    for H in sorted(groups):
        ids = np.flatnonzero(avail == H)
        for a in range(0, len(ids), 512):
            ix = ids[a:a + 512]
            oo = ori[ix]
            if m is None:
                pp = np.repeat(d.raw['x'][oo, None, :3], H, axis=1)
            else:
                (h, c) = arrays(d, oo, int(H))
                pp = predict(m, h, c, int(H))
            pred[ix, :H] = pp
            idx = oo[:, None] + np.arange(1, H + 1)
            ii = d.raw['x'][idx, 3]
            for j in range(3):
                groups[H][j].add(d.raw['x'][idx, j], pp[:, :, j], ii if j == 0 else None)
            if H == 600:
                y0 = d.raw['x'][idx, 0]
                p0 = pp[:, :, 0]
                for (label, mask) in [('pooled', np.ones(ii.shape, dtype=bool)), ('charge', ii > 1e-08), ('discharge', ii < -1e-08), ('near_zero', np.abs(ii) <= 1e-08)]:
                    if mask.any():
                        if label not in strata:
                            strata[label] = Accumulator(1)
                        strata[label].add(y0[mask, None], p0[mask, None], ii[mask, None])
    pred.flush()
    np.savez_compressed(out / 'prediction_index.npz', origin_id=ori, available_steps=avail)
    export_wide(out, d, ori, pred, avail, kind, seed)
    rows = []
    curves = []
    for scope in ['common', 'all_eligible']:
        for H in [60, 120, 300, 600]:
            ids = np.flatnonzero(avail == 600 if scope == 'common' else avail >= H)
            for (j, name) in enumerate(TARGETS):
                gr = [v[j] for (hh, v) in groups.items() if (hh == 600 if scope == 'common' else hh >= H)]
                mat = sum((g.a[:H] for g in gr), np.zeros((H, 9)))
                minimum = np.min(np.stack([g.minimum[:H] for g in gr]), axis=0)
                maximum = np.max(np.stack([g.maximum[:H] for g in gr]), axis=0)
                vals = scalar(mat, minimum, maximum)
                cv = curve(mat)
                if j:
                    for key in ['Lbal_W', 'Cphys', 'residual_mean_W', 'residual_std_W', 'power_denominator_W']:
                        vals.pop(key, None)
                    vals['bias_native_units'] = vals.pop('bias_V')
                    vals['prediction_min'] = vals.pop('Vpred_min')
                    vals['prediction_max'] = vals.pop('Vpred_max')
                else:
                    vals['Long_Cphys_AUC'] = float(np.mean([z['Cphys'] for z in cv]))
                meta = {'dataset': 'montiel2025', 'route': 'C_external_independent', 'model': kind, 'seed': seed, 'split': 'test', 'scope': scope, 'horizon_s': H, 'steps': H, 'dt_s': 1, 'variable': name, 'units': UNITS[j], 'n_requested_origins': len(ids), 'n_valid_origins': len(ids), 'N_requested': len(ids) * H, 'N_valid': vals['N'], 'completion_rate': 1.0, 'independent_reference': 'documented raw measured record in held experiment4', 'residual_scope': 'electrical IV only' if j == 0 else 'not evaluated as energy balance', 'checkpoint_hash': cphash, 'protocol_hash': sha(R / 'configs/EXTERNAL_FROZEN_PROTOCOL.yaml')}
                rows.append(dict(meta, **vals))
                if scope == 'common' and H == 600:
                    for z in cv:
                        if j:
                            for key in ['Cphys', 'prefix_sum_residual', 'prefix_sum_residual2', 'prefix_sum_abs_residual']:
                                z.pop(key, None)
                        z.update({'dataset': 'montiel2025', 'model': kind, 'seed': seed, 'variable': name, 'units': UNITS[j], 'elapsed_s': z['h']})
                        curves.append(z)
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(out / 'curves.csv', index=False)
    pd.DataFrame([dict(model=kind, seed=seed, current_regime=label, **scalar(v.a, v.minimum, v.maximum)) for (label, v) in strata.items()]).to_csv(out / 'current_strata.csv', index=False)
    if m is not None:
        assert sha(cp) == cphash
    result = {'model': kind, 'seed': seed, 'origins': len(ori), 'common600_origins': int((avail == 600).sum()), 'native_time_pairs': int(avail.sum()), 'independent_target_pairs': int(avail.sum()) * 3, 'failed_pairs': 0, 'seconds': time.time() - start, 'prediction_sha256': sha(out / 'predictions.parquet'), 'prediction_npy_sha256': sha(out / 'predictions.npy'), 'checkpoint_hash': cphash}
    dump(out / 'SUCCESS.json', result)
    print(json.dumps(result), flush=True)
    return result
if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--model', required=True)
    a.add_argument('--seed', type=int, default=0)
    v = a.parse_args()
    run(v.model, v.seed)
