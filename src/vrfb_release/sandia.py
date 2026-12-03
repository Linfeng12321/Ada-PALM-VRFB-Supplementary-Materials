"""Irregular native-step training and query-grid-conditioned recursion."""
from pathlib import Path
import json, time, math, csv
import numpy as np, pandas as pd, torch
from . import component_engine as engine

def train(root, seed):
    B = Path(root) / 'data/sandia'
    cfg = json.loads((B / 'CONFIGURATION.json').read_text())
    n = json.loads((B / 'NORMALIZATION.json').read_text())
    z = np.load(B / 'SANDIA_TRAINING_WINDOWS.npz', allow_pickle=False)
    (x, y, ii) = [torch.from_numpy(z['calibration_' + k]) for k in ['x', 'y', 'current']]
    (vx, vy) = [torch.from_numpy(z['validation_' + k]) for k in ['x', 'y']]
    folder = Path(root) / 'runs/sandia' / f'seed_{seed}'
    if folder.exists():
        raise FileExistsError('Existing runs are preserved.')
    folder.mkdir(parents=True)

    def write(p, obj):
        p.write_text(json.dumps(obj, indent=2), encoding='utf-8')

    def sha(p):
        return engine.sha(p)
    engine.setup(seed, 1)
    m = engine.AdaPALM(cfg, n)
    torch.save(m.state_dict(), folder / 'initial_state.pt')
    write(folder / 'config.json', dict(seed=seed, initial_tensor_hash=engine.tensor_hash(m.state_dict())))
    opt = torch.optim.Adam(m.parameters(), lr=0.001, betas=(0.9, 0.999), weight_decay=0)
    best = float('inf')
    bestepoch = None
    pat = 0
    previous = None
    start = time.time()
    with open(folder / 'epoch_log.csv', 'w', newline='') as ef, open(folder / 'batch_log.csv', 'w', newline='') as bf:
        ew = csv.writer(ef)
        ew.writerow(['epoch', 'train_data', 'train_phys', 'validation_data', 'best_epoch', 'elapsed_s'])
        bw = csv.writer(bf)
        bw.writerow(['epoch', 'batch', 'n', 'data_loss', 'physical_loss', 'previous_D', 'lambda_target', 'ramp', 'gradient_norm'])
        for epoch in range(1, 201):
            m.train()
            order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 100000 + epoch))
            sd = sp = 0
            for (bi, a) in enumerate(range(0, len(order), 64)):
                ids = order[a:a + 64]
                (p, _) = m(x[ids])
                (ld, lp, _) = engine.losses(m, p, y[ids], ii[ids])
                lam = engine.adaptive(0.5, 0.2, 1.0, previous)
                rp = engine.ramp(epoch, cfg)
                loss = ld + lam * rp * lp
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
                opt.step()
                bw.writerow([epoch, bi, len(ids), float(ld), float(lp), previous, lam, rp, gn])
                previous = float(ld - lp)
                sd += float(ld) * len(ids)
                sp += float(lp) * len(ids)
            m.eval()
            with torch.no_grad():
                v = float((m(vx)[0] - vy).double().square().mean())
            if epoch >= 15 and v < best:
                best = v
                bestepoch = epoch
                pat = 0
                torch.save(m.state_dict(), folder / 'checkpoint.pt')
            elif epoch >= 16:
                pat += 1
            ew.writerow([epoch, sd / len(x), sp / len(x), v, bestepoch, time.time() - start])
            ef.flush()
            bf.flush()
            if pat >= 10:
                break
    meta = {'seed': seed, 'epochs': epoch, 'best_epoch': bestepoch, 'best_validation_MSE': best, 'checkpoint_sha256': sha(folder / 'checkpoint.pt'), 'runtime_s': time.time() - start, 'new_training_attempt': True}
    write(folder / 'SUCCESS.json', meta)
    print('SANDIA_TRAIN_SUCCESS', meta, flush=True)
    return meta

@torch.no_grad()
def predict_query_grid(model, history_physical, query_times, origin_current, normalization):
    """history V/I/log(query interval) has two rows; query_times include origin then H future queries."""
    q = np.asarray(query_times, float)
    if q.ndim != 1 or len(q) < 2 or (not np.all(np.diff(q) > 0)):
        raise ValueError('Query times must increase; no temporal interpolation is applied.')
    if np.asarray(history_physical).shape != (2, 3):
        raise ValueError('Exactly two historical observations are required.')
    mu = np.asarray(normalization['mean'])
    sd = np.asarray(normalization['std_safe'])
    hist = torch.tensor(((np.asarray(history_physical) - mu) / sd)[None], dtype=torch.float32)
    model.eval()
    (p, state) = model(hist)
    pred = []
    for j in range(1, len(q)):
        pred.append(float(model.physical_v(p)))
        if j < len(q) - 1:
            feature = np.array([pred[-1], origin_current, np.log1p(q[j + 1] - q[j])])
            feature = (feature - mu) / sd
            (p, state) = model.step(torch.tensor(feature[None], dtype=torch.float32), state)
    return np.asarray(pred)
