"""Component and adaptive-weight sensitivity implementation."""
import os, json, hashlib, random, time, csv, gzip, math, traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .paths import workspace
ROOT = workspace()

def readjson(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda : f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def tensor_hash(state):
    h = hashlib.sha256()
    for (k, v) in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def setup(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)

def ramp(epoch, c):
    return max(0.0, min(1.0, (epoch - c['freeze_epochs']) / c['ramp_epochs']))

def adaptive(l0, g, b, dprev):
    return l0 if dprev is None else l0 + g * math.tanh(b * dprev)

class AdaPALM(nn.Module):

    def __init__(self, c, n):
        super().__init__()
        h = c['hidden']
        self.data = nn.LSTM(3, h, batch_first=True)
        self.phys = nn.Sequential(nn.Linear(1, h), nn.ReLU())
        self.film = nn.Sequential(nn.Linear(1, h), nn.ReLU(), nn.Linear(h, 2 * h))
        self.gate = nn.Linear(3, 1)
        self.head = nn.Linear(h, 1)
        self.register_buffer('mu', torch.tensor(n['mean'], dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(n['std_safe'], dtype=torch.float32))
        self.register_buffer('pref', torch.tensor(n['P_ref_W'], dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.film[-1].weight, 0.0, 0.001)
            self.film[-1].bias[:h] = 1.0
            self.film[-1].bias[h:] = 0.0
            self.gate.weight.zero_()
            self.gate.bias.zero_()

    def residual(self, x):
        raw = x * self.sd + self.mu
        return raw[..., 0:1] * raw[..., 1:2] / self.pref

    def emit(self, h, xlast):
        r = self.residual(xlast)
        u = self.phys(r)
        (a, b) = self.film(r).chunk(2, dim=-1)
        hp = a * u + b
        gate = torch.sigmoid(self.gate(xlast))
        fused = h + gate * hp
        return self.head(fused).squeeze(-1)

    def forward(self, x):
        (seq, state) = self.data(x)
        return (self.emit(seq[:, -1], x[:, -1]), state)

    def step(self, x, state):
        (seq, state) = self.data(x[:, None, :], state)
        return (self.emit(seq[:, 0], x), state)

    def physical_v(self, p):
        return p * self.sd[0] + self.mu[0]

def losses(model, p, y, current):
    ld = ((p - y) ** 2).mean()
    r = current * model.physical_v(p)
    lp = ((r / model.pref) ** 2).mean()
    return (ld, lp, r)

class Data:

    def __init__(self, c):
        self.c = c
        self.n = readjson(ROOT / 'configs/normalization.json')
        self.raw = dict(np.load(ROOT / 'data/processed/data.npz', allow_pickle=False))
        self.x = np.c_[self.raw['voltage'], self.raw['current'], self.raw['rpm']]
        self.x = ((self.x - np.array(self.n['mean'])) / np.array(self.n['std_safe'])).astype('float32')
        self.windows = {}
        self.origins = {}
        for sp in ['train', 'validation', 'test']:
            st = self.raw['windows_' + sp][::c.get('train_stride', 1)]
            self.windows[sp] = (torch.from_numpy(self.x[st[:, None] + np.arange(c['W'])]), torch.from_numpy(self.x[st + c['W'], 0]), torch.from_numpy(self.raw['current'][st + c['W']].astype('float32')))
            self.origins[sp] = self.raw['origins_' + sp]

def grad_groups(model, grads):
    out = {}
    for ((name, p), g) in zip(model.named_parameters(), grads):
        key = name.split('.')[0]
        out[key] = out.get(key, 0.0) + (float(g.detach().double().square().sum()) if g is not None else 0.0)
    return {k: math.sqrt(v) for (k, v) in out.items()}

@torch.no_grad()
def validate(model, data, c):
    model.eval()
    (x, y, i) = data.windows['validation']
    ss = 0.0
    count = 0
    for a in range(0, len(x), c['batch_size'] * 8):
        (p, _) = model(x[a:a + c['batch_size'] * 8])
        ss += float(((p - y[a:a + len(p)]).double() ** 2).sum())
        count += len(p)
    return ss / count

def train(c, params, seed, directory, smoke=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    setup(seed, c['threads_per_process'])
    d = Data(c)
    model = AdaPALM(c, d.n)
    initial_dir = ROOT / 'configs/initial_states'
    initial_dir.mkdir(exist_ok=True)
    initial = initial_dir / (str(seed) + '.pt')
    if initial.exists():
        model.load_state_dict(torch.load(initial, map_location='cpu'))
    else:
        torch.save(model.state_dict(), initial)
    ih = tensor_hash(model.state_dict())
    torch.save(model.state_dict(), directory / 'initial_state.pt')
    (directory / 'config.json').write_text(json.dumps({'common': c, 'parameters': params, 'seed': seed, 'initial_tensor_hash': ih}, indent=2), encoding='utf-8')
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], betas=tuple(c['adam_betas']), weight_decay=c['weight_decay'])
    best = float('inf')
    bestepoch = None
    patience = 0
    dprev = None
    stepid = 0
    start = time.time()
    (x, y, current) = d.windows['train']
    epochs = 2 if smoke else c['max_epochs']
    batch_fields = ['epoch', 'batch', 'step', 'n', 'D_prev', 'Ldata_prev', 'Lphys_prev', 'lambda_adaptive', 'ramp', 'lambda_effective', 'Ldata', 'Lphys', 'loss_total', 'grad_data_output_norm', 'grad_phys_output_norm', 'grad_total_norm', 'saturated']
    prevld = None
    prevlp = None
    groups = []
    with open(directory / 'batch_log.csv', 'w', newline='') as f, open(directory / 'epoch_log.csv', 'w', newline='') as ef:
        writer = csv.DictWriter(f, fieldnames=batch_fields)
        writer.writeheader()
        ew = csv.DictWriter(ef, fieldnames=['epoch', 'train_data', 'train_phys', 'validation_data', 'ramp', 'seconds', 'best_epoch'])
        ew.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            generator = torch.Generator().manual_seed(seed * 100000 + epoch)
            order = torch.randperm(len(x), generator=generator)
            ldsum = lpsum = 0.0
            seen = 0
            epochstart = time.time()
            if smoke:
                order = order[:c['batch_size'] * 4]
            for (bi, a) in enumerate(range(0, len(order), c['batch_size'])):
                ids = order[a:a + c['batch_size']]
                (p, _) = model(x[ids])
                (ld, lp, r) = losses(model, p, y[ids], current[ids])
                lam = adaptive(*params, dprev)
                rp = ramp(epoch, c)
                weight = lam * rp
                loss = ld + weight * lp
                assert math.isfinite(lam) and lam >= 0 and torch.isfinite(loss)
                gd = torch.autograd.grad(ld, p, retain_graph=True)[0]
                gp = torch.autograd.grad(lp, p, retain_graph=True)[0]
                if bi == 0:
                    pars = list(model.parameters())
                    ag = torch.autograd.grad(ld, pars, retain_graph=True, allow_unused=True)
                    bg = torch.autograd.grad(lp, pars, retain_graph=True, allow_unused=True)
                    groups.append({'epoch': epoch, 'data': grad_groups(model, ag), 'phys': grad_groups(model, bg)})
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), c['clip_grad']))
                opt.step()
                ldv = float(ld.detach())
                lpv = float(lp.detach())
                stepid += 1
                nb = len(ids)
                seen += nb
                ldsum += ldv * nb
                lpsum += lpv * nb
                writer.writerow(dict(zip(batch_fields, [epoch, bi, stepid, nb, dprev, prevld, prevlp, lam, rp, weight, ldv, lpv, float(loss.detach()), float(gd.norm()), float(gp.norm()), gn, int(dprev is not None and abs(params[2] * dprev) >= 3)])))
                (prevld, prevlp) = (ldv, lpv)
                dprev = ldv - lpv
            vl = validate(model, d, c)
            eligible = smoke or epoch >= c['freeze_epochs'] + c['ramp_epochs']
            if eligible and vl < best:
                best = vl
                bestepoch = epoch
                patience = 0
                torch.save(model.state_dict(), directory / 'checkpoint.pt')
            elif eligible and epoch >= c['early_stopping_start_epoch']:
                patience += 1
            ew.writerow({'epoch': epoch, 'train_data': ldsum / seen, 'train_phys': lpsum / seen, 'validation_data': vl, 'ramp': rp, 'seconds': time.time() - epochstart, 'best_epoch': bestepoch})
            f.flush()
            ef.flush()
            print(json.dumps({'event': 'epoch', 'run': str(directory.name), 'seed': seed, 'epoch': epoch, 'validation_MSE': vl, 'best_epoch': bestepoch, 'elapsed_s': round(time.time() - start, 2)}), flush=True)
            if not smoke and patience >= c['patience']:
                break
    (directory / 'gradient_groups.json').write_text(json.dumps(groups, indent=2), encoding='utf-8')
    model.load_state_dict(torch.load(directory / 'checkpoint.pt', map_location='cpu'))
    meta = {'seed': seed, 'epochs': epoch, 'best_epoch': bestepoch, 'best_validation_data_MSE': best, 'training_seconds': time.time() - start, 'initial_tensor_hash': ih, 'checkpoint_sha256': sha(directory / 'checkpoint.pt'), 'train_steps': stepid, 'smoke': smoke}
    (directory / 'train_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return (model, d, meta)

@torch.no_grad()
def rollout(model, data, origins, H, c):
    model.eval()
    out = np.empty((len(origins), H), dtype=np.float32)
    W = c['W']
    B = c['eval_batch']
    for a in range(0, len(origins), B):
        ori = origins[a:a + B]
        xx = torch.from_numpy(data.x[ori[:, None] - np.arange(W - 1, -1, -1)])
        (p, state) = model(xx)
        for j in range(H):
            out[a:a + len(ori), j] = model.physical_v(p).numpy()
            if j < H - 1:
                nxt = torch.from_numpy(data.x[ori + j + 1].copy())
                nxt[:, 0] = p
                (p, state) = model.step(nxt, state)
    return out

def compute_metrics(truth, pred, current, eps):
    y = np.asarray(truth, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    i = np.asarray(current, dtype=np.float64)
    err = p - y
    res = i * p
    power = np.abs(res)
    H = p.shape[1]
    prefix = []
    for h in range(1, H + 1):
        rr = res[:, :h]
        den = float(power[:, :h].mean()) + eps
        cphys = 1.0 / (1.0 + float(rr.std(ddof=0)) / den)
        prefix.append({'h': h, 'Cphys': cphys, 'N': int(rr.size), 'residual_mean_W': float(rr.mean()), 'residual_std_W': float(rr.std(ddof=0)), 'mean_abs_power_W': float(power[:, :h].mean()), 'sum_residual_W': float(rr.sum()), 'sum_squared_residual_W2': float((rr ** 2).sum())})
    e = err[:, :60]
    yy = y[:, :60]
    ss = float(((yy - yy.mean()) ** 2).sum())
    cc = prefix[59]['Cphys']
    metrics = {'RMSE': float(np.sqrt((e ** 2).mean())), 'MAE': float(np.abs(e).mean()), 'R2': float(1 - (e ** 2).sum() / ss) if ss > 0 else None, 'Cphys': cc, 'Long_Cphys_AUC': float(np.mean([x['Cphys'] for x in prefix])), 'Lbal_W': float(power[:, :60].mean()), 'bias_V': float(e.mean()), 'mean_V_pred': float(p[:, :60].mean()), 'mean_V_true': float(yy.mean()), 'mean_abs_electrical_power_W': float(power[:, :60].mean()), 'N': int(e.size), 'origins': len(y), 'SSE': float((e ** 2).sum()), 'SAE': float(np.abs(e).sum()), 'SST': ss, 'RMSE120': float(np.sqrt((err ** 2).mean()))}
    return (metrics, prefix)

def save_predictions(directory, sp, data, origins, pred, full_csv=True):
    H = pred.shape[1]
    indices = origins[:, None] + np.arange(1, H + 1)
    truth = data.raw['voltage'][indices]
    curr = data.raw['current'][indices]
    np.savez_compressed(directory / (sp + '_predictions.npz'), origin_id=origins, segment_id=data.raw['segment_id'][origins], target_row=indices, target_time=data.raw['time'][indices], horizon_step=np.arange(1, H + 1), V_true=truth, V_pred=pred, I=curr, pump_rpm=data.raw['rpm'][indices], residual_W=curr * pred)
    if data.c.get('prediction_format') == 'parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq
        cfg = readjson(directory / 'config.json')
        (n, H) = pred.shape
        nn = n * H
        cols = {'segment': np.repeat(data.raw['segment_id'][origins], H), 'origin_id': np.repeat(origins, H), 'target_row': indices.ravel(), 'target_time': data.raw['time'][indices].ravel(), 'horizon_step': np.tile(np.arange(1, H + 1, dtype=np.int16), n), 'V_true': truth.ravel(), 'V_pred': pred.astype('float64').ravel(), 'I': curr.ravel(), 'pump_rpm': data.raw['rpm'][indices].ravel(), 'residual_W': (curr * pred.astype('float64')).ravel(), 'valid': np.ones(nn, dtype=bool)}
        table = pa.table(cols)
        for (key, value) in [('dataset', 'self_platform_voltage_electrical'), ('config', directory.parent.name), ('seed', str(cfg['seed'])), ('split', sp)]:
            col = pa.DictionaryArray.from_arrays(pa.array(np.zeros(nn, dtype=np.int8)), pa.array([value]))
            table = table.append_column(key, col)
        pq.write_table(table, directory / (sp + '_predictions.parquet'), compression='zstd', row_group_size=120000)
    elif full_csv:
        with gzip.open(directory / (sp + '_predictions.csv.gz'), 'wt', newline='', compresslevel=1) as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'config', 'seed', 'split', 'segment', 'origin_id', 'target_row', 'target_time', 'horizon_step', 'V_true', 'V_pred', 'I', 'pump_rpm', 'residual_W', 'valid'])
            cfg = readjson(directory / 'config.json')
            name = directory.parent.name
            seed = cfg['seed']
            for (k, ori) in enumerate(origins):
                for j in range(H):
                    w.writerow(['self_platform_voltage_electrical', name, seed, sp, int(data.raw['segment_id'][ori]), int(ori), int(indices[k, j]), float(data.raw['time'][indices[k, j]]), j + 1, repr(float(truth[k, j])), repr(float(pred[k, j])), repr(float(curr[k, j])), repr(float(data.raw['rpm'][indices[k, j]])), repr(float(curr[k, j] * float(pred[k, j]))), 1])
    return (truth, curr)

def evaluate(model, data, meta, directory, c):
    prefixall = []
    results = {}
    start = time.time()
    for sp in ['train', 'test']:
        ori = data.origins[sp]
        pred = rollout(model, data, ori, c['Hlong'], c)
        (truth, curr) = save_predictions(directory, sp, data, ori, pred, full_csv=sp == 'test')
        (m, prefix) = compute_metrics(truth, pred, curr, c['epsilon_W'])
        results[sp] = m
        for row in prefix:
            row.update({'split': sp, 'seed': meta['seed'], 'config': directory.parent.name})
            prefixall.append(row)
    results['Delta_Cphys'] = abs(results['train']['Cphys'] - results['test']['Cphys'])
    results['evaluation_seconds'] = time.time() - start
    import pandas as pd
    pd.DataFrame(prefixall).to_csv(directory / 'prefix_cphys.csv', index=False)
    (directory / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results
