"""Joint voltage and measured electrolyte temperature forecasting.
Electrical-only residual features do not constitute a thermal balance or pressure validation.
"""
from pathlib import Path
import json, time, math, csv, sys
import numpy as np, pandas as pd, torch
from torch import nn
from .research_engine import R, setup, AdaPALM, PlainLSTM, sha, dump

class ExternalData:

    def __init__(self):
        self.raw = dict(np.load(R / 'data/processed/montiel2025.npz', allow_pickle=False))
        self.name = 'montiel2025'
        self.W = 60
        self.dt = 1
        self.din = 6
        self.norm = {'mean': self.raw['mean'].tolist(), 'std_safe': self.raw['std'].tolist(), 'P_ref_W': float(self.raw['pref'])}
        self.x = ((self.raw['x'] - self.raw['mean']) / self.raw['std']).astype('float32')
        self.seg = pd.read_csv(R / 'data/processed/montiel2025_segments.csv')
        self.windows = {}
        self.end = np.zeros(len(self.x), dtype='int64')
        for s in self.seg.itertuples():
            self.end[s.first:s.last + 1] = s.last
        for sp in ['train', 'validation', 'test']:
            starts = np.concatenate([np.arange(s.first, s.last - self.W + 1, dtype='int64') for s in self.seg.itertuples() if s.split == sp and s.n > self.W])[::32]
            self.windows[sp] = (torch.from_numpy(self.x[starts[:, None] + np.arange(self.W)]), torch.from_numpy(self.x[starts + self.W, :3]), torch.from_numpy(self.raw['x'][starts + self.W, 3].astype('float32')))

    def origins(self, split, h):
        return np.concatenate([np.arange(s.first + self.W - 1, s.last - h + 1, dtype='int64') for s in self.seg.itertuples() if s.split == split and s.n >= self.W + h])

class MultiAda(AdaPALM):

    def __init__(self, d, seed):
        super().__init__(d, seed)
        self.head = nn.Linear(64, 3)

    def residual(self, x):
        raw = x * self.sd + self.mu
        return raw[..., 0:1] * raw[..., 3:4] / self.pref

    def physical_y(self, y):
        return y * self.sd[:3] + self.mu[:3]

class MultiPlain(PlainLSTM):

    def __init__(self, d):
        super().__init__(d)
        self.head = nn.Linear(64, 3)

    def physical_y(self, y):
        return y * self.sd[:3] + self.mu[:3]

def model_for(d, kind, seed):
    setup(seed)
    base = MultiAda(d, seed)
    ip = R / f'configs/external_initial_{seed}.pt'
    if ip.exists():
        base.load_state_dict(torch.load(ip, map_location='cpu'))
    else:
        torch.save(base.state_dict(), ip)
    if kind == 'AdaPALM':
        return base
    m = MultiPlain(d)
    m.load_state_dict({k: base.state_dict()[k] for k in m.state_dict()})
    return m

def losses(m, p, y, current):
    return (((p - y) ** 2).mean(), ((current * (p[:, 0] * m.sd[0] + m.mu[0]) / m.pref) ** 2).mean())

@torch.no_grad()
def validate(m, d):
    m.eval()
    (x, y, _) = d.windows['validation']
    s = 0.0
    for a in range(0, len(x), 512):
        (p, _) = m(x[a:a + 512])
        s += float(((p - y[a:a + len(p)]).double() ** 2).sum())
    return s / (len(y) * 3)

def train(kind, seed, smoke=False):
    setup(seed)
    d = ExternalData()
    m = model_for(d, kind, seed)
    folder = R / ('runs/external_smoke' if smoke else 'runs/external') / kind / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'SUCCESS.json').exists()
    start = time.time()
    dump(folder / 'STARTED.json', {'epoch': start, 'smoke': smoke})
    opt = torch.optim.Adam(m.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)
    torch.save(m.state_dict(), folder / 'initial_state.pt')
    dump(folder / 'config.json', {'dataset': 'montiel2025', 'route': 'C independent external multivariable experiment', 'model': kind, 'seed': seed, 'inputs': ['V', 'Tpositive', 'Tnegative', 'I', 'Qpositive', 'Qnegative'], 'outputs': ['V', 'Tpositive', 'Tnegative'], 'W': 60, 'dt_s': 1, 'training_stride': 32, 'validation_stride': 32, 'normalization_fit': 'experiments1+2', 'parameter_count': sum((p.numel() for p in m.parameters())), 'loss': 'mean standardized MSE across3 observed targets + electrical zero-target penalty for physics models', 'init': 'common data/head state per seed; Ada near-identity FiLM and zero fusion gate', 'code_hash': sha(Path(__file__))})
    (x, y, i) = d.windows['train']
    best = float('inf')
    bestepoch = None
    pat = 0
    prev = None
    with (folder / 'epoch_log.csv').open('w', newline='') as ef, (folder / 'batch_log.csv').open('w', newline='') as bf:
        ew = csv.writer(ef)
        ew.writerow(['epoch', 'train_data', 'train_phys', 'validation_data', 'best_epoch', 'elapsed_s'])
        bw = csv.writer(bf)
        bw.writerow(['epoch', 'batch', 'n', 'Ldata', 'Lphys', 'lambda_target', 'ramp', 'grad_norm'])
        for ep in range(1, (2 if smoke else 200) + 1):
            m.train()
            order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 100000 + ep))
            sd = sp = 0.0
            seen = 0
            if smoke:
                order = order[:128]
            for (bi, a) in enumerate(range(0, len(order), 64)):
                ids = order[a:a + 64]
                (p, _) = m(x[ids])
                (ld, lp) = losses(m, p, y[ids], i[ids])
                lam = 0.0 if kind == 'LSTM' else 0.5 if kind == 'PhysLSTM' or prev is None else 0.5 + 0.2 * math.tanh(prev)
                ramp = max(0.0, min(1.0, (ep - 5) / 10))
                loss = ld + lam * ramp * lp
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(m.parameters(), 1.0))
                opt.step()
                (dv, pv) = (float(ld.detach()), float(lp.detach()))
                prev = dv - pv
                bw.writerow([ep, bi, len(ids), dv, pv, lam, ramp, gn])
                sd += dv * len(ids)
                sp += pv * len(ids)
                seen += len(ids)
            val = validate(m, d)
            eligible = smoke or ep >= 15
            if eligible and val < best:
                best = val
                bestepoch = ep
                pat = 0
                torch.save(m.state_dict(), folder / 'checkpoint.pt')
            elif eligible and ep >= 16:
                pat += 1
            ew.writerow([ep, sd / seen, sp / seen, val, bestepoch, time.time() - start])
            ef.flush()
            bf.flush()
            if ep % 5 == 0 or smoke:
                print(json.dumps({'dataset': 'montiel2025', 'model': kind, 'seed': seed, 'epoch': ep, 'validation': val, 'best': bestepoch, 'seconds': round(time.time() - start, 2)}), flush=True)
            if not smoke and pat >= 10:
                break
    result = {'model': kind, 'seed': seed, 'epochs': ep, 'best_epoch': bestepoch, 'best_validation_MSE': best, 'seconds': time.time() - start, 'checkpoint_hash': sha(folder / 'checkpoint.pt'), 'parameters': sum((p.numel() for p in m.parameters())), 'smoke': smoke}
    dump(folder / 'SUCCESS.json', result)
    print(json.dumps(result), flush=True)
    return result

@torch.no_grad()
def predict(m, history, drivers, H):
    m.eval()
    history = torch.as_tensor(history, dtype=torch.float32)
    drivers = torch.as_tensor(drivers, dtype=torch.float32)
    (p, state) = m(history)
    out = []
    for h in range(H):
        out.append(m.physical_y(p).cpu().numpy())
        if h < H - 1:
            nxt = torch.cat([p, drivers[:, h]], dim=1)
            (p, state) = m.step(nxt, state)
    return np.stack(out, axis=1)

def arrays(d, origins, H):
    return (d.x[origins[:, None] - np.arange(59, -1, -1)].copy(), d.x[origins[:, None] + np.arange(1, H), 3:].copy())
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    train(a.model, a.seed, a.smoke)
