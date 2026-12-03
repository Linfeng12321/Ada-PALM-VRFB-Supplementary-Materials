"""Fixed-duration voltage models and training implementation.
Predictor consumes history and allowed future drivers only. Future voltage is evaluator-only.
"""
from pathlib import Path
import json, hashlib, time, random, math, csv
import numpy as np, pandas as pd, torch
from torch import nn
from .paths import workspace
R = workspace()

def dump(p, a):
    Path(p).write_text(json.dumps(a, indent=2), encoding='utf-8')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

class Data:

    def __init__(self, name):
        self.name = name
        self.raw = dict(np.load(R / f'data/processed/{name}.npz', allow_pickle=False))
        self.norm = json.loads((R / f'data/processed/{name}_normalization.json').read_text())
        self.seg = pd.read_csv(R / f'data/processed/{name}_segments.csv')
        self.W = 60 if name == 'self' else 30
        self.dt = 1 if name == 'self' else 2
        self.din = 3 if name == 'self' else 2
        xx = np.c_[self.raw['voltage'], self.raw['current'], self.raw['rpm']][:, :self.din]
        self.x = ((xx - np.array(self.norm['mean'])[:self.din]) / np.array(self.norm['std_safe'])[:self.din]).astype('float32')
        self.windows = {}
        self.phase = np.zeros(len(xx), dtype='int16')
        self.cycle = np.zeros(len(xx), dtype='int16')
        self.end = np.zeros(len(xx), dtype='int64')
        for s in self.seg.itertuples():
            self.phase[s.row_first_0:s.row_last_0 + 1] = s.type
            self.cycle[s.row_first_0:s.row_last_0 + 1] = s.cycle
            self.end[s.row_first_0:s.row_last_0 + 1] = s.row_last_0
        for sp in ['train', 'validation', 'test']:
            starts = np.concatenate([np.arange(int(s.row_first_0), int(s.row_last_0) - self.W + 1, dtype='int64') for s in self.seg.itertuples() if s.split == sp and s.n > self.W])[::8]
            self.windows[sp] = (torch.from_numpy(self.x[starts[:, None] + np.arange(self.W)]), torch.from_numpy(self.x[starts + self.W, 0]), torch.from_numpy(self.raw['current'][starts + self.W].astype('float32')))

    def origins(self, split, seconds):
        h = seconds // self.dt
        parts = [np.arange(int(s.row_first_0) + self.W - 1, int(s.row_last_0) - h + 1, dtype='int64') for s in self.seg.itertuples() if s.split == split and s.n >= self.W + h]
        return np.concatenate(parts) if parts else np.empty(0, dtype='int64')

class AdaPALM(nn.Module):

    def __init__(self, d, seed):
        super().__init__()
        h = 64
        self.data = nn.LSTM(d.din, h, batch_first=True)
        self.phys = nn.Sequential(nn.Linear(1, h), nn.ReLU())
        self.film = nn.Sequential(nn.Linear(1, h), nn.ReLU(), nn.Linear(h, 2 * h))
        self.gate = nn.Linear(d.din, 1)
        self.head = nn.Linear(h, 1)
        self.register_buffer('mu', torch.tensor(d.norm['mean'][:d.din], dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(d.norm['std_safe'][:d.din], dtype=torch.float32))
        self.register_buffer('pref', torch.tensor(d.norm['P_ref_W'], dtype=torch.float32))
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
        rr = self.residual(xlast)
        (a, b) = self.film(rr).chunk(2, -1)
        return self.head(h + torch.sigmoid(self.gate(xlast)) * (a * self.phys(rr) + b)).squeeze(-1)

    def forward(self, x):
        (h, state) = self.data(x)
        return (self.emit(h[:, -1], x[:, -1]), state)

    def step(self, x, state):
        (h, state) = self.data(x[:, None, :], state)
        return (self.emit(h[:, 0], x), state)

    def physical_v(self, y):
        return y * self.sd[0] + self.mu[0]

class PlainLSTM(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.data = nn.LSTM(d.din, 64, batch_first=True)
        self.head = nn.Linear(64, 1)
        self.register_buffer('mu', torch.tensor(d.norm['mean'][:d.din], dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(d.norm['std_safe'][:d.din], dtype=torch.float32))
        self.register_buffer('pref', torch.tensor(d.norm['P_ref_W'], dtype=torch.float32))

    def forward(self, x):
        (h, state) = self.data(x)
        return (self.head(h[:, -1]).squeeze(-1), state)

    def step(self, x, state):
        (h, state) = self.data(x[:, None, :], state)
        return (self.head(h[:, 0]).squeeze(-1), state)

    def physical_v(self, y):
        return y * self.sd[0] + self.mu[0]

def make_model(d, modelid, seed):
    setup(seed)
    base = AdaPALM(d, seed)
    ip = R / f'configs/initial_{d.name}_{seed}.pt'
    if d.name == 'self':
        old = R / 'configs/initial_states' / f'{seed}.pt'
        base.load_state_dict(torch.load(old, map_location='cpu'))
    elif ip.exists():
        base.load_state_dict(torch.load(ip, map_location='cpu'))
    else:
        torch.save(base.state_dict(), ip)
    if modelid in ['AdaPALM', 'AdaPALM_PowerRef']:
        return base
    plain = PlainLSTM(d)
    own = plain.state_dict()
    src = base.state_dict()
    plain.load_state_dict({k: src[k] for k in own})
    return plain

def loss_terms(model, p, y, current, kind):
    ld = ((p - y) ** 2).mean()
    vp = model.physical_v(p)
    if kind == 'AdaPALM_PowerRef':
        lp = ((current * (vp - model.physical_v(y)) / model.pref) ** 2).mean()
    else:
        lp = ((current * vp / model.pref) ** 2).mean()
    return (ld, lp)

@torch.no_grad()
def validation(model, d):
    model.eval()
    (x, y, _) = d.windows['validation']
    s = 0.0
    for a in range(0, len(x), 512):
        (p, _) = model(x[a:a + 512])
        s += float(((p - y[a:a + len(p)]).double() ** 2).sum())
    return s / len(y)

def fit(dataset, kind, seed, smoke=False):
    setup(seed)
    d = Data(dataset)
    m = make_model(d, kind, seed)
    folder = R / ('runs/smoke' if smoke else 'runs/main') / dataset / kind / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'SUCCESS.json').exists(), 'Completed runs are immutable; choose another run ID for repair.'
    start = time.time()
    opt = torch.optim.Adam(m.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)
    (x, y, ii) = d.windows['train']
    best = float('inf')
    bestepoch = None
    pat = 0
    dprev = None
    cfg = {'dataset': dataset, 'model': kind, 'seed': seed, 'smoke': smoke, 'W': d.W, 'dt_s': d.dt, 'input_dim': d.din, 'output_dim': 1, 'hidden': 64, 'layers': 1, 'batch': 64, 'lr': 0.001, 'max_epochs': 2 if smoke else 200, 'patience': 10, 'checkpoint_min_epoch': 15, 'warmup': 5, 'ramp': 10, 'zero_target_power_loss': kind in ['PhysLSTM', 'AdaPALM'], 'supervised_power_error_loss': kind == 'AdaPALM_PowerRef', 'train_window_stride': 8, 'train_samples': len(x), 'validation_samples': len(d.windows['validation'][0]), 'parameters': sum((p.numel() for p in m.parameters())), 'source_sha256': sha(Path(__file__))}
    dump(folder / 'config.json', cfg)
    torch.save(m.state_dict(), folder / 'initial_state.pt')
    dump(folder / 'STARTED.json', {'epoch': start, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))})
    with (folder / 'batch_log.csv').open('w', newline='') as bf, (folder / 'epoch_log.csv').open('w', newline='') as ef:
        bw = csv.writer(bf)
        bw.writerow(['epoch', 'batch', 'n', 'Ldata', 'Lphys', 'D_previous', 'lambda_target', 'ramp', 'lambda_effective', 'gradient_norm'])
        ew = csv.writer(ef)
        ew.writerow(['epoch', 'train_data', 'train_phys', 'validation_data', 'best_epoch', 'elapsed_s'])
        for epoch in range(1, (2 if smoke else 200) + 1):
            m.train()
            order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 100000 + epoch))
            a_ld = a_lp = 0.0
            seen = 0
            if smoke:
                order = order[:128]
            for (bi, a) in enumerate(range(0, len(order), 64)):
                ids = order[a:a + 64]
                (p, _) = m(x[ids])
                (ld, lp) = loss_terms(m, p, y[ids], ii[ids], kind)
                lam = 0.0 if kind == 'LSTM' else 0.5 if kind == 'PhysLSTM' else 0.5 if dprev is None else 0.5 + 0.2 * math.tanh(dprev)
                ramp = max(0.0, min(1.0, (epoch - 5) / 10))
                loss = ld + lam * ramp * lp
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(m.parameters(), 1.0))
                opt.step()
                (ldv, lpv) = (float(ld.detach()), float(lp.detach()))
                bw.writerow([epoch, bi, len(ids), ldv, lpv, dprev, lam, ramp, lam * ramp, gn])
                dprev = ldv - lpv
                a_ld += ldv * len(ids)
                a_lp += lpv * len(ids)
                seen += len(ids)
            val = validation(m, d)
            eligible = smoke or epoch >= 15
            if eligible and val < best:
                best = val
                bestepoch = epoch
                pat = 0
                torch.save(m.state_dict(), folder / 'checkpoint.pt')
            elif eligible and epoch >= 16:
                pat += 1
            ew.writerow([epoch, a_ld / seen, a_lp / seen, val, bestepoch, time.time() - start])
            bf.flush()
            ef.flush()
            if epoch % 5 == 0 or smoke:
                print(json.dumps({'dataset': dataset, 'model': kind, 'seed': seed, 'epoch': epoch, 'validation': val, 'best': bestepoch, 'seconds': round(time.time() - start, 2)}), flush=True)
            if not smoke and pat >= 10:
                break
    result = {'dataset': dataset, 'model': kind, 'seed': seed, 'epochs': epoch, 'best_epoch': bestepoch, 'best_validation_MSE': best, 'seconds': time.time() - start, 'checkpoint_sha256': sha(folder / 'checkpoint.pt'), 'parameter_count': cfg['parameters'], 'smoke': smoke}
    dump(folder / 'SUCCESS.json', result)
    return result

@torch.no_grad()
def predict(model, history, drivers, H, mode='state'):
    """history [N,W,D] measured <=origin; drivers [N,H-1,D-1], NO future targets."""
    history = torch.as_tensor(history, dtype=torch.float32)
    drivers = torch.as_tensor(drivers, dtype=torch.float32)
    model.eval()
    (p, state) = model(history)
    out = []
    for j in range(H):
        out.append(model.physical_v(p).cpu().numpy())
        if j < H - 1:
            nxt = torch.cat([p[:, None], drivers[:, j]], dim=-1)
            if mode == 'state':
                (p, state) = model.step(nxt, state)
            else:
                history = torch.cat([history[:, 1:], nxt[:, None]], dim=1)
                (p, state) = model(history)
    return np.stack(out, axis=1)

def predictor_arrays(d, origins, H):
    history = d.x[origins[:, None] - np.arange(d.W - 1, -1, -1)].copy()
    ix = origins[:, None] + np.arange(1, H)
    drivers = d.x[ix, 1:].copy()
    return (history, drivers)
if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--dataset', required=True)
    a.add_argument('--model', required=True)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--smoke', action='store_true')
    c = a.parse_args()
    print(json.dumps(fit(c.dataset, c.model, c.seed, c.smoke)), flush=True)
