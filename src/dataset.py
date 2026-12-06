"""Loading, normalisation and sampling of the landslide dataset."""
import numpy as np
import torch


def load_data(cfg):
    raw = np.load(cfg["data"]["path"])
    return {k: raw[k] for k in raw.files}


def make_labels(events, horizon):
    """label[y, t] = 1 if a landslide happens in days t+1 .. t+horizon."""
    Y, D = events.shape[:2]
    lab = np.zeros_like(events)
    for t in range(D):
        lab[:, t] = events[:, t + 1:t + 1 + horizon].max(1) if t + 1 < D else 0
    return lab


def road_buffer(road_cells, H, W, r=2):
    m = np.zeros((H, W), bool)
    for i, j in road_cells:
        m[i, max(0, j - r):j + r + 1] = True
    return m


class Normalizer:
    """Fitted on training years only, saved with the model for use at prediction time."""

    def __init__(self, d=None, train_years=None):
        if d is None:
            return
        s = d["static"]
        self.s_mean = s.reshape(s.shape[0], -1).mean(1)
        self.s_std = s.reshape(s.shape[0], -1).std(1) + 1e-6
        ty = list(train_years)
        self.vv = (float(d["vv"][ty].mean()), float(d["vv"][ty].std()))
        self.vh = (float(d["vh"][ty].mean()), float(d["vh"][ty].std()))

    def state(self):
        return dict(s_mean=self.s_mean, s_std=self.s_std, vv=self.vv, vh=self.vh)

    @classmethod
    def from_state(cls, st):
        n = cls()
        n.s_mean, n.s_std, n.vv, n.vh = st["s_mean"], st["s_std"], st["vv"], st["vh"]
        return n

    def dynamic(self, rain, vv, vh):
        """-> (Y, D, 3, H, W) float32"""
        return np.stack([
            np.log1p(rain) / 4.0,
            (vv - self.vv[0]) / self.vv[1],
            (vh - self.vh[0]) / self.vh[1],
        ], axis=2).astype(np.float32)

    def static(self, static):
        return ((static - self.s_mean[:, None, None]) / self.s_std[:, None, None]).astype(np.float32)

    @staticmethod
    def forecast(fc):
        return (np.log1p(fc) / 5.0).astype(np.float32)


class Prepared:
    """All arrays in model-ready form."""

    def __init__(self, d, cfg, norm):
        self.L = cfg["data"]["seq_len"]
        self.hz = cfg["data"]["horizon"]
        self.dyn = norm.dynamic(d["rain"], d["vv"], d["vh"])
        self.stat = norm.static(d["static"])
        self.fc = norm.forecast(d["fc_rain"])
        self.lab = make_labels(d["events"], self.hz)
        self.Y, self.D = d["rain"].shape[:2]
        self.H, self.W = d["rain"].shape[2:]

    def valid_days(self):
        return range(self.L - 1, self.D - self.hz)

    def sample(self, y, t, i0=0, j0=0, P=None):
        H = P or self.H
        W = P or self.W
        sl = (slice(i0, i0 + H), slice(j0, j0 + W))
        dyn = self.dyn[y, t - self.L + 1:t + 1][:, :, sl[0], sl[1]]
        stat = np.concatenate([self.stat[:, sl[0], sl[1]], self.fc[y, t][None, sl[0], sl[1]]], 0)
        lab = self.lab[y, t][None, sl[0], sl[1]].astype(np.float32)
        return dyn, stat, lab


class PatchDataset(torch.utils.data.Dataset):
    """Random patches; a share of them is centred near a known landslide (class imbalance)."""

    def __init__(self, prep, years, cfg, n_samples, seed=0):
        self.p, self.years, self.n = prep, list(years), n_samples
        self.P = cfg["train"]["patch"]
        self.pos_frac = cfg["train"]["pos_fraction"]
        self.rng = np.random.default_rng(seed)
        days = np.array(list(prep.valid_days()))
        pos = []
        for y in self.years:
            idx = np.argwhere(prep.lab[y][days] > 0)
            idx[:, 0] = days[idx[:, 0]]
            pos.append(np.c_[np.full(len(idx), y), idx])
        self.pos = np.concatenate(pos)
        self.days = days

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        p, P, r = self.p, self.P, self.rng
        if r.random() < self.pos_frac:
            y, t, i, j = self.pos[r.integers(len(self.pos))]
            i0 = int(np.clip(i - r.integers(P), 0, p.H - P))
            j0 = int(np.clip(j - r.integers(P), 0, p.W - P))
        else:
            y = self.years[r.integers(len(self.years))]
            t = int(r.choice(self.days))
            i0, j0 = int(r.integers(p.H - P + 1)), int(r.integers(p.W - P + 1))
        dyn, stat, lab = p.sample(int(y), int(t), i0, j0, P)
        return torch.from_numpy(dyn), torch.from_numpy(stat), torch.from_numpy(lab)


def full_grid_batches(prep, years, batch_size, day_step=1):
    """Yield whole-region samples for evaluation: (dyn, stat, lab, [(y, t), ...])."""
    items = [(y, t) for y in years for t in list(prep.valid_days())[::day_step]]
    for b in range(0, len(items), batch_size):
        chunk = items[b:b + batch_size]
        parts = [prep.sample(y, t) for y, t in chunk]
        yield (torch.from_numpy(np.stack([q[0] for q in parts])),
               torch.from_numpy(np.stack([q[1] for q in parts])),
               torch.from_numpy(np.stack([q[2] for q in parts])), chunk)
