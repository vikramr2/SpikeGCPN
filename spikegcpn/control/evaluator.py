"""
Closed-loop control evaluation of a spiking reservoir (inner.mode: control).

  masked obs (x, θ) ──population code──► sources ──► searched reservoir (state persists
  across env steps) ──► read-out neurons' spike counts during this env step ──► linear
  readout ──► action

Each env step lasts `ticks_per_step` simulator ticks with the current
observation's code held on the sources. Per topology:

1. Behaviour cloning. Fixed-seed episodes are driven by the full-state expert
   with DART-style noise (a random action with probability `bc_noise`), so the
   data covers recoveries from small mistakes. These rollouts do not depend on
   the reservoir, so they are precomputed once and every reservoir is simulated
   open-loop over the same input trains. The readout is fit from the read-out
   neurons' per-step counts to the expert's action (readout_target: action,
   logistic regression; the default) or to its continuous control signal
   0.1x + 0.5ẋ + 10θ + 1.5θ̇ (readout_target: value, ridge; act on the sign).
2. Closed loop. The reservoir + readout then controls its own environments
   for `eval_episodes` fixed seeds.

Reward = (1 − bc_weight) · mean return / max_steps + bc_weight · R², where R²
(clipped at 0) is that of a ridge regression of the expert's control signal
from the read-out features, fit on the BC rollouts and scored on
`bc_holdout_episodes` held-out ones. Closed-loop returns pile up at 10–40
steps for most topologies, which gives GRPO little signal; R² varies smoothly
with how much velocity information the reservoir carries. (Action agreement
does not work as that proxy: the expert chatters near equilibrium, so even a
readout that balances perfectly agrees only ~54% of the time.)

Everything is seeded, so the reward is a deterministic function of the
topology (the oracle cache relies on this). Several topologies run in
parallel, each controlling its own copy of every episode (LIFBatch.step with
per-graph inputs).

The expert needs the hidden velocities; a policy on the visible (x, θ) alone
cannot balance the pole (best memoryless linear policy ≈ 47 / 500), so a
reservoir only scores well if it supplies memory.

With obs_delay = d the sources at env step t carry the code of the state at
t − d (the initial state for t < d), while the readout still has to produce the
expert's action for the *current* state. Predicting the present from a stale
observation needs the effect of the last d actions, which were themselves
functions of older observations, so the useful history grows with d.
Cloning the current-state expert from delayed observations turned out to be
infeasible for linear readouts (even over 16 lagged codes: ≤ 36 / 500 at d=2),
since DART's random actions inside the gap are invisible. teacher: delayed
instead clones the expert applied to the same d-step-old state the controller
sees (it still balances up to d = 3), and drives the BC rollouts with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

from spikegcpn.control import cartpole as cp
from spikegcpn.data.nmnist import NMNISTSample
from spikegcpn.simulator.torch_lif import LIFBatch
from spikegcpn.train.readout import Readout, ReadoutConfig, fit_readout


@dataclass
class ValueReadout:
    """Linear regression of the expert's control signal; the action is its sign."""
    mu: torch.Tensor
    sd: torch.Tensor
    w: torch.Tensor
    b: float

    def value(self, feats: torch.Tensor) -> torch.Tensor:
        return ((feats.double() - self.mu) / self.sd) @ self.w + self.b

    def predict(self, feats: torch.Tensor) -> torch.Tensor:
        return (self.value(feats) > 0).long()


def fit_value(F: torch.Tensor, y: torch.Tensor, lam: float) -> ValueReadout:
    F, y = F.double(), y.double()
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Z = (F - mu) / sd
    b = float(y.mean())
    w = torch.linalg.solve(Z.T @ Z + lam * torch.eye(Z.shape[1], dtype=torch.float64), Z.T @ (y - b))
    return ValueReadout(mu, sd, w, b)


def r_squared(pred: torch.Tensor, y: torch.Tensor) -> float:
    y = y.double()
    return float(1.0 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


@dataclass
class ControlConfig:
    ticks_per_step: int = 4
    max_steps: int = cp.MAX_STEPS
    bc_episodes: int = 16
    bc_noise: float = 0.2
    bc_holdout_episodes: int = 4
    bc_weight: float = 0.0               # weight of held-out expert agreement in the reward
    eval_episodes: int = 10
    test_episodes: int = 100
    readout_neurons: str = "outputs"     # outputs (sinks only) | all
    readout_target: str = "action"       # action (logistic) | value (ridge on the expert's control signal)
    ridge_lambda: float = 1.0            # value readout, on standardised features
    l2: float = 1e-3
    max_iter: int = 200
    seed: int = 0                        # BC noise; episode seeds are fixed ranges below
    max_graphs_per_batch: int = 16
    obs_delay: int = 0                   # observation lag in env steps
    teacher: str = "current"             # current: expert on the true state | delayed: expert on the observed (lagged) state
    baseline_histories: tuple = (4, 8)   # extra input-readout baselines over this many lagged observations


BC_SEEDS, HOLDOUT_SEEDS, EVAL_SEEDS, TEST_SEEDS = 1000, 1500, 2000, 3000


def shift(states: np.ndarray, lag: int) -> np.ndarray:
    """[T, ...] → the state `lag` steps earlier at each t (the first state for t < lag)."""
    if lag == 0:
        return states
    return np.concatenate([np.repeat(states[:1], lag, 0), states[:-lag]])


class ControlEvaluator:
    def __init__(self, num_source: int, num_sink: int, cfg: ControlConfig):
        if num_source % 2:
            raise ValueError("control sources are 2 × bins (x code, then θ code)")
        self.S, self.K, self.cfg = num_source, num_sink, cfg
        self.bins = num_source // 2
        self.rcfg = ReadoutConfig(l2=cfg.l2, max_iter=cfg.max_iter)
        if cfg.teacher not in ("current", "delayed"):
            raise ValueError(f"unknown teacher {cfg.teacher!r}")
        if cfg.readout_target not in ("value", "action"):
            raise ValueError(f"unknown readout_target {cfg.readout_target!r}")
        states, labels, alive = self._expert_rollouts(BC_SEEDS, cfg.bc_episodes, cfg.seed)
        self.bc_states, self.bc_labels, self.bc_alive = states, labels, alive
        self.bc_inputs = self._inputs(states)
        hs, hl, ha = self._expert_rollouts(HOLDOUT_SEEDS, cfg.bc_holdout_episodes, cfg.seed + 1)
        self.ho_states, self.ho_inputs, self.ho_labels, self.ho_alive = hs, self._inputs(hs), hl, ha

    def _teacher_value(self, states: np.ndarray) -> np.ndarray:
        """[T, E] the teacher's continuous control signal (on the lagged state with teacher: delayed)."""
        return cp.expert_value(shift(states, self.cfg.obs_delay) if self.cfg.teacher == "delayed" else states)

    def _targets(self, states: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """[T, E] regression / classification target per step."""
        return self._teacher_value(states) if self.cfg.readout_target == "value" else labels

    def _inputs(self, states: np.ndarray) -> torch.Tensor:
        enc = torch.from_numpy(cp.encode(shift(states, self.cfg.obs_delay), self.bins)).permute(1, 0, 2)  # [E, T, S]
        return enc.repeat_interleave(self.cfg.ticks_per_step, dim=1)               # [E, steps·k, S]

    # ------------------------------------------------------------------
    def _expert_rollouts(self, seed0: int, E: int, noise_seed: int):
        cfg = self.cfg
        rng = np.random.default_rng(noise_seed)
        T = cfg.max_steps
        state = cp.reset(seed0 + np.arange(E))
        alive = np.ones(E, dtype=bool)
        states, labels, alive_t = np.zeros((T, E, 4)), np.zeros((T, E), dtype=np.int64), np.zeros((T, E), dtype=bool)
        lag = cfg.obs_delay if cfg.teacher == "delayed" else 0
        hist = [state] * (lag + 1)
        for t in range(T):
            states[t], labels[t], alive_t[t] = state, cp.expert(hist[0]), alive
            act = np.where(rng.random(E) < cfg.bc_noise, rng.integers(0, 2, E), labels[t])
            nxt, done = cp.step(state, act)
            alive &= ~done
            state = np.where(alive[:, None], nxt, state)
            hist = hist[1:] + [state]
        return states, labels, alive_t

    def _read(self, feats: torch.Tensor, sl: slice) -> torch.Tensor:
        """[B, total_ns, ...] → this graph's read-out neurons."""
        f = feats[:, sl]
        return f[:, :self.K] if self.cfg.readout_neurons == "outputs" else f

    def _open_loop(self, graphs, inputs, labels, alive):
        """Per graph: (read-out features [N, M], expert labels [N]) over alive steps of open-loop rollouts."""
        net = LIFBatch(graphs, self.S, self.K, extra_ticks=0, fixed=True)
        _, win = net(inputs, windows=self.cfg.max_steps)                           # [E, total_ns, T]
        mask = torch.from_numpy(alive.T.reshape(-1))                               # [E·T]
        y = torch.from_numpy(np.ascontiguousarray(labels.T).reshape(-1))[mask]
        out = []
        for sl in net.ns_slices:
            f = self._read(win, sl)
            out.append((f.permute(0, 2, 1).reshape(-1, f.shape[1])[mask], y))
        return out

    def _fit_one(self, f: torch.Tensor, y: torch.Tensor):
        if self.cfg.readout_target == "value":
            return fit_value(f, y, self.cfg.ridge_lambda)
        return fit_readout(f, y.long(), 2, self.rcfg)

    @torch.no_grad()
    def fit(self, graphs: list[Data]) -> list:
        """Behaviour-cloned readout per graph (open-loop over the expert rollouts)."""
        tgt = self._targets(self.bc_states, self.bc_labels)
        return [self._fit_one(f, y) for f, y in self._open_loop(graphs, self.bc_inputs, tgt, self.bc_alive)]

    @torch.no_grad()
    def value_r2(self, graphs: list[Data]) -> list[float]:
        """Held-out R² (≥ 0) of a ridge regression of the expert's control signal from the read-out features."""
        fit = self._open_loop(graphs, self.bc_inputs, self._teacher_value(self.bc_states), self.bc_alive)
        ho = self._open_loop(graphs, self.ho_inputs, self._teacher_value(self.ho_states), self.ho_alive)
        out = []
        for (f, y), (fh, yh) in zip(fit, ho):
            vr = fit_value(f, y, self.cfg.ridge_lambda)
            out.append(max(0.0, r_squared(vr.value(fh), yh)))
        return out

    @torch.no_grad()
    def closed_loop(self, graphs: list[Data], readouts: list[Readout], seeds: np.ndarray, record: bool = False):
        """Returns [G, E] episode returns (and, with record, per-tick source inputs and per-step features)."""
        cfg, G, E = self.cfg, len(graphs), len(seeds)
        net = LIFBatch(graphs, self.S, self.K, extra_ticks=0, fixed=True)
        st = net.init_state(E)
        state = np.repeat(cp.reset(seeds)[:, None], G, axis=1)                     # [E, G, 4]
        hist = [state] * (cfg.obs_delay + 1)                                       # oldest first; hist[-1] = state
        alive = np.ones((E, G), dtype=bool)
        ret = np.zeros((E, G))
        inputs, feats_log = [], []
        for _ in range(cfg.max_steps):
            x = torch.from_numpy(cp.encode(hist[0], self.bins))                    # [E, G, S], d steps old
            acc = torch.zeros(E, net.total_ns, dtype=torch.float64)
            for _ in range(cfg.ticks_per_step):
                acc += net.step(st, x)
                if record:
                    inputs.append(x[:, 0].clone())
            act = np.stack([readouts[g].predict(self._read(acc, sl)).numpy()
                            for g, sl in enumerate(net.ns_slices)], axis=1)       # [E, G]
            if record:
                feats_log.append(self._read(acc, net.ns_slices[0]).clone())
            nxt, done = cp.step(state, act)
            ret += alive
            alive &= ~done
            state = np.where(alive[..., None], nxt, state)
            hist = hist[1:] + [state]
            if not alive.any() and not record:
                break
        if record:
            return ret.T, torch.stack(inputs, 1), torch.stack(feats_log, 2)        # [E, T·k, S], [E, M, T]
        return ret.T

    def train_and_eval(self, graphs: list[Data]) -> tuple[list[float], list[Readout]]:
        """Reward per graph: normalised closed-loop return, mixed with expert agreement (bc_weight)."""
        scores, readouts = [], []
        seeds = EVAL_SEEDS + np.arange(self.cfg.eval_episodes)
        step = self.cfg.max_graphs_per_batch
        for i in range(0, len(graphs), step):
            chunk = graphs[i:i + step]
            ro = self.fit(chunk)
            score = self.closed_loop(chunk, ro, seeds).mean(1) / self.cfg.max_steps
            if self.cfg.bc_weight > 0:
                score = (1 - self.cfg.bc_weight) * score + self.cfg.bc_weight * np.array(self.value_r2(chunk))
            scores += score.tolist()
            readouts += ro
        return scores, readouts

    def test(self, graph: Data, readout: Readout) -> float:
        """Mean return on the held-out test episodes."""
        return float(self.closed_loop([graph], [readout], TEST_SEEDS + np.arange(self.cfg.test_episodes)).mean())

    # ------------------------------------------------------------------
    def verify_superneuromat(self, graph: Data, readout: Readout, episodes: int = 3) -> dict:
        """
        Re-run closed-loop episodes' input trains through SuperNeuroMAT. If its
        per-step read-out counts equal torch's, the actions (hence returns) are
        identical, i.e. the controller behaves the same on SuperNeuroMAT.
        """
        from spikegcpn.simulator.wrapper import window_spike_counts
        ret, inputs, feats = self.closed_loop([graph], [readout], TEST_SEEDS + np.arange(episodes), record=True)
        T = self.cfg.max_steps
        samples = [NMNISTSample(spike_train=inputs[e].numpy().astype(bool), label=0) for e in range(episodes)]
        snm = window_spike_counts(graph, samples, self.S, self.K, 0, T)           # [E, ns, T]
        snm = snm[:, :self.K] if self.cfg.readout_neurons == "outputs" else snm
        return {"superneuromat_match": bool(np.array_equal(snm, feats.numpy().astype(np.int64))),
                "superneuromat_check_episodes": episodes}

    # ------------------------------------------------------------------
    def baselines(self) -> dict:
        """
        Expert, random, and input readouts on the eval and test seeds. An input
        readout is the same behaviour-cloned readout fit directly on the
        population codes of the observations at lags d, d+1, …: memoryless (the
        current observation only), two_step (+ the previous one) and hist{k}
        (k observations). expert_delayed applies the expert to the d-step-old
        full state (velocities included).
        """
        cfg, d = self.cfg, self.cfg.obs_delay

        def run(policy, seeds, L):
            state = cp.reset(seeds)
            hist = [state] * (L + 1)                                               # hist[-1 - l] = l steps ago
            alive, ret = np.ones(len(seeds), dtype=bool), np.zeros(len(seeds))
            rng = np.random.default_rng(0)
            for _ in range(cfg.max_steps):
                a = policy(hist, rng)
                nxt, done = cp.step(state, a)
                ret += alive
                alive &= ~done
                state = np.where(alive[:, None], nxt, state)
                hist = hist[1:] + [state]
                if not alive.any():
                    break
            return float(ret.mean())

        test_seeds = TEST_SEEDS + np.arange(cfg.test_episodes)
        out = {"expert_return": run(lambda h, r: cp.expert(h[-1]), test_seeds, 0),
               "random_return": run(lambda h, r: r.integers(0, 2, len(h[-1])), test_seeds, 0)}
        if d:
            out["expert_delayed_return"] = run(lambda h, r: cp.expert(h[-1 - d]), test_seeds, d)
        y = torch.from_numpy(self._targets(self.bc_states, self.bc_labels)[self.bc_alive])
        S, H = self.bc_states, self.ho_states
        histories = [("memoryless", 1), ("two_step", 2)] + [(f"hist{k}", k) for k in cfg.baseline_histories]
        for name, k in histories:
            lags = list(range(d, d + k))

            def feats(get, lags=lags):
                return np.concatenate([cp.encode(get(l), self.bins).astype(np.float64) for l in lags], -1)
            F = torch.from_numpy(feats(lambda l: shift(S, l))[self.bc_alive])
            ro = self._fit_one(F, y)
            out[f"input_readout_{name}_return"] = run(
                lambda h, r, ro=ro, feats=feats: ro.predict(torch.from_numpy(feats(lambda l: h[-1 - l]))).numpy(),
                test_seeds, lags[-1])
            vr = fit_value(F, torch.from_numpy(self._teacher_value(S)[self.bc_alive]), cfg.ridge_lambda)
            out[f"input_readout_{name}_value_r2"] = max(0.0, r_squared(
                vr.value(torch.from_numpy(feats(lambda l: shift(H, l))[self.ho_alive])),
                torch.from_numpy(self._teacher_value(H)[self.ho_alive])))
        return out
