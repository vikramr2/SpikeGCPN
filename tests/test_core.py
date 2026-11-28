"""
Invariant tests for the macro-action environment, masks, batched policy re-scoring and the simulator wrapper.
Run with:  .venv/bin/python -m pytest -q
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from spikegcpn.data.nmnist import NMNISTSample
from spikegcpn.env.snn_env import CONNECT, NEW, NUM_POL_CHOICES, STOP_ACTION, GraphSpec, SNNEnv, prefix_graph
from spikegcpn.env.validity import is_dag
from spikegcpn.model.encoder import GraphEncoder
from spikegcpn.model.policy import PolicyHead, collate
from spikegcpn.train.grpo import GRPOConfig, GRPOTrainer
from spikegcpn.train.rollout import random_action, rescore_batch, sample_trajectories

# 18 sources = 2 polarities × 3×3 patch grid
SMALL = dict(num_source=18, num_sink=2, max_hidden=4, max_edges=24, rf_radii=[0, 1])


def random_state(spec: GraphSpec, rng: random.Random, steps: int) -> SNNEnv:
    env = SNNEnv(spec)
    env.reset()
    for _ in range(steps):
        a = random_action(env, rng)
        if a["a_stop"]:
            break
        env.step(a)
    return env


def _edge_set(g: Data):
    return sorted(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist(), g.edge_attr[:, 0].tolist()))


def _same_graph(a: Data, b: Data) -> bool:
    return a.num_nodes == b.num_nodes and torch.equal(a.x, b.x) and _edge_set(a) == _edge_set(b)


# ---------------------------------------------------------------------------
# Environment and masks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cycles", [False, True])
@pytest.mark.parametrize("seed", range(15))
def test_random_rollouts_stay_valid(seed, cycles):
    spec = GraphSpec(**SMALL, allow_cycles=cycles)
    rng = random.Random(seed)
    env = SNNEnv(spec)
    env.reset()
    while True:
        g, done = env.step(random_action(env, rng, p_stop=0.05))
        if done:
            break
    S, K = spec.num_source, spec.num_sink
    pairs = list(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist()))
    assert len(pairs) == len(set(pairs)), "duplicate edge"
    assert all(u != v for u, v in pairs), "self-loop"
    assert all(v >= S for _, v in pairs), "edge into a source"
    assert all(not (S <= u < S + K) for u, _ in pairs), "edge out of a sink"
    assert all(v >= S + K for u, v in pairs if u < S), "source edges only feed hidden neurons (receptive fields)"
    assert g.edge_index.shape[1] <= spec.max_edges and env.num_hidden <= spec.max_hidden
    if not cycles:
        assert is_dag(g.edge_index, g.num_nodes)
    for j in range(S + K, g.num_nodes):    # every hidden neuron has a non-empty receptive field
        assert any(u < S for u, v in pairs if v == j)


def test_receptive_fields():
    spec = GraphSpec(num_source=18, num_sink=2, rf_radii=[0, 1, 2])
    assert spec.grid == 3
    assert spec.rf_sources(4, 0, 0) == [4]                      # centre cell, OFF
    assert spec.rf_sources(4, 0, 2) == [4, 13]                  # both polarities
    assert len(spec.rf_sources(4, 1, 1)) == 9                   # full 3×3, ON
    assert len(spec.rf_sources(0, 1, 2)) == 8                   # corner, clipped 2×2 × 2
    t = spec.rf_edge_table()
    assert t.shape == (9, 3, NUM_POL_CHOICES) and int(t[4, 1, 2]) == 18


def test_budget_masks_receptive_fields():
    spec = GraphSpec(**SMALL)
    env = SNNEnv(spec)
    env.reset()
    env.step(dict(STOP_ACTION, a_stop=0, a_kind=NEW, a_cell=4, a_radius=1, a_pol=2, a_node=0, a_edge=0))  # 18 edges
    assert env.masks().remaining == 6
    with pytest.raises(ValueError):    # a full 3×3 × 2 field (18 edges) no longer fits
        env.step(dict(STOP_ACTION, a_stop=0, a_kind=NEW, a_cell=4, a_radius=1, a_pol=2, a_node=0, a_edge=0))


def test_stop_forced_at_edge_budget_and_min_edges():
    spec = GraphSpec(**SMALL, min_edges=5)
    env = SNNEnv(spec)
    env.reset()
    with pytest.raises(ValueError):
        env.step({"a_stop": 1})
    env = random_state(spec, random.Random(0), steps=1000)
    assert not env.masks().continue_allowed and env.masks().stop_allowed


def test_prefix_graph_matches_intermediate_states():
    spec = GraphSpec(**SMALL, allow_cycles=True)
    rng = random.Random(3)
    env = SNNEnv(spec)
    env.reset()
    snaps = []
    while True:
        snaps.append((env.graph, env.num_hidden, env.num_edges))
        g, done = env.step(random_action(env, rng, p_stop=0.05))
        if done:
            break
    for gt, h, e in snaps:
        p = prefix_graph(g, e, h, spec)
        assert torch.equal(p.x, gt.x) and torch.equal(p.edge_index, gt.edge_index)


# ---------------------------------------------------------------------------
# Policy / trainers
# ---------------------------------------------------------------------------

POLICY_SPEC = dict(num_source=50, num_sink=3, max_hidden=6, max_edges=40, rf_radii=[0, 1, 2], allow_cycles=True)


def _models(spec):
    torch.manual_seed(0)
    return GraphEncoder(spec.num_sink, 16, 2), PolicyHead(spec, 16, 32)


def test_rescore_matches_sampling_log_probs():
    spec = GraphSpec(**POLICY_SPEC)
    enc, pol = _models(spec)
    trajs = sample_trajectories(spec, enc, pol, 6)
    assert any(a["a_kind"] == CONNECT for t in trajs for a in t.actions)
    assert any(a["a_kind"] == NEW for t in trajs for a in t.actions)
    for tr, (lp, _) in zip(trajs, rescore_batch(trajs, enc, pol)):
        assert torch.allclose(lp, torch.tensor(tr.old_log_probs), atol=1e-4)


def test_encode_batch_matches_full_encoder():
    spec = GraphSpec(**POLICY_SPEC)
    enc, pol = _models(spec)
    trajs = sample_trajectories(spec, enc, pol, 3)
    graphs = [prefix_graph(t.final, t.edge_counts[s], t.hidden_counts[s], spec)
              for t in trajs for s in range(0, len(t) + 1, 3)]
    x, ei, ea, ptr = collate(graphs)
    with torch.no_grad():
        full, fast = enc(x, ei, ea), enc.encode_batch(x, ei, ea, ptr, spec.num_source)
    assert torch.allclose(full, fast, atol=1e-5)


def test_rescore_subset_of_steps():
    spec = GraphSpec(**POLICY_SPEC)
    enc, pol = _models(spec)
    trajs = sample_trajectories(spec, enc, pol, 3)
    steps = [[0, len(t) - 1] for t in trajs]
    for tr, ts, (lp, _) in zip(trajs, steps, rescore_batch(trajs, enc, pol, steps)):
        assert torch.allclose(lp, torch.tensor([tr.old_log_probs[t] for t in ts]), atol=1e-4)


def test_batched_sampling_produces_legal_episodes():
    spec = GraphSpec(**POLICY_SPEC, min_edges=10)
    enc, pol = _models(spec)
    for tr in sample_trajectories(spec, enc, pol, 8, eps=0.2):
        env = SNNEnv(spec)
        env.reset()
        for a in tr.actions:          # replaying through env.step re-checks every mask
            g, done = env.step(a)
        assert done and _same_graph(g, tr.final) and tr.num_edges >= spec.min_edges


def test_sources_and_sinks_are_distinguishable_at_reset():
    spec = GraphSpec(**POLICY_SPEC)
    enc, _ = _models(spec)
    g = SNNEnv(spec).reset()
    H = enc(g.x, g.edge_index, g.edge_attr)
    S = spec.num_source
    assert torch.unique(H[:S].round(decimals=5), dim=0).shape[0] == S
    assert torch.unique(H[S:].round(decimals=5), dim=0).shape[0] == spec.num_sink


def test_grpo_update_changes_parameters():
    spec = GraphSpec(**POLICY_SPEC)
    enc, pol = _models(spec)
    trajs = sample_trajectories(spec, enc, pol, 4)
    before = [p.detach().clone() for p in pol.parameters()]
    stats = GRPOTrainer(enc, pol, GRPOConfig(epochs=1, minibatch_trajs=2, step_frac=0.5)).update(trajs, [0.1, 0.2, 0.3, 0.4])
    assert np.isfinite(stats["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.parameters()))


# ---------------------------------------------------------------------------
# Simulator wrapper: pruning isolated sources must not change accuracy
# ---------------------------------------------------------------------------

def _naive_accuracy(g: Data, samples, S: int, K: int, extra: int) -> float:
    from superneuromat import SNN
    snn = SNN()
    neurons = [snn.create_neuron(threshold=float(g.x[i, 0]), leak=float(g.x[i, 1]),
                                 reset_state=float(g.x[i, 2]), refractory_period=int(g.x[i, 3]))
               for i in range(g.num_nodes)]
    for (s, d), (w, delay) in zip(g.edge_index.t().tolist(), g.edge_attr.tolist()):
        snn.create_synapse(neurons[s], neurons[d], weight=w, delay=int(delay))
    credit = 0.0
    for smp in samples:
        snn.reset()
        T = smp.spike_train.shape[0]
        for t in range(T):
            for i in np.flatnonzero(smp.spike_train[t]):
                snn.add_spike(t, neurons[i], 1.0)
        snn.simulate(T + extra, use="cpu")
        counts = snn.ispikes[:, [neurons[S + c].idx for c in range(K)]].sum(0)
        winners = counts == counts.max()
        credit += winners[smp.label] / winners.sum()
    return credit / len(samples)


@pytest.mark.parametrize("seed", range(5))
def test_pruned_simulation_matches_naive(seed):
    from spikegcpn.env.validity import longest_path_length
    from spikegcpn.simulator.wrapper import evaluate_samples

    spec = GraphSpec(num_source=18, num_sink=3, max_hidden=4, max_edges=20, rf_radii=[0])
    env = random_state(spec, random.Random(seed), steps=20)
    g = env.graph
    nrng = np.random.default_rng(seed)
    samples = [NMNISTSample(spike_train=nrng.random((20, spec.num_source)) < 0.3, label=int(nrng.integers(3)))
               for _ in range(6)]
    fast = evaluate_samples(g, samples, spec.num_source, spec.num_sink)
    slow = _naive_accuracy(g, samples, spec.num_source, spec.num_sink, longest_path_length(g.edge_index, g.num_nodes))
    assert fast == pytest.approx(slow)


# ---------------------------------------------------------------------------
# MOTIF action
# ---------------------------------------------------------------------------

MOTIF_SPEC = dict(num_source=18, num_sink=3, max_hidden=6, max_edges=40, rf_radii=[-1, 0, 1], allow_cycles=True,
                  motifs=True, weight_levels=[0.5, 1.0])


def test_motif_builds_a_loop_into_an_output():
    from spikegcpn.env.snn_env import MOTIF
    spec = GraphSpec(**MOTIF_SPEC)
    env = SNNEnv(spec)
    env.reset()
    assert not env.masks().motif_allowed                                 # needs an existing hidden neuron
    env.step(dict(STOP_ACTION, a_stop=0, a_kind=NEW, a_cell=4, a_radius=1, a_pol=0, a_node=0, a_edge=0))
    g, _ = env.step(dict(STOP_ACTION, a_stop=0, a_kind=MOTIF, a_first=21, a_second=19, a_node=1, a_edge=3))
    u, L, o = 21, 22, 19
    edges = {(int(a), int(b)): float(w) for a, b, w in zip(*g.edge_index, g.edge_attr[:, 0])}
    assert edges[(u, L)] == 1.0 and edges[(L, u)] == -1.0 and edges[(L, o)] == 1.0
    assert not is_dag(g.edge_index, g.num_nodes)
    dag = SNNEnv(GraphSpec(**{**MOTIF_SPEC, "allow_cycles": False}))      # a motif is a cycle: DAG mode masks it
    dag.reset()
    dag.step(dict(STOP_ACTION, a_stop=0, a_kind=NEW, a_cell=4, a_radius=1, a_pol=0, a_node=0, a_edge=0))
    assert not dag.masks().motif_allowed


def test_motif_policy_samples_and_rescores_exactly():
    from spikegcpn.env.snn_env import MOTIF
    spec = GraphSpec(**MOTIF_SPEC)
    torch.manual_seed(1)
    enc, pol = GraphEncoder(spec.num_sink, 16, 2), PolicyHead(spec, 16, 32)
    trajs = sample_trajectories(spec, enc, pol, 8)
    assert any(a["a_kind"] == MOTIF for t in trajs for a in t.actions)
    for tr, (lp, _) in zip(trajs, rescore_batch(trajs, enc, pol)):
        env = SNNEnv(spec)
        env.reset()
        for a in tr.actions:
            g, done = env.step(a)
        assert done and _same_graph(g, tr.final)
        assert torch.allclose(lp, torch.tensor(tr.old_log_probs), atol=1e-4)
    rng = random.Random(0)
    env = SNNEnv(spec)
    for _ in range(5):                                                    # random baseline handles MOTIF
        from spikegcpn.train.rollout import sample_random_trajectory
        sample_random_trajectory(env, rng)
