import json
import math
from pathlib import Path

import numpy as np
import pytest

from beqas.circuits.operator_pool import legal_circuit
from beqas.circuits.structure import (
    StructureAction,
    apply_action,
    candidate_actions,
)
from beqas.learning.encoders import (
    ACTION_DIM,
    STATE_DIM,
    TASK_DIM,
    action_features,
    pauli_axis_strengths,
    state_features,
    task_features,
)
from beqas.learning.reward import structure_reward
from beqas.learning.structure_policy import StructurePolicy
from beqas.optimization import Trial
from beqas.optimization.adaptive import AdaptiveSPSA as AdaptiveSPSAClass
from beqas.search.meter import Meter
from beqas.search.phase1 import _heuristic_scores, _stalled, run_phase1
from experiments.objectives import SampledObjective
from experiments.tasks import configuration


def load_task_and_resources():
    task = json.loads(Path("configs", "bell.task.json").read_bytes())
    resources = json.loads(Path("configs", "resources2.json").read_bytes())
    return task, resources


def bell_objective(budget=1800):
    task, resources = load_task_and_resources()
    resources = dict(resources, budget=budget)
    cfg = configuration(task, resources)
    return SampledObjective(task), cfg


def task_from_terms(terms, n=4):
    return {
        "version": 2,
        "n_qubits": n,
        "objective": {
            "type": "hamiltonian",
            "direction": "min",
            "offset": 0.0,
            "terms": [[float(c), p] for c, p in terms],
        },
    }


def feature_cfg(n=4, edges=None):
    if edges is None:
        edges = [(i, i + 1) for i in range(n - 1)]
    return {
        "n": n,
        "budget": 10000,
        "limit": 20,
        "depth": 20,
        "seed": 1,
        "gates": ("h", "rx", "ry", "rz", "cx"),
        "edges": tuple(edges),
        "initial": "0" * n,
    }


def test_encoders_distinguish_pauli_axes_and_keep_explainable_actions():
    cfg = feature_cfg()
    xx = SampledObjective(task_from_terms([(1.0, "XXII")]))
    zz = SampledObjective(task_from_terms([(1.0, "ZZII")]))
    xx_features = task_features(xx, cfg)
    zz_features = task_features(zz, cfg)
    assert xx_features.shape == (TASK_DIM,) and zz_features.shape == (TASK_DIM,)
    assert np.all(np.isfinite(xx_features)) and np.all(np.isfinite(zz_features))
    task_edge = TASK_DIM - 7 + 3
    assert xx_features[task_edge] > 0.5
    assert zz_features[task_edge + 2] > 0.5
    assert xx_features[task_edge + 2] == 0.0
    assert zz_features[task_edge] == 0.0

    parent = Trial.create([("ry", 0, 0.0), ("ry", 1, 0.0)])
    add_xx = StructureAction("add_entangler", gate=("rxx", 0, 1, 0.0))
    add_zz = StructureAction("add_entangler", gate=("rzz", 0, 1, 0.0))
    action_edge = ACTION_DIM - 7 + 3
    xx_action = action_features(add_xx, parent, cfg, objective=xx)
    zz_action = action_features(add_zz, parent, cfg, objective=zz)
    assert xx_action.shape == (ACTION_DIM,) and zz_action.shape == (ACTION_DIM,)
    assert xx_action[action_edge] > 0.0
    assert zz_action[action_edge + 2] > 0.0
    xx_scores = _heuristic_scores([add_xx, add_zz], parent, cfg, xx)
    zz_scores = _heuristic_scores([add_xx, add_zz], parent, cfg, zz)
    assert xx_scores[0] > xx_scores[1]
    assert zz_scores[1] > zz_scores[0]


def test_candidate_actions_are_legal_and_preserve_identity():
    task, resources = load_task_and_resources()
    cfg = configuration(task, resources)
    cfg.update(depth=8, limit=4)
    parent = Trial.create([("ry", 0, 0.0), ("cx", 0, 1)])
    actions = candidate_actions(parent, cfg, np.random.default_rng(4), max_actions=40)
    assert actions
    assert len({(a.kind, a.index, a.position, a.gate) for a in actions}) == len(actions)
    for action in actions:
        child = apply_action(parent, action, 999)
        assert legal_circuit(child.circuit, cfg)
        if action.kind == "train":
            assert child.ids == parent.ids
        if action.kind in ("add_rotation", "add_entangler"):
            new = [g for g in child.circuit if g[0] in ("ry", "rz", "rx", "rxx", "ryy", "rzz")]
            assert any(float(g[-1]) == 0.0 for g in new)
    moved = apply_action(
        parent, StructureAction("move", index=0, position=1), 1000
    )
    assert moved.circuit == (parent.circuit[1], parent.circuit[0])
    assert moved.ids == (parent.ids[1], parent.ids[0])
    replaced = apply_action(
        parent, StructureAction("replace", index=1, gate=("rzz", 0, 1, 0.0)), 1001
    )
    assert replaced.circuit[1] == ("rzz", 0, 1, 0.0)
    assert replaced.ids[1] == "1001.1"


def test_recombine_action_grafts_exact_donor_segment():
    task, resources = load_task_and_resources()
    cfg = configuration(task, resources)
    cfg.update(depth=24, limit=12)
    parent = Trial.create([("ry", 0, 0.0), ("cx", 0, 1)])
    donor = Trial.create([("rz", 1, 0.2), ("ry", 1, 0.1)])
    actions = candidate_actions(
        parent,
        cfg,
        np.random.default_rng(11),
        max_actions=400,
        donors=[donor],
    )
    recombine = [a for a in actions if a.kind == "recombine"]
    assert recombine
    action = recombine[0]
    child = apply_action(parent, action, 1006)
    assert legal_circuit(child.circuit, cfg)
    assert child.circuit[action.position : action.position + len(action.segment)] == action.segment
    assert len(child.circuit) == len(parent.circuit) + len(action.segment)
    assert parent.circuit == (("ry", 0, 0.0), ("cx", 0, 1))
    assert len(set(child.ids)) == len(child.ids)


def test_encoders_policy_mask_and_update(tmp_path):
    task, resources = load_task_and_resources()
    cfg = configuration(task, resources)
    obj = SampledObjective(task)
    obj.space(cfg)
    trial = Trial.create([("ry", 0, 0.0), ("ry", 1, 0.0)])
    state = state_features(trial, cfg, objective=obj, loss=0.2, se=0.02, remaining=500)
    assert state.shape == (STATE_DIM,)
    assert np.all(np.isfinite(state))
    actions = [
        StructureAction("train"),
        StructureAction("add_rotation", position=0, gate=("ry", 0, 0.0)),
        StructureAction("delete", index=0),
    ]
    matrix = np.stack([action_features(a, trial, cfg, objective=obj) for a in actions])
    assert matrix.shape == (len(actions), ACTION_DIM)
    assert np.all(np.isfinite(matrix))

    policy = StructurePolicy(seed=3)
    probs = policy.probabilities(state, matrix, mask=[True, False, True])
    assert float(probs.sum().detach()) == pytest.approx(1.0, abs=1e-6)
    assert float(probs[1].detach()) == pytest.approx(0.0, abs=1e-7)
    before = {k: v.clone() for k, v in policy.state_net.state_dict().items()}
    index, _ = policy.choose(state, matrix, mask=[True, False, True], explore=True)
    assert index in (0, 2)
    diagnostics = policy.update(1.0)
    assert diagnostics["updates"] == 1
    assert any(
        not np.array_equal(before[k].numpy(), v.numpy())
        for k, v in policy.state_net.state_dict().items()
    )
    path = tmp_path / "policy.pt"
    policy.save(path)
    restored = StructurePolicy.load(path)
    assert restored.updates == 1
    assert torch_equal(restored.state_net, policy.state_net)
    assert torch_equal(restored.action_net, policy.action_net)


def torch_equal(left, right):
    return all(
        np.array_equal(a.detach().numpy(), b.detach().numpy())
        for a, b in zip(left.parameters(), right.parameters())
    )


def test_reward_sign_confidence_and_cost_penalty():
    good = structure_reward(1.0, 0.0, 1000, reference_shots=1000)
    bad = structure_reward(0.0, 1.0, 1000, reference_shots=1000)
    assert good["reward"] > 0 > bad["reward"]
    assert good["reward"] == pytest.approx(0.5)
    noisy = structure_reward(1.0, 0.0, 1000, parent_se=0.7, child_se=0.7)
    # The 95% interval still crosses zero, so the confidence is halved.
    assert noisy["confidence"] == pytest.approx(
        0.5 * 1.0 / (1.96 * math.hypot(0.7, 0.7))
    )
    expensive = structure_reward(
        1.0, 0.0, 1000, parent_depth=1, child_depth=10, parent_two=0, child_two=4
    )
    assert expensive["reward"] < good["reward"]
    cheap = structure_reward(1.0, 0.0, 1000, parent_depth=10, child_depth=1, parent_two=4, child_two=0)
    assert cheap["reward"] >= good["reward"]
    with pytest.raises(ValueError):
        structure_reward(1.0, 0.0, -1)


def test_adaptive_spsa_persists_steps_and_snr():
    task, resources = load_task_and_resources()
    resources = dict(resources, budget=700)
    cfg = configuration(task, resources)
    obj = SampledObjective(task)
    obj.space(cfg)
    trial = Trial.create([("ry", 0, 0.0), ("ry", 1, 0.0)])
    meter = Meter(obj, 700, 42, 32)
    meter.assess(trial, "initial", total=32)
    opt = AdaptiveSPSAClass(min_snr=0.0)
    rng = np.random.default_rng(3)
    first = opt.step(trial, meter, rng)
    assert first is not None
    assert trial.steps == 1
    assert first["step"] == 1
    assert "gradient_snr" in first and first["shots"] == 64
    second = opt.step(trial, meter, rng)
    assert second is not None and second["step"] == 2
    assert trial.steps == 2
    assert set(trial.params) <= set(trial.spsa_state)


def test_phase1_methods_budget_diagnostics_and_policy():
    for method, budget in (("M0", 1800), ("M1", 1800), ("M2", 1800), ("M3", 1800), ("M4", 2200)):
        obj, cfg = bell_objective(budget)
        result = run_phase1(
            obj,
            cfg,
            method=method,
            batch=32,
            initial_steps=1,
            local_steps=1,
            max_actions=10,
            max_iterations=30,
            min_snr=0.0,
        )
        assert result["spent"] <= budget
        assert result["final"] == budget // 10
        assert result["depth"] <= cfg["depth"] and result["two"] <= cfg["limit"]
        assert result["qasm"].startswith("OPENQASM 2.0;")
        assert result["gradient_history"]
        assert result["trace"] and result["trace"][0][0] <= result["spent"]
        assert result["diagnostics"]["ideal"] == pytest.approx(0.5, abs=0.25)
        if method in ("M2", "M3", "M4"):
            assert result["history"]
            assert result["architecture_history"]
        if method == "M4":
            assert result["policy_history"]
            assert result["policy_snapshot"]["updates"] >= 1


@pytest.mark.parametrize(("n", "pauli"), [(3, "ZZI"), (4, "ZZII")])
def test_phase1_handles_three_and_four_qubit_instances(n, pauli):
    obj = SampledObjective(task_from_terms([(-1.0, pauli)], n))
    cfg = feature_cfg(n)
    cfg["budget"] = 1600
    result = run_phase1(
        obj,
        cfg,
        method="M2",
        batch=24,
        initial_steps=0,
        local_steps=1,
        max_actions=8,
        max_iterations=8,
        min_snr=0.0,
    )
    assert result["spent"] <= 1600
    assert result["final"] == 160
    assert result["depth"] <= cfg["depth"] and result["two"] <= cfg["limit"]
    assert result["diagnostics"]["ideal"] is not None
    assert np.isfinite(result["value"])


def test_encoders_handle_local_high_order_and_edge_free_tasks():
    cfg = feature_cfg(edges=[])
    obj = SampledObjective(task_from_terms([(1.0, "XXXI"), (0.5, "IIIZ")]))
    features = task_features(obj, cfg)
    assert features.shape == (TASK_DIM,)
    assert np.all(np.isfinite(features))
    assert features[8] == 0.0  # no hardware edges
    assert features[14] > 0.0  # high-order support retained
    local, edges, mixed, total = pauli_axis_strengths(obj, 4)
    assert total == pytest.approx(1.5)
    assert local[3, 2] == pytest.approx(0.5)
    assert not edges.any() and not mixed.any()
    for n in (2, 8):
        other = SampledObjective(
            task_from_terms(
                [(1.0, "X" + "I" * (n - 1)), (0.5, "Z" * n)],
                n,
            )
        )
        vector = task_features(other, feature_cfg(n))
        assert vector.shape == (TASK_DIM,)
        assert np.all(np.isfinite(vector))


def test_stalled_window_detects_no_recent_improvement():
    assert _stalled([1.0, 1.0, 1.0], 2, 0.1)
    assert not _stalled([1.0, 1.0, 0.5], 2, 0.2)
    assert not _stalled([1.0, 0.5, 0.4], 2, 0.0)
    assert _stalled([1.0, 0.5, 0.4], 2, 0.7)
    assert not _stalled([1.0, 0.5, 0.4], 0, 0.0)


def test_adaptive_spsa_schedule_survives_child_continuation():
    obj, cfg = bell_objective(2000)
    obj.space(cfg)
    first = Trial.create([("ry", 0, 0.0), ("ry", 1, 0.0)])
    second = Trial.create([("ry", 0, 0.0), ("ry", 1, 0.0)])
    meter_a = Meter(obj, 2000, 42, 32)
    meter_b = Meter(obj, 2000, 42, 32)
    opt = AdaptiveSPSAClass(min_snr=0.0)
    rng_a = np.random.default_rng(5)
    rng_b = np.random.default_rng(5)
    for _ in range(2):
        opt.step(first, meter_a, rng_a)
        opt.step(second, meter_b, rng_b)
    child = second.child(1, list(range(len(second.circuit))))
    opt.step(first, meter_a, rng_a)
    opt.step(child, meter_b, rng_b)
    assert child.steps == first.steps
    for key in first.params:
        assert child.params[key] == pytest.approx(first.params[key])


def test_phase1_is_reproducible_for_a_fixed_seed():
    obj, cfg = bell_objective(1200)
    first = run_phase1(
        obj, cfg, method="M2", batch=32, initial_steps=1, local_steps=1,
        max_actions=8, max_iterations=10, min_snr=0.0,
    )
    obj, cfg = bell_objective(1200)
    second = run_phase1(
        obj, cfg, method="M2", batch=32, initial_steps=1, local_steps=1,
        max_actions=8, max_iterations=10, min_snr=0.0,
    )
    assert first["gates"] == second["gates"]
    assert first["trace"] == second["trace"]
    assert first["spent"] == second["spent"]
    assert first["value"] == pytest.approx(second["value"])
