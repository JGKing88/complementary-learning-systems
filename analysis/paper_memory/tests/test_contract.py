"""B4: the frozen contract, its files and check(kind, arm, config)."""
from __future__ import annotations

import json

import pytest

from analysis.paper_memory import cli, contract, store
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    STEP_TARGETS, agenthash_config, iw_config, mint_fake_testset, protocol_config,
    registered_testset, repo_contract,
)

pytestmark = pytest.mark.usefixtures("repo_contract")


# ---------------------------------------------------------------------------
# The contract's own files
# ---------------------------------------------------------------------------

def test_the_tree_holds_the_frozen_contract(capsys):
    assert contract.file_sha256(contract.CONTRACT_PATH) == contract.CONTRACT_V1_SHA256
    assert contract.load()["version"] == 1
    assert cli.main(["contract", "install"]) == 0
    assert cli.main(["contract", "check"]) == 0
    assert "contract v1 OK" in capsys.readouterr().out
    assert contract.installed_path().read_bytes() == contract.CONTRACT_PATH.read_bytes()


def test_an_edited_contract_fails_pm_contract_check(capsys):
    contract.install()
    text = contract.CONTRACT_PATH.read_text()
    assert '"goal_reward": 2.0' in text
    contract.CONTRACT_PATH.write_text(text.replace('"goal_reward": 2.0', '"goal_reward": 2.5'))
    assert cli.main(["contract", "check"]) == 1
    err = capsys.readouterr().err
    assert "the contract was edited" in err and contract.CONTRACT_V1_SHA256 in err
    with pytest.raises(contract.ContractError):
        contract.load()
    with pytest.raises(contract.ContractError):
        contract.check("iw-pretrain", "noxi", iw_config())


def test_a_whitespace_edit_fails_too():
    contract.CONTRACT_PATH.write_text(contract.CONTRACT_PATH.read_text() + "\n")
    assert contract.verify() and "edited" in contract.verify()[0]


def test_the_stores_copy_is_checked_against_both(capsys):
    assert cli.main(["contract", "check"]) == 1          # not installed yet
    assert "pm contract install" in capsys.readouterr().err
    contract.install()
    inst = contract.installed_path()
    inst.write_text(inst.read_text().replace('"size": 20', '"size": 21'))
    problems = contract.verify()
    assert any("store's copy" in p and "has sha256" in p for p in problems)
    assert any("differs from" in p for p in problems)
    with pytest.raises(contract.ContractError, match="store's copy"):
        contract.check("iw-pretrain", "noxi", iw_config())
    with pytest.raises(contract.ContractError, match="never overwritten"):
        contract.install()


def test_install_is_safe_to_run_twice():
    first = contract.install()
    assert len(first) == 3
    assert contract.install() == []
    assert contract.verify() == []


# ---------------------------------------------------------------------------
# Agent-HaSH's own config
# ---------------------------------------------------------------------------

def test_the_fixture_is_agenthash_runs_config():
    src = contract.load()["source"]
    assert store.config_hash(agenthash_config()) == src["config_sha256"]


def test_agenthash_config_passes_environment_and_reward_groups():
    cfg = agenthash_config()
    ms = contract.mismatches("iw-pretrain", "noxi", cfg)
    groups = {m.group for m in ms}
    assert not groups & {"environment", "reward_inputs", "ppo_returns", "inputs",
                         "inputs (noxi arm)", "forbidden inputs"}, ms
    # What remains is what makes it Agent-HaSH and not an in-weights agent:
    # its memory readout, and no step-target checkpoints.
    assert {m.key for m in ms} == {"agent.memory_backend", "agent.input_hopfield_signal",
                                   "agent.input_hopfield_multistep", "ckpt_step_targets"}


def test_agenthash_protocol_run_passes_whole():
    sha = registered_testset()
    cfg = protocol_config("agenthash", agenthash_config(), sha)
    assert contract.check("agenthash-protocol", "noxi", cfg) == contract.CONTRACT_V1_SHA256
    with pytest.raises(contract.ContractError, match="arm 'xi' is not one of agenthash"):
        contract.check("agenthash-protocol", "xi", cfg)


# ---------------------------------------------------------------------------
# Trainer kinds
# ---------------------------------------------------------------------------

def test_an_in_weights_config_passes():
    for kind in ("iw-pretrain", "meta-train", "ictx-train", "ictx-ppo-train"):
        assert contract.check(kind, "noxi", iw_config("noxi"))
        assert contract.check(kind, "xi", iw_config("xi"))


def test_a_trainconfig_dataclass_is_accepted():
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    tc = cfg_from_checkpoint(agenthash_config())
    ms = contract.mismatches("ictx-ppo-train", "noxi", tc)
    assert {m.group for m in ms} == {"memory readout (ictx)", "budget"}


def test_goal_in_memory_fails_and_is_named():
    cfg = iw_config()
    cfg["agent"]["input_goal_in_memory"] = True
    with pytest.raises(contract.ContractError) as exc:
        contract.check("iw-pretrain", "noxi", cfg)
    assert any("input_goal_in_memory" in p for p in exc.value.problems)
    assert "agent.input_goal_in_memory = True" in str(exc.value)


def test_every_mismatch_is_listed_not_only_the_first():
    cfg = iw_config()
    cfg["agent"]["input_goal_in_memory"] = True
    cfg["agent"]["input_visited"] = True
    cfg["agent"]["input_abs_position"] = True
    cfg["env"]["goal_radius"] = 0.5
    cfg["env"]["time_penalty"] = 0.01
    cfg["agent"]["movement_mode"] = "discrete"
    with pytest.raises(contract.ContractError) as exc:
        contract.check("iw-pretrain", "noxi", cfg)
    text = "\n".join(exc.value.problems)
    for key in ("input_goal_in_memory", "input_visited", "input_abs_position",
                "env.goal_radius", "env.time_penalty", "agent.movement_mode"):
        assert key in text, key
    assert len(exc.value.problems) == 6


def test_the_xi_arm_needs_unit_variance():
    cfg = iw_config("xi")
    assert contract.check("iw-pretrain", "xi", cfg)
    del cfg["encoded_state_unit_var"]
    with pytest.raises(contract.ContractError) as exc:
        contract.check("iw-pretrain", "xi", cfg)
    assert any("encoded_state_unit_var is missing" in p for p in exc.value.problems)
    cfg["agent"]["encoded_state_unit_var"] = False       # wherever B13 puts it
    with pytest.raises(contract.ContractError, match="encoded_state_unit_var = False"):
        contract.check("iw-pretrain", "xi", cfg)


def test_the_noxi_arm_refuses_xi_and_the_xi_arm_needs_it():
    with pytest.raises(contract.ContractError, match="input_encoded_state = True"):
        contract.check("iw-pretrain", "noxi", iw_config("xi"))
    with pytest.raises(contract.ContractError, match="input_encoded_state = False"):
        contract.check("iw-pretrain", "xi", iw_config("noxi"))


def test_memory_readouts_and_the_grid_code_are_forbidden_outside_agenthash():
    cfg = iw_config()
    cfg["agent"]["input_grid_code"] = True
    cfg["agent"]["input_q_magnitude"] = True
    cfg["agent"]["input_chart_frac"] = True
    ms = {m.key for m in contract.mismatches("ictx-train", "noxi", cfg)}
    assert ms == {"agent.input_grid_code", "agent.input_q_magnitude",
                  "agent.input_chart_frac"}


def test_ppo_returns_are_checked_only_where_returns_are_computed():
    cfg = iw_config()
    cfg["hopfield"]["persistence_realized"] = True
    cfg["ppo"]["gamma"] = 0.95
    for kind in ("iw-pretrain", "ictx-ppo-train"):
        keys = {m.key for m in contract.mismatches(kind, "noxi", cfg)}
        assert keys == {"hopfield.persistence_realized", "ppo.gamma"}, kind
    for kind in ("meta-train", "ictx-train"):
        assert contract.mismatches(kind, "noxi", cfg) == [], kind


def test_bools_are_not_numbers():
    cfg = iw_config()
    cfg["agent"]["input_sensory"] = 1
    assert [m.key for m in contract.mismatches("ictx-train", "noxi", cfg)] == [
        "agent.input_sensory"]


def test_step_targets():
    cfg = iw_config()
    for ok in (STEP_TARGETS, ["1M", "2M", "4M", "8M", "16M", "32M", "64M", "128M", "160M"],
               "1M,2M,4M,8M,16M,32M,64M,128M,160M", list(reversed(STEP_TARGETS))):
        cfg["ckpt_step_targets"] = ok
        assert contract.mismatches("ictx-train", "noxi", cfg) == [], ok
    for bad in (STEP_TARGETS[:-1], [1, 4, 16, 64, 160], "16M", None):
        cfg["ckpt_step_targets"] = bad
        assert [m.group for m in contract.mismatches("ictx-train", "noxi", cfg)] == [
            "budget"], bad


def test_unknown_kind_and_arm_are_refused():
    with pytest.raises(contract.ContractError, match="unknown kind"):
        contract.check("iw-train", "noxi", iw_config())
    with pytest.raises(contract.ContractError, match="arm 'both'"):
        contract.check("iw-pretrain", "both", iw_config())


# ---------------------------------------------------------------------------
# Protocol kinds
# ---------------------------------------------------------------------------

def test_protocol_settings_are_checked():
    sha = registered_testset()
    good = protocol_config("iw", iw_config(), sha)
    assert contract.check("iw-protocol", "noxi", good)
    bad = dict(good, sampled=False, store_cap=100, eval_cap=200, blockend_episodes=10,
               goal_radius=0.5, ends_on_arrival=False, start_cells="random",
               n_arenas=5, schedule=150)
    keys = {m.key for m in contract.mismatches("iw-protocol", "noxi", bad)}
    assert keys == {"sampled", "store_cap", "eval_cap", "blockend_episodes",
                    "goal_radius", "ends_on_arrival", "start_cells", "n_arenas",
                    "schedule"}


def test_k10pass_is_the_in_context_agents_only():
    sha = registered_testset()
    ictx = protocol_config("ictx", iw_config(), sha, schedule="k10pass", n_arenas=30)
    assert contract.check("ictx-protocol", "noxi", ictx)
    iw = protocol_config("iw", iw_config(), sha, schedule="k10pass")
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", iw)] == ["schedule"]


def test_the_model_under_test_is_checked_through_train_config():
    sha = registered_testset()
    tc = iw_config()
    tc["agent"]["input_goal_in_memory"] = True
    cfg = protocol_config("meta", tc, sha)
    assert [m.key for m in contract.mismatches("meta-protocol", "noxi", cfg)] == [
        "agent.input_goal_in_memory"]
    del cfg["train_config"]
    assert "train_config" in {m.key for m in contract.mismatches("meta-protocol", "noxi", cfg)}


def test_a_ppo_learner_brings_the_ppo_return_group():
    sha = registered_testset()
    tc = iw_config()
    tc["hopfield"]["wall_penalty"] = 0.0
    assert contract.mismatches("iw-protocol", "noxi", protocol_config("iw", tc, sha)) == []
    ppo = protocol_config("iw", tc, sha, learner="ppo")
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", ppo)] == [
        "hopfield.wall_penalty"]
    bad = protocol_config("iw", tc, sha, learner="sgd")
    assert "learner" in {m.key for m in contract.mismatches("iw-protocol", "noxi", bad)}


def test_test_sets_need_final_and_tuning_sets_forbid_it():
    test_sha = registered_testset(kind="test", seed=0, n=30)
    tune_sha = registered_testset(kind="tune", seed=9001, n=10)
    tc = agenthash_config()
    ok_test = protocol_config("agenthash", tc, test_sha, final=True)
    ok_tune = protocol_config("agenthash", tc, tune_sha, final=False)
    assert contract.check("agenthash-protocol", "noxi", ok_test)
    assert contract.check("agenthash-protocol", "noxi", ok_tune)
    for cfg in (dict(ok_test, final=False), dict(ok_tune, final=True)):
        assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
            "final"]
    big = dict(ok_tune, n_arenas=30)
    assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", big)] == [
        "n_arenas"]
    other = dict(ok_test, stream=43)
    assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", other)] == [
        "stream"]
    unknown = dict(ok_test, testset_hash="0" * 64)
    assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", unknown)] == [
        "testset_hash"]


def test_agenthash_protocol_needs_the_oracle_store():
    sha = registered_testset()
    cfg = protocol_config("agenthash", agenthash_config(), sha, lock_store_after_goal=False)
    del cfg["oracle_store_at_goal"]
    keys = {m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)}
    assert keys == {"oracle_store_at_goal", "lock_store_after_goal"}


# ---------------------------------------------------------------------------
# The test-set registry
# ---------------------------------------------------------------------------

def test_registering_adds_to_both_copies_and_never_changes_an_entry():
    contract.install()
    p0 = mint_fake_testset(seed=0)
    mint_fake_testset(kind="tune", seed=9001, n=10)
    new = contract.register_testsets(42)
    assert [e["file"] for e in new] == ["test_p0_n30.json", "tune_p9001_n10.json"]
    assert contract.repo_registry_path().read_bytes() == contract.registry_path().read_bytes()
    assert contract.verify() == []
    assert contract.register_testsets(42) == []            # safe to run twice
    p0.write_text('{"arenas": [1]}')
    with pytest.raises(contract.ContractError, match="a registered set never changes"):
        contract.register_testsets(42)
    assert any("registered as" in p for p in contract.verify())


def test_registry_copies_must_match():
    contract.install()
    mint_fake_testset()
    contract.register_testsets(42)
    reg = json.loads(contract.repo_registry_path().read_text())
    reg["entries"] = []
    contract.repo_registry_path().write_text(json.dumps(reg))
    assert any("differs from git's" in p for p in contract.verify())
    with pytest.raises(contract.ContractError, match="reconcile"):
        contract.register_testsets(42)


def test_registry_refuses_sets_outside_the_contracts_seeds():
    contract.install()
    mint_fake_testset(kind="test", seed=8)
    mint_fake_testset(kind="tune", seed=12, n=10, body="{}")
    with pytest.raises(contract.ContractError) as exc:
        contract.register_testsets(42)
    text = "\n".join(exc.value.problems)
    assert "test protocol seed 8" in text and "tuning protocol seeds start at 9001" in text
    assert contract.load_registry()["entries"] == []


def test_two_sets_cannot_share_a_hash():
    contract.install()
    mint_fake_testset(seed=0, body="same")
    mint_fake_testset(seed=1, body="same")
    with pytest.raises(contract.ContractError, match="cannot share one"):
        contract.register_testsets(42)


def test_a_missing_registered_file_fails_check():
    contract.install()
    p = mint_fake_testset()
    contract.register_testsets(42)
    p.unlink()
    assert any("does not exist" in p for p in contract.verify())


def test_contract_kinds_cover_the_brief():
    kinds = contract.load()["kinds"]
    assert set(kinds) == {"agenthash-protocol", "iw-pretrain", "iw-protocol", "meta-train",
                          "meta-protocol", "ictx-train", "ictx-ppo-train", "ictx-protocol"}
    c = contract.load()
    assert c["budget"]["step_targets"] == STEP_TARGETS
    assert c["evaluation"]["protocol"]["store_cap"] == 200
    assert c["ppo_returns"]["config"]["novelty_reward"] == 0.3


def test_agenthash_values_come_from_its_run():
    """Every frozen config value that Agent-HaSH's run also sets equals the run's."""
    cfg = contract._with_defaults(agenthash_config())
    c = contract.load()
    groups = [c["environment"]["config"], c["reward_inputs"]["config"],
              c["ppo_returns"]["config"], c["inputs"]["all_models"],
              c["inputs"]["forbidden"], c["inputs"]["memory"]["agenthash"],
              c["inputs"]["arms"]["noxi"]]
    for g in groups:
        for name, want in g.items():
            for path, got in contract._lookup(cfg, name):
                assert contract._same(want, got), (path, want, got)
    gen = c["environment"]["arenas"]["generator"]
    raw = agenthash_config()
    for k, v in gen.items():
        assert raw[k] == v, k
