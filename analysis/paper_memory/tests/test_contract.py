"""B4: the frozen contract, its files and check(kind, arm, config)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.paper_memory import cli, contract, store
from hopfield_nav.config import TrainConfig
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    STEP_TARGETS, aided_config, agenthash_config, dpre_config, dpre_file, iw_config,
    mint_fake_testset, protocol_config, registered_testset, repo_contract, stream_file,
    train_config, kind_config, ppo_config, PPO_SCHEDULE,
)

pytestmark = pytest.mark.usefixtures("repo_contract")


def check(kind, arm, cfg):
    """contract.check with run_model set to the kind's own model."""
    model = contract.load()["kinds"].get(kind, {}).get("model", "iw")
    return contract.check(kind, arm, cfg, model)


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
        check("iw-pretrain", "noxi", iw_config())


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
        check("iw-pretrain", "noxi", iw_config())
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

KIND_MODEL = {"iw-pretrain": "iw", "meta-train": "meta", "ictx-train": "ictx",
              "ictx-ppo-train": "ictx", "ictx-ppo-tune": "ictx"}
NOT_PPO = ("iw-pretrain", "meta-train", "ictx-train")


def kind_cases():
    """Every (trainer kind, arm, passing config) the contract allows: each
    kind's own arms (its ``arms``, else its model's), the xi-aided kinds with
    their own fixtures."""
    c = contract.load()
    out = []
    for kind, spec in c["kinds"].items():
        if spec["stage"] != "train" or "source" in spec:
            continue
        model = spec["model"]
        for arm in spec.get("arms", c["models"][model]["arms"]):
            cfg = (dpre_config() if kind == "ictx-decode-pretrain"
                   else kind_config(kind, model, arm))
            out.append((kind, arm, cfg))
    return out


def test_the_fixture_is_agenthash_runs_config():
    src = contract.load()["source"]
    assert store.config_hash(agenthash_config()) == src["config_sha256"]


def test_agenthash_config_passes_environment_and_reward_groups():
    cfg = agenthash_config()
    ms = contract.mismatches("iw-pretrain", "noxi", cfg)
    groups = {m.group for m in ms}
    assert not groups & {"environment", "reward_inputs", "ppo_returns", "inputs",
                         "inputs (noxi arm)", "forbidden inputs", "policy_head",
                         "policy_init", "network (controller)", "input_dropouts",
                         "aux_losses"}, ms
    # What remains is what makes it Agent-HaSH and not an in-weights agent (its
    # memory readout) and the fields B2 and B13 add, which its run predates.
    assert {m.key for m in ms} == {"agent.memory_backend", "agent.input_hopfield_signal",
                                   "agent.input_hopfield_multistep", "ckpt_step_targets",
                                   "stop_at_last_step_target", "arena_stream"}


def test_agenthash_protocol_run_passes_whole():
    sha = registered_testset()
    cfg = protocol_config("agenthash", agenthash_config(), sha)
    assert check("agenthash-protocol", "noxi", cfg) == contract.CONTRACT_V1_SHA256
    with pytest.raises(contract.ContractError, match="arm 'xi' is not one of agenthash"):
        check("agenthash-protocol", "xi", cfg)


# ---------------------------------------------------------------------------
# Trainer kinds
# ---------------------------------------------------------------------------

def test_every_models_config_passes_for_each_of_its_arms():
    cases = kind_cases()
    for kind, arm, cfg in cases:
        assert check(kind, arm, cfg), (kind, arm)
    # iw and meta: noxi, xi, grid (B23); ictx-train: noxi, xi, grid-aided,
    # grid (B23); ictx-ppo-train and ictx-ppo-tune: noxi, xi (runbook 4.4
    # step 4); the decode pretraining and the aided lifetimes: xi-aided.
    assert len(cases) == 3 + 3 + 4 + 2 + 2 + 1 + 1
    assert {(k, a) for k, a, _ in cases if a == "xi-aided"} == {
        ("ictx-decode-pretrain", "xi-aided"), ("ictx-aided-train", "xi-aided")}
    assert {k for k, a, _ in cases if a == "grid-aided"} == {"ictx-train"}


def test_xi_aided_trains_only_under_its_own_kinds():
    """The aided arm cannot skip its pretraining checks by naming ictx-train
    or ictx-ppo-train, and the aided kinds take no other arm."""
    for kind, arm in (("ictx-train", "xi-aided"), ("ictx-ppo-train", "xi-aided"),
                      ("ictx-ppo-tune", "xi-aided"), ("ictx-ppo-train", "grid-aided"),
                      ("ictx-ppo-tune", "grid-aided")):
        cfg = kind_config(kind, "ictx", arm)
        ms = contract.mismatches(kind, arm, cfg)
        assert [(m.group, m.key) for m in ms][:1] == [(f"kind ({kind})", "arm")], kind
        assert "does not train as" in str(ms[0])
    for kind in ("ictx-aided-train", "ictx-decode-pretrain"):
        with pytest.raises(contract.ContractError, match="arm 'xi' does not train as"):
            check(kind, "xi", train_config("ictx", "xi"))


def test_the_arms_are_the_contracts():
    c = contract.load()
    assert contract.ARMS == tuple(a for a in c["arms"] if a != "about")
    assert c["models"]["ictx"]["arms"] == ["noxi", "xi", "xi-aided", "grid-aided", "grid"]
    for model in ("iw", "meta"):
        with pytest.raises(contract.ContractError, match="arm 'xi-aided' is not one of"):
            check(f"{model}-protocol", "xi-aided", {})


def test_a_trainconfig_dataclass_is_accepted():
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    tc = cfg_from_checkpoint(agenthash_config())
    ms = contract.mismatches("iw-pretrain", "noxi", tc)
    assert {m.group for m in ms} == {"memory readout (iw)", "budget", "arena source"}


def test_goal_in_memory_fails_and_is_named():
    cfg = iw_config()
    cfg["agent"]["input_goal_in_memory"] = True
    with pytest.raises(contract.ContractError) as exc:
        check("iw-pretrain", "noxi", cfg)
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
        check("iw-pretrain", "noxi", cfg)
    text = "\n".join(exc.value.problems)
    for key in ("input_goal_in_memory", "input_visited", "input_abs_position",
                "env.goal_radius", "env.time_penalty", "agent.movement_mode"):
        assert key in text, key
    assert len(exc.value.problems) == 6


def test_the_xi_arm_needs_unit_variance():
    for model, arm in (("iw", "xi"), ("ictx", "xi"), ("ictx", "xi-aided")):
        kind = {"iw": "iw-pretrain", "xi": "ictx-train"}.get(
            model if model == "iw" else arm, "ictx-aided-train")
        cfg = train_config(model, arm)
        assert check(kind, arm, cfg)
        del cfg["agent"]["encoded_state_unit_var"]
        with pytest.raises(contract.ContractError) as exc:
            check(kind, arm, cfg)
        # Missing before B13 is integrated; TrainConfig's False after.
        assert any("encoded_state_unit_var is missing" in p
                   or "encoded_state_unit_var = False" in p for p in exc.value.problems)
        cfg["encoded_state_unit_var"] = False        # wherever B13 puts it
        with pytest.raises(contract.ContractError, match="encoded_state_unit_var = False"):
            check(kind, arm, cfg)


def test_grid_aided_must_scale_xi_if_it_feeds_it():
    cfg = train_config("ictx", "grid-aided")
    assert check("ictx-train", "grid-aided", cfg)       # no xi
    cfg["agent"]["input_encoded_state"] = True
    ms = contract.mismatches("ictx-train", "grid-aided", cfg)
    assert [m.group for m in ms] == ["inputs (grid-aided arm feeds xi)"]
    assert ms[0].key.endswith("encoded_state_unit_var")      # agent. once B13 is in
    cfg["agent"]["encoded_state_unit_var"] = True
    assert check("ictx-train", "grid-aided", cfg)


def test_the_noxi_arm_refuses_xi_and_the_xi_arm_needs_it():
    with pytest.raises(contract.ContractError, match="input_encoded_state = True"):
        check("iw-pretrain", "noxi", iw_config("xi"))
    with pytest.raises(contract.ContractError, match="input_encoded_state = False"):
        check("iw-pretrain", "xi", iw_config("noxi"))


def test_memory_readouts_and_the_grid_code_are_forbidden_outside_agenthash():
    cfg = train_config("ictx")
    cfg["agent"]["input_grid_code"] = True
    cfg["agent"]["input_q_magnitude"] = True
    cfg["agent"]["input_chart_frac"] = True
    ms = {m.key for m in contract.mismatches("ictx-train", "noxi", cfg)}
    assert ms == {"agent.input_grid_code", "agent.input_q_magnitude",
                  "agent.input_chart_frac"}
    # Only the labelled fallback arm may feed the grid code.
    for arm, kind in (("xi", "ictx-train"), ("xi-aided", "ictx-aided-train")):
        cfg = train_config("ictx", arm)
        cfg["agent"]["input_grid_code"] = True
        assert [m.key for m in contract.mismatches(kind, arm, cfg)] == [
            "agent.input_grid_code"], arm
    assert check("ictx-train", "grid-aided", train_config("ictx", "grid-aided"))


def test_memory_imposing_auxiliary_losses_only_in_the_aided_arms():
    for model, arm in (("ictx", "noxi"), ("ictx", "xi"), ("iw", "noxi"), ("meta", "xi")):
        kind = {"iw": "iw-pretrain", "meta": "meta-train", "ictx": "ictx-train"}[model]
        cfg = train_config(model, arm)
        cfg["agent"].update(aux_goal_weight=0.5, aux_disp_weight=0.5, aux_visited_weight=0.5)
        keys = {m.key for m in contract.mismatches(kind, arm, cfg)}
        assert keys == {"agent.aux_goal_weight", "agent.aux_disp_weight",
                        "agent.aux_visited_weight"}, (model, arm)
    for arm, kind in (("xi-aided", "ictx-aided-train"), ("grid-aided", "ictx-train")):
        cfg = train_config("ictx", arm)
        assert cfg["agent"]["aux_disp_weight"] > 0
        assert check(kind, arm, cfg)
        cfg["agent"]["aux_visited_weight"] = 0.5          # never allowed
        assert [m.key for m in contract.mismatches(kind, arm, cfg)] == [
            "agent.aux_visited_weight"], arm


def test_the_policy_head_is_frozen_for_every_model():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg["agent"].update(action_polar=False, state_dependent_std=False,
                            log_kappa_max=5.0, log_kappa_max_end=3.0)
        keys = {m.key for m in contract.mismatches(kind, "noxi", cfg)}
        assert keys == {"agent.action_polar", "agent.state_dependent_std",
                        "agent.log_kappa_max", "agent.log_kappa_max_end"}, kind


def test_the_initial_spread_is_tunable_only_for_ppo():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg["agent"].update(init_log_kappa=1.0, init_log_std=-0.5, freeze_log_std=True)
        keys = {m.key for m in contract.mismatches(kind, "noxi", cfg)}
        if kind in NOT_PPO:
            assert keys == {"agent.init_log_kappa", "agent.init_log_std",
                            "agent.freeze_log_std"}, kind
        else:
            assert keys == set(), kind


def test_epsilon_is_never_checked():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg.update(epsilon_explore=0.3, epsilon_anneal_updates=0)
        assert contract.mismatches(kind, "noxi", cfg) == [], kind


def test_each_model_has_its_network():
    for model, kind in (("iw", "iw-pretrain"), ("meta", "meta-train")):
        cfg = train_config(model)
        cfg["agent"].update(rnn_cell="gru", hidden_size=512)
        assert {m.key for m in contract.mismatches(kind, "noxi", cfg)} == {
            "agent.rnn_cell", "agent.hidden_size"}, model
    for width in (512, 2048):
        cfg = train_config("ictx")
        cfg["agent"]["hidden_size"] = width
        assert check("ictx-train", "noxi", cfg)
    cfg = ppo_config()
    cfg["agent"].update(hidden_size=1024, num_rnn_layers=1, rnn_cell="rnn")
    ms = contract.mismatches("ictx-ppo-train", "noxi", cfg)
    assert {m.key for m in ms} == {"agent.hidden_size", "agent.num_rnn_layers",
                                   "agent.rnn_cell"}
    assert "one of [512, 2048]" in str(next(m for m in ms if m.key == "agent.hidden_size"))


def test_input_dropouts_are_frozen_for_every_model():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg.update(obs_dropout=0.1, exploit_heading_dropout=0.0)
        cfg["hopfield"]["place_dropout"] = 0.1
        keys = {m.key for m in contract.mismatches(kind, "noxi", cfg)}
        assert keys == {"obs_dropout", "exploit_heading_dropout",
                        "hopfield.place_dropout"}, kind


def test_the_label_speed_is_checked_once_a_field_carries_it():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        assert contract.mismatches(kind, "noxi", cfg) == []       # no field yet
        cfg["label_speed_frac"] = 0.9
        assert contract.mismatches(kind, "noxi", cfg) == []
        cfg["label_speed_frac"] = 1.0
        keys = [m.key for m in contract.mismatches(kind, "noxi", cfg)]
        assert keys == (["label_speed_frac"] if kind in NOT_PPO else []), kind


def test_ppo_returns_are_checked_only_where_returns_are_computed():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg["hopfield"]["persistence_realized"] = True
        cfg["ppo"]["gamma"] = 0.95
        keys = {m.key for m in contract.mismatches(kind, "noxi", cfg)}
        if kind in ("iw-pretrain", "ictx-ppo-train", "ictx-ppo-tune"):
            assert keys == {"hopfield.persistence_realized", "ppo.gamma"}, kind
        else:
            assert keys == set(), kind


def test_bools_are_not_numbers():
    cfg = train_config("ictx")
    cfg["agent"]["input_sensory"] = 1
    assert [m.key for m in contract.mismatches("ictx-train", "noxi", cfg)] == [
        "agent.input_sensory"]


def test_the_arena_source_is_a_stream_and_the_generator_flags():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        del cfg["arena_stream"]
        # Missing before B2 is integrated; TrainConfig's None after.
        assert [(m.group, m.key) for m in contract.mismatches(kind, "noxi", cfg)] == [
            ("arena source", "arena_stream")], kind
        for bad in (None, "", "  "):
            cfg["arena_stream"] = bad
            assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == [
                "arena_stream"], (kind, bad)
        cfg = kind_config(kind, model)
        cfg.update(place_margin=50, envs_per_world=4, env_generator=False)
        assert {m.key for m in contract.mismatches(kind, "noxi", cfg)} == {
            "place_margin", "envs_per_world", "env_generator"}, kind


def test_step_targets():
    cfg = train_config("ictx")
    for ok in (STEP_TARGETS, ["1M", "2M", "4M", "8M", "16M", "32M", "64M", "128M", "160M"],
               "1M,2M,4M,8M,16M,32M,64M,128M,160M", list(reversed(STEP_TARGETS))):
        cfg["ckpt_step_targets"] = ok
        assert contract.mismatches("ictx-train", "noxi", cfg) == [], ok
    for bad in (STEP_TARGETS[:-1], [1, 4, 16, 64, 160], "16M", None, []):
        cfg["ckpt_step_targets"] = bad
        assert [m.group for m in contract.mismatches("ictx-train", "noxi", cfg)] == [
            "budget"], bad


def test_the_run_must_stop_at_the_last_target():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg["stop_at_last_step_target"] = False
        assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == [
            "stop_at_last_step_target"], kind


def test_budget_fields_absent_everywhere_fail_loudly():
    """Before B13 is integrated TrainConfig has neither field, so a config
    without them is missing both; after, TrainConfig's defaults ([] and False)
    fail instead. Either way the training is refused."""
    cfg = train_config("iw")
    del cfg["ckpt_step_targets"], cfg["stop_at_last_step_target"]
    ms = contract.mismatches("iw-pretrain", "noxi", cfg)
    assert {(m.group, m.key) for m in ms} == {("budget", "ckpt_step_targets"),
                                              ("budget", "stop_at_last_step_target")}


def test_unknown_kind_and_arm_are_refused():
    with pytest.raises(contract.ContractError, match="unknown kind"):
        check("iw-train", "noxi", iw_config())
    with pytest.raises(contract.ContractError, match="arm 'both'"):
        check("iw-pretrain", "both", iw_config())


# ---------------------------------------------------------------------------
# Protocol kinds
# ---------------------------------------------------------------------------

def test_protocol_settings_are_checked():
    sha = registered_testset()
    good = protocol_config("iw", iw_config(), sha)
    assert check("iw-protocol", "noxi", good)
    bad = dict(good, sampled=False, store_cap=100, eval_cap=200, blockend_episodes=10,
               goal_radius=0.5, ends_on_arrival=False, start_cells="random",
               n_arenas=5, schedule=150)
    keys = {m.key for m in contract.mismatches("iw-protocol", "noxi", bad)}
    assert keys == {"sampled", "store_cap", "eval_cap", "blockend_episodes",
                    "goal_radius", "ends_on_arrival", "start_cells", "n_arenas",
                    "schedule"}


def test_k10pass_is_the_in_context_agents_only():
    sha = registered_testset()
    ictx = protocol_config("ictx", train_config("ictx"), sha, schedule="k10pass",
                           n_arenas=30)
    assert check("ictx-protocol", "noxi", ictx)
    iw = protocol_config("iw", iw_config(), sha, schedule="k10pass")
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", iw)] == ["schedule"]


def test_k10pass_carries_the_state_and_evaluates_from_copies():
    sha = registered_testset()
    cfg = protocol_config("ictx", train_config("ictx"), sha, schedule="k10pass",
                          n_arenas=30)
    del cfg["carry_state"]
    cfg.update(trials_per_new_arena=4, blockend_from_state_copies=False)
    keys = {m.key for m in contract.mismatches("ictx-protocol", "noxi", cfg)}
    assert keys == {"carry_state", "trials_per_new_arena", "blockend_from_state_copies"}
    # A per-arena schedule does not need them.
    plain = protocol_config("ictx", train_config("ictx"), sha, schedule=200)
    assert check("ictx-protocol", "noxi", plain)


def test_the_model_under_test_is_checked_through_train_config():
    sha = registered_testset()
    tc = train_config("meta")
    tc["agent"]["input_goal_in_memory"] = True
    cfg = protocol_config("meta", tc, sha)
    assert [m.key for m in contract.mismatches("meta-protocol", "noxi", cfg)] == [
        "agent.input_goal_in_memory"]
    del cfg["train_config"]
    assert "train_config" in {m.key for m in contract.mismatches("meta-protocol", "noxi", cfg)}


def test_the_training_kind_names_how_the_model_was_made():
    sha = registered_testset()
    cfg = protocol_config("iw", iw_config(), sha, train_kind="meta-train")
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", cfg)] == ["train_kind"]
    del cfg["train_kind"]
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", cfg)] == ["train_kind"]
    # The whole training check applies: a model trained without its budget
    # fields or stream cannot be tested.
    tc = iw_config()
    del tc["arena_stream"]
    tc["stop_at_last_step_target"] = False
    cfg = protocol_config("iw", tc, sha)
    assert {m.key for m in contract.mismatches("iw-protocol", "noxi", cfg)} == {
        "arena_stream", "stop_at_last_step_target"}
    # The in-context agent's PPO arm may move its initial spread; its DAgger arm may not.
    tc = ppo_config("xi")
    tc["agent"]["init_log_std"] = -0.5
    ppo = protocol_config("ictx", tc, sha, train_kind="ictx-ppo-train")
    assert check("ictx-protocol", "xi", ppo)
    tc = train_config("ictx", "xi")
    tc["agent"]["init_log_std"] = -0.5
    dagger = protocol_config("ictx", tc, sha, train_kind="ictx-train")
    assert [m.key for m in contract.mismatches("ictx-protocol", "xi", dagger)] == [
        "agent.init_log_std"]


def test_a_ppo_learner_brings_the_ppo_return_group():
    sha = registered_testset()
    tc = train_config("meta")
    tc["hopfield"]["wall_penalty"] = 0.0
    assert contract.mismatches("meta-protocol", "noxi", protocol_config("meta", tc, sha)) == []
    ppo = protocol_config("meta", tc, sha, learner="ppo")
    assert [m.key for m in contract.mismatches("meta-protocol", "noxi", ppo)] == [
        "hopfield.wall_penalty"]
    # iw-pretrain computes returns itself, so its models meet the group either way.
    iw = protocol_config("iw", dict(iw_config(), hopfield=tc["hopfield"]), sha)
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", iw)] == [
        "hopfield.wall_penalty"]
    bad = protocol_config("meta", train_config("meta"), sha, learner="sgd")
    assert "learner" in {m.key for m in contract.mismatches("meta-protocol", "noxi", bad)}


def test_test_sets_need_final_and_tuning_sets_forbid_it():
    test_sha = registered_testset(kind="test", seed=0, n=30)
    tune_sha = registered_testset(kind="tune", seed=9001, n=10)
    tc = agenthash_config()
    ok_test = protocol_config("agenthash", tc, test_sha, final=True)
    ok_tune = protocol_config("agenthash", tc, tune_sha, final=False)
    assert check("agenthash-protocol", "noxi", ok_test)
    assert check("agenthash-protocol", "noxi", ok_tune)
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
    c = contract.load()
    kinds = c["kinds"]
    assert set(kinds) == {"agenthash-protocol", "iw-pretrain", "iw-transplant",
                          "iw-protocol", "meta-train", "meta-protocol", "ictx-train",
                          "ictx-ppo-train", "ictx-ppo-tune", "ictx-decode-pretrain",
                          "ictx-aided-train",
                          "ictx-protocol"}
    assert {k: v["learner"] for k, v in kinds.items() if v["stage"] == "train"} == {
        "iw-pretrain": "cloning", "iw-transplant": None, "meta-train": "cloning",
        "ictx-train": "dagger", "ictx-ppo-train": "ppo", "ictx-ppo-tune": "ppo",
        "ictx-decode-pretrain": "synthetic", "ictx-aided-train": "dagger"}
    assert kinds["iw-protocol"]["train_kinds"] == ["iw-pretrain", "iw-transplant"]
    assert kinds["ictx-protocol"]["train_kinds"] == ["ictx-train", "ictx-ppo-train",
                                                     "ictx-ppo-tune", "ictx-aided-train"]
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
              c["arms"]["noxi"]["config"], c["policy_head"]["config"],
              c["policy_init"]["config"], c["networks"]["controller"],
              c["input_dropouts"]["config"], c["aux_losses"]["config"],
              c["oracles"]["config"]]
    for g in groups:
        for name, want in g.items():
            hits = contract._lookup(cfg, name)
            assert hits, name
            for path, got in hits:
                assert contract._matches(contract._frozen(want), got), (path, want, got)
    gen = c["environment"]["arenas"]["generator"]
    raw = agenthash_config()
    for k, v in gen.items():
        assert raw[k] == v, k
    enc = c["xi_encoder"]
    assert raw[enc["config_key"]].endswith("/" + enc["path_suffix"])
    assert contract.file_sha256(contract.Path(raw[enc["config_key"]])) == enc["sha256"]
    assert raw[enc["gain_key"]] == 100.0


# ---------------------------------------------------------------------------
# Round 3: oracles, the xi encoder, frozen head values, kind entries, the run
# id's model and the test-set file
# ---------------------------------------------------------------------------

def test_the_place_region_is_frozen_with_the_generator_flags():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg["place_region"] = "rect:0,0,500,500"
        assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == [
            "place_region"], kind


def test_the_oracles_are_off_for_every_kind():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg.update(hopfield_oracle=True, action_oracle=True)
        assert {(m.group, m.key) for m in contract.mismatches(kind, "noxi", cfg)} == {
            ("oracles", "hopfield_oracle"), ("oracles", "action_oracle")}, kind
    sha = registered_testset()
    cfg = protocol_config("agenthash", dict(agenthash_config(), action_oracle=True), sha)
    assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
        "action_oracle"]


def test_the_xi_encoder_is_e4(tmp_path):
    """The xi arms and Agent-HaSH's memory read E4, by path and by bytes."""
    e4 = contract.load()["xi_encoder"]
    for kind, arm, cfg in kind_cases():
        if arm not in ("xi", "xi-aided"):
            continue
        assert contract.mismatches(kind, arm, cfg) == [], (kind, arm)
        cfg["encoder_checkpoint"] = "/pool/encoders/E5_r9_t0.5_n1024/encoder_final.pt"
        assert [(m.group, m.key) for m in contract.mismatches(kind, arm, cfg)] == [
            (f"xi encoder ({arm} arm)", "encoder_checkpoint")], (kind, arm)
    # Same path suffix, other bytes: refused by the file's sha256.
    fake = tmp_path / "E4_r7.5_t0.64_n1024" / "encoder_final.pt"
    fake.parent.mkdir()
    fake.write_bytes(b"not E4")
    cfg = train_config("iw", "xi")
    cfg["encoder_checkpoint"] = str(fake)
    ms = contract.mismatches("iw-pretrain", "xi", cfg)
    assert [m.key for m in ms] == ["encoder_checkpoint"]
    assert e4["sha256"] in str(ms[0])
    fake.unlink()
    assert "not a readable file" in str(contract.mismatches("iw-pretrain", "xi", cfg)[0])
    # Its own gain, or the checkpoint's (None).
    cfg = train_config("iw", "xi")
    cfg["encoder_gain"] = None
    assert contract.mismatches("iw-pretrain", "xi", cfg) == []
    cfg["encoder_gain"] = 50.0
    assert [m.key for m in contract.mismatches("iw-pretrain", "xi", cfg)] == ["encoder_gain"]
    # The noxi arms of the alternatives read no encoder code: not checked.
    cfg = train_config("iw", "noxi")
    cfg["encoder_checkpoint"] = "/elsewhere/encoder.pt"
    assert contract.mismatches("iw-pretrain", "noxi", cfg) == []
    # Agent-HaSH's memory key is E4 too.
    sha = registered_testset()
    tc = dict(agenthash_config(), encoder_checkpoint="/elsewhere/encoder.pt")
    cfg = protocol_config("agenthash", tc, sha)
    assert [(m.group, m.key) for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
        ("xi encoder (Agent-HaSH's memory)", "encoder_checkpoint")]


def test_the_head_values_from_seed_42_are_frozen():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        cfg["agent"].update(dir_soft=0.01, log_kappa_min=-2.0, log_std_min=-3.0,
                            log_std_max=1.0, init_speed_mu=0.4, init_speed_nu=2.0,
                            speed_nu_min=1.0, speed_nu_max=100.0, speed_mu_eps=0.1,
                            dropout=0.1)
        cfg["log_std_anneal_target"] = -1.5
        cfg["ppo"]["store_bc_weight"] = 0.5
        keys = {m.key for m in contract.mismatches(kind, "noxi", cfg)}
        assert keys == {"agent.dir_soft", "agent.log_kappa_min", "agent.log_std_min",
                        "agent.log_std_max", "log_std_anneal_target",
                        "agent.init_speed_mu", "agent.init_speed_nu",
                        "agent.speed_nu_min", "agent.speed_nu_max",
                        "agent.speed_mu_eps", "agent.dropout",
                        "ppo.store_bc_weight"}, kind


def test_input_q_magnitude_is_off_for_agenthash():
    sha = registered_testset()
    tc = agenthash_config()
    tc["agent"]["input_q_magnitude"] = True
    cfg = protocol_config("agenthash", tc, sha)
    assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
        "agent.input_q_magnitude"]


def test_the_in_context_kinds_read_lifetimes_in_stream_order():
    for kind in ("ictx-train", "ictx-ppo-train", "ictx-ppo-tune"):
        cfg = kind_config(kind, "ictx")
        assert contract.mismatches(kind, "noxi", cfg) == []
        cfg["lifetime_order"] = "random"
        assert [(m.group, m.key) for m in contract.mismatches(kind, "noxi", cfg)] == [
            (f"kind ({kind})", "lifetime_order")]
        del cfg["lifetime_order"]           # missing before B13; "random" after
        assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == ["lifetime_order"]
    cfg = train_config("iw")
    cfg["lifetime_order"] = "random"
    assert contract.mismatches("iw-pretrain", "noxi", cfg) == []


def test_check_refuses_a_kind_of_another_model_than_the_run_id():
    cfg = train_config("ictx")
    assert contract.check("ictx-train", "noxi", cfg, run_model="ictx")
    with pytest.raises(contract.ContractError,
                       match="ictx-train is a ictx kind, but the run id names model iw"):
        contract.check("ictx-train", "noxi", cfg, run_model="iw")
    with pytest.raises(TypeError):
        contract.check("ictx-train", "noxi", cfg)              # run_model is required


def test_agenthash_recall_is_seed_42s():
    sha = registered_testset()
    for block, key, bad in (("hopfield", "alpha", 1.0), ("hopfield", "steps", 2),
                            ("hopfield", "init_mode", "pre_stored"),
                            ("hopfield", "beta", 50.0),
                            ("agent", "hopfield_mode", "discrete")):
        tc = agenthash_config()
        tc[block][key] = bad
        cfg = protocol_config("agenthash", tc, sha)
        assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
            f"{block}.{key}"], key
    tc = agenthash_config()
    tc["hopfield"]["beta"] = None                          # the encoder's gain, 100
    assert check("agenthash-protocol", "noxi", protocol_config("agenthash", tc, sha))
    # A dotted name reads one block: an alpha elsewhere is not Agent-HaSH's.
    assert contract._lookup({"hopfield": {"alpha": 1}, "bc": {"alpha": 2}},
                            "hopfield.alpha") == [("hopfield.alpha", 1)]


def test_the_arena_stream_is_the_config_seeds():
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        seed = cfg["seed"]                  # 42, or the PPO tuning seed 44
        cfg["arena_stream"] = stream_file(seed + 1)
        ms = contract.mismatches(kind, "noxi", cfg)
        assert [m.key for m in ms] == ["arena_stream"], kind
        assert str(contract.stream_path(seed)) in str(ms[0])
        cfg["seed"] = seed + 1
        # The stream follows the seed; a PPO kind also limits the seed itself
        # to its contract seeds (round 14 item 7), and 45 is not a tuning seed.
        seeds = contract.seeds_of(kind)
        want = [] if seeds is None or seed + 1 in seeds else ["seed"]
        assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == want, kind


def test_the_arena_stream_is_the_stores_file_not_just_its_name(tmp_path):
    """A stream_42.jsonl.gz outside the store (a scratch copy, an older
    export) is not the store's stream file."""
    for kind, model in KIND_MODEL.items():
        cfg = kind_config(kind, model)
        name = Path(cfg["arena_stream"]).name     # the config seed's (44 for a PPO tuning run)
        assert contract.mismatches(kind, "noxi", cfg) == [], kind
        cfg["arena_stream"] = str(tmp_path / "elsewhere" / "streams" / name)
        assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == \
            ["arena_stream"], kind
        # The same file through a symlinked directory is the same file.
        link = tmp_path / f"link_{kind}"
        link.symlink_to(contract.paths.root())
        cfg["arena_stream"] = str(link / "streams" / name)
        assert contract.mismatches(kind, "noxi", cfg) == [], kind


def test_the_protocol_reads_the_registered_test_set_file():
    sha = registered_testset()
    ok = protocol_config("agenthash", agenthash_config(), sha)
    assert check("agenthash-protocol", "noxi", ok)
    f = contract.paths.testsets_dir(42) / "test_p0_n30.json"
    # The config must name the registered file.
    for bad in (None, "/elsewhere/test_p0_n30.json"):
        cfg = dict(ok, testset_file=bad)
        assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
            "testset_file"], bad
    cfg = dict(ok)
    del cfg["testset_file"]
    assert [m.key for m in contract.mismatches("agenthash-protocol", "noxi", cfg)] == [
        "testset_file"]
    # The file edited after registration: its hash, and the entry, both fail.
    body = f.read_bytes()
    f.write_bytes(body + b" ")
    text = [str(m) for m in contract.mismatches("agenthash-protocol", "noxi", ok)]
    assert any("the run names" in t for t in text)
    assert any("registered as" in t for t in text)
    f.write_bytes(body)
    assert contract.mismatches("agenthash-protocol", "noxi", ok) == []
    # B3's sha256.json disagrees.
    lst = f.parent / "sha256.json"
    good = lst.read_text()
    lst.write_text(json.dumps({f.name: "0" * 64}))
    text = [str(m) for m in contract.mismatches("agenthash-protocol", "noxi", ok)]
    assert any("sha256.json lists test_p0_n30.json as " + "0" * 64 in t for t in text)
    lst.write_text(good)
    # Git's registry copy lacks the entry.
    reg = json.loads(contract.repo_registry_path().read_text())
    contract.repo_registry_path().write_text(json.dumps(dict(reg, entries=[])))
    text = [str(m) for m in contract.mismatches("agenthash-protocol", "noxi", ok)]
    assert any("git's registry" in t for t in text)
    assert any("differs from git's" in p for p in contract.verify())


# ---------------------------------------------------------------------------
# Round 6: the transplant kind (B12's second pretraining)
# ---------------------------------------------------------------------------

def test_the_transplant_source_is_seed_42s_agenthash_checkpoint():
    src = contract.load()["kinds"]["iw-transplant"]["source"]
    assert src["path"].endswith("navigate_embw_E4a95m2p_gseh_s42/navigate_final.pt")
    assert contract.file_sha256(contract.Path(src["path"])) == src["sha256"]


@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_the_transplant_kind_checks_the_iw_groups_and_its_source(arm):
    from analysis.paper_memory.tests.fixtures_b4b5 import transplant_config
    assert contract.check("iw-transplant", arm, transplant_config(arm), "iw")
    # The groups every iw config meets still hold.
    cfg = transplant_config(arm)
    cfg["agent"]["hidden_size"] = 512
    assert any("hidden_size" in str(m) for m in contract.mismatches("iw-transplant", arm, cfg))
    cfg = transplant_config(arm)
    cfg["agent"]["memory_backend"] = "hopfield"
    assert any("memory_backend" in str(m) for m in contract.mismatches("iw-transplant", arm, cfg))
    # No arena source and no budget: nothing trains.
    cfg = transplant_config(arm)
    cfg["arena_stream"] = None
    assert contract.mismatches("iw-transplant", arm, cfg) == []
    # No learner: the head's initial spread and the label speed are not read.
    cfg = transplant_config(arm)
    cfg["agent"]["init_log_std"] = -1.0
    assert contract.mismatches("iw-transplant", arm, cfg) == []
    cfg["ckpt_step_targets"] = STEP_TARGETS
    assert [m.key for m in contract.mismatches("iw-transplant", arm, cfg)] == [
        "ckpt_step_targets"]


def test_an_iw_protocol_run_reads_its_learners_groups_on_a_transplant():
    """The transplant learned nothing, so a cloning protocol run checks the
    head's initial spread on its train_config, and a ppo one the returns."""
    from analysis.paper_memory.tests.fixtures_b4b5 import transplant_config
    sha = registered_testset()
    for learner in ("cloning", "ppo"):
        cfg = protocol_config("iw", transplant_config(), sha, train_kind="iw-transplant",
                              learner=learner)
        assert contract.mismatches("iw-protocol", "noxi", cfg) == [], learner
    tc = transplant_config()
    tc["agent"]["init_log_std"] = -1.0
    tc["ppo"]["gamma"] = 0.9
    cloning = protocol_config("iw", tc, sha, train_kind="iw-transplant", learner="cloning")
    ppo = protocol_config("iw", tc, sha, train_kind="iw-transplant", learner="ppo")
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", cloning)] == [
        "agent.init_log_std"]
    assert [m.key for m in contract.mismatches("iw-protocol", "noxi", ppo)] == ["ppo.gamma"]


# ---------------------------------------------------------------------------
# The aided arm: decode pretraining and lifetimes (round 9, items 6 and 7)
# ---------------------------------------------------------------------------

def test_the_decode_pretraining_kind_pins_b15s_recipe():
    """ictx-decode-pretrain: 20k Adam steps of 256 x 400 at lr 1e-3, the aided
    lifetimes' own displacement loss, no step targets; each value is checked."""
    spec = contract.load()["kinds"]["ictx-decode-pretrain"]
    assert (spec["seed"], spec["serves_seeds"], spec["env_steps"]) == (42, [42, 43], 0)
    assert spec["budget"] is False and spec["synthetic_steps_in_budget"] is False
    assert spec["record"]["values"] == {"steps": 20000, "batch": 256, "seq": 400,
                                        "visit": 200, "lr": 0.001, "grad_clip": 1.0}
    recipe = {"decode_pretrain_steps": 20000, "decode_pretrain_batch": 256,
              "decode_pretrain_seq": 400, "decode_pretrain_visit": 200,
              "decode_pretrain_lr": 0.001}
    assert {k: spec["config"][k] for k in recipe} == recipe
    assert check("ictx-decode-pretrain", "xi-aided", dpre_config())
    defaults = TrainConfig()
    for key, bad in (("decode_pretrain_steps", 10000), ("decode_pretrain_batch", 128),
                     ("decode_pretrain_seq", 200), ("decode_pretrain_visit", 50),
                     ("decode_pretrain_lr", 3e-4)):
        cfg = dpre_config()
        cfg[key] = bad
        assert [m.key for m in contract.mismatches("ictx-decode-pretrain", "xi-aided",
                                                   cfg)] == [key], key
        # A missing key reads as B15's TrainConfig default. The batch, seq,
        # visit and lr defaults are the recipe, so only the steps (default 0)
        # mismatch.
        del cfg[key]
        want = [] if getattr(defaults, key) == recipe[key] else [key]
        assert [m.key for m in contract.mismatches("ictx-decode-pretrain", "xi-aided",
                                                   cfg)] == want, key
    assert defaults.decode_pretrain_steps == 0
    cfg = dpre_config()
    cfg["agent"]["aux_disp_weight"] = 1.0
    assert [m.key for m in contract.mismatches("ictx-decode-pretrain", "xi-aided", cfg)] == [
        "agent.aux_disp_weight"]


def test_the_decode_pretraining_has_no_budget_and_no_step_targets():
    cfg = dpre_config()
    assert cfg["ckpt_step_targets"] == []                 # the budget check would refuse it
    assert check("ictx-decode-pretrain", "xi-aided", cfg)
    cfg.update(ckpt_step_targets=list(STEP_TARGETS), stop_at_last_step_target=True)
    assert {m.key for m in contract.mismatches("ictx-decode-pretrain", "xi-aided", cfg)} == {
        "ckpt_step_targets", "stop_at_last_step_target"}
    # The arena source is still checked: its own stream's validation arenas.
    cfg = dpre_config()
    cfg["arena_stream"] = stream_file(43)
    assert "arena_stream" in {m.key for m in contract.mismatches(
        "ictx-decode-pretrain", "xi-aided", cfg)}


def test_the_decode_pretraining_runs_at_its_seed_clear_of_every_served_stream():
    cfg = dpre_config(seed=43)
    ms = contract.mismatches("ictx-decode-pretrain", "xi-aided", cfg)
    assert [m.key for m in ms] == ["seed"]
    assert "serves seeds [42, 43] runs at seed 42" in str(ms[0])
    for bad in ([], [stream_file(42)], [stream_file(43), stream_file(44)], "s43.json",
                [""], None):
        cfg = dpre_config()
        cfg["decode_pretrain_exclude_streams"] = bad
        ms = contract.mismatches("ictx-decode-pretrain", "xi-aided", cfg)
        assert [m.key for m in ms] == ["decode_pretrain_exclude_streams"], bad
        assert "other seeds this pretraining serves" in str(ms[0])
    cfg = dpre_config()
    del cfg["decode_pretrain_exclude_streams"]
    assert [m.key for m in contract.mismatches("ictx-decode-pretrain", "xi-aided", cfg)] == [
        "decode_pretrain_exclude_streams"]


def test_the_aided_lifetimes_need_their_loss_settings():
    assert check("ictx-aided-train", "xi-aided", aided_config())
    for key, bad in (("aux_disp_weight", 1.0), ("aux_disp_weight", 0.0),
                     ("aux_goal_weight", 0.5)):
        cfg = aided_config()
        cfg["agent"][key] = bad
        assert [m.key for m in contract.mismatches("ictx-aided-train", "xi-aided", cfg)] == [
            f"agent.{key}"], (key, bad)
    cfg = aided_config()
    cfg["decode_pretrain_steps"] = 20000           # a lifetime run that pretrains again
    assert [m.key for m in contract.mismatches("ictx-aided-train", "xi-aided", cfg)] == [
        "decode_pretrain_steps"]
    # It is still a lifetimes training: the budget and the stream order hold.
    cfg = aided_config()
    cfg["ckpt_step_targets"] = []
    assert [m.group for m in contract.mismatches("ictx-aided-train", "xi-aided", cfg)] == [
        "budget"]


def test_the_aided_lifetimes_name_the_pretraining_by_path_and_sha256(tmp_path):
    good = aided_config()
    assert good["decode_pretrain_parent"] == str(dpre_file())
    cases = {
        "relative": dict(decode_pretrain_parent="stand_in/navigate_final.pt"),
        "other file": dict(decode_pretrain_parent=str(dpre_file().with_name("latest.pt"))),
        "no parent": dict(decode_pretrain_parent=None),
        "short sha": dict(decode_pretrain_parent_sha256="abc"),
        "other sha": dict(decode_pretrain_parent_sha256="0" * 64),
    }
    for what, over in cases.items():
        cfg = dict(good, **over)
        ms = contract.mismatches("ictx-aided-train", "xi-aided", cfg)
        assert [m.group for m in ms] == ["pretraining (ictx-aided-train)"], what
    gone = tmp_path / "gone" / "navigate_final.pt"
    cfg = dict(good, decode_pretrain_parent=str(gone))
    assert "is not a readable file" in str(
        contract.mismatches("ictx-aided-train", "xi-aided", cfg)[0])
    for key in ("decode_pretrain_parent", "decode_pretrain_parent_sha256"):
        cfg = dict(good)
        del cfg[key]
        assert [m.key for m in contract.mismatches("ictx-aided-train", "xi-aided", cfg)] == [
            key], key
    # Changing the file's bytes after the fork breaks the sha256.
    dpre_file().write_bytes(b"retrained")
    ms = contract.mismatches("ictx-aided-train", "xi-aided", good)
    assert [m.key for m in ms] == ["decode_pretrain_parent_sha256"]
    assert "has sha256" in str(ms[0])


def test_an_aided_protocol_run_reads_the_aided_lifetimes():
    sha = registered_testset()
    tc = aided_config(seed=42)
    cfg = protocol_config("ictx", tc, sha, train_kind="ictx-aided-train")
    assert check("ictx-protocol", "xi-aided", cfg)
    # The same train_config under ictx-train is refused for its arm.
    cfg = protocol_config("ictx", tc, sha, train_kind="ictx-train")
    assert [m.key for m in contract.mismatches("ictx-protocol", "xi-aided", cfg)] == ["arm"]
    # And its pretraining file is read through the train_config too.
    cfg = protocol_config("ictx", dict(tc, decode_pretrain_parent_sha256="0" * 64), sha,
                          train_kind="ictx-aided-train")
    assert [m.key for m in contract.mismatches("ictx-protocol", "xi-aided", cfg)] == [
        "decode_pretrain_parent_sha256"]


# ---------------------------------------------------------------------------
# Round 12 item 7: the PPO arm's lifetimes, its tuning runs, the aided lr
# ---------------------------------------------------------------------------

def test_the_ppo_arm_trains_the_main_arms_lifetimes_by_ppo():
    """Item 7c: ictx-ppo-train pins one lifetime stage with envs=10 and k=10
    and no other override (no sup, so a DAgger schedule fails), PPO's
    training mode, the 200-step trial cap, 8 rows per lifetime, the gate, no
    early stop, and the advantages normalised over the alive steps. The
    update count is free. The arms are noxi and xi."""
    for arm in ("noxi", "xi"):
        assert check("ictx-ppo-train", arm, ppo_config(arm))
    cfg = ppo_config()
    for ok in ("lifetime:3000,envs=10,k=10", PPO_SCHEDULE):
        cfg["schedule"] = ok
        assert contract.mismatches("ictx-ppo-train", "noxi", cfg) == [], ok
    for bad in ("lifetime:20000,envs=10,k=10,sup=1,beta=0",       # DAgger
                "lifetime:20000,envs=10,k=4", "lifetime:20000,envs=6,k=10",
                "lifetime:20000,lr=0.001,envs=10,k=10",
                "lifetime:20000,envs=10,iters=2,k=10",
                "lifetime:100,envs=10,k=10 ; lifetime:100,envs=10,k=10",
                "interleave:1000,empty_frac=0.5", None):
        cfg = ppo_config()
        cfg["schedule"] = bad
        ms = contract.mismatches("ictx-ppo-train", "noxi", cfg)
        assert [m.key for m in ms] == ["schedule"], bad
        assert "a string matching 'lifetime:[1-9][0-9]*,envs=10,k=10'" in str(ms[0])
    for key, bad in (("training_mode", "bc"), ("steps_per_rollout", 100),
                     ("batch_envs", 16), ("lifetime_gate", 0.8), ("lifetime_gate", None),
                     ("lifetime_gate_window", 100), ("lifetime_gate_start", 3),
                     ("stop_at_env_steps", 16_000_000)):
        cfg = ppo_config()
        cfg[key] = bad
        assert [(m.group, m.key) for m in contract.mismatches("ictx-ppo-train", "noxi",
                                                              cfg)] == [
            ("kind (ictx-ppo-train)", key)], (key, bad)
    cfg = ppo_config()
    cfg["ppo"]["adv_norm_real_steps"] = False      # B16's default
    assert [(m.group, m.key) for m in contract.mismatches("ictx-ppo-train", "noxi",
                                                          cfg)] == [
        ("kind (ictx-ppo-train)", "ppo.adv_norm_real_steps")]
    # A missing key reads as B16's TrainConfig default. stop_at_env_steps
    # None is ictx-ppo-train's pin, so only adv_norm_real_steps (default
    # False) mismatches; in a tuning run the missing stop is refused too.
    defaults = TrainConfig()
    assert defaults.stop_at_env_steps is None and defaults.ppo.adv_norm_real_steps is False
    for block, key, want in ((None, "stop_at_env_steps", []),
                             ("ppo", "adv_norm_real_steps", ["ppo.adv_norm_real_steps"])):
        cfg = ppo_config()
        del (cfg[block] if block else cfg)[key]
        assert [m.key for m in contract.mismatches("ictx-ppo-train", "noxi", cfg)] == want, key
    cfg = ppo_config(tuning=True)
    del cfg["stop_at_env_steps"]
    assert [m.key for m in contract.mismatches("ictx-ppo-tune", "noxi", cfg)] == [
        "stop_at_env_steps"]


def test_tuning_and_final_ppo_runs_are_apart():
    """Item 7c: a tuning run (ictx-ppo-tune) stops at exactly 16M and is
    scored on tuning sets only; a final run (ictx-ppo-train) has no early
    stop. Neither passes the other's kind."""
    tune, final = ppo_config("xi", tuning=True), ppo_config("xi")
    assert check("ictx-ppo-tune", "xi", tune)
    # Round 14 item 7: and each trains only at its own seeds (the kind's "seeds").
    assert [m.key for m in contract.mismatches("ictx-ppo-train", "xi", tune)] == [
        "stop_at_env_steps", "seed"]
    assert [m.key for m in contract.mismatches("ictx-ppo-tune", "xi", final)] == [
        "stop_at_env_steps", "seed"]
    for bad in (8_000_000, 160_000_000):
        assert [m.key for m in contract.mismatches(
            "ictx-ppo-tune", "xi", dict(tune, stop_at_env_steps=bad))] == [
            "stop_at_env_steps"], bad
    test_sha = registered_testset()
    tune_sha = registered_testset(kind="tune", seed=9001, n=10)
    ok = protocol_config("ictx", tune, tune_sha, train_kind="ictx-ppo-tune", final=False)
    assert check("ictx-protocol", "xi", ok)
    on_test = protocol_config("ictx", tune, test_sha, train_kind="ictx-ppo-tune")
    ms = contract.mismatches("ictx-protocol", "xi", on_test)
    assert [m.key for m in ms] == ["testset_hash"]
    assert "train_kind ictx-ppo-tune is a tuning run, so its protocol runs read a " \
           "tuning set with final False, not the test set" in str(ms[0])
    # A final run's protocol runs read either, as every other kind's do.
    assert check("ictx-protocol", "xi", protocol_config(
        "ictx", final, test_sha, train_kind="ictx-ppo-train"))
    assert check("ictx-protocol", "xi", protocol_config(
        "ictx", final, tune_sha, train_kind="ictx-ppo-train", final=False))


def test_the_aided_lifetimes_learn_at_3e4():
    """Item 7b: the aided lifetimes' Adam lr is 3e-4 (ppo.lr), with no
    warmup, no KL-adaptive multiplier and no stage override in the
    schedule. bc.lr is another trainer's and is not read."""
    cfg = aided_config()
    assert cfg["ppo"]["lr"] == 3e-4 and check("ictx-aided-train", "xi-aided", cfg)
    for block, key, bad in (("ppo", "lr", 1e-4), ("ppo", "lr_warmup_updates", 10),
                            ("ppo", "adaptive_kl", 0.02), (None, "schedule",
                            "lifetime:100,lr=0.001,envs=10,k=10,sup=1,beta=0")):
        cfg = aided_config()
        (cfg[block] if block else cfg)[key] = bad
        want = f"{block}.{key}" if block else key
        assert [m.key for m in contract.mismatches("ictx-aided-train", "xi-aided",
                                                   cfg)] == [want], want
    # Round 13 item 11: spaces before the = do not get an lr override past it.
    for bad in ("lifetime:100,lr =0.001,envs=10,k=10,sup=1,beta=0",
                "lifetime:100,lr  =0.001,envs=10,k=10,sup=1,beta=0",
                "lifetime:100,envs=10,k=10,sup=1,beta=0 ; lifetime:100,lr\t=1e-3,sup=1"):
        cfg = aided_config()
        cfg["schedule"] = bad
        ms = contract.mismatches("ictx-aided-train", "xi-aided", cfg)
        assert [m.key for m in ms] == ["schedule"], bad
    cfg = aided_config()
    cfg["schedule"] = "lifetime:100,envs=10,k=10,sup=1,beta=0"
    cfg["bc"]["lr"] = 1e-3
    assert contract.mismatches("ictx-aided-train", "xi-aided", cfg) == []


def test_each_ppo_kind_trains_only_at_the_contracts_seeds():
    """Round 14 item 7: the PPO kinds' seeds are contract values (each kind's
    "seeds"), not code: ictx-ppo-tune trains at the tuning seed 44 only and
    ictx-ppo-train at the final seeds 42 and 43 only."""
    assert (contract.seeds_of("ictx-ppo-tune"), contract.seeds_of("ictx-ppo-train")) == \
        ([44], [42, 43])
    assert contract.seeds_of("ictx-train") is None
    for kind, ok, bad in (("ictx-ppo-tune", [44], [42, 43, 45]),
                          ("ictx-ppo-train", [42, 43], [44, 41])):
        for seed in ok + bad:
            cfg = ppo_config("xi", tuning=kind == "ictx-ppo-tune")
            cfg.update(seed=seed, arena_stream=stream_file(seed))
            ms = contract.mismatches(kind, "xi", cfg)
            if seed in ok:
                assert ms == [], (kind, seed, ms)
                continue
            assert [str(m) for m in ms] == [
                f"kind ({kind}): seed = {seed}, but {kind} trains at seed(s) {ok} only"]


def test_the_ppo_schedule_pattern_admits_no_override_with_spaces():
    """Round 13 item 11: the PPO kinds' schedule pattern matches the whole
    string (re.fullmatch), so an override with or without spaces fails."""
    for kind in ("ictx-ppo-train", "ictx-ppo-tune"):
        for bad in ("lifetime:3000,envs=10,k=10,lr =0.001",
                    "lifetime:3000, envs=10,k=10", "lifetime:3000,envs=10,k=10 ",
                    "lifetime:3000,lr=0.001,envs=10,k=10"):
            cfg = ppo_config(tuning=kind == "ictx-ppo-tune")
            cfg["schedule"] = bad
            assert [m.key for m in contract.mismatches(kind, "noxi", cfg)] == \
                ["schedule"], (kind, bad)
