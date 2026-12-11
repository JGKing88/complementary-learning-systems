"""Start an in-weights agent from Agent-HaSH's trained controller (B12).

The paper memory plan (section 2.5) runs the best in-weights agent a second
time from Agent-HaSH's own controller, "both memory inputs zeroed and, in the
xi arm, xi's new input weights starting at zero", so that the two models'
pretraining is identical. Agent-HaSH's controller reads its memory as four
numbers: q after one recall step (``hopfield_signal``) and after two
(``hopfield_multistep_2``), two each. An in-weights agent has no memory, so
those readouts would be zero for it.

``transplant`` builds that agent from the controller's checkpoint:

- the first layer's input columns are matched by channel name between the two
  layouts (``policy/channels.py``) and copied;
- the memory readouts' columns are left out. With the readouts at zero their
  columns contribute exactly nothing, so leaving them out is the same as
  zeroing them, and the agent keeps the in-weights agents' own layout (no
  memory input, which the contract forbids outside Agent-HaSH);
- in a xi arm, xi's columns are new and start at zero. With
  ``encoded_state_last`` they come after the controller's columns, which keeps
  its outputs bit-identical (``AgentConfig.encoded_state_last``);
- in the grid arm (B23), the grid code's columns are new and start at zero
  the same way. With no xi they are the last input columns, so the
  controller's outputs stay bit-identical too;
- every other tensor must exist in both with the same shape and is copied;
  the xi-scale and grid-scale buffers are the target's own;
- any other difference is refused: an input channel the target has and the
  controller lacks (other than xi and the grid code), a channel the
  controller has that is not a
  memory readout, a different width, a missing or extra tensor, an agent
  setting outside the input channels, or an environment setting that changes
  what an input means or the action bounds.

The returned report names every column copied, dropped and added, and the
trainer prints it.
"""
from __future__ import annotations

import dataclasses

import torch

from ..config import AgentConfig, TrainConfig
from . import channels

# The agent settings a transplant may change: the memory readouts it removes,
# the backend that provides them, and xi or (B23) the grid code, which it may
# add.
TRANSPLANT_FIELDS = frozenset({
    "memory_backend", "input_hopfield_signal", "input_hopfield_raw",
    "input_hopfield_multistep", "input_encoded_state", "encoded_state_unit_var",
    "encoded_state_dim", "encoded_state_last",
    "input_grid_code", "grid_code_dim", "grid_lambdas", "grid_code_unit_var",
})
# Input channels a transplant may add, at zero, and the scale buffer each
# brings, which stays the target's own.
ADDED_CHANNELS = {"encoded_state": "encoded_state_scale", "grid_code": "grid_code_scale"}

# Environment settings that decide what the inputs mean (the view, the reward
# inputs, the moves behind prev_action and prev_displacement), the action
# bounds the polar head's speed lives in, or what the carried state holds at
# a teleport. The reward inputs read goal_reward inside goal_radius of an
# active goal and -time_penalty elsewhere.
ENV_FIELDS = ("size", "observation_size", "wall_resolution", "distal_amp",
              "egocentric_heading", "movement_mode", "continuous_normalize",
              "continuous_scale", "min_action_norm", "max_action_norm",
              "speed", "goal_reward", "time_penalty", "goal_radius",
              "goals_active", "reset_state_on_teleport")

# The one tensor whose columns follow the input layout. `head_mlp` would be a
# second; a controller with one is refused through `head_mlp_layers`.
INPUT_WEIGHT = "rnn.weight_ih_l0"


class TransplantError(ValueError):
    """The checkpoint differs from the target in a way a transplant may not fix."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("cannot start from this controller:\n  "
                         + "\n  ".join(self.problems))


def is_memory_readout(name: str) -> bool:
    """Agent-HaSH's memory readouts: q after one and after s recall steps."""
    return name == "hopfield_signal" or name.startswith("hopfield_multistep_")


def _layout(agent_cfg: AgentConfig, embed_dim: int, sensory_dim: int):
    out, off = {}, 0
    order = []
    for spec in channels.channel_specs(agent_cfg, embed_dim, sensory_dim):
        out[spec.name] = (off, off + spec.width)
        order.append(spec.name)
        off += spec.width
    return out, order, off


def check_configs(src: TrainConfig, tgt: TrainConfig) -> list[str]:
    """Every agent and environment setting outside the transplant's own that
    differs between the controller's run and this one."""
    problems = []
    for f in dataclasses.fields(AgentConfig):
        if f.name in TRANSPLANT_FIELDS:
            continue
        a, b = getattr(src.agent, f.name), getattr(tgt.agent, f.name)
        if a != b:
            problems.append(f"agent.{f.name}: controller {a!r}, this run {b!r}")
    for name in ENV_FIELDS:
        a, b = getattr(src.env, name), getattr(tgt.env, name)
        if a != b:
            problems.append(f"env.{name}: controller {a!r}, this run {b!r}")
    return problems


def transplant(agent: torch.nn.Module, tgt_cfg: TrainConfig,
               src_cfg: TrainConfig, sd_src: dict, *, embed_dim: int,
               source: str = "") -> dict:
    """Load the controller ``sd_src``, trained under ``src_cfg``, into
    ``agent``; return the report.

    ``agent`` was built from ``tgt_cfg``, whose xi width is ``embed_dim``.
    ``src_cfg`` is the checkpoint's config read back
    (``evaluation.checkpoint_io.cfg_from_checkpoint``). Raises
    ``TransplantError`` listing every mismatch, and changes nothing then.
    """
    sd_tgt = agent.state_dict()
    problems = check_configs(src_cfg, tgt_cfg)

    src_lay, src_order, src_w = _layout(src_cfg.agent, embed_dim,
                                        src_cfg.env.observation_size)
    tgt_lay, tgt_order, tgt_w = _layout(tgt_cfg.agent, embed_dim,
                                        tgt_cfg.env.observation_size)
    if src_cfg.agent.input_encoded_state:
        problems.append("the controller already reads xi; a transplant adds xi "
                        "to a controller without it")
    if getattr(src_cfg.agent, "input_grid_code", False):
        problems.append("the controller already reads the grid code; a transplant "
                        "adds it to a controller without it")
    if INPUT_WEIGHT not in sd_src or INPUT_WEIGHT not in sd_tgt:
        problems.append(f"{INPUT_WEIGHT} is missing from the "
                        f"{'controller' if INPUT_WEIGHT not in sd_src else 'agent'}")
    else:
        if tuple(sd_src[INPUT_WEIGHT].shape[1:]) != (src_w,):
            problems.append(f"the controller's {INPUT_WEIGHT} has "
                            f"{sd_src[INPUT_WEIGHT].shape[1]} input columns, its "
                            f"config's layout {src_w}")
        if tuple(sd_tgt[INPUT_WEIGHT].shape[1:]) != (tgt_w,):
            problems.append(f"the agent's {INPUT_WEIGHT} has "
                            f"{sd_tgt[INPUT_WEIGHT].shape[1]} input columns, its "
                            f"config's layout {tgt_w}")
        if sd_src[INPUT_WEIGHT].shape[0] != sd_tgt[INPUT_WEIGHT].shape[0]:
            problems.append(f"{INPUT_WEIGHT} has {sd_src[INPUT_WEIGHT].shape[0]} "
                            f"rows in the controller, {sd_tgt[INPUT_WEIGHT].shape[0]} "
                            "in the agent")

    copied, dropped, added = [], [], []
    for name in tgt_order:
        a, b = tgt_lay[name]
        if name in src_lay:
            sa, sb = src_lay[name]
            if sb - sa != b - a:
                problems.append(f"channel {name}: width {sb - sa} in the "
                                f"controller, {b - a} here")
            copied.append((name, (sa, sb), (a, b)))
        elif name in ADDED_CHANNELS:
            added.append((name, (a, b)))
        else:
            problems.append(f"channel {name} is an input here but not the "
                            "controller's, and only xi and the grid code may be "
                            "added")
    for name in src_order:
        if name in tgt_lay:
            continue
        if is_memory_readout(name):
            dropped.append((name, src_lay[name]))
        else:
            problems.append(f"channel {name} is an input of the controller but "
                            "not here, and only memory readouts may go")

    own = {buf for buf in ADDED_CHANNELS.values() if buf in sd_tgt}
    for k in sd_src:
        if k not in sd_tgt:
            problems.append(f"tensor {k} is in the controller but not the agent")
    for k in sd_tgt:
        if k in own or k == INPUT_WEIGHT:
            continue
        if k not in sd_src:
            problems.append(f"tensor {k} is in the agent but not the controller")
        elif sd_src[k].shape != sd_tgt[k].shape:
            problems.append(f"tensor {k}: shape {tuple(sd_src[k].shape)} in the "
                            f"controller, {tuple(sd_tgt[k].shape)} here")
    if problems:
        raise TransplantError(problems)

    new = {}
    for k, v in sd_tgt.items():
        if k in own:
            new[k] = v.clone()
        elif k == INPUT_WEIGHT:
            w = torch.zeros_like(v)
            src_w_ih = sd_src[k].to(device=v.device, dtype=v.dtype)
            for _, (sa, sb), (a, b) in copied:
                w[:, a:b] = src_w_ih[:, sa:sb]
            new[k] = w
        else:
            new[k] = sd_src[k].to(device=v.device, dtype=v.dtype).clone()
    agent.load_state_dict(new, strict=True)
    return {
        "source": source,
        "input_columns": {"controller": src_w, "agent": tgt_w},
        "copied": [{"channel": n, "from": list(s), "to": list(t)}
                   for n, s, t in copied],
        "dropped": [{"channel": n, "columns": list(s)} for n, s in dropped],
        "added_at_zero": [{"channel": n, "columns": list(s)} for n, s in added],
        "tensors_copied": sorted(k for k in sd_tgt
                                 if k not in own and k != INPUT_WEIGHT),
        "kept_own": sorted(own),
        "encoder": {"controller": src_cfg.encoder_checkpoint,
                    "agent": tgt_cfg.encoder_checkpoint},
    }


def describe(report: dict) -> str:
    """One paragraph for the training log."""
    def cols(items, key):
        return ", ".join(f"{d['channel']}[{d[key][0]}:{d[key][1]}]" for d in items) or "none"
    ic = report["input_columns"]
    return (f"Started from the controller in {report['source']}: input columns "
            f"{ic['controller']} -> {ic['agent']}; dropped (its memory readouts, "
            f"zero for this agent): {cols(report['dropped'], 'columns')}; added "
            f"at zero: {cols(report['added_at_zero'], 'columns')}; copied: "
            + ", ".join(f"{d['channel']}[{d['from'][0]}:{d['from'][1]}]->"
                        f"[{d['to'][0]}:{d['to'][1]}]" for d in report["copied"])
            + f"; {len(report['tensors_copied'])} other tensors copied whole"
            + (f"; kept this agent's own {', '.join(report['kept_own'])}"
               if report["kept_own"] else ""))


__all__ = ["ADDED_CHANNELS", "ENV_FIELDS", "TRANSPLANT_FIELDS", "TransplantError", "check_configs",
           "describe", "is_memory_readout", "transplant"]
