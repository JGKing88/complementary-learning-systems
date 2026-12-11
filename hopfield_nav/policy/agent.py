"""NavAgent: RNN policy with movement, store, and value heads."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical, Bernoulli, Normal

from . import channels
from .recurrent import build_recurrent_core
from .action_head import build_log_std, movement_std, squash_mean
from .polar_head import PolarHead
from ..config import AgentConfig


def compute_input_dim(cfg: AgentConfig, embed_dim: int, sensory_dim: int = 0) -> int:
    """RNN input dimension for this config.

    Derived from the channel specs in ``channels.py`` rather than restating the
    per-channel widths, so the width the agent is built with and the layout the
    observation is assembled from cannot disagree. Kept here under its original
    name: it is imported by the training entry points, the evaluators and the
    analysis scripts.
    """
    return channels.input_dim(cfg, embed_dim, sensory_dim)


def channel_slice(cfg: AgentConfig, input_dim: int, name: str) -> tuple[int, int]:
    """``(start, end)`` of channel ``name`` in an input ``input_dim`` wide.

    The agent knows its input width but not the view's, so the view's width
    is what the layout leaves over (``input_dim`` minus every other channel;
    xi's width comes from ``encoded_state_dim``). Raises if the layout has no
    such channel or cannot be ``input_dim`` wide.
    """
    embed = 0
    if cfg.input_encoded_state:
        embed = int(getattr(cfg, "encoded_state_dim", 0) or 0)
        if embed <= 0:
            raise ValueError(f"the {name} slice needs encoded_state_dim when xi is "
                             "an input too")
    sensory = int(input_dim) - channels.input_dim(cfg, embed, 0) if cfg.input_sensory else 0
    specs = channels.channel_specs(cfg, embed, sensory)
    if sensory < 0 or sum(s.width for s in specs) != int(input_dim):
        raise ValueError(f"no layout of this config is {input_dim} wide: "
                         f"{channels.describe(specs)}")
    start = 0
    for spec in specs:
        if spec.name == name:
            return start, start + spec.width
        start += spec.width
    raise ValueError(f"the input has no {name} channel: {channels.describe(specs)}")


def scale_inputs(agent: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``NavAgent.forward``'s first step: xi (B13) and the grid code (B23) at
    unit variance, each where its flag is on; ``x`` unchanged otherwise.

    The isolation wrappers and the meta-learning loop run the trunk
    themselves and call this too. Each scale is cast to ``x``'s dtype and
    device only when they differ, so a float32 forward multiplies by the
    buffer itself, as before B23.
    """
    for sl, buf in ((getattr(agent, "_xi_slice", None), "encoded_state_scale"),
                    (getattr(agent, "_grid_slice", None), "grid_code_scale")):
        if sl is None:
            continue
        a, b = sl
        scale = getattr(agent, buf)
        if scale.dtype != x.dtype or scale.device != x.device:
            scale = scale.to(x.device, x.dtype)
        x = torch.cat([x[..., :a], x[..., a:b] * scale, x[..., b:]], dim=-1)
    return x


class NavAgent(nn.Module):
    """Three-headed RNN policy for Hopfield navigation.

    Outputs:
        movement: Categorical(4) for discrete, DiagGaussian(2) for continuous
        store: Bernoulli(1) — whether to store current state in Hopfield
        value: scalar value estimate
    """

    def __init__(self, cfg: AgentConfig, input_dim: int,
                 action_bounds: tuple[float, float] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        # (min, max) action norm from the ENV config; see agent_rnn.
        self.action_bounds = action_bounds

        self.rnn = build_recurrent_core(cfg, input_dim)
        if getattr(cfg, "freeze_trunk", False):
            # Idea 3 after synthetic pretraining (AgentConfig.freeze_trunk).
            for p in self.rnn.parameters():
                p.requires_grad_(False)
        # Optional MLP between the trunk and the heads (AgentConfig.
        # head_mlp_layers). Its output is hidden_size wide, so every head below
        # is unchanged; absent, the state_dict keys are the historical ones.
        n_mlp = int(getattr(cfg, "head_mlp_layers", 0) or 0)
        if n_mlp > 0:
            layers, d_in = [], cfg.hidden_size + input_dim
            for _ in range(n_mlp):
                layers += [nn.Linear(d_in, cfg.hidden_size), nn.ReLU()]
                d_in = cfg.hidden_size
            self.head_mlp = nn.Sequential(*layers)
        else:
            self.head_mlp = None

        # Movement head
        if cfg.movement_mode == "discrete":
            self.movement_head = nn.Linear(cfg.hidden_size, 4)
        else:
            # Under polar this Linear is the DIRECTION head: its output is read
            # as a 2-vector and atan2-ed to an allocentric heading, so a
            # checkpoint forked into a polar run keeps its learned direction.
            self.movement_mean = nn.Linear(cfg.hidden_size, 2)
            if getattr(cfg, "action_polar", False):
                if action_bounds is None:
                    raise ValueError(
                        "action_polar needs the env's min/max_action_norm "
                        "passed as action_bounds; the speed Beta is defined "
                        "on that interval")
                # Left absent rather than set to None: under polar there is no
                # Gaussian sigma at all, and a stale key would let a Cartesian
                # checkpoint load into a polar agent without complaint.
                self.polar_head = PolarHead(cfg, cfg.hidden_size, *action_bounds)
            else:
                self.polar_head = None
                # Init log_std negative so std < 1: deterministic eval (action = mean)
                # is meaningful. With zero-init, training entropy bonus drives std up
                # to 2-3 per dim, making the policy reliant on sampling noise for motion.
                log_std, log_std_head = build_log_std(cfg, cfg.hidden_size)
                if log_std is not None:
                    self.movement_log_std = nn.Parameter(log_std)
                    self.movement_log_std.requires_grad = log_std.requires_grad
                    self.movement_log_std_head = None
                else:
                    self.movement_log_std = None
                    self.movement_log_std_head = log_std_head
                if getattr(cfg, "action_squash", False) and action_bounds is None:
                    raise ValueError(
                        "action_squash needs the env's min/max_action_norm passed "
                        "as action_bounds; without them there is no range")

        # Store head (binary)
        self.store_head = nn.Linear(cfg.hidden_size, 1)

        # Value head
        self.value_head = nn.Linear(cfg.hidden_size, 1)
        # Auxiliary visitation head (§24.2 lever B). Present only when
        # asked for, so a checkpoint from a run without it has no
        # unexpected parameters and load_state_dict stays strict.
        self.aux_visited_weight = float(
            getattr(cfg, "aux_visited_weight", 0.0))
        self.visited_head = (
            nn.Linear(cfg.hidden_size, 8)
            if self.aux_visited_weight > 0 else None)
        # Idea 3 diagnostic (AgentConfig.aux_goal_weight): predicts the grid
        # code at the last rewarded step. Read only by the PPO update.
        self.aux_goal_weight = float(getattr(cfg, "aux_goal_weight", 0.0))
        self.goal_code_head = (
            nn.Linear(cfg.hidden_size, int(cfg.grid_code_dim))
            if self.aux_goal_weight > 0 else None)
        # Idea 3 diagnostic (AgentConfig.aux_disp_weight): predicts the
        # displacement to the last rewarded cell. Read only by the PPO update.
        self.aux_disp_weight = float(getattr(cfg, "aux_disp_weight", 0.0))
        self.goal_disp_head = (
            nn.Linear(cfg.hidden_size, 2) if self.aux_disp_weight > 0 else None)
        # B13: xi at unit variance (AgentConfig.encoded_state_unit_var,
        # policy/xi_scale.py). A buffer, so checkpoints carry the scale; ones
        # until the trainer fills it. Absent otherwise, so every other
        # state_dict is unchanged.
        self._xi_slice = None
        if getattr(cfg, "encoded_state_unit_var", False):
            dim = int(getattr(cfg, "encoded_state_dim", 0) or 0)
            if not cfg.input_encoded_state or dim <= 0:
                raise ValueError("encoded_state_unit_var needs input_encoded_state "
                                 "and encoded_state_dim (set from the encoder)")
            # The slice from the one layout definition; channels before xi do
            # not depend on the view's width. With xi last (B9/B12,
            # AgentConfig.encoded_state_last) the view comes before it, so
            # the slice is the last `dim` columns of the input.
            if getattr(cfg, "encoded_state_last", False):
                start = int(input_dim) - dim
            else:
                start = 0
                for spec in channels.channel_specs(cfg, dim):
                    if spec.name == "encoded_state":
                        break
                    start += spec.width
            self._xi_slice = (start, start + dim)
            self.register_buffer("encoded_state_scale", torch.ones(dim))
        # B23: the grid code at unit variance (AgentConfig.grid_code_unit_var,
        # policy/grid_scale.py), held like xi's scale. Absent otherwise, so
        # every other state_dict is unchanged.
        self._grid_slice = None
        if getattr(cfg, "grid_code_unit_var", False):
            gdim = int(getattr(cfg, "grid_code_dim", 0) or 0)
            if not getattr(cfg, "input_grid_code", False) or gdim <= 0:
                raise ValueError("grid_code_unit_var needs input_grid_code and "
                                 "grid_code_dim (set from the scaffold's lambdas)")
            self._grid_slice = channel_slice(cfg, int(input_dim), "grid_code")
            if self._grid_slice[1] - self._grid_slice[0] != gdim:
                raise ValueError(f"the grid_code channel is {self._grid_slice}, "
                                 f"not {gdim} wide")
            self.register_buffer("grid_code_scale", torch.ones(gdim))

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> tuple:
        """Forward pass.

        x: (B, T, input_dim)
        h: (num_layers, B, hidden_size) or None
        return_features: if True, also return the RNN features so a caller can
            apply supervised losses with trunk gradient detached
            (e.g. BCE on store head that shouldn't backprop through the RNN).

        Returns (move_dist, store_dist, values, h_next) or, with
        return_features=True, (move_dist, store_dist, values, h_next, features).
        """
        x = scale_inputs(self, x)
        features, h_next = self.rnn(x, h)  # (B, T, hidden)
        if self.head_mlp is not None:
            # The step's own input rides along, so the MLP compares the
            # current grid code with whatever the trunk holds.
            features = self.head_mlp(torch.cat([features, x], dim=-1))

        # Movement distribution
        if self.cfg.movement_mode == "discrete":
            logits = self.movement_head(features)  # (B, T, 4)
            move_dist = Categorical(logits=logits)
        elif self.polar_head is not None:
            # movement_mean's output is a DIRECTION here; its magnitude is
            # discarded by atan2, so the speed range is enforced by the Beta
            # rather than by any squash.
            move_dist = self.polar_head(features, self.movement_mean(features))
        else:
            mean = self.movement_mean(features)  # (B, T, 2)
            if getattr(self.cfg, "action_squash", False):
                mean = squash_mean(mean, *self.action_bounds)
            std = movement_std(self.cfg, features, mean,
                               self.movement_log_std, self.movement_log_std_head)
            move_dist = Normal(mean, std)

        # Store distribution
        store_logits = self.store_head(features).squeeze(-1)  # (B, T)
        store_dist = Bernoulli(logits=store_logits)

        # Value
        values = self.value_head(features).squeeze(-1)  # (B, T)

        if return_features:
            return move_dist, store_dist, values, h_next, features
        return move_dist, store_dist, values, h_next

    def store_logits_from(self, features: torch.Tensor) -> torch.Tensor:
        """Recompute store logits from arbitrary features tensor.

        Used to route BCE through ``features.detach()`` so its gradient only
        updates the store_head Linear's own weights — the trunk-pollution fix
        that runs 2/8/10 in Phase 1 lacked.
        """
        return self.store_head(features).squeeze(-1)

    def visited_logits(self, features):
        """(B, T, 8) logits for 'have I already visited that cell?'.

        Auxiliary only -- read by the PPO update, never by the policy
        or by any evaluator. Its job is to shape `features`.
        """
        if self.visited_head is None:
            return None
        return self.visited_head(features)

    @torch.no_grad()
    def get_action_and_value(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
        deterministic: bool = False,
        move_action_override: torch.Tensor | None = None,
        move_override_mask: torch.Tensor | None = None,
        action_temperature: float = 1.0,
    ) -> dict:
        """Single-step action selection for rollout collection.

        x: (B, 1, input_dim)

        Optional teacher forcing on the movement action:
            move_action_override: (B, 1) long for discrete, (B, 1, 2) float for continuous.
            move_override_mask:   (B,) bool — envs where the override should replace the sample.
        When the mask is True for env b, move_action[b] is set to move_action_override[b] and
        its log_prob is re-scored under the current policy so PPO's importance ratio is
        well-defined for the action that was actually executed.

        Returns dict with: move_action, store_action, move_log_prob,
                           store_log_prob, value, h_next
        """
        move_dist, store_dist, values, h_next = self.forward(x, h)

        # Scale movement distribution std by action_temperature for sampling.
        # Default 1.0 = no change. Used to do "low-noise stochastic" eval.
        # Continuous-only — discrete movement uses categorical, no σ to scale.
        if (action_temperature != 1.0
                and self.cfg.movement_mode == "continuous"):
            if isinstance(move_dist, Normal):
                scaled_std = move_dist.scale * float(action_temperature)
                scaled_std = scaled_std.clamp_min(1e-8)
                move_dist = Normal(move_dist.mean, scaled_std)
            else:
                # Polar: sigma has no single counterpart, so both spreads are
                # scaled by t (kappa -> kappa/t^2, (nu+1) -> (nu+1)/t^2).
                move_dist = move_dist.with_temperature(float(action_temperature))

        if deterministic:
            if self.cfg.movement_mode == "discrete":
                move_action = move_dist.probs.argmax(-1)  # (B, 1)
            else:
                move_action = move_dist.mean  # (B, 1, 2)
            store_action = (store_dist.probs > 0.5).float()  # (B, 1)
        else:
            move_action = move_dist.sample()  # (B, 1) or (B, 1, 2)
            store_action = store_dist.sample()  # (B, 1)

        if move_action_override is not None and move_override_mask is not None:
            if self.cfg.movement_mode == "discrete":
                # move_action: (B, 1) long; override: (B, 1) long; mask: (B,) bool
                move_action = torch.where(
                    move_override_mask.unsqueeze(-1),
                    move_action_override.to(move_action.dtype),
                    move_action,
                )
            else:
                # move_action: (B, 1, 2) float; override: (B, 1, 2) float; mask: (B,) bool
                move_action = torch.where(
                    move_override_mask.view(-1, 1, 1),
                    move_action_override.to(move_action.dtype),
                    move_action,
                )

        move_log_prob = move_dist.log_prob(move_action)
        if self.cfg.movement_mode == "continuous":
            move_log_prob = move_log_prob.sum(-1)  # sum over action dims
        store_log_prob = store_dist.log_prob(store_action)

        return {
            "move_mean": move_dist.mean.detach() if hasattr(move_dist, "mean") else None,
            "move_std": move_dist.stddev.detach() if hasattr(move_dist, "stddev") else None,
            # Polar only. The probe cannot derive directional spread from
            # move_std the Cartesian way: under polar `stddev` is (radial,
            # tangential) and sigma/||mu|| is not the circular sd. Handing it
            # kappa directly is what keeps the ang_* columns meaning the same
            # thing across both parameterizations.
            "move_kappa": (move_dist.kappa.detach()
                           if hasattr(move_dist, "kappa") else None),
            "move_action": move_action.squeeze(1),           # (B,) or (B, 2)
            "store_action": store_action.squeeze(1),          # (B,)
            "move_log_prob": move_log_prob.squeeze(1),        # (B,)
            "store_log_prob": store_log_prob.squeeze(1),      # (B,)
            "value": values.squeeze(1),                       # (B,)
            "h_next": h_next,
        }
