"""Which model a run id names, and how Figure 6 draws it (plan §4, Figure 6).

Every protocol run id starts with its training id,
``{thread}-{model part}-{arm}-s{seed}``. ``classify`` reads the model part
and the arm and returns an ``Entry``: the model family, the variant (the
continual-learning method for the in-weights and meta-learned agents; main,
aided, PPO or pilot for the in-context agent), the pretraining an in-weights
test started from (``pre`` native, ``ahc`` Agent-HaSH's controller), the arm,
and the color, line style and marker the figure uses.

Colors (plan §4). Agent-HaSH is black. Each continual-learning family (the
method: naive, EWC, SI, ...) has its own hue, and so do the meta-learned
in-weights agent and the in-context agent. The three models that appear in
every main panel beside Agent-HaSH (the best in-weights agent, the
meta-learned agent and the in-context agent) take the first three slots of
the dataviz reference palette (blue, orange, aqua): the only three slots
that stay apart in every pair under colorblind simulation (worst pair OKLab
dE 12.6, normal vision 23.0, light mode). Blue goes to ER, the best
in-weights agent by the rule as of 12-08; a color follows the method, not
its rank, so if the rule picks another method the main panels show that
method's hue. Panel B's other methods take slots 4 to 8 and four muted
extras, and carry a second code (the marker) and a legend, so identity
never rests on hue alone.

Line style and fill follow the ablation ladder (plan §2.1): view only is
solid or filled, xi dashed or open, and the grid code dotted or half filled
(the wave 2 arm, ``grid``, is registered now so that its runs draw without a
code change). Markers: circle for cloning, triangle for PPO, square for the
methods given the arena's identity, diamond for the in-context agent's aided
arm, downward triangle for a meta-learned agent tested with the best
in-weights method instead of plain steps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .. import store

INK = "#191919"

# The dataviz reference palette's light-mode slots, in its order.
SLOT = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600", 5: "#ee7fac",
        6: "#008a17", 7: "#6a4ce2", 8: "#ec4647"}

MODEL_COLORS = {"agenthash": INK, "ictx": SLOT[2], "meta": SLOT[3]}

# One hue per continual-learning family. PPO versions share their cloning
# method's hue and differ by marker.
METHOD_COLORS = {
    "er": SLOT[1],
    "naive": SLOT[4],
    "ewc": SLOT[5],
    "si": SLOT[6],
    "clear": SLOT[7],
    "derpp": SLOT[8],
    "lwf": "#8a8985",
    "xdg": "#9c6b3c",
    "xdgsi": "#4f7f8a",
    "multihead": "#a39a3a",
}

# Methods given the arena's identity at test (runbook D3, and Jack's 12-08
# decision in runbook §0.4, row 12-07: plain XdG applies the current arena's
# mask by its index too). Panel B marks them; none can be the best
# in-weights agent.
GIVEN_ARENA_ID = frozenset({"xdg", "xdgsi", "multihead"})

# The in-weights methods panel B expects (runbook §4.2): every cloning
# method of grid v2 and PPO for naive and EWC.
CLONING_METHODS = ("naive", "ewc", "si", "xdg", "xdgsi", "er", "derpp", "clear",
                   "lwf", "multihead")
PPO_METHODS = ("ppo-naive", "ppo-ewc")
IW_METHODS = CLONING_METHODS + PPO_METHODS

# Oracle-label mode of an in-weights test (runbook §0.4 decision 3, as
# changed on 12-10): the agents get oracle labels only after their own first
# find. The current runs carry no label token and got labels from the first
# episode. B25 (pm-B25-labels) reruns panel B's cloning sets in the
# after-find mode under ids not fixed yet. This mapping, from the label token
# in a test's model part (one or more "-" separated segments, anywhere after
# "iw-" or "meta-") to the mode, is the one place those ids enter: add their
# token (say "af": AFTER_FIND) and they draw as their own entries, keyed
# apart from the current runs. "" is a model part with no token.
FIRST_EPISODE, AFTER_FIND = "", "after_find"
LABEL_MODES = {"": FIRST_EPISODE}
LABEL_TEXT = {FIRST_EPISODE: "labels from the first episode",
              AFTER_FIND: "labels after its own first find"}

# Arms in ladder order; ``grid`` is the wave 2 grid-code arm, not yet in the
# contract.
ARMS = ("noxi", "xi", "grid", "xi-aided", "grid-aided")
ARM_STYLE = {
    "noxi": {"linestyle": "-", "fill": "full"},
    "xi": {"linestyle": (0, (4, 2)), "fill": "none"},
    "grid": {"linestyle": (0, (1, 1.5)), "fill": "left"},
    "xi-aided": {"linestyle": (0, (4, 2)), "fill": "none"},
    "grid-aided": {"linestyle": (0, (1, 1.5)), "fill": "left"},
}
ARM_LABEL = {"noxi": "view only", "xi": "with xi", "grid": "with grid code",
             "xi-aided": "with xi, aided", "grid-aided": "with grid code, aided"}

METHOD_LABEL = {
    "naive": "naive", "ewc": "EWC", "si": "SI", "xdg": "XdG", "xdgsi": "XdG + SI",
    "er": "ER", "derpp": "DER++", "clear": "CLEAR", "lwf": "LwF",
    "multihead": "multi-head", "ppo-naive": "PPO naive", "ppo-ewc": "PPO EWC",
}

# Training seeds and protocol seeds each family is run with (plan §2.6, §6):
# Agent-HaSH three seeds, the in-context and meta-learned agents two, the
# in-weights agents one pretraining; 8 protocol seeds, 4 per meta-training
# seed.
EXPECTED_SEEDS = {
    "agenthash": ((42, 43, 44), tuple(range(8))),
    "iw": ((42,), tuple(range(8))),
    "meta": ((42, 43), tuple(range(4))),
    "ictx": ((42, 43), tuple(range(8))),
}

# Families whose error bars run over protocol seeds, since all their runs
# come from one pretraining (plan §2.6); the others run over training seeds,
# each the mean of its protocol seeds.
ERROR_OVER_PROTOCOL_SEEDS = frozenset({"iw"})


@dataclass(frozen=True)
class Entry:
    """One model and arm as the figure draws it."""
    family: str             # agenthash, iw, meta, ictx
    variant: str            # method (iw, meta); main, aided, ppo, pilot, ppo-tune (ictx); "" (agenthash)
    arm: str
    pretraining: str = ""   # pre or ahc (iw, meta)
    width: int | None = None  # the in-context agent's GRU width
    labels: str = FIRST_EPISODE  # oracle-label mode (iw, meta); the current runs' mode is ""

    @property
    def key(self) -> str:
        # The first-episode mode adds nothing, so the current runs keep their keys.
        parts = [self.family, self.variant, self.pretraining, self.labels,
                 f"gru{self.width}" if self.width else "", self.arm]
        return ":".join(p for p in parts if p)

    @property
    def cloning(self) -> bool:
        """An in-weights agent trained by behaviour cloning on oracle labels."""
        return self.family == "iw" and self.variant in CLONING_METHODS

    @property
    def labels_text(self) -> str:
        """The oracle-label mode in words: every cloning in-weights agent, and
        any test in the after-find mode; "" for the rest."""
        if self.cloning or self.labels != FIRST_EPISODE:
            return LABEL_TEXT.get(self.labels, self.labels)
        return ""

    @property
    def method(self) -> str | None:
        return self.variant if self.family in ("iw", "meta") else None

    @property
    def color(self) -> str:
        if self.family == "iw":
            return METHOD_COLORS.get(self.variant.removeprefix("ppo-"), "#8a8985")
        return MODEL_COLORS.get(self.family, "#8a8985")

    @property
    def linestyle(self):
        return ARM_STYLE.get(self.arm, ARM_STYLE["noxi"])["linestyle"]

    @property
    def fill(self) -> str:
        return ARM_STYLE.get(self.arm, ARM_STYLE["noxi"])["fill"]

    @property
    def marker(self) -> str:
        if self.family == "iw":
            if self.variant.startswith("ppo-"):
                return "^"
            return "s" if self.variant in GIVEN_ARENA_ID else "o"
        if self.family == "ictx":
            return {"aided": "D", "ppo": "^"}.get(self.variant, "o")
        if self.family == "meta":
            return "o" if self.variant == "naive" else "v"
        return "o"

    @property
    def given_arena_id(self) -> bool:
        return self.family == "iw" and self.variant in GIVEN_ARENA_ID

    @property
    def model_label(self) -> str:
        """The model without its arm."""
        if self.family == "agenthash":
            return "Agent-HaSH"
        if self.family == "iw":
            name = METHOD_LABEL.get(self.variant, self.variant)
            return name if self.pretraining == "pre" else f"{name} (from Agent-HaSH)"
        if self.family == "meta":
            how = ("plain steps" if self.variant == "naive"
                   else METHOD_LABEL.get(self.variant, self.variant))
            return f"meta-learned ({how})"
        # Plan §2.5: the aided arm is reported as "given storage supervision".
        return {"main": "in-context", "aided": "in-context, given storage supervision",
                "ppo": "in-context, PPO", "pilot": f"in-context pilot {self.width}",
                "ppo-tune": "in-context PPO tuning"}.get(self.variant, "in-context")

    @property
    def label(self) -> str:
        if self.family == "agenthash" or self.arm in ("xi-aided", "grid-aided"):
            return self.model_label
        out = f"{self.model_label}, {ARM_LABEL.get(self.arm, self.arm)}"
        return f"{out}, {self.labels_text}" if self.labels_text else out


# A rerun suffix (``gru512r2``) maps to the same entry as ``gru512``;
# ``one_training_each`` refuses a store that holds both for one seed.
_ICTX = re.compile(rf"^ictx-gru(?P<w>[0-9]+)(?:r[0-9]+)?"
                   rf"(?P<rest>-pilot|-ppo|-ppo-(?:{store.PPO_TUNING_CONFIG})|-dpre)?$")
_IW = re.compile(r"^iw-(?P<method>[a-z0-9]+(?:-[a-z0-9]+)*)-(?P<pt>pre|ahc)$")
_META = re.compile(r"^meta-(?P<method>[a-z0-9]+(?:-[a-z0-9]+)*)-(?P<pt>pre)$")


def label_mode(model: str) -> tuple[str, str]:
    """(the model part without its label token, the label mode), by
    ``LABEL_MODES``. Only the segments after the family ("iw-", "meta-")
    are searched, longest token first."""
    head, _, rest = model.partition("-")
    segs = rest.split("-")
    for token in sorted((t for t in LABEL_MODES if t), key=lambda t: -len(t.split("-"))):
        t = token.split("-")
        for i in range(len(segs) - len(t) + 1):
            if segs[i:i + len(t)] == t:
                return "-".join([head] + segs[:i] + segs[i + len(t):]), LABEL_MODES[token]
    return model, LABEL_MODES[""]


def classify(training_id: str) -> Entry | None:
    """The entry a training id (or a protocol run id) names, or None for one
    the figure does not draw (a training itself, a decode pretraining, an
    unknown model part or an id that fits no grammar)."""
    try:
        rid = store.parse_run_id(training_id)
    except store.StoreError:
        return None
    model, arm = rid.model, rid.arm
    if model == "agenthash":
        return Entry("agenthash", "", arm)
    if model.startswith(("iw-", "meta-")):
        bare, labels = label_mode(model)
        m = _IW.match(bare)
        if m:
            return Entry("iw", m["method"], arm, m["pt"], labels=labels)
        m = _META.match(bare)
        if m:
            return Entry("meta", m["method"], arm, m["pt"], labels=labels)
    m = _ICTX.match(model)
    if m:
        rest = m["rest"] or ""
        if rest == "-dpre":
            return None
        if rest == "-pilot":
            variant = "pilot"
        elif rest == "-ppo":
            variant = "ppo"
        elif rest.startswith("-ppo-"):
            variant = "ppo-tune"
        elif arm in ("xi-aided", "grid-aided"):
            variant = "aided"
        else:
            variant = "main"
        return Entry("ictx", variant, arm, width=int(m["w"]))
    return None


def one_training_each(pairs) -> None:
    """Refuse two training ids that the registry maps to one model, arm and
    training seed (for example ``gru512`` and its rerun ``gru512r2``), which
    the figure would otherwise pool as one model. ``pairs``: (training id,
    entry key, seed) for every run."""
    seen: dict[tuple[str, int], set[str]] = {}
    for tid, key, seed in pairs:
        seen.setdefault((key, int(seed)), set()).add(tid)
    bad = {k: sorted(v) for k, v in seen.items() if len(v) > 1}
    if bad:
        raise ValueError(
            "several trainings map to one model, arm and training seed, so the figure "
            "would pool them: " + "; ".join(f"{k} s{s}: {v}" for (k, s), v in sorted(bad.items()))
            + "; name the one to draw in the registry before rendering")
