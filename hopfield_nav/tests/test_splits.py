"""Tests for the env generator: domains, separation, and the split entry points.

The properties worth pinning here are the ones that make a split *mean*
something. A generator that quietly returns overlapping envs, or that produces
different envs on a second invocation, would look fine at every call site and be
wrong everywhere downstream.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from hopfield_nav.config import EnvConfig, VectorHashConfig
from hopfield_nav.world import domains as dom
from hopfield_nav.world import generate as gen
from hopfield_nav.world.env import GridEnv
from hopfield_nav.world.scaffold import VectorHash
from hopfield_nav.world.spec import EnvSpec, GeneratedSplit, TraitDomains

LAMBDAS = [3, 4, 5]          # Npos = 60, small enough to build per session
SIZE = 6
OBS = 12


@pytest.fixture(scope="module")
def field():
    vh = VectorHash(VectorHashConfig(lambdas=LAMBDAS, static_vectorhash=True))
    vh.build_scaffold()
    torch.manual_seed(0)
    enc = torch.nn.Linear(vh.Ng, 16)
    enc.eval()
    vh.precompute_encoded_phi(enc, 0.25, device="cpu")
    return vh


@pytest.fixture
def env_cfg():
    return EnvConfig(size=SIZE, observation_size=OBS)


@pytest.fixture
def domains():
    return TraitDomains(place=dom.Anywhere(), wall=dom.SeedRange(0, 100_000),
                        goal=dom.AnyCells(), size=dom.Sizes((SIZE,)))


# ---------------------------------------------------------------------------
# Deterministic seeding
# ---------------------------------------------------------------------------

def test_stable_hash_is_stable_across_processes():
    """The one that catches an accidental `hash()`.

    Python salts `hash()` per interpreter run, so a generator seeded from it
    would silently produce a different world on every launch -- and would pass
    any single-process test.
    """
    here = dom.stable_hash("place", 7, "train")
    out = subprocess.run(
        [sys.executable, "-c",
         "from hopfield_nav.world.domains import stable_hash;"
         "print(stable_hash('place', 7, 'train'))"],
        capture_output=True, text=True, check=True,
        env={"PYTHONHASHSEED": "1", "PATH": "/usr/bin:/bin",
             "HOME": "/tmp", "PYTHONPATH": "."},
    )
    assert int(out.stdout.strip()) == here


def test_trait_streams_are_independent():
    """Changing one trait's tick must not move another trait's draws."""
    a = dom.trait_rng(5, "place", tick=0).randint(0, 10_000, size=8)
    b = dom.trait_rng(5, "place", tick=0).randint(0, 10_000, size=8)
    assert np.array_equal(a, b)
    # A different tick on `goal` leaves `place` alone -- streams are derived per
    # key, not advanced from a shared one.
    c = dom.trait_rng(5, "place", tick=0).randint(0, 10_000, size=8)
    dom.trait_rng(5, "goal", tick=3).randint(0, 10_000, size=8)
    assert np.array_equal(a, c)
    assert not np.array_equal(a, dom.trait_rng(5, "place", tick=1)
                              .randint(0, 10_000, size=8))


# ---------------------------------------------------------------------------
# Domains
# ---------------------------------------------------------------------------

def test_goal_complement_is_an_involution():
    for d in (dom.Ring(1), dom.Interior(2), dom.Cells(frozenset({(0, 0), (1, 1)}))):
        assert d.complement().complement() == d


def test_ring_and_interior_partition_the_arena():
    ring, interior = dom.Ring(1).cells(SIZE), dom.Interior(1).cells(SIZE)
    assert ring | interior == frozenset((x, y) for x in range(SIZE)
                                        for y in range(SIZE))
    assert not (ring & interior)


@pytest.mark.parametrize("domain, why", [
    (dom.Anywhere(), "whole scaffold"),
    (dom.AnyCells(), "every cell"),
    (dom.SeedRange(0, 10), "wall patterns"),
    (dom.Sizes((20,)), "env size"),
])
def test_unbounded_domains_refuse_to_complement(domain, why):
    """OOD is only meaningful where the universe is bounded.

    Asking for place-OOD on a model trained everywhere, or wall-OOD at all, has
    to fail where the mistake is rather than yield a silently empty set.
    """
    with pytest.raises(ValueError):
        domain.complement()


def test_quadrant_complement_needs_a_size():
    with pytest.raises(ValueError, match="arena size"):
        dom.Quadrant(0).complement()
    assert dom.complement_for(dom.Quadrant(0), SIZE).cells(SIZE) == (
        frozenset((x, y) for x in range(SIZE) for y in range(SIZE))
        - dom.Quadrant(0).cells(SIZE))


def test_rect_contains_the_footprint_not_just_the_corner():
    """`Rect` means the env fits inside, which is what "place envs here" means."""
    r = dom.Rect(10, 10, 20, 20)
    assert r.contains((10, 10), size=SIZE, Npos=60)
    assert r.contains((24, 24), size=SIZE, Npos=60)       # 24+6 == 30, just fits
    assert not r.contains((25, 25), size=SIZE, Npos=60)   # would poke out


def test_domain_json_round_trip():
    for d in (dom.Anywhere(), dom.Rect(1, 2, 3, 4),
              dom.Rect(1, 2, 30, 40).complement(5), dom.AnyCells(),
              dom.Ring(2), dom.Interior(1), dom.Quadrant(3),
              dom.Cells(frozenset({(1, 2)})), dom.SeedRange(0, 9),
              dom.Sizes((6, 8))):
        assert dom.from_json(json.loads(json.dumps(d.to_json()))) == d


# ---------------------------------------------------------------------------
# Wall bits -- the structural claim from EVAL_SPLITS_DESIGN §1.7
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [4, 6, 8])
def test_south_wall_is_perceptually_dead_under_fixed_heading(size):
    """With the cone pinned North, no ray can ever hit wall 2.

    Every ray has dy = cos(theta) >= 0.5 > 0 at +/-60 deg, so a Hamming distance
    over all 4*size bits would count size silent no-ops -- a quarter of the
    "identity" of an env that nothing can observe.
    """
    live = np.array(gen.live_wall_bits(size, OBS, False), dtype=bool)
    assert live.shape == (4, size)
    assert live[2].sum() == 0, "South wall should contribute no live bits"
    for w in (0, 1, 3):
        assert live[w].all(), f"wall {w} has dead bits: {live[w]}"
    assert live.sum() == 3 * size


@pytest.mark.parametrize("size", [4, 6, 8])
def test_egocentric_heading_makes_every_wall_live(size):
    """Once the cone turns with the agent, the South wall is observable.

    Env identity goes from 3*size bits to the full 4*size. That can only *raise*
    the Hamming distance between two envs, so a split that was separated under
    the fixed-heading count stays separated under this one -- which is why the
    change needs no re-derivation of margins.
    """
    live = np.array(gen.live_wall_bits(size, OBS, True), dtype=bool)
    assert live.shape == (4, size)
    assert live.all(), f"dead bits under egocentric heading: {live}"
    assert live.sum() == 4 * size

    fixed = np.array(gen.live_wall_bits(size, OBS, False), dtype=bool)
    assert (live >= fixed).all(), "egocentric must not kill a bit fixed could see"


def test_wall_hamming_counts_live_bits_only():
    for ego, cap in ((False, 3 * SIZE), (True, 4 * SIZE)):
        d = gen.wall_hamming(1, 2, SIZE, OBS, ego)
        assert 0 <= d <= cap
        assert gen.wall_hamming(7, 7, SIZE, OBS, ego) == 0

    # Turning the cone can only reveal differences, never hide them.
    assert (gen.wall_hamming(1, 2, SIZE, OBS, True)
            >= gen.wall_hamming(1, 2, SIZE, OBS, False))


def test_wall_code_matches_what_the_env_builds():
    """wall_code_for must reproduce GridEnv's first RNG draw exactly."""
    env = GridEnv(size=SIZE, observation_size=OBS, seed=1234)
    assert np.array_equal(gen.wall_code_for(1234, SIZE), env._wall_code)


# ---------------------------------------------------------------------------
# Toroidal separation
# ---------------------------------------------------------------------------

def test_gap_is_negative_when_footprints_overlap():
    assert gen.toroidal_gap((0, 0), 6, (0, 0), 6, 60) < 0
    assert gen.toroidal_gap((0, 0), 6, (3, 3), 6, 60) < 0


def test_gap_separates_on_a_single_axis():
    """Boxes far apart in x are separated however they line up in y."""
    assert gen.toroidal_gap((0, 0), 6, (20, 0), 6, 60) == 14


def test_gap_wraps_at_the_seam():
    """The scaffold is a torus: x~0 and x~Npos-1 are the same coordinate.

    A flat check calls the measured worst case -- (1715,987) vs (4,989) at
    cos +0.972 -- 1711 cells apart. This is the check that catches that.
    """
    period = 60
    near = gen.toroidal_gap((58, 0), 2, (0, 0), 2, period)
    assert near == 0, f"seam-adjacent envs should touch, got gap {near}"
    assert gen.toroidal_gap((55, 0), 2, (0, 0), 2, period) == 3


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_generate_split_is_deterministic(field, env_cfg, domains):
    a = gen.generate_split(field, env_cfg, domains, 4, 2, seed=3, margin=6)
    b = gen.generate_split(field, env_cfg, domains, 4, 2, seed=3, margin=6)
    assert a.train == b.train and a.base_val == b.base_val


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_split_separates_on_every_trait(field, env_cfg, domains, seed):
    split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=seed, margin=6)
    gen.verify_split(split, env_cfg)          # raises on any violation
    train_goals = {t.goal for t in split.train}
    train_offs = {t.offset for t in split.train}
    train_seeds = {t.wall_seed for t in split.train}
    for v in split.base_val:
        assert v.goal not in train_goals
        assert v.offset not in train_offs
        assert v.wall_seed not in train_seeds
        for t in split.train:
            assert gen.toroidal_gap(v.offset, v.size, t.offset, t.size,
                                    split.period) >= split.margin


def test_capacity_error_names_the_knob(field, env_cfg):
    """A region too small must fail fast, not spin in rejection sampling."""
    tight = TraitDomains(place=dom.Rect(0, 0, 12, 12), wall=dom.SeedRange(0, 1000),
                         goal=dom.AnyCells(), size=dom.Sizes((SIZE,)))
    with pytest.raises(ValueError, match="lower the margin|holds"):
        gen.generate_split(field, env_cfg, tight, n_train=20, n_val=8,
                           seed=0, margin=20)


def test_goal_partition_when_refresh_is_on(field, env_cfg, domains):
    """Refresh would exhaust the grid, so the train cell set is capped up front."""
    split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=0,
                               margin=6, refresh_goal=True, val_frac=0.25)
    all_cells = dom.AnyCells().cells(SIZE)
    assert split.goal_cells_train | split.goal_cells_val == all_cells
    assert not (split.goal_cells_train & split.goal_cells_val)
    assert len(split.goal_cells_val) == round(0.25 * len(all_cells))


def test_goal_val_is_the_complement_when_refresh_is_off(field, env_cfg, domains):
    split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=0, margin=6)
    assert not (split.goal_cells_train & split.goal_cells_val)
    for v in split.base_val:
        assert v.goal in split.goal_cells_val


def test_spec_round_trip_rebuilds_identical_envs(field, env_cfg, domains):
    """Equal seeds is not enough -- the wall *arrays* must match."""
    split = gen.generate_split(field, env_cfg, domains, 3, 2, seed=11, margin=6)
    rebuilt = GeneratedSplit.from_json(json.loads(json.dumps(split.to_json())))
    assert rebuilt.train == split.train
    assert rebuilt.goal_cells_val == split.goal_cells_val
    a = gen.build_envs(split.base_val, env_cfg, "discrete")
    b = gen.build_envs(rebuilt.base_val, env_cfg, "discrete")
    for ea, eb, spec in zip(a, b, split.base_val):
        assert np.array_equal(ea._wall_code, eb._wall_code)
        assert np.array_equal(ea._codebook, eb._codebook)
        assert ea.goal_location == eb.goal_location == spec.goal


def test_build_envs_applies_the_spec_goal(field, env_cfg, domains):
    split = gen.generate_split(field, env_cfg, domains, 3, 2, seed=2, margin=6)
    for env, spec in zip(gen.build_envs(split.train, env_cfg, "discrete"),
                         split.train):
        assert env.goal_location == spec.goal
        assert env.size == spec.size


def test_set_goal_rejects_out_of_bounds():
    env = GridEnv(size=SIZE, observation_size=OBS, seed=0)
    with pytest.raises(ValueError, match="out of bounds"):
        env.set_goal((SIZE, 0))


# ---------------------------------------------------------------------------
# derive_margin
# ---------------------------------------------------------------------------

class _SyntheticField:
    """A field whose embedding decorrelates at a known length.

    Random Fourier features with Gaussian frequencies of scale ``1/length``, so
    cosine similarity follows ``exp(-d^2 / 2 length^2)`` -- a field that actually
    decorrelates, unlike a sum of fixed cosines, which stays quasi-periodic
    forever and would make this test assert on the wrong thing.
    """

    def __init__(self, Npos=200, length=20, dim=512, seed=0):
        self.Npos, self.lambdas = Npos, [Npos]
        rng = np.random.RandomState(seed)
        w = rng.standard_normal((2, dim)).astype(np.float32) / float(length)
        b = rng.uniform(0, 2 * np.pi, size=dim).astype(np.float32)
        xs, ys = np.meshgrid(np.arange(Npos), np.arange(Npos), indexing="ij")
        coords = np.stack([xs, ys], -1).astype(np.float32)
        self.encoded_Phi = np.cos(coords @ w + b).astype(np.float32)


@pytest.mark.parametrize("length, lo, hi", [(10, 10, 60), (25, 30, 140)])
def test_derive_margin_tracks_the_correlation_length(length, lo, hi):
    """A longer correlation length must yield a larger margin."""
    f = _SyntheticField(length=length)
    m = gen.derive_margin(f, np.random.RandomState(0), quantile=0.99,
                          threshold=0.15, n_pairs=1024)
    assert lo <= m <= hi, f"length={length} gave margin {m}"


def test_derive_margin_raises_when_the_field_never_decorrelates():
    """fwhm_ratio=0.5 plateaus around +0.12; a hardcoded margin would hide it."""
    f = _SyntheticField(length=10_000)      # correlated everywhere
    with pytest.raises(RuntimeError, match="does not decorrelate"):
        gen.derive_margin(f, np.random.RandomState(0), n_pairs=256)


# ---------------------------------------------------------------------------
# make_val_set
# ---------------------------------------------------------------------------

def test_same_level_reuses_training_values(field, env_cfg, domains):
    split = gen.generate_split(field, env_cfg, domains, 6, 2, seed=4, margin=6)
    vs = gen.make_val_set(split, 4, {"place": "same", "wall": "same",
                                     "goal": "same"}, seed=9)
    assert {v.offset for v in vs} <= split.used_offsets()
    assert {v.wall_seed for v in vs} <= split.used["wall"]
    assert {v.goal for v in vs} <= split.used["goal"]


def test_held_out_level_avoids_everything_training_used(field, env_cfg, domains):
    split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=5, margin=6)
    vs = gen.make_val_set(split, 3, {"place": "held_out", "wall": "held_out",
                                     "goal": "held_out"}, seed=9)
    for v in vs:
        assert v.wall_seed not in split.used["wall"]
        assert v.goal not in split.used["goal"]
        for o, s in split.used_boxes():
            assert gen.toroidal_gap(v.offset, v.size, o, s,
                                    split.period) >= split.margin


def test_mix_and_match_is_per_trait(field, env_cfg, domains):
    """'train scaffold locations, val goals and patterns' -- the isolation case."""
    split = gen.generate_split(field, env_cfg, domains, 6, 2, seed=6, margin=6)
    vs = gen.make_val_set(split, 3, {"place": "same", "wall": "held_out",
                                     "goal": "held_out"}, seed=9)
    for v in vs:
        assert v.offset in split.used_offsets()
        assert v.wall_seed not in split.used["wall"]
        assert v.goal not in split.used["goal"]


def test_place_ood_lands_outside_the_declared_region(field, env_cfg):
    region = dom.Rect(0, 0, 30, 30)
    domains = TraitDomains(place=region, wall=dom.SeedRange(0, 100_000),
                           goal=dom.AnyCells(), size=dom.Sizes((SIZE,)))
    split = gen.generate_split(field, env_cfg, domains, 3, 2, seed=7, margin=4)
    for t in split.train:
        assert region.contains(t.offset, SIZE, field.Npos)
    vs = gen.make_val_set(split, 3, {"place": "ood", "wall": "held_out",
                                     "goal": "held_out"}, seed=9)
    for v in vs:
        assert not region.contains(v.offset, SIZE, field.Npos)


def test_goal_ood_uses_the_region_complement(field, env_cfg):
    domains = TraitDomains(place=dom.Anywhere(), wall=dom.SeedRange(0, 100_000),
                           goal=dom.Ring(1), size=dom.Sizes((SIZE,)))
    split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=8, margin=6)
    for t in split.train:
        assert t.goal in dom.Ring(1).cells(SIZE)
    vs = gen.make_val_set(split, 3, {"place": "held_out", "wall": "held_out",
                                     "goal": "ood"}, seed=9)
    interior = dom.Interior(1).cells(SIZE)
    for v in vs:
        assert v.goal in interior


def test_ood_on_an_unrestricted_trait_is_an_error(field, env_cfg, domains):
    split = gen.generate_split(field, env_cfg, domains, 3, 2, seed=0, margin=6)
    with pytest.raises(ValueError, match="nothing outside"):
        gen.make_val_set(split, 2, {"place": "ood"}, seed=1)
    with pytest.raises(ValueError, match="no bounded universe"):
        gen.make_val_set(split, 2, {"wall": "ood"}, seed=1)
    with pytest.raises(ValueError, match="only level 'same'"):
        gen.make_val_set(split, 2, {"size": "held_out"}, seed=1)


def test_size_ood_is_named_outright(field, env_cfg, domains):
    """Size has no bounded universe, so an OOD size is passed, not derived."""
    split = gen.generate_split(field, env_cfg, domains, 3, 2, seed=0, margin=6)
    vs = gen.make_val_set(split, 2, {"place": "held_out", "wall": "held_out",
                                     "goal": "held_out"}, seed=1, size=4)
    assert all(v.size == 4 for v in vs)
    for env in gen.build_envs(vs, env_cfg, "discrete"):
        assert env.size == 4


def test_unknown_level_is_rejected(field, env_cfg, domains):
    split = gen.generate_split(field, env_cfg, domains, 3, 2, seed=0, margin=6)
    with pytest.raises(ValueError, match="unknown level"):
        gen.make_val_set(split, 2, {"place": "novel"}, seed=1)


def _dense_same_split(field, env_cfg, domains):
    """A split whose training used a placement every 2 cells: place=same
    without spacing then draws overlapping envs (B24)."""
    import dataclasses
    split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=8, margin=6)
    boxes = {((x, y), SIZE) for x in range(0, field.Npos, 2) for y in range(0, field.Npos, 2)}
    return dataclasses.replace(split, used={**split.used, "place": boxes})


SAME_LEVELS = {"place": "same", "wall": "held_out", "goal": "held_out"}


def test_place_same_without_spacing_is_the_draw_it_always_was(field, env_cfg, domains):
    """B24: space_same is off by default and leaves the unspaced draw as it
    was: rng.choice over the sorted training placements."""
    split = _dense_same_split(field, env_cfg, domains)
    for seed in range(5):
        rng = dom.trait_rng(seed, "place", 0, role="val")
        used = sorted(split.used_offsets())
        want = [used[i] for i in rng.choice(len(used), 6, replace=False)]
        assert [v.offset for v in gen.make_val_set(split, 6, SAME_LEVELS, seed)] == want
        assert gen.make_val_set(split, 6, SAME_LEVELS, seed) == \
            gen.make_val_set(split, 6, SAME_LEVELS, seed, space_same=False)


def test_place_same_with_spacing_keeps_every_pair_a_margin_apart(field, env_cfg, domains):
    split = _dense_same_split(field, env_cfg, domains)
    used = split.used_offsets()
    close_unspaced = 0
    for seed in range(20):
        vs = gen.make_val_set(split, 4, SAME_LEVELS, seed, space_same=True)
        assert {v.offset for v in vs} <= used
        gaps = [gen.toroidal_gap(a.offset, a.size, b.offset, b.size, split.period)
                for i, a in enumerate(vs) for b in vs[i + 1:]]
        assert min(gaps) >= split.margin
        # Walls and goals are the unspaced draw's: their generators are apart.
        plain = gen.make_val_set(split, 4, SAME_LEVELS, seed)
        assert [(v.wall_seed, v.goal) for v in vs] == [(v.wall_seed, v.goal) for v in plain]
        close_unspaced += min(gen.toroidal_gap(a.offset, a.size, b.offset, b.size,
                                               split.period)
                              for i, a in enumerate(plain) for b in plain[i + 1:]) < split.margin
    assert close_unspaced > 0      # the option matters on this split
    # Deterministic, and held_out and ood ignore it.
    assert gen.make_val_set(split, 4, SAME_LEVELS, 3, space_same=True) == \
        gen.make_val_set(split, 4, SAME_LEVELS, 3, space_same=True)
    held = {"place": "held_out", "wall": "held_out", "goal": "held_out"}
    plain_split = gen.generate_split(field, env_cfg, domains, 4, 2, seed=8, margin=6)
    assert gen.make_val_set(plain_split, 2, held, 3, space_same=True) == \
        gen.make_val_set(plain_split, 2, held, 3)


def test_place_same_with_spacing_is_a_greedy_walk_in_a_drawn_order(field, env_cfg, domains):
    split = _dense_same_split(field, env_cfg, domains)
    used = sorted(split.used_offsets())
    rng = dom.trait_rng(5, "place", 0, role="val")
    taken = []
    for i in rng.permutation(len(used)):
        if all(gen.toroidal_gap(used[i], SIZE, t, SIZE, split.period) >= split.margin
               for t in taken):
            taken.append(used[i])
        if len(taken) == 4:
            break
    got = gen.make_val_set(split, 4, SAME_LEVELS, 5, space_same=True)
    assert [v.offset for v in got] == taken


def test_place_same_with_spacing_says_when_too_few_fit(field, env_cfg, domains):
    split = _dense_same_split(field, env_cfg, domains)
    # 6-cell envs 6 apart on a 60-cell torus: at most 5 per axis.
    with pytest.raises(ValueError, match="6 cells apart.*26 were asked for"):
        gen.make_val_set(split, 26, SAME_LEVELS, 1, space_same=True)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def test_diagnostics_report_but_do_not_gate(field, env_cfg, domains):
    """A high cosine must not change which envs come out.

    The split is derivable from coordinates alone; the cosine numbers are
    evidence about it, never an input to it.
    """
    a = gen.generate_split(field, env_cfg, domains, 4, 2, seed=12, margin=6,
                           diagnostics=True)
    b = gen.generate_split(field, env_cfg, domains, 4, 2, seed=12, margin=6,
                           diagnostics=False)
    assert a.train == b.train and a.base_val == b.base_val
    assert b.diagnostics == {}
    c = a.diagnostics["cosine"]
    assert len(c["per_env_max"]) == len(a.base_val)
    assert -1.0 <= c["max"] <= 1.0
    assert a.diagnostics["min_place_gap"] >= a.margin


# ---------------------------------------------------------------------------
# Dense packing -- the case unit tests with room to spare kept missing
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def wide_field():
    """Npos=132, big enough that a margin can actually bind."""
    vh = VectorHash(VectorHashConfig(lambdas=[11, 12], static_vectorhash=True))
    vh.build_scaffold()
    torch.manual_seed(0)
    enc = torch.nn.Linear(vh.Ng, 16)
    enc.eval()
    vh.precompute_encoded_phi(enc, 0.25, device="cpu")
    return vh


def test_dense_packing_still_places_everything(wide_field):
    """15 envs at margin 20 on Npos=132 -- most of the scaffold is excluded.

    Every placed env blocks a (size + 2*margin)^2 zone, so twelve of them cover
    27648 cells of a 17424-cell scaffold. Uniform rejection sampling cannot find
    the remaining slots; the lattice fallback has to.
    """
    env_cfg = EnvConfig(size=8, observation_size=OBS)
    domains = TraitDomains(dom.Anywhere(), dom.SeedRange(0, 10_000_000),
                           dom.AnyCells(), dom.Sizes((8,)))
    split = gen.generate_split(wide_field, env_cfg, domains, 12, 3,
                               seed=42, margin=20)
    assert len(split.train) == 12 and len(split.base_val) == 3
    gen.verify_split(split, env_cfg)


def test_lattice_slots_clear_the_torus_seam():
    """A lattice on a torus must not let its last slot touch its first.

    At Npos=132, pitch=41 the naive slots are 0/41/82/123 -- and 123 is 9 cells
    from 0, not 123. That single wrapped pair silently violates the spacing the
    lattice exists to guarantee.
    """
    naive = list(range(0, 125, 41))
    assert naive == [0, 41, 82, 123]
    assert gen.axis_separation(123, 8, 0, 8, 132) == 1      # the seam
    slots = gen._axis_slots(0, 124, 41, size=8, spacing=20, period=132)
    assert slots == [0, 41, 82]
    for a in slots:
        for b in slots:
            if a != b:
                assert gen.axis_separation(a, 8, b, 8, 132) >= 20


def test_lattice_jitter_room_is_bounded_by_the_wrap_gap():
    """Slack comes from the slots, not from the pitch -- they differ at the seam.

    `_axis_slots` drops trailing slots until the wrap clears, so the survivors
    are not evenly spaced: at Npos=15, pitch=10, the slots [0, 10] are 7 apart
    going up and **2** apart going round. Pitch-based slack licensed a jitter of
    2, which closes the wrap gap to 1.
    """
    assert gen._axis_slots(0, 12, 10, size=3, spacing=2, period=15) == [0, 10]
    # Going up: 10 - 0 - 3 = 7. Going round: 15 - 10 + 0 - 3 = 2, which binds.
    assert gen._axis_slack([0, 10], size=3, spacing=2, period=15, pitch=10) == 0
    # A straight run with real room still gets some.
    assert gen._axis_slack([0, 20, 40], size=3, spacing=2, period=200,
                           pitch=20) == 7


def test_lattice_places_everything_it_has_slots_for(wide_field):
    """A jittered env must not squeeze out a slot the lattice was counting on.

    Four slots, four envs, two fixed obstacles that all four clear. The jitter
    moved the first placements off-lattice, they blocked a later slot, and the
    fallback returned None -- reported as "no lattice of that pitch fits" when
    one plainly did. Only reachable with a non-empty `exclude`, which is to say
    only from a refresh: `generate_split` draws train and val in one call with
    nothing pre-placed.
    """
    obstacles = [((5, 5), 3), ((5, 10), 3)]
    placed = gen._lattice_places(
        dom.Anywhere(), np.random.RandomState(0), 4, size=3, Npos=15,
        period=15, exclude=obstacles, margin=2, self_margin=2)
    assert placed is not None and len(placed) == 4
    for i, a in enumerate(placed):
        for off, s in obstacles:
            assert gen.toroidal_gap(a, 3, off, s, 15) >= 2
        for b in placed[i + 1:]:
            assert gen.toroidal_gap(a, 3, b, 3, 15) >= 2


def test_held_out_val_is_disjoint_on_every_trait(wide_field):
    """The property the whole design exists for, stated once, at scale."""
    env_cfg = EnvConfig(size=8, observation_size=OBS)
    domains = TraitDomains(dom.Anywhere(), dom.SeedRange(0, 10_000_000),
                           dom.AnyCells(), dom.Sizes((8,)))
    split = gen.generate_split(wide_field, env_cfg, domains, 12, 3,
                               seed=42, margin=12)
    vs = gen.make_val_set(split, 5, {"place": "held_out", "wall": "held_out",
                                     "goal": "held_out"}, seed=99)
    assert not {v.wall_seed for v in vs} & split.used["wall"]
    assert not {v.offset for v in vs} & split.used_offsets()
    assert not {v.goal for v in vs} & split.used["goal"]
    for v in vs:
        for o, s in split.used_boxes():
            assert gen.toroidal_gap(v.offset, v.size, o, s,
                                    split.period) >= split.margin


def test_margin_spaces_every_pair(wide_field):
    """Margin is spacing, and it applies to all three pair types.

    train<->train, train<->val and val<->val all get the same clearance. The
    generated set must not be able to stack envs on one patch of scaffold just
    because they happen to be on the same side of the split.
    """
    env_cfg = EnvConfig(size=8, observation_size=OBS)
    domains = TraitDomains(dom.Anywhere(), dom.SeedRange(0, 10_000_000),
                           dom.AnyCells(), dom.Sizes((8,)))
    split = gen.generate_split(wide_field, env_cfg, domains, 8, 4,
                               seed=7, margin=12)
    everything = split.train + split.base_val
    for i, a in enumerate(everything):
        for b in everything[i + 1:]:
            assert gen.toroidal_gap(a.offset, a.size, b.offset, b.size,
                                    split.period) >= split.margin

    # ...and a set minted later is spaced internally too, not just from train.
    vs = gen.make_val_set(split, 4, {"place": "held_out", "wall": "held_out",
                                     "goal": "held_out"}, seed=3)
    for i, a in enumerate(vs):
        for b in vs[i + 1:]:
            assert gen.toroidal_gap(a.offset, a.size, b.offset, b.size,
                                    split.period) >= split.margin


# ---------------------------------------------------------------------------
# The mask: a second implementation of the separation predicate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("period, size, margin", [
    (35, 4, 5), (60, 6, 6), (60, 6, 0), (132, 8, 20), (132, 8, 12), (47, 3, 9),
])
def test_the_mask_agrees_with_the_predicate_it_replaces(period, size, margin):
    """Cell for cell, over the whole scaffold. Not a spot check.

    `legal_mask` is a rewrite of `toroidal_gap(...) >= margin` in closed form, so
    a subtly wrong span would not error -- it would hand back offsets that
    overlap what training used, which is the exact failure the split exists to
    prevent. Includes offsets on the seam, where the forbidden interval wraps.
    """
    rng = np.random.RandomState(period)
    exclude = [((int(rng.randint(0, period)), int(rng.randint(0, period))), size)
               for _ in range(6)]
    exclude += [((0, 0), size), ((period - 1, period - 2), size)]   # the seam
    mask = gen.legal_mask(exclude, size=size, Npos=period, period=period,
                          margin=margin)
    assert mask.shape == (period, period)
    truth = np.array([
        [all(gen.toroidal_gap((x, y), size, o, s, period) >= margin
             for o, s in exclude)
         for y in range(period)]
        for x in range(period)])
    assert np.array_equal(mask, truth), (
        f"mask and toroidal_gap disagree on "
        f"{int((mask != truth).sum())} of {period * period} offsets")


def test_the_mask_handles_a_differently_sized_excluded_env():
    """The forbidden span is asymmetric when the two envs differ in size.

    `axis_separation` subtracts the candidate's size on one side and the
    excluded env's on the other, so assuming a square centred on the offset is
    wrong the moment a val set is drawn at a size the train set did not use.
    """
    period, size = 60, 4
    exclude = [((20, 20), 12)]
    mask = gen.legal_mask(exclude, size=size, Npos=period, period=period,
                          margin=3)
    truth = np.array([
        [gen.toroidal_gap((x, y), size, (20, 20), 12, period) >= 3
         for y in range(period)] for x in range(period)])
    assert np.array_equal(mask, truth)


def test_masked_and_unmasked_sampling_both_obey_the_margin(wide_field):
    """Two code paths, one contract. Neither may return a violating offset."""
    domain = dom.Anywhere()
    exclude = [((100, 100), 8), ((400, 700), 8), ((1000, 200), 8)]
    for use_mask in (False, True):
        offs = gen.sample_places(domain, np.random.RandomState(0), 5, size=8,
                                 Npos=132, period=132, exclude=exclude,
                                 margin=10, self_margin=10, use_mask=use_mask)
        assert len(offs) == 5
        for i, a in enumerate(offs):
            for o, s in exclude:
                assert gen.toroidal_gap(a, 8, o, s, 132) >= 10
            for b in offs[i + 1:]:
                assert gen.toroidal_gap(a, 8, b, 8, 132) >= 10


def test_an_exhausted_exclusion_set_says_it_is_not_a_capacity_problem():
    """The old message suggested raising Npos, which does not help here.

    Capacity is fine -- the region holds hundreds. What is gone is the room
    *between* what is already placed, and only the exclusion set can be blamed.
    """
    period = 60
    # Blanket the scaffold: every offset is within margin of something.
    exclude = [((x, y), 4) for x in range(0, period, 6)
               for y in range(0, period, 6)]
    with pytest.raises(RuntimeError, match="not a capacity problem"):
        gen.sample_places(dom.Anywhere(), np.random.RandomState(0), 3, size=4,
                          Npos=period, period=period, exclude=exclude,
                          margin=6, self_margin=6, use_mask=True)
