# Paper section plan: why this memory

Revision 11, 2026-12-02. One section of the Agent-HaSH paper, written for a
neuroscience audience. Decisions are agreed with Jack; background is in
`GRID_MLP_NAV_PLAN.md` (§7, §7b, §10) and `CONTINUAL_CONTROLS_PLAN.md`. How
to build, run, check and store wave 1 is in `PAPER_MEMORY_SECTION_RUNBOOK.md`;
revision 11 applies that runbook's §12 changes, approved by Jack on
2026-12-02.

## At a glance

**Question.** After the main results, a reader asks: is Agent-HaSH's memory
the right solution, or would another memory do as well?

**Claim.** Agent-HaSH's memory prior, a separate memory written once per goal
on scaffold keys, generalises to new arenas, to new places on the scaffold
and to more arenas than it was built for, and learns each goal from one
visit. Networks without that prior (learning in weights, plain or
meta-learned, or holding goals in activity) fail on generalisation, on sample
efficiency, or on both. Part 1 shows that a memory prior is needed; whether
its storage must be synaptic rather than activity in a separate module is
part 2's question, which is parked. The claim covers the memory classes
tested here, not every possible memory.

**Two parts.**

| part | what varies | models | test |
|---|---|---|---|
| 1. No memory prior | where a network keeps goals when nothing tells it what to store | in-weights agents with plain or meta-learned pretraining (weights), the in-context agent (activity), Agent-HaSH | the agent, on the continual protocol |
| 2. Agent-HaSH's memory prior (parked) | how the goal is stored, with keys, store moment and neuron count fixed | Hebbian memory, fast-weight memory, activity memory; ξ and view keys | the memory alone, offline |

**Two named readouts, in both parts.**
- Generalisation: to new arenas, to new places on the scaffold, and to more
  arenas than training showed.
- Sample efficiency: experience needed to learn a new goal at test, and
  training needed to build the ability beforehand.

**Biological readings.** Each alternative stands for a familiar proposal,
which the text names:

| model | reading |
|---|---|
| in-weights agents | slow learning in synapses, as in neocortex in complementary learning systems |
| in-context agent | persistent activity in a recurrent network trained across many tasks, as in prefrontal meta-reinforcement learning (Wang et al. 2018) |
| activity memory (part 2, parked) | a dedicated working-memory circuit that holds goals in persistent activity |
| fast-weight memory (part 2, parked) | fast synaptic plasticity whose inputs and outputs are learned |
| Agent-HaSH | fast hippocampal plasticity on an entorhinal grid scaffold |

**Names.** Five models carry over from earlier work, where they had other
names:

| name here | earlier name | what it is |
|---|---|---|
| lookup-table memory | idea 1 (`GRID_MLP_NAV_PLAN.md`) | a row per goal, keyed by the panorama view at the goal |
| plastic-network memory | idea 2 (`GRID_MLP_NAV_PLAN.md`) | a small network that stores goals by gradient steps |
| in-context agent | idea 3 (`GRID_MLP_NAV_PLAN.md`) | one recurrent network that navigates and holds goals in its activity |
| activity memory | idea 4 (`GRID_MLP_NAV_PLAN.md`) | a separate recurrent module (an LSTM) that holds goals in its activity |
| in-weights agents | the continual-learning controls (`CONTINUAL_CONTROLS_PLAN.md`, Cosyne Fig 3) | a controller that learns each new arena by gradient steps on its weights, with a continual-learning method (naive, EWC, replay, ...) |

**Scope.** Wave 1 (§6) is what the paper needs: part 1, plus the Hebbian
capacity test for the keys experiment. Part 2 is parked (2026-12-01):
designed, but not planned to run. Later waves run in a stated order or when a
stated result triggers them. The main text shows representatives chosen by
rules fixed now (§1).

**Ground rule.** Every number in the paper comes from runs in the paper's
setting. Earlier runs set the recipes and say what to expect; they are not
cited as results.

## Contents

1. Shared setting
2. Part 1: alternatives with no memory prior
3. Part 2: Agent-HaSH's memory prior, only the storage varied
4. Figures
5. Supplement
6. Waves, runs and build
7. Open decisions
8. Checks for the Agent-HaSH section (not this one)

---

## 1. Shared setting

**Where this section sits.** The keys experiment comes earlier, in the main
Agent-HaSH results: a Hebbian memory works with scaffold keys and fails with
grid-code and view keys. It uses part 2's offline test and key definitions,
so one test runs through both. The positive case for Agent-HaSH (scaffold
keys that separate arenas, a direction read from the memory's geometry) also
comes from those sections. This section opens by pointing back to them; on
its own it argues by elimination.

**Agent-HaSH.** The run `navigate_embw_E4a95m2p_gseh` (decided 2026-12-02),
trained on the shared environments below:
- run directories `/orcd/pool/003/jackking/cls_runs/agent_ckpts/navigate_embw_E4a95m2p_gseh_s42/`
  and `navigate_embw_E4a95m2p_gseh_s43/`, each with the full config and
  command line in `run.json` and the arenas and held-out split in
  `world.json`; training logs
  `/orcd/pool/003/jackking/cls_runs/logs/nav_p2_31281722.out` (seed 42) and
  `nav_p2_31281725.out` (seed 43);
- code: branch `worktree-embedding-paper-section`, commit 78cb61b, kept as
  the record of the training and not built on. Its training code is the same
  as ffb6596's: the two commits between them add docs and a launcher option.
  Main holds that branch and `worktree-sensory-key-retrieval` merged
  (2026-12-02), and every wave 1 build goes on a branch off main (runbook
  D1);
- encoder: the ideal threshold encoder E4 (r 7.5, threshold 0.64, 1,024
  units, gain 100);
- controller: a vanilla ReLU RNN of width 1024 with the polar action head. It
  reads the memory twice each step, as q after one recall step and q after
  two (`--input_hopfield_multistep 2`), 2 numbers each. The recall is linear,
  so two steps equal one step at a larger step size
  (`docs/EXPERIMENTS_EMBED_WIDTH.md` §4.3, on the embedding-paper-section
  branch): on E4, q after two steps is 2 to 3 times longer 10 to 14 cells
  from the goal, with about one cell less range;
- recipe: d0_base-style interleave of an exploit regime (goal pre-loaded) and
  an explore regime (goals off), 1,000 updates of 160 episodes (8 per arena,
  100 steps each): 160k episodes, about 16M environment steps, the
  sample-efficient budget;
- seeds 42 and 43 finished 2026-12-02 at u1000 (about 4.7 hours each),
  with the identical command apart from the seed; the final checkpoints are
  the ones used. Seed 44 trains with the same command and code, launched
  2026-12-02 from a detached worktree at 78cb61b so that its `run.json`
  records the commit (runbook D12; job 31369081), so every Agent-HaSH result
  has three seeds;
- it replaces `navigate_embw_E4a95qp_gseh` (decided 2026-12-01), whose config
  differs only in lacking the two-step channel. Seed 42's `world.json` is
  byte-identical in the two runs, so the arena stream, the panorama check and
  the test sets carry over unchanged.

Every other result in the paper uses the same model, so the paper has one
Agent-HaSH. Its controller trains with up to 9 other arenas' goals pre-loaded in memory, so
at most 10 goals stored (d0_base used up to 11). Its training N is then 10, the
same as the in-context agent's and the meta-learned in-weights agents', and
the tests at up to 30 arenas show it using a fuller memory than it trained
with. The memory itself has no N in training.

**Shared training environments.** Every part 1 model trains on exactly the
same arenas, and part 2 draws from the same generator. The spec, mostly
existing generator flags (`EnvConfig`, `run_nav_p2.sh`):

| setting | value | flag |
|---|---|---|
| generator | on | `--env_generator` |
| arena | 20 × 20 cells | `--size 20` |
| view | 60 rays, wall resolution 4, panorama at amplitude 1 | `--observation_size 60 --wall_resolution 4 --distal_amp 1.0` |
| goal radius | 1 | `--goal_radius 1.0` |
| training region | one half of the scaffold, e.g. the left half | `--place_region rect:0,0,858,1716` |
| spacing | arenas at least 80 cells apart, where the encoder's patterns stop correlating | `--place_margin 80` |
| placements | redrawn every update | `--refresh_place 1` |
| walls and panorama | redrawn every update from the training range of wall seeds; the panorama is drawn from the arena's seed, so a new wall seed gives a new panorama (checked 2026-12-01 on the run: 19,520 training wall seeds gave 19,520 distinct panoramas, cosine between arenas at chance, sd 0.075; the 6 validation arenas' best match to any training panorama is 0.29 to 0.34, the chance maximum over that many) | `--refresh_wall 1`, `--wall_seeds` |
| goals | redrawn every update; 20% of goal cells (80 of 400) reserved for tests, chosen at random from the training seed (below) | `--refresh_goal 1 --goal_val_frac 0.2` |
| arenas per update | 20, for every model (below) | `--num_worlds 1 --envs_per_world 20` |
| pre-loaded goals (Agent-HaSH) | 0 to 9 per rollout in the exploit regime, 0 to 10 in the explore regime, so at most 10 goals stored. Drawn by `sample_distractors` from anywhere on the scaffold outside the current arena, test half included: the agent saw test-half patterns as memory content but never navigated there. Accepted and stated in the methods; seeds 43 and 44 keep it identical | `--n_train_distractors_min 0 --n_train_distractors_max 9 --n_train_emp_distractors_min 0 --n_train_emp_distractors_max 10` |
| exploit/explore assignment | reshuffled every update | `--regime_assignment shuffle` |
| test arenas | the other half, 80 cells apart; walls from seeds training never used (the same seed range: walls have no separate test range); goals in the training seed's reserved cells | `--split place=ood,wall=held_out,goal=held_out`, minted per training seed (below) |
| budget | 1,000 updates × 160 episodes (8 per arena) × 100 steps: 160k episodes, about 16M steps, the sample-efficient budget | `--schedule interleave:1000,empty_frac=0.5 --batch_envs 8 --steps_per_rollout 100` |

The Agent-HaSH run uses exactly this spec. It is close to an earlier arm,
`ood_place_rp` in `run_nav_p2.sh` (half the scaffold, placements redrawn
every update), with which d0_base showed no gap on the other half.

**The same arenas for every model.** One seeded stream of arenas, shared by
all models: update u gives every model the stream's next 20 arenas, in the
same order. Training seed s uses stream s, so Agent-HaSH's seed 42 and the
in-context agent's seed 42 train on the same arenas. With the same number of
updates, every model sees identical walls, panoramas, goals and placements.
Seeds: Agent-HaSH 42, 43 and 44; the in-context and meta-learned agents 42
and 43; the in-weights agents' pretraining 42.

**Test sets per stream.** Each training seed reserves its own 80 test goal
cells (a permutation keyed on the seed, `trait_rng(seed, "goal",
role="split")` in `generate.py`) and leaves its own unused wall seeds. A test
set built for seed 42 is new only for seed 42: for a seed-43 model about 80%
of its goals would sit on cells it trained on. So each test set is minted
from its stream's own split (`--split place=ood,wall=held_out,goal=held_out`,
with the val seed derived from the stream and the protocol seed, so that
each training seed's test sets are drawn independently), saved as files that
every model's code reads, and models compared head to head share a stream:
each model's seed s is tested on stream s's test sets. With the bare protocol
seed as the val seed, streams 42 and 43 drew the same walls at the same
protocol seed, which would make error bars over training seeds understate
test-set variance (changed 2026-12-02, before any run used the sets).

| model | one update uses the stream's next 20 arenas as |
|---|---|
| Agent-HaSH | 20 parallel training arenas, as in its run |
| in-weights agents (pretraining) | the arenas of that update's cloning batch |
| in-context agent | two lifetimes of 10 arenas, in stream order |
| meta-learned in-weights agent | two inner lifetimes of 10 arenas, in stream order |

Experience per arena. Agent-HaSH spends about 800 steps per arena per update
(8 episodes of 100 steps). The lifetime models (the in-context and
meta-learned agents) use 8 rows per lifetime, for a usable batch of 16
sequences per update. Their trials average about 100 steps (measured on the
last lifetime run, runbook §0.2), so a 10-arena row of 145 trials at k = 10
gives about 1,450 steps per arena, and 8 rows about 14 times Agent-HaSH's
experience per arena per update. The 10× budget cap (§2.5) limits total
steps, not steps per arena. Matched experience only needs to be a floor, so
that the alternatives get at least as much; comparisons at equal experience
come from shared checkpoint targets (§2.7). Each model's actual steps are
reported.

Each model keeps its own training procedure in those environments (PPO,
behaviour cloning, DAgger lifetimes, meta-training): the in-context agent
needs lifetimes of several arenas in sequence to learn the thing being
tested, which Agent-HaSH's episodes do not have. The wording in the paper:
"the same environments and experience budget, each model's own training
procedure".

**Trial structure.**

| | what happens at the goal | what comes next |
|---|---|---|
| Agent-HaSH's training | exploit regime: the goal is pre-loaded (no store in training); a goal touch teleports the agent to a random cell of the same arena, its controller state carried (`--no-reset_state_on_teleport`). Explore regime: goals off | more navigation in the same rollout, up to 100 steps |
| the in-context agent's and the meta-learned in-weights agents' training | the trial ends | k consecutive trials in the new arena, then a pass over the earlier arenas (§2.5) |
| every test | the trial ends on arrival (`evaluation/protocols.py`, ENDS_ON_ARRIVAL) | the next trial starts at a random cell outside the goal radius (a start inside it would succeed at step 0) |

For the in-context agent, teleporting and starting a new trial in the same
arena are the same experience: its state carries either way, and supervised
training has no returns. What matters is consecutive trials in the new arena.

**Environment, the same for every model.**
- View: the near-wall code (60 rays, wall resolution 4) plus the distal
  panorama (`--distal_amp 1.0`).
- Continuous movement, steps of 0.5 to 1.0 cells, polar action head.
- Goal radius 1 (Fig 3 scored at 0.5 to match the old controls; the paper's
  tests use 1). Sampled actions at evaluation.

**The panorama makes arenas recognisable.** Each arena's panorama is a fixed
random pattern at absolute directions, the same from every cell. A model that
has seen an arena's panorama across headings can recognise the arena from a
later view; one view alone, a 120° cone at one heading, does not identify it
(a single-heading key was at chance, `GRID_MLP_NAV_PLAN.md` §2.4).
Recognition is much easier than with near-wall views alone, but it remains a
possible cause of failure. A linear probe of arena identity from the
in-context agent's state at the end of each block checks it (§2.7).

**Every test is on fully new environments.** Every test arena, in both parts
and every figure, is new in all three ways: walls and panorama never seen,
a goal position never seen, and scaffold positions in the region no model
trained in. Training moves arenas all over the rest of the scaffold, so
without the held-out region a new arena's positions would usually have been
visited inside other arenas, and a model that sees the scaffold's position
code (ξ or the grid code) could lean on that familiarity. At the 80-cell
spacing, the held-out half holds about 119 arenas (measured on 2026-09-11 for
the same half-scaffold domain at margin 80, the `ood_place` arm): enough for part 1's N of up to 30 and for part 2's main capacity
curve to about 100 (§3.7). Testing in the trained region as well is a
supplement diagnostic (S5, S7): does familiarity with positions help a
model?

**The encoded state ξ(x).** The scaffold encoder's pattern at the agent's
true cell, 1024 numbers (the run's encoder, ideal threshold E4): the pattern
Agent-HaSH's memory stores and reads.
Different arenas get nearly orthogonal patterns. The raw grid code is
periodic and does not separate arenas as well. When fed to a network, ξ is
scaled to unit variance per element.

**Main text and supplement.** Fixed now, before any results:
- The best in-weights agent: among the behaviour-cloning methods with native
  pretraining and no ξ, the one with the best final success at 10 arenas
  averaged over the 100- and 200-episode schedules, under the suite's own
  configuration rule. Methods given the arena's identity (XdG + SI and
  multi-head, §2.2) are not eligible. It is
  the one in-weights agent carried through Figure 6's panels C to F, without
  and with ξ. Every in-weights method appears in panel B.
- The in-context agent at its best size (from the pilot, §2.5) by the same
  measure, trained by DAgger without storage supervision; its aided and
  PPO-trained versions appear in panel B.
- The meta-learned in-weights agent, without and with ξ, in every main
  panel: it is the strongest case for learning in weights.
- Anything in the supplement moves to the main text if it changes the story,
  for example if it matches Agent-HaSH.

---

## 2. Part 1: alternatives with no memory prior

### 2.1 Question

Does the task need a memory prior at all, or can a network that is free to
store anything, in weights or in activity, solve it?

**An ablation ladder of Agent-HaSH.** The input arms remove Agent-HaSH's
components one at a time, so part 1 also reads as an ablation study run on
the alternative learners:

| what the model has | input | what is ablated |
|---|---|---|
| Agent-HaSH | grid scaffold, metric encoder, memory | nothing |
| scaffold and encoder, no memory | ξ | the memory module |
| scaffold only | the grid code | the metric encoder and the memory module (wave 2, priority 1) |
| senses only | the view | the scaffold, the encoder and the memory |

ξ against the grid code isolates the encoder's contribution without a
memory, as the keys experiment's "why the encoder?" cell does for the Hebbian
memory.

### 2.2 Models

| model | where a new goal goes | input arms |
|---|---|---|
| in-weights agents | the controller's weights, by gradient steps at test | without ξ; with ξ |
| meta-learned in-weights agents | the controller's weights, by gradient steps at test, from a meta-learned start | without ξ; with ξ |
| in-context agent | its activity; weights frozen at test; trained by DAgger (main), by DAgger with storage supervision (aided) and by PPO | without ξ; with ξ |
| Agent-HaSH | its memory's synapses, one Hebbian write per arena | (none) |

Part 1 then crosses where goals live with how the network was prepared:

| | plain pretraining | meta-learned across lifetimes |
|---|---|---|
| weights | in-weights agents | meta-learned in-weights agents |
| activity | (not meaningful) | in-context agent |

**In-weights agents.** Every behaviour-cloning method in the suite (naive,
EWC, SI, XdG + SI, replay, CLEAR, multi-head, ...), plus PPO versions of
naive and EWC. XdG + SI and multi-head need the arena's identity at test:
XdG gives each arena a random set of active units, but applies the current
arena's mask by its index (`isolate.py`), and multi-head picks a head by it.
Panel B marks them "given arena ID", and neither can be the best in-weights
agent (runbook D3). HNET is not run: its hypernetwork would have to output
the controller's ~1M weights for each arena, and it has never been sized at
width 1024 (runbook D4).

**Meta-learned in-weights agents** are the strongest form of learning in
weights: a network whose starting point is trained so that gradient steps on
a new arena leave the earlier ones intact. `CONTINUAL_CONTROLS_PLAN.md` names
this its strongest control (§5.1, OML and ANML). It is also the original
question of the plastic-network memory, asked of the controller's own
weights. Its design (§2.5) follows from an earlier result that rules out the
simplest version.

**The in-context agent** answers one objection: the task might not need
explicit goal storage. It is judged only on behaviour and decides for itself
what to keep. Every trial starts at a random cell, so whatever it keeps has
to locate the goal from anywhere.

**The ξ arms** give a network the scaffold's position code with no memory.
The panorama already supplies arena identity, so ξ adds position and the
scaffold's separation of arenas. At width 1024, ξ adds about a million input
weights; a random-projection arm (ξ to about 128 numbers) separates the
information from the extra weights if ξ helps (wave 2).

### 2.3 How each model learns across arenas

| | before the test | during the test | a new goal goes into |
|---|---|---|---|
| in-weights agents | pretraining in the shared environments (§2.5) | gradient steps on each new arena in turn, with each method's protection against forgetting | the weights |
| meta-learned in-weights agents | meta-trained across lifetimes of 10 arenas learned in sequence (§2.5) | gradient steps on each new arena in turn | the weights |
| in-context agent | trained across lifetimes of up to 10 arenas, gradient through whole lifetimes; then frozen | no weight updates; the state carries through the test | the activity |
| Agent-HaSH | controller trained by RL with up to 10 goals stored; then frozen | no weight updates; one Hebbian write per arena | the memory's synapses |

What may change at test separates the models, more than how they were
pretrained. The in-weights agents reset their state at every episode, so only
their weights carry a goal; the in-context agent's weights are frozen, so only
its state does. Pretraining a recurrent controller on lifetimes with its state
carried and a teacher's labels is exactly the in-context agent's training.

`CONTINUAL_CONTROLS_PLAN.md` already names the in-context agent's setup as
its in-context control (§5.2), "the one result that would genuinely hurt"
the claim. The in-context agent extends it by carrying the state across
arenas instead of resetting it for each.

**The in-weights agents learn the goal without finding it.** An in-weights
agent never sees its labels; they are the oracle's moves and enter only the
loss. But every oracle move points toward the goal from the first episode in
an arena, so each gradient step writes the goal into the weights whether or
not the network reached it. The in-context agent and Agent-HaSH get the goal
only when they reach it. This favoured the in-weights agents, and was first
kept as the conservative choice. Changed 2026-12-10 (§7, decision 3): with ξ,
ER cloning from early pretraining checkpoints reached final success 1.0 on
labels alone, so the in-weights agents now get the oracle's labels only after
their own first arrival at the goal in each arena, and the loss is masked
before it.

**Agent-HaSH's store is given, not learned.** At test Agent-HaSH stores by
oracle at the first arrival (`--oracle_store_at_goal --lock_store_after_goal`;
its store head was frozen in training), and at goal radius 1 the write snaps
to the true goal cell (`allow_offcell_store` False). The in-context agent has
to learn both when to keep a goal and where it is. Stated in the methods.

### 2.4 Inputs

Every part 1 model gets Agent-HaSH's controller inputs, minus the two memory
readouts (q after one and after two recall steps):
- the view (§1);
- current reward, which carries the at-goal signal at test;
- previous reward, previous action, previous displacement.

Previous reward carries the goal reward across a teleport in Agent-HaSH's
training (it resets only with `reset_state_on_teleport`), but every test
trial ends at the goal, so at test it never does. The current- and
previous-reward inputs carry only the goal and time reward, as in the
Agent-HaSH run: 2.0 at the goal and −0.05 elsewhere (`collector.py` at
78cb61b). The shaped reward (novelty 0.3 scaled by cells remaining and capped
at 10, wall penalty 0.1, persistence bonus 0.2) enters only PPO's returns, so
it applies only to the PPO-trained models; no model gets a novelty input. The
ξ arms add ξ.

### 2.5 Training

**In-weights agents: Agent-HaSH's controller without its memory.** The same
network and action head as Agent-HaSH's controller (a vanilla ReLU RNN of
width 1024, the polar head with steps of 0.5 to 1 cell) and the same inputs, pretrained in the shared environments (§1). Two
pretrainings:

| pretraining | what it answers | runs |
|---|---|---|
| native: the suite's behaviour cloning, with the matched network, inputs and environments | "you gave them a prior that suits your model": here the network finds its own solution | every method |
| from Agent-HaSH's trained controller, both memory inputs zeroed and, in the ξ arm, ξ's new input weights starting at zero | "they were trained differently": here pretraining is identical | the best in-weights agent |

Test-time learning: behaviour cloning on oracle moves with each method, and
PPO for naive and EWC. Cloning labels set the speed to 0.9 of the step range
(0.5 + 0.9 × 0.5 = 0.95 cells), as the in-context agent's teacher does:
unit-length labels drive the polar head's speed to the edge of its range,
where its likelihood is clamped (runbook D8). Each method's configuration is
reselected under sampled evaluation for each schedule, on a separate tuning
stream of arenas, by the suite's own rule, over its existing configuration
grid with 2 tuning seeds per configuration (counted in §6). The tuning arenas
come from the held-out half, with protocol seeds 9001 and up and wall seeds
disjoint from every test set, so no tuning arena is a test arena (runbook
D9). The old suite chose configurations on the same seeds it reported.

**Meta-learned in-weights agents.** The same inputs and environments as the
in-weights agents.
- What we already know. OML splits a network into a trunk and a head;
  meta-training shapes the trunk so that, at test, learning only the head
  does not disturb earlier tasks. In this task, learning only the head on a
  normally pretrained trunk was harmful: retention 0.043 against a 0.044
  reference, and success on the current arena 0.40 against 0.75
  (`CONTINUAL_CONTROLS_LOG.md`, 2026-08-31, result P4; on the old GRU-128
  controls, with experience replay in the frozen-trunk arm). There the head
  was the action layer, about 260 weights, and a frozen trunk does not
  represent a goal it has never seen. With one recurrent layer there is nothing between
  "head only" and "everything", so the log did not run §5.1.
- Wave 1 arm: a meta-learned starting point in which every weight learns at
  test, trained first-order. It asks whether a good start alone makes
  sequential learning interfere less. The two-layer trunk split (bottom
  meta-learned and frozen, top layer and head learning at test) is wave 2,
  run if the first arm shows promise.
- Inner loop: the in-context agent's training lifetimes exactly (up to 10
  arenas, a curriculum from 2 to 10, 10 consecutive trials in each new arena
  then a pass over the earlier ones, 145 trials at 10, 8 rows per lifetime), with one difference:
  it resets its state every episode and learns by a cloning step after each
  trial in the new arena, where the in-context agent carries its state (if
  it carried its state it would be the in-context agent). The pass over
  earlier arenas takes no gradient steps: those trials feed only the outer
  loss, since an update there would be replay, which the test does not have.
  Labels: the oracle's goal-directed moves at 0.9 of the step range, as the
  in-weights agents get at test (§7, decision 3). Optionally a learning rate
  per weight (the
  plastic-network memory's α).
- Outer loss: the cloning loss on every arena of the lifetime, measured at
  its end, so forgetting is in the loss.
- At test: plain gradient steps on each new arena (the point of meta-learning
  is that plain steps stop interfering), and the best in-weights agent's
  method. The full sweep of continual-learning methods is run once, from the
  plain start (the in-weights agents); any other start is tested with plain
  steps and that winner, a rule fixed now.
- Trained short, tested long: meta-training takes 10 cloning steps per new
  arena, far fewer than the 100 to 200 of the default schedule. Like every
  model it runs the default schedule in panels B, D, E and F; its 10-episode
  result, the closest to its training, appears in panel C.

**In-context agent: train short, test long.** No network can be trained on a
whole test lifetime: a 30-arena test has 3,000 to 6,000 store-allowed
episodes (at 100 or 200 per arena) and about 47,000 to 93,000 per-update
evaluation episodes. So the in-context
agent trains on short lifetimes, and the test measures generalisation.
- Supervised DAgger: the teacher searches (toward the nearest unvisited cell)
  before the arena's goal is found and goes straight to it after; the
  student drives from the start and the teacher only labels.
- Training lifetimes: up to 10 arenas, a curriculum from 2 to 10. Block i is
  k consecutive trials in the new arena, then one pass over the earlier
  arenas: 145 trials at 10 arenas with k = 10. The gradient runs through each
  whole lifetime. Consecutive trials make a store pay off on the next trial;
  returns to earlier arenas train holding several goals. k = 10 (rather than
  4) brings training closer to the test's stays of 10 to 200 episodes per
  arena, and to Agent-HaSH's own training, which touches the goal many times
  per rollout; it costs about 1.3 to 1.7 times the time per update. A k = 20
  arm is wave 2, run if the agent fails on long stays (§2.6).
- No auxiliary goal-vector loss in the main arm (it imposes goal storage,
  the prior this baseline must lack). The aided arm adds it (below).
- A three-layer GRU (runbook D5). Earlier students needed three layers: a
  one-layer student lagged badly even with decode pretraining
  (`GRID_MLP_NAV_PLAN.md` §7.6). The LSTM held more goals than a GRU in the
  exact-keys test only at width 2048 (17.5 goals against 15.2); at 1024 the
  GRU held more (14.1 against 13.7). The code has no LSTM, and every earlier
  in-context run used a GRU, so an LSTM is built only if the pilot at 2048
  points to it. A pilot at hidden 512 and 2048, one seed, picks the size; the
  main runs use that size with two seeds.
- Batch: each update's 2 lifetimes × 8 rows (16 sequences) form one optimizer
  batch, with 2 passes over it (`sup_epochs 2`); trials are capped at 200
  steps. Trials average about 100 steps (runbook §0.2), so an update is about
  230k steps: 16M steps come at about update 70, and the 160M cap at about
  update 700.
- Trained until its training curve (panel F) has flattened, capped at the
  budget cap (below).
- PPO arm: the same network at the chosen size, trained by PPO from reward
  on the same lifetimes with its state carried, without and with ξ, two
  seeds, to the budget cap. It asks whether the ordering holds under
  Agent-HaSH's own kind of training. Earlier PPO runs from scratch never used
  a goal they had found (`GRID_MLP_NAV_PLAN.md` §10.13), so DAgger stays the
  main, best-case arm.
- One-goal pass check: before reading a multi-arena failure as memory, the
  model must reach a goal it has found reliably (at least 0.9 of revisits at
  N = 1) and by a near-straight path (path ratio under 1.5). Otherwise the
  failure may be in turning position into direction. Pre-registered rule: if
  the main arm fails the check, its results are not read as memory results,
  and the aided arm takes the in-context agent's place in the figures,
  labelled as such.
- Aided arm (wave 1): the recipe that worked before (`GRID_MLP_NAV_PLAN.md`
  §7.6): single-arena synthetic pretraining of the grid decode with a
  displacement head, then the same DAgger lifetimes with the auxiliary
  goal-vector loss. Reported as "given storage supervision", an upper bound
  for the in-context agent; with ξ, 2 seeds. If even this arm fails beyond
  10 arenas, the conclusion is stronger.

**Budget.** Agent-HaSH's run uses about 16M environment steps (1,000
updates, 160k episodes). The alternatives (the in-context agent, the
in-weights agents' pretraining, the meta-learned agents' meta-training) train
until their training curves flatten, capped at about 10 times that, about
160M steps, so too little training cannot explain a failure. Past
Agent-HaSH's 1,000 updates they cycle through the same arena stream again, so
they only ever see Agent-HaSH's arenas. Panel F marks Agent-HaSH's 16M,
which shows the gap in training efficiency directly. Steps used are stated
in the methods.

**Stopping and gates, as numbers.**
- A training curve has flattened when final success at 10 arenas changes by
  less than 0.02 across its last three log-spaced checkpoints. A curve that
  has not flattened at the cap is reported as such, and its failure is not
  claimed to be independent of training.
- The lifetime models' curriculum moves from n to n + 1 arenas when success
  on revisits of found goals in the training lifetimes reaches 0.9 over the
  last 200 lifetimes.

**Recipe choices from earlier runs** (lessons, not results):
1. Train whole lifetimes in protocol order, with the state carried across
   trials and arenas. Storing a goal pays off only on a later trial in that
   arena, and holding it pays off only on returns after other arenas, so the
   gradient has to cross trial boundaries back to the store.
2. Start every trial at a random cell and move the agent after each goal
   touch. A walker that heads to a found goal lets the network re-read the
   goal from its own path instead of holding it. Random starts and moves are
   untested as the fix: the tested fix was a synthetic walker that does not
   pursue found goals, and real-task training still wore that memory down.
3. Let the student drive from the start. Teacher-driven stages left a gap
   between the teacher's states and the student's.
4. Redraw walls and move arenas across the scaffold every update. A fixed set
   of arenas was memorised.
5. Recall fell with arrival order. Balanced pretraining halved the later
   positions' error on synthetic recall, but a 7 to 25° position effect
   remained, and it was no better on the protocol; balancing the loss in
   real-task lifetimes is untested.
6. Use a curriculum on arenas per lifetime. Under a strict gate, recurrent
   memories held about as many goals as they were trained on. The evidence
   comes from the activity memory's offline tests, where each further goal
   cost 2 to 3 times the training.
7. Use Adam at 3e-4. At 1e-3 no recurrent memory passed about 4 goals.
8. Use two or more training seeds, scored at four or more checkpoints and
   reported as a series; scores swung 0.2 to 0.3 between checkpoints. The
   earlier runs' "two seeds" were protocol seeds; several training seeds
   were never run.

### 2.6 Protocol

The same design as the continual protocol of Cosyne Fig 3, with new settings
(below). None of Fig 3's settings, test arenas or results carry over.

**Per update.** One store-allowed episode in the current arena (200-step cap),
then one evaluation episode from a random start in every arena seen so far
(100-step cap). The evaluation episodes are the full record of success
throughout the protocol, kept for every run though no main figure needs it
(it feeds the supplement: per-update learning curves, fading against
overwriting).

**Block-end scores, for the figures.** After each arena's block, 20
evaluation episodes in every arena seen, each from a random start, with
sampled actions and the 100-step cap. One episode per update is too noisy at
a single point, and a window of recent updates would be only 10 updates long
at the 10-episode schedule. During them nothing learns or stores:
- in-weights and meta-learned agents: weights frozen, state reset each
  episode, as always;
- in-context agent: every episode starts from a copy of its state at the end
  of the block, and the copy is discarded afterwards, so all 20 probe the
  same memory content;
- Agent-HaSH: no storing, so its memory is unchanged.

The protocol then continues from the true end-of-block state. The per-update
evaluation episodes work the same way (the in-context agent runs them from a
copy of its current state).

**Schedules.** 10, 50, 100 or 200 store-allowed episodes per arena. The
default schedule, used by panels B, D, E and F, follows from run set 1 (every
in-weights method at 100 and 200, below): the best in-weights agent is chosen
by its mean over both (§1), and the default is 100 if its plasticity at 100
is at least 0.9 times its plasticity at 200; otherwise 200. The default must be long enough for the in-weights agents to learn each
arena, or panel B would mix not learning with forgetting. Both 100 and 200
are run for B, D, E and F; the non-default one goes to the supplement.

**Runs.** Three sets:

| runs | models | used for |
|---|---|---|
| 100 and 200 episodes per arena, 10 arenas | every in-weights method (cloning and PPO), without and with ξ | B |
| 100 and 200 episodes per arena, 30 arenas | the best in-weights agent, the meta-learned agent and the in-context agent, each without and with ξ, and Agent-HaSH | D and E; their first 10 blocks are their points in B and C |
| 10 and 50 episodes per arena, 10 arenas | the models in C | C |

The 30-arena runs fit in the held-out half, which holds about 119 arenas at
the 80-cell spacing. Every test arena is a fully new environment in the
held-out region (§1), from its stream's own test sets.

Each trained model runs its stream's test sets with 8 protocol seeds (arena
order and start cells). Error bars are ±1 standard error over training
seeds, each the mean of its protocol seeds; with 2 or 3 training seeds they
are wide, and every caption gives n. For the in-weights agents, whose 8 seeds
are test-time runs from one pretraining, the error is over those 8.
Configuration reselection runs only on the tuning stream (§2.5), never on a
test set.

**The in-context agent's two one-variable tests.** Its long test changes two
things at once: more arenas (30 against its training 10) and much longer
stays (100 or 200 trials per arena against 10). Each test changes one:
1. long stays at its training length: its 10-arena results, the first 10
   blocks of its 30-arena runs;
2. more arenas with training-like stays: its training lifetime structure (10
   consecutive trials per new arena, then a pass over the earlier ones) run
   out to 30 arenas, one cheap evaluation since its weights do not change.

**Long stays are a generalisation test for every model.** Stays of 100 to 200
episodes per arena lie outside every model's training, Agent-HaSH's
included, and part of the test is whether each memory generalises to them.
Every model therefore runs the same schedule in panels B, D, E and F; panel
C shows how each depends on stay length, and the one-variable tests say
whether a failure comes from more arenas or longer stays.

### 2.7 Readouts

- Plasticity P (success on each arena at the end of its own block) and final
  success ACC (success on all arenas at the end), from the success matrix
  a[k, j]; forgetting is P minus ACC.
- Success weighted by path length (SPL), in place of path ratio on successful
  trials, which rewards a model for succeeding only on easy trials.
- Success on each arena by the order it arrived.
- Arena identity in the in-context agent's state: a linear probe, trained on
  held-out lifetimes, decoding which arena the agent is in from its state at
  the end of each block. If it fails, the in-context agent's failures may be
  recognition rather than storage.
- Forgetting curve: success on arena j against the number of arenas learned
  since, from the 30-arena runs (and from the 10-arena runs for every method,
  in the supplement). In one schedule, time and new arenas move together, so this curve
  does not separate fading from overwriting; the comparison across schedules
  that can is in the supplement (S5).
- Sample efficiency at test: final success at 10 arenas against episodes per
  arena (10, 50, 100, 200), and the per-update learning curve in a new arena
  (from the per-update record).
- Success against training experience: final success on the continual
  protocol at checkpoints along each model's training, against environment
  steps (log axis). It shows whether each curve has flattened within the
  budget cap, so a failure cannot be put down to too little training.
  - The models train differently (PPO, cloning, DAgger, meta-training) but
    share the environments, the currency (environment steps) and the budget,
    which allows one axis. The supervised models get a label every step
    against a reward, which favours them; the caption says so.
  - Shared checkpoint targets: every model is saved and evaluated at 1, 4,
    16, 64 and 160M environment steps, plus 2, 8, 32 and 128M where an
    evaluation is cheap (Agent-HaSH and the in-context agent). Agent-HaSH
    saves every 400k steps and stops at 16M, so it uses its checkpoints
    nearest the targets up to 16M. Up to 16M the models compare at about equal
    experience; beyond, the alternatives compare against Agent-HaSH's final
    level. At equal steps the 8-row models have seen fewer distinct arenas
    (at 16M, about update 70, the first 1,400 or so of Agent-HaSH's 20,000,
    in the same order);
    the caption says so.
  - Agent-HaSH and the in-context agent: score their own training
    checkpoints directly (evaluation only).
  - The best in-weights agent and the meta-learned in-weights agents: each
    point is a full test-time run from that pretraining checkpoint, at 10
    arenas on the default schedule (the other schedule in the supplement).
- Success against N, from 1 to 30, every model on the default schedule. A
  30-arena run gives every N from its block-end scores. The curve means
  different things:
  - the in-context agent, the meta-learned in-weights agents and Agent-HaSH:
    generalisation beyond a shared training N of 10 (marked);
  - the in-weights agents: no training N, since their pretraining mixes
    arenas and the sequence is the test itself; the curve shows forgetting as
    arenas pile up.

### 2.8 Outcomes and how to read them

- **The in-weights agents and the in-context agent fail, Agent-HaSH
  succeeds.** The expected result: without a memory prior, neither weights
  nor activity keeps the goals.
- **Sample efficiency at test (panel C), expected.** Agent-HaSH is flat and
  high from 10 episodes per arena: it stores the goal on the first episode
  that finds it. The best in-weights agent rises with episodes: it learns the
  goal from gradient steps, so at 10 it has not learned the arena. The
  in-context agent is flat at its own level, or declines at 100 and 200 if
  long stays let its activity drift.
- **The in-weights agents with ξ forget much less.** Nearly orthogonal inputs
  send each arena's gradient into weight directions the others do not use,
  the reason a Hebbian memory on these keys does not interfere. Then the
  scaffold alone prevents interference, and Agent-HaSH's edge is sample
  efficiency at test (panel C).
- **The meta-learned in-weights agents stop forgetting.** Untested in
  continuous navigation, and the plastic-network memory failed offline on
  view keys; ξ makes success more likely. If they succeed, learning in
  weights is possible here, and Agent-HaSH's edge is sample efficiency at
  test and generalisation beyond the shared training N.
- **The in-context agent with ξ matches Agent-HaSH up to 10 arenas but
  not beyond.** Read it through the two one-variable conditions (§2.6): failure
  under condition 1 is about long stays, failure under condition 2 is about
  N. In this scenario condition 1 passes by construction, so condition 2
  decides it.
- **The in-context agent matches Agent-HaSH at every N, schedule and place.**
  Then a network with no memory prior can do the task, and the claim narrows
  to cost: training (panel F) and the model's reliance on a matched training
  structure. This would be the result that hurts, and it should be reported
  as such.

---

## 3. Part 2: Agent-HaSH's memory prior, only the storage varied

**Parked (2026-12-01): designed, not planned to run.** Part 2 would mostly
confirm what is known: with metric keys a fast-weight memory should match the
Hebbian memory, and holding many goals in activity is known to be hard. Any
memory that maps positions to a goal would work with the rest of Agent-HaSH;
what is special is the scaffold keys plus a single write. (Agent-HaSH's memory
is a linear associative memory, read after one and two recall steps, not an
attractor that relaxes to the goal: `docs/MEMORY_MECHANISM.md`.) The section is part 1. Two pieces live
elsewhere:
- Agent-HaSH's own memory capacity and scaffold crowding go to the main
  Agent-HaSH results (§8), from the Hebbian capacity test that stays in wave
  1 for the keys experiment;
- activity against synapses is covered in the agent by part 1's in-context
  agent with ξ.

The design below is kept for reference.

### 3.1 Questions

1. Given scaffold keys, a separate memory, the store at the goal and the
   same number of neurons, must the goal be stored in synapses, or could
   activity hold it?
2. Could a learned memory make its own keys from the senses and not need the
   scaffold?

### 3.2 The shared interface

All three memories fill the slot Agent-HaSH's memory fills.

- **In, each step:** the key input (§3.4) and the store flag, which is 1 at
  the first arrival at the arena's goal. At goal radius 1 the flag can fire
  on the goal or a neighbouring cell. The cell where it fires is the stored
  cell s, and ξ(s) is the value to store. Targets and the 1.5-cell exclusion
  (§3.6) refer to s.
- **Out, each step:**
  - an estimate of the current arena's stored pattern ξ(s), in the
    1024-number space of ξ, normalised;
  - a confidence: a learned scalar (sigmoid) for the learned memories; for
    the Hebbian memory, the size of its read before normalisation.
- **From output to goal and direction, the same for all:** the goal is the
  arena's cell whose pattern is nearest the output; the direction is
  Agent-HaSH's q, the output minus ξ(x) projected onto the encoder's local
  map.

### 3.3 The three memories

| | where the goal is stored | the maps around it |
|---|---|---|
| Hebbian memory | synapses | fixed |
| fast-weight memory | synapses | learned |
| activity memory (an LSTM) | activity | learned |

**Neurons matched.** Every memory gets the same population, 1,024 neurons.
Each has two kinds of numbers, both reported:

| at 1,024 neurons | changing store (where goals live at test) | fixed weights (trained, then frozen) |
|---|---|---|
| Hebbian memory | W, 1024 × 1024, about 1M | none |
| fast-weight memory | M, 1024 × 1024, about 1M | W_k, W_v, W_r, about 1M each |
| activity memory | the LSTM's state, about 2,000 | about 8M to 13M, depending on the key input |

- Hebbian against fast weights: same neurons, same store; only designed
  against learned changes.
- Fast weights against activity: same neurons, same learning; only where
  the goal is stored changes.
- The store gap is the claim, not a confound: with N neurons, synapses give
  about N² numbers to store into and activity about N.
- A neuron sweep (256 to 2,048) is wave 2, run if the activity memory comes
  close to the synaptic memories at 1,024 (§6).

**Hebbian memory (Agent-HaSH's).** At the flag, add value × keyᵀ to the
matrix W; each step, read W × key(x). On ξ keys the key is the value:
W += ξ(s) ξ(s)ᵀ, read W ξ(x), the sum of the stored goal patterns, each
weighted by its similarity to the current cell. On view keys it pairs the key
with the value: W += ξ(s) key(s)ᵀ, read W key(x). Nothing is trained.

**Fast-weight memory.** A matrix M, zero at the start of each lifetime, and
three learned maps. Each step:
1. Key: k = normalise(W_k · key input).
2. Write, only at the flag: M ← M + v kᵀ, with v = W_v ξ(s).
3. Read: y = M k; output = normalise(W_r y).

The readout sees only y, so its output cannot come from the current input
alone. (The cell in `analysis/idea4/recall_probe.py` also feeds the key
encoding to its readout, so the port is not a copy.) W_k, W_v and W_r are
trained exactly as the activity memory is (same data, loss, optimiser,
curriculum), then frozen; at test only M changes. With all three maps at the
identity on ξ keys it is the Hebbian memory, so learning can only add to it
there.

**Activity memory.** An LSTM steps on [key input, flag, value input], and a
linear readout of its state gives the output and the confidence. Trained,
then frozen, so at test a goal lives only in its state.

### 3.4 Key conditions

Each condition gives every memory one key format and nothing else, so within
a condition only the storage varies.

| condition | key input, every step | value at the flag | what it asks | wave |
|---|---|---|---|---|
| ξ keys | ξ(x), the encoder's pattern | ξ(s) | storage alone: all three memories get identical input | 1 |
| view keys | the live view as a direction-aligned canvas (below) | ξ(s) | can a learned memory do without the scaffold? | 1 (curriculum arm, one seed) |
| grid keys | the grid code the encoder reads | ξ(s) | can a learned memory replace the encoder? | Hebbian only (the keys experiment) |

In the view condition the activity memory sees ξ only at the flag, as the
value; a ξ input every step would hand it the encoder's keys.

- **View keys.** The key is the live view (near-wall code plus panorama)
  placed on a canvas indexed by absolute direction, with a mask for the
  directions it covers (`gpu_views.GpuPool.canvas`, as idea 4's code
  builds it). The Hebbian write uses the one view at the flag. A key from one
  view at one heading was at chance for the lookup-table memory, which needed
  a four-heading panorama key at the goal (`GRID_MLP_NAV_PLAN.md` §2.4), so
  the Hebbian memory is expected to fail here; the learned memories see the
  views of the whole visit and can build a better key. The panorama gives
  every view an arena identity, so a learned key map on views might succeed.
  The keys experiment uses the same definition.
- **Grid keys.** ξ is computed from the grid code, so the grid code carries
  all of ξ's information but not its separation: the raw code is periodic.
  For the Hebbian memory this is the keys experiment's "why the encoder?"
  cell. The learned memories on grid keys are not run.

### 3.5 Data

Everything in part 2 is synthetic: scripted movement through simulated
arenas, with no agent. That is what "offline" means here.

- **Arenas.** The shared generator (§1) through `EnvPool`
  (`analysis/idea2/lifetimes.py`): 20 × 20 arenas, each with its own walls and
  panorama. Training arenas come from the training half and test arenas from
  the held-out half, 80 cells apart, as in part 1 (§1); the shared stream
  supplies them. Each lifetime places its arenas at random offsets within its
  half, with random goal cells.
- **Movement.** Agent-like continuous movement (`analysis/idea4/motion.py`):
  unit steps in any direction from a float position, snapped to the nearest
  cell, facing the direction travelled, as the agent moves. Earlier memories
  trained on one-cell steps along an axis broke on the agent's own movement,
  where about a quarter of steps change cell diagonally and a tenth do not
  change cell (`GRID_MLP_NAV_PLAN.md` §7b.14).
  - A search: a wander from a random start, then an approach to the goal. Its
    last step is the first arrival, where the flag is 1. The approach comes
    before the store, so it gives nothing away.
  - A revisit: a wander of fixed length (20 to 40 steps) from a random start,
    not heading to the goal. `motion.py`'s `revisit` approaches the goal,
    which would let a recurrent memory read the goal's direction off its own
    path (lesson 2, §2.5), so it is not used.
- **Lifetime structure.** As the in-context agent's training lifetimes
  (§2.5): block i is k consecutive visits to the new arena (a search, then
  revisits), then one revisit to each earlier arena.
- **Copy reads in training.** After each visit, reads at random cells and
  headings of every visited arena and of unseen ones, from copies of the
  state, as `train_experience.py` does now. Training then includes the reads
  the capacity test makes; a model reads well only from the kinds of views it
  was trained to read from (`GRID_MLP_NAV_PLAN.md` §7b.12).
- **Each step's input.** The condition's key at the current cell and heading,
  and the flag; ξ(s) as the value at the flag. The Hebbian memory writes at
  the flag and reads every step.
- **ξ for every cell.** The loss needs ξ for all 400 cells of each arena;
  the encoder runs on the GPU for this (the full table is about 12 GB).

### 3.6 Training the learned memories

`analysis/idea4/train_experience.py`, with the new interface and the data of
§3.5. Its current one-cell walks and lifetime structure both change.
- **Loss: score against the arena's cells.** A softmax over the similarity
  of the output to every cell's pattern in the current arena, divided by a
  temperature, cross-entropy to the stored cell s.
  - Temperature: learned, starting at 0.005. Within an arena the encoder's
    cosine is 0.996 one cell away and 0.985 two away, so at temperature 1
    the softmax is as flat as a plain cosine; at 0.005 neighbouring cells
    differ by one to two logits.
  - Applied on every step once the current arena's goal is stored, at cells
    more than 1.5 cells from s. Closer than that, the cell's own pattern is
    nearly the answer, so a memory could score without remembering.
  - Confidence: binary cross-entropy on every step, target 1 once the
    current arena's goal is stored, 0 before.
- **Gate on decode accuracy:** 0.9 within 1.5 cells, averaged over the last
  500 lifetimes (the strict gate's window), before the curriculum moves on.
- **Budget:** 300k updates per arm, as in `GRID_MLP_NAV_PLAN.md` §7b.11.
  The learning curve (panel D) is read inside it: the training step at which
  the curriculum passes the gate at each N.
- **Arms (wave 1)**, for the fast-weight and activity memories at 1,024
  neurons, Adam 3e-4:
  - ξ keys: training lifetimes of N_train = 6 and 12 arenas, no curriculum;
    a curriculum on lifetime length, two seeds;
  - view keys: the curriculum arm, one seed.

### 3.7 The offline test

Two regimes, because one cannot do both jobs:

| regime | what is written and read | N | measures |
|---|---|---|---|
| capacity | N held-out arenas, each written once by a search; then reads at random cells and headings of every arena, each from a copy of the final state | 1 to about 100 (the held-out half's capacity at 80-cell spacing) | generalisation in N |
| use | the full lifetime structure of §3.5 on held-out arenas, scored on every step of the revisits with the state carried | up to about 20 to 50 | reading in sequence; whether new goals still get in after long reading |

- The use regime grows as N²: block i revisits i arenas, so N = 100 would be
  about 5,000 visits. The capacity regime stays cheap.
- Beyond about 100 arenas the held-out half has no room at the 80-cell
  spacing. A supplement curve (S7) goes further with closer spacing, labelled
  as such: closer arenas have correlated patterns, so it measures how crowded
  the scaffold gets as well as the memory. Past some N, the scaffold's room
  rather than the memory may limit Agent-HaSH.
- Only the use regime shows what reading does. A Hebbian read leaves W
  unchanged; a recurrent memory's state changes on every step, reads
  included. Each new arena's write in the use regime also comes after long
  reading, so it shows whether new goals still get in.
- A read is correct when the decoded goal is within 1.5 cells of s (chance
  about 0.02). Also measured: q's direction error, and confidence on
  held-out arenas never written (written against unwritten, as an AUC).

What the test is for: it removes the agent's failure modes (exploration, its
own paths, a controller learning to use the readout). It is not an upper
bound on agent success, since navigation needs only a direction and reads get
easier near the goal.

### 3.8 Readouts

- Generalisation in N: accuracy and q direction error against N, with the
  training length marked.
- Use (use regime): accuracy against steps since the arena's write, state
  carried; success of each new arena's write after long reading.
- Sample efficiency in training, as a learning curve: the number of goals a
  memory holds (the largest N whose gate it has passed) against training
  steps, from the curriculum arms. Hebbian holds its full capacity from step
  0, with no training.
- Accuracy and q error by distance from the goal.

### 3.9 Outcomes and how to read them

- **The fast-weight memory succeeds and the activity memory fails** (same
  neurons, same training): storage in activity is the problem.
- **Both learned memories fail:** learning a memory is the problem, and the
  Hebbian memory's advantage is that its write is designed and its keys come
  from the scaffold. On ξ keys the fast-weight memory contains the Hebbian
  memory as a special case, so a failure there means training did not find
  it.
- **The activity memory holds most goals at its trained N** on ξ keys (they
  are nearly orthogonal, close to the exact-keys case): the decision rests on
  generalisation beyond the trained N, the use regime and training cost. If
  the activity memory holds up on all of these offline, the agent test (S1)
  and the neuron sweep move up (wave 2).
- **The fast-weight memory succeeds on view keys:** the claim becomes "the
  scaffold supplies separated keys for free, where views need a learned key
  map". Weaker, but true, and better found by us than by a reviewer.
- **Learned memories fail on view keys:** the scaffold is necessary.

---

## 4. Figures

### Figure 6: part 1, no memory prior

One color per model throughout: Agent-HaSH black, each continual-learning
family its own hue, the meta-learned in-weights agent and the in-context
agent their own hues. The ablation ladder by line style: view only solid or
filled, grid code dotted (once the wave 2 priority-1 arm has run), ξ dashed
or open. Means with ±1 standard error over training seeds (§2.6).

| panel | content | readout |
|---|---|---|
| A | schematic of how each model takes in a new goal: into the weights (a controller with a gradient arrow), into activity (a recurrent loop), into memory synapses (Agent-HaSH's controller reading a Hebbian matrix over the scaffold); under each, what changes at test | |
| B | scatter of plasticity P (x) against final success ACC (y) at 10 arenas, the shared training length, on the default schedule, with the y = x line (on it, nothing forgotten; the drop below it is the amount forgotten), as in Cosyne Fig 3; every in-weights method, cloning and PPO, without and with ξ; the meta-learned in-weights agent; the in-context agent; Agent-HaSH; error bars on both axes; the best in-weights agent highlighted; the same scatter at 30 arenas and on the other schedule in the supplement | which model keeps what it learns |
| C | final success at 10 arenas against episodes per arena (10, 50, 100, 200, log x): best in-weights agent without and with ξ, meta-learned in-weights agent, in-context agent, Agent-HaSH | sample efficiency at test |
| D | success against N (1 to 30), same models, default schedule; one tick at the shared training N of 10 (or the N the curriculum reached, if lower) | generalisation in N |
| E | forgetting curve from the 30-arena runs: success on an arena against arenas learned since; inset, the in-context agent's two one-variable tests as two bars | where goals are lost |
| F | final success at 10 arenas, default schedule, against environment steps of training (log x), one curve per model, points at the shared checkpoint targets (1, 4, 16, 64, 160M, plus 2, 8, 32, 128M where cheap), Agent-HaSH's 16M steps and the 10× cap as vertical lines | sample efficiency in training; whether more training would help |

Panels B and C are scored at 10 arenas, inside the trained N of the models
that have one, so they separate forgetting and sample efficiency from
generalisation in N. Their stays (100 to 200 episodes per arena) are still
longer than any model trained with, as §2.6 notes. Panels D and E go beyond 10. For the models in D and E,
the 10-arena results are the first 10 blocks of their 30-arena runs.

Panel F is a learning curve per model on a shared axis, not a comparison of
total costs: the models' training does different jobs, so only the shape
(where each curve flattens, and at what level) is read across models.

### Figure 7: part 2, the storage (parked)

Hebbian black, fast weights one hue, activity another. Line style marks
training length (N_train 6, 12, curriculum). Means over seeds and held-out
lifetimes, with bands.

| panel | content | readout |
|---|---|---|
| A | schematic of the shared slot (ξ(x) and the flag in; a goal pattern out; nearest cell for the goal, q for the direction) and the three memories, each annotated with neurons, changing store and fixed weights; a side label, N² store for synapses against N for activity | |
| B | accuracy against N written (log x, 1 to about 100) on ξ keys; triangles mark training lengths; q direction error on a twin axis; chance as a dotted line | generalisation in N |
| C | use regime: accuracy on an arena against steps since its write, state carried; inset, success of a new write against the reading before it | use |
| D | learning curve: goals held (largest N passing the gate) against training steps (log x); Hebbian a flat line at its capacity from step 0, labelled "no training"; fast weights and activity memory as staircases from the curriculum's gate crossings, seeds thin and mean bold; the 300k-update budget as a dashed line | sample efficiency in training |
| E | grouped bars at N = 20: accuracy on ξ keys against view keys for each memory; the Hebbian view-key bar outlined as the keys experiment's result | keys |

---

## 5. Supplement

Supplement numbers follow the ground rule: rerun in the paper's setting, or
left out.

**S1. The learned memories inside the agent (parked with part 2).** Drop the activity
memory (and the fast-weight memory) into Agent-HaSH's controller in place of
the Hebbian memory, possible because all output a goal pattern. Agent-HaSH's
controller reads the size of q as its confidence (about 0.30 for the stored
goal against 0.07 for another arena's), so the dropped-in memory needs a
unit-norm output, its confidence mapped to q's size, and a target before the
store (ξ(x) or the Hebbian read). Freeze the memory during any PPO fine-tune
of the controller (PPO at the controller's learning rate erased the activity
memory before). Run if the activity memory holds up offline (§3.9).

**S2. The lookup-table memory (not in wave 1).** Key: the panorama view at
the goal; value: the goal's grid code; read by best match; direction from the
frozen grid MLP. It works on views because it picks one row instead of
summing all stored goals, so overlap between keys matters only when a wrong
row wins. Not the main model: it needs a dedicated unit per goal, a
winner-take-all read and a separately trained direction network. Included
only if rerun in the paper's setting.

**S3. The grid MLP against the encoder.** Both trained from random walks with
odometry, without goals: training data, sample cost and direction precision.
Agent-HaSH gets its direction from the memory's geometry with no separate
decoder. Source: `NN_CONTROL_PLAN.md` §1.8 and §6.4, on branch
`worktree-nn-generalization-control` (commit 9050eaf).

**S4. In-context agent in detail.** The pilot sizes; the two one-variable
test conditions (§2.6); the aided arm in full; the arena-identity probe; the
PPO arm's training curves and full results; the k = 20 arm if run.

**S5. Part 1 in detail.**
- Test arenas in the trained region against the held-out region, per model
  and input arm: does familiarity with scaffold positions help? Trained-region
  test arenas are minted with `place=same` and the 80-cell spacing enforced
  among them (`make_val_set` does not space `same` placements today, so this
  is a build).
- Per-arena success matrices for every model and arm, and each method's
  configuration selection.
- The best in-weights agent with the second pretraining (from Agent-HaSH's
  controller).
- The meta-learned in-weights agents' meta-training curves.
- Fading against overwriting: success on an arena against the number of
  arenas learned since, one curve per schedule (10, 50, 100, 200). Learning 5
  more arenas takes 50 updates at 10 per arena and 1,000 at 200. If the curves
  lie on top of each other, each new arena costs the same however long it
  took; if the longer schedules' curves fall faster, forgetting also grows
  with the experience since. The 10- and 50-episode runs go to 10 arenas, so
  for those schedules the comparison stays within 10 arenas.

**S6. Room for activity (parked with part 2).** The activity and fast-weight memories on
the exact-keys task (random keys, identical at write and read), with
1024-number keys and values, at 1,024 neurons. Run if the activity memory
fails in part 2: if it holds most goals there, its limit is learning to
write, not state size.

**S7. Part 2 in detail.** Capacity beyond about 100 arenas with closer
spacing, labelled as scaffold crowding (§3.7); test arenas in the trained
region against the held-out region (does familiarity with positions help a
memory?); accuracy
and q error by distance; confidence on
unwritten arenas; every arm's training curve; the neuron sweep if run.

**S8. The plastic-network memory as a separate module (open, §7).** A
meta-learned plastic network on views. Its question is now asked in part 1 by
the meta-learned in-weights agents. The module's own failure came from
overlap between view keys, so it supports the keys experiment, not a claim
about write rules.

---

## 6. Waves, runs and build

Time one run of each model type before launching batches: the rebuilt
in-weights agents use Agent-HaSH's controller (width 1024), much larger than
the old controls' GRU of width 128.

### Wave 1: what the paper needs

**Part 1**

| item | runs |
|---|---|
| Agent-HaSH: the run `navigate_embw_E4a95m2p_gseh`, seeds 42 and 43 trained (2026-12-02); seed 44 with the identical command and code, about 5 hours, launched 2026-12-02 from a detached worktree at 78cb61b on the pool (`cls_runs/code/pm_t1_agenthash_s44_wt78cb61b`), which nothing builds on, so that `run.json` records the commit (runbook D12), checkpoints every 25 updates | 1 training |
| Agent-HaSH on the protocol: 30 arenas at 100 and 200 episodes per arena; 10 arenas at 10 and 50 | evaluation |
| in-weights agents, native pretraining: without and with ξ | 2 pretrainings |
| every cloning method, without and with ξ, 10 arenas, 100 and 200 episodes per arena, 8 seeds (panel B; selects the best in-weights agent and the default schedule) | about 280 |
| configuration reselection per schedule: each method's existing grid at 100 and 200 episodes, 2 tuning seeds per configuration, on a separate tuning stream | count from the suite's grids |
| best in-weights agent, without and with ξ: 30 arenas at 100 and 200; 10 arenas at 10 and 50; 8 seeds | 64 |
| best in-weights agent from Agent-HaSH's controller, without and with ξ, 10 arenas, default schedule, 8 seeds | 16 |
| PPO, naive and EWC, without and with ξ, 10 arenas, 100 and 200 episodes per arena, 8 seeds | 64 |
| meta-learned in-weights agent (fully adapting start): meta-training without and with ξ, 2 seeds each; tests with plain steps and the best in-weights method, 30 arenas at 100 and 200, 10 arenas at 10 and 50, 4 protocol seeds per meta-training seed | 4 trainings, 128 tests |
| in-context agent: pilot (three-layer GRU, hidden 512 and 2048, one seed, with ξ); then the chosen size, without and with ξ, 2 seeds, trained until flat | 2 + 4 trainings |
| in-context agent, aided: decode pretraining with a displacement head, then DAgger with the auxiliary goal-vector loss; chosen size, with ξ, 2 seeds, trained until flat | 1 pretraining + 2 trainings |
| in-context agent by PPO: the chosen size, without and with ξ, 2 seeds, to the budget cap | 4 trainings |
| in-context agent on the protocol: 30 arenas at 100 and 200; 10 arenas at 10 and 50; its training structure to 30 arenas; the aided arm at 10 arenas on both schedules; the arena-identity probe | evaluation |
| in-context agent by PPO on the protocol: 10 arenas at 100 and 200 episodes per arena (panel B) | evaluation |
| training-curve evaluations at the shared checkpoint targets (§2.7), 10 arenas, 100 and 200 episodes per arena | evaluation |

**Part 2**

| item | runs |
|---|---|
| Hebbian on ξ, view and grid keys, capacity regime, N to about 100, held-out region (for the keys experiment in the earlier section) | evaluation, minutes |

The rest of part 2 is parked.

**Estimated cost:** about 1,000 to 2,400 GPU-hours (runbook §10, from
measured rates; the timing runs of gate G2 replace these numbers). Capacity
is up to 16 non-preemptible GPUs on `ou_bcs_normal` (8 A100, 8 H100) and 2
A100 on `pi_fiete`, plus up to 64 preemptible GPUs on `ou_bcs_low` for
short, restartable protocol and tuning runs, not 8 GPUs. By thread:
- foundation (smoke and timing runs): 20 to 40;
- Agent-HaSH (seed 44, 96 protocol runs, 288 training-curve runs): 25 to 80;
- the in-weights agents (2 pretrainings, about 650 tuning runs, 384 panel B
  runs, 80 best-agent runs, 160 training-curve runs): 150 to 450;
- the meta-learned agents (4 meta-trainings, 128 tests): 200 to 500;
- the in-context agent (2 pilots; 4 main, 2 aided and 4 PPO trainings to at
  most 160M; about 830 protocol and training-curve runs): 600 to 1,300;
- the Hebbian capacity test: under 5.

### Wave 2: priority 1 first, then triggered items

| item | trigger |
|---|---|
| **priority 1:** grid-code arm for the best in-weights agent, the meta-learned in-weights agent and the in-context agent (DAgger), with the same runs as their ξ arms | none; runs first after wave 1, to complete the ablation ladder (§2.1) |
| arena diversity: Agent-HaSH and the in-context agent (DAgger) trained on 20 fixed arenas (shared across both) instead of the stream, same total steps, 2 seeds each, tested on new arenas | none; runs after priority 1. Holds experience fixed and varies only the number of distinct arenas. Expected: Agent-HaSH transfers from 20 arenas (its memory carries what differs between arenas), the in-context agent memorises a small fixed set. Supplement figure, main text if the contrast is large; dropped from the story if they behave alike |
| **part 2 in full (§3):** fast-weight and activity memories on ξ keys at 1,024 neurons (N_train 6 and 12, curriculum with 2 seeds) and on view keys (curriculum, one seed); the Hebbian memory in the use regime; Figure 7 | parked (2026-12-01): designed, not planned to run |
| random-projection arm for the best in-weights agent | ξ helps the in-weights agents |
| XdG + SI with the arena inferred from a stored panorama per arena, labelled as carrying an explicit arena index | optional (runbook D3) |
| two-layer trunk arm of the meta-learned in-weights agents | the fully adapting arm shows promise |
| in-context agent with k = 20 | it fails on long stays (one-variable condition 1) |
| neuron sweep, 256 to 2,048, all three memories on ξ keys | the activity memory comes close to the synaptic memories at 1,024 |
| learned memories on view keys, more arms and seeds | the fast-weight memory looks promising on view keys |
| exact-keys room control (S6) | the activity memory fails in part 2 |
| learned memories inside the agent (S1) | the activity memory holds up offline |

Parked with part 2 (not planned to run): the part 2 row above and the four
items that depend on it, namely the neuron sweep, more view-key arms, the
exact-keys room control and the learned memories inside the agent (S1).

### Not run

PPO for CLEAR and XdG + SI (they need V-trace and a value head per method);
HNET (runbook D4); the in-context agent as an LSTM unless the pilot points to
it, at one layer, or at other sizes; 50-arena runs; learned memories on grid
keys; N_train = 3; the lookup-table and plastic-network memory reruns.

### Build, for wave 1

**Part 1**

| item | notes |
|---|---|
| shared environment spec (§1) and one seeded arena stream read by every model's code: `train_navigate` (Agent-HaSH, the in-context agent's lifetime stage), the in-weights agents' code and the meta-learning loop | check the arenas are identical across codebases (placement differs today) |
| 8 rows per lifetime (16 sequences per update) | in-context and meta-learned agents |
| checkpoints saved at the shared step targets (1, 2, 4, 8, 16, 32, 64, 128, 160M) | every model's training |
| alternatives' training past 1,000 updates cycles the same arena stream | in-context, in-weights and meta-learned training |
| Agent-HaSH seed 44: the run's command and code (78cb61b) unchanged | |
| in-weights agents rebuilt as Agent-HaSH's controller: network, polar head with step bounds, current-reward and previous-displacement channels | the existing continual-learning controls' code lacks both channels and bounds |
| ξ for the in-weights agents: arenas on the full scaffold (lambdas 11/12/13), per-arena ξ tables precomputed | the full ξ table is about 12 GB; parallel workers cannot each load it |
| PPO path with a value head in the continual-learning controls' code, for naive and EWC | |
| schedules counted in episodes; scoring by 20 held-out episodes after each block; per-update series; tuning stream per schedule (held-out half, protocol seeds 9001 and up, wall seeds disjoint from every test set) | §2.5, §2.6 |
| meta-learning loop for the fully adapting start, first-order, with update-free passes over earlier arenas | reuses the continual-learning controls' code |
| in-context agent lifetimes with k consecutive trials per new arena, then a pass over the earlier ones | `rollout/lifetime.py` protocol order |
| in-context agent on the protocol: held-out episodes from state copies; the two one-variable conditions | |
| the held-out protocol script: at 78cb61b `run_agenthash_heldout.sh` already takes the checkpoint and passes `--heldout_eval_steps`, but it uses `--env_seed`, which ignores `--split` (`agenthash.py`), at goal radius 0.5 with 5 arenas; it must read the per-stream test sets from the held-out half at goal radius 1 | |
| test sets minted per training stream (`--split place=ood,wall=held_out,goal=held_out`, val seed derived from stream and protocol seed), saved as files every model's code reads | §1 |
| aided arm: decode pretraining and displacement head for the in-context agent | `analysis/idea3/pretrain_decode.py`, §7.6 of `GRID_MLP_NAV_PLAN.md` |
| arena-identity probe on the in-context agent's block-end states | §2.7 |

**Part 2**

Wave 1, for the keys experiment:

| item | notes |
|---|---|
| part 2 arenas from the shared generator and stream: held-out half at 80-cell spacing for tests | replaces `EnvPool`'s own placement |
| `eval_many.py`: the Hebbian memory on ξ, view and grid keys in the capacity regime, writes by `motion.py` searches, q error, held-out region | |

Parked, for the rest of part 2:

| item | notes |
|---|---|
| new interface in `train_experience.py`: key input, value ξ(s) at the flag, pattern and confidence outputs, cell-softmax loss with learned temperature, decode gate | |
| ξ in the part 2 pipeline: the encoder on GPU for all cells of each arena | `train_experience.py` works in 12 grid phases today |
| `motion.py` movement with non-pursuing revisits, the §3.5 lifetime structure and copy reads, in `train_experience.py` and `eval_many.py` | replaces the one-cell walks |
| training arenas from the shared generator's training half | |
| fast-weight cell ported from `recall_probe.py`, readout from y only, 1024 × 1024 | |
| `eval_many.py`: the fast-weight and activity memories, the use regime, confidence AUC | |

## 7. Open decisions

1. Decided 2026-12-02: Agent-HaSH is the run `navigate_embw_E4a95m2p_gseh`
   (§1), seeds 42 and 43 trained and seed 44 to match. It replaces
   `navigate_embw_E4a95qp_gseh` (decided 2026-12-01), which lacks the
   two-step q channel. Its pre-loaded goals came from the whole scaffold,
   accepted and stated in the methods.
2. Decided 2026-12-01: the reward inputs carry that run's goal and time
   reward, and its shaped reward enters only PPO returns (§2.4); the
   alternatives train up to about 10 times its 16M steps (§2.5).
3. Decided 2026-12-01, changed 2026-12-10: the in-weights agents get the
   oracle's goal-directed labels only after their own first arrival at the
   goal in each arena (the loss is masked before it), and the meta-learned
   agent's inner loop uses the same rule. Labels from the first episode, the
   first choice, let ER with ξ reach final success 1.0 without ever needing to
   find a goal (runbook §0.4, 12-10).
4. S1 and the wave 2 items: decide when their triggers are read.
5. S8, the plastic-network memory as a separate module: keep (rerun) or drop,
   now that its question is asked in part 1.
6. Dropped (2026-11-30): a hybrid arm, the in-context agent also learning by
   gradient steps at test. Its question (activity and weights together)
   combines two questions already asked, and matters only if each half
   partly works.

## 8. Checks for the Agent-HaSH section (not this one)

Checks a reviewer will ask for, which belong with the main Agent-HaSH results:
- Memory lesion: Agent-HaSH on the protocol with its memory cleared. If it
  drops to search level, the memory is doing the work.
- Goal swap: after a store, replace the stored goal with another location.
  If the agent goes to the new place, it follows the memory, not its weights.
- Retention against time since the arena was last seen.
- First-find rates: how fast the agent finds a goal it has never stored.
- Hebbian capacity: the memory alone as N grows, and where the scaffold's
  room (arenas that fit at a given spacing) limits it. From the Hebbian
  capacity test in wave 1, with the closer-spacing crowding curve; these
  moved here from part 2 when it was parked.
- Seeds: three or more training seeds for every Agent-HaSH result.
