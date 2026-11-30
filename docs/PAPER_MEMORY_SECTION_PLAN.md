# Paper section plan: why this memory

Revision 8, 2026-11-30. One section of the Agent-HaSH paper, written for a
neuroscience audience. Decisions are agreed with Jack; background is in
`GRID_MLP_NAV_PLAN.md` (§7, §7b, §10) and `CONTINUAL_CONTROLS_PLAN.md`.

## At a glance

**Question.** After the main results, a reader asks: is Agent-HaSH's memory
the right solution, or would another memory do as well?

**Claim.** A memory that stores each goal with one synaptic write on scaffold
keys generalises to new arenas and to more arenas than it was built for, with
no training, and learns each goal from one visit. The alternatives fail on
generalisation, on sample efficiency, or on both. The claim covers the memory
classes tested here, not every possible memory.

**Two parts.**

| part | what varies | models | test |
|---|---|---|---|
| 1. No memory prior | where a network keeps goals when nothing tells it what to store | in-weights agents with plain or meta-learned pretraining (weights), the in-context agent (activity), Agent-HaSH | the agent, on the continual protocol |
| 2. Agent-HaSH's memory prior | how the goal is stored, with keys, store moment and neuron count fixed | Hebbian memory, fast-weight memory, activity memory; ξ, grid-code and view keys | the memory alone, offline |

**Two named readouts.**
- Generalisation: to new arenas and to more arenas than training showed
  (both parts), and to new places on the scaffold (part 2).
- Sample efficiency: experience needed to learn a new goal at test, and
  training needed to build the ability beforehand.

**Biological readings.** Each alternative stands for a familiar proposal,
which the text names:

| model | reading |
|---|---|
| in-weights agents | slow learning in synapses, as in neocortex in complementary learning systems |
| in-context agent | persistent activity in a recurrent network trained across many tasks, as in prefrontal meta-reinforcement learning (Wang et al. 2018) |
| activity memory | a dedicated working-memory circuit that holds goals in persistent activity |
| fast-weight memory | fast synaptic plasticity whose inputs and outputs are learned |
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

**Scope.** Run everything in this plan, then choose what the main text shows
by rules fixed now (§1, "Main text and supplement"). The main text stays
lean; everything else goes to the supplement unless it changes the story.

**Ground rule.** Every number in the paper comes from runs in the paper's
setting. Earlier runs set the recipes and say what to expect; they are not
cited as results.

## Contents

1. Shared setting
2. Part 1: alternatives with no memory prior
3. Part 2: Agent-HaSH's memory prior, only the storage varied
4. Figures
5. Supplement
6. Runs and build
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

**Agent-HaSH.** Retrained with the panorama view, with at least three seeds.
Which recipe is on hold (§7, decision 1); items that depend on it are marked
**[recipe]**. Every other result in the paper moves to the same model, so the
paper has one Agent-HaSH. Its controller trains with other arenas' goals
pre-loaded in memory (d0_base: 0 to 10, so up to 11 goals stored). Keep that
count below the largest test N, so the tests show the controller using a
fuller memory than it trained with. The memory itself has no N in training.

**Trial structure.**

| | what happens at the goal | what comes next |
|---|---|---|
| Agent-HaSH's training **[recipe]** | `task3r_k2_h128`: teleport to a random cell of the same arena, the controller's state carries. d0_base: its exploit regime pre-loads the goal and never stores; its explore regime has goals off | `task3r`: more search and revisits in the same rollout, so a store pays off on the next touch |
| the in-context agent's and the meta-learned in-weights agents' training | the trial ends | k consecutive trials in the new arena, then a pass over the earlier arenas (§2.5) |
| every test | the trial ends on arrival (`evaluation/protocols.py`, ENDS_ON_ARRIVAL) | the next trial starts at a random cell |

For the in-context agent, teleporting and starting a new trial in the same
arena are the same experience: its state carries either way, and supervised
training has no returns. What matters is consecutive trials in the new arena.

**Environment, the same for every model.**
- View: the near-wall code (60 rays, wall resolution 4) plus the distal
  panorama (`--distal_amp 1.0`).
- Continuous movement, steps of 0.5 to 1.0 cells, polar action head.
- Goal radius 1 (Fig 3 scored at 0.5 to match the old controls; the paper's
  tests use 1). Sampled actions at evaluation.

**The panorama gives every view an arena identity.** Each arena's panorama is
a fixed random pattern, the same from every cell, so one view tells a model
which arena it is in. This holds for every model, Agent-HaSH included. It
removes one excuse from part 1: a model that knows its arena and still loses
the goal fails at storing, not at recognising.

**The encoded state ξ(x).** The scaffold encoder's pattern at the agent's
true cell, 1024 numbers: the pattern Agent-HaSH's memory stores and reads.
Different arenas get nearly orthogonal patterns. The raw grid code is
periodic and does not separate arenas as well. When fed to a network, ξ is
scaled to unit variance per element (as stored it has unit norm, about 0.03
per element).

**Main text and supplement.** Fixed now, before any results:
- Each family of continual-learning methods (regularisation, replay,
  isolation, plus naive) is shown in the main text by one method: the one
  with the best final success at 20 arenas on the 200-episode schedule,
  under the suite's own configuration rule, with native pretraining.
- The in-context agent is shown at its best size and cell by the same
  measure.
- The main text shows each of these without and with ξ, beside Agent-HaSH.
- The supplement holds everything else: every method, the PPO rows, the
  second pretraining, the random-projection arm and the meta-learned
  in-weights agents. Any of these moves to the main text if it changes the
  story, for example if a model in it matches Agent-HaSH.

---

## 2. Part 1: alternatives with no memory prior

### 2.1 Question

Does the task need a memory prior at all, or can a network that is free to
store anything, in weights or in activity, solve it?

### 2.2 Models

| model | where a new goal goes | input arms |
|---|---|---|
| in-weights agents | the controller's weights, by gradient steps at test | without ξ; with ξ; with ξ through a fixed random projection (best method per family only) |
| meta-learned in-weights agents | the controller's weights, by gradient steps at test, from a meta-learned start | without ξ; with ξ |
| in-context agent | its activity; weights frozen at test | without ξ; with ξ |
| Agent-HaSH | its memory's synapses, one Hebbian write per arena | (none) |

Part 1 then crosses where goals live with how the network was prepared:

| | plain pretraining | meta-learned across lifetimes |
|---|---|---|
| weights | in-weights agents | meta-learned in-weights agents |
| activity | (not meaningful) | in-context agent |

**In-weights agents.** Every behaviour-cloning method in the suite (naive,
EWC, SI, XdG + SI, replay, CLEAR, multi-head, ...), plus PPO versions with
one method per family: naive; EWC (regularisation); CLEAR with V-trace
restored (replay; the repo's CLEAR has it stripped); XdG + SI (isolation).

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
weights. The random-projection arm (ξ to about 128 numbers, arenas still
nearly orthogonal) checks that a gain comes from the information, not from
the extra weights.

### 2.3 How each model learns across arenas

| | before the test | during the test | a new goal goes into |
|---|---|---|---|
| in-weights agents | pretraining on many arenas (§2.5) | gradient steps on each new arena in turn, with each method's protection against forgetting | the weights |
| meta-learned in-weights agents | meta-trained across short lifetimes of arenas learned in sequence (§2.5) | gradient steps on each new arena in turn, plain and with the best regular method | the weights |
| in-context agent | trained across many lifetimes of several arenas, gradient through whole lifetimes; then frozen | no weight updates; the state carries through the test | the activity |
| Agent-HaSH | controller trained by RL across many arenas; then frozen | no weight updates; one Hebbian write per arena | the memory's synapses |

`CONTINUAL_CONTROLS_PLAN.md` already names the in-context agent's setup as
its in-context control (§5.2), "the one result that would genuinely hurt"
the claim. The in-context agent extends it by carrying the state across
arenas instead of resetting it for each.

**The in-weights agents learn the goal without finding it.** An in-weights
agent never sees its labels; they are the oracle's moves and enter only the
loss. But every oracle move points toward the goal from the first episode in
an arena, so each gradient step writes the goal into the weights whether or
not the network reached it. The in-context agent and Agent-HaSH get the goal
only when they reach it. This favours the in-weights agents (§7, decision 3).

### 2.4 Inputs

Every part 1 model gets Agent-HaSH's controller inputs, minus the memory
readout:
- the view (§1);
- current reward, which carries the at-goal signal at test;
- previous reward, previous action, previous displacement.

Previous reward carries the goal reward across a teleport in Agent-HaSH's
training (it resets only with `reset_state_on_teleport`), but every test
trial ends at the goal, so at test it never does. The reward channels carry
one reward function for every model, fixed with Agent-HaSH's recipe (§7,
decision 2). The ξ arms add ξ.

### 2.5 Training

**In-weights agents: Agent-HaSH's controller without its memory.** The same
network and action head as the retrained Agent-HaSH's controller **[recipe]**
(d0_base's is a vanilla RNN of width 1024; `task3r_k2_h128`'s has width 128),
the same inputs, and the same training arena regime as Agent-HaSH's recipe
**[recipe]** (d0_base: 20 fixed arenas; `task3r`: 3 arenas with goals
redrawn; the existing continual-learning controls pretrain on a fixed pool of
32). Two pretrainings:

| pretraining | what it answers |
|---|---|
| native: the suite's behaviour cloning, with the matched network, inputs and arenas | "you gave them a prior that suits your model": here the network finds its own solution |
| from Agent-HaSH's trained controller, memory input zeroed | "they were trained differently": here pretraining is identical |

Test-time learning is the same for both: behaviour cloning on oracle moves
with each method, and the PPO rows. Each method's configuration is reselected
under sampled evaluation for each schedule, on a separate tuning stream of
arenas, by the suite's own rule.

**Meta-learned in-weights agents.** The same inputs and arenas as the
in-weights agents.
- What we already know. OML splits a network into a trunk and a head;
  meta-training shapes the trunk so that, at test, learning only the head
  does not disturb earlier tasks. In this task, learning only the head on a
  normally pretrained trunk was harmful: retention 0.043 against a 0.044
  reference, and success on the current arena 0.40 against 0.75
  (`CONTINUAL_CONTROLS_LOG.md`, 2026-08-31, result P4). The head is the
  action layer, about 260 weights, and a frozen trunk does not represent a
  goal it has never seen. With one recurrent layer there is no choice
  between "head only" and "everything", so the log did not run §5.1 and
  listed what must come first: a two-layer trunk and a first-order outer
  loop.
- Two arms:
  1. Two-layer trunk. The bottom layer is meta-learned and frozen at test;
     the top layer and the head learn at test.
  2. A meta-learned starting point in which every weight learns at test
     (first-order). This asks whether a good start alone makes sequential
     learning interfere less.
- Inner loop: one lifetime of a few arenas learned in sequence, a few
  cloning steps per arena, in the trial structure of the in-context agent's
  lifetimes. Optionally a learning rate per weight (the plastic-network
  memory's α).
- Outer loss: the cloning loss on every arena of the lifetime, measured at
  its end, so forgetting is in the loss.
- Trained short, tested long: meta-training uses a few steps per arena, so
  the 10-episode schedule is the closest test and its main readout.

**In-context agent: train short, test long.** No network can be trained on a
whole test lifetime: at 20 arenas Fig 3's schedule has about 4,000
store-allowed episodes and about 42,000 held-out ones. So the in-context
agent trains on short lifetimes, and the test measures generalisation.
- Supervised DAgger: the teacher searches (toward the nearest unvisited cell)
  before the arena's goal is found and goes straight to it after; the
  student drives from the start and the teacher only labels.
- Training lifetimes: up to 6 arenas, a curriculum from 2 to 6. Block i is k
  consecutive trials in the new arena, then one pass over the earlier
  arenas: 39 trials at 6 arenas with k = 4. The gradient runs through each
  whole lifetime. Consecutive trials make a store pay off on the next trial;
  returns to earlier arenas train holding several goals. Main arms k = 4;
  one arm k = 20, to narrow the gap to the test's long stays.
- No auxiliary goal-vector loss in the main arms (it imposes goal storage,
  the prior this baseline must lack); it goes to the supplement.
- Cell and size: one layer at hidden 256, 512, 1024 and 2048, as a GRU and as
  an LSTM (the LSTM held more goals in the exact-keys test); three layers at
  one size; two seeds each. An optional arm adds the single-arena grid-decode
  pretraining.
- One-goal pass check: before reading a multi-arena failure as memory, the
  model must reach a goal it has found reliably and by a near-straight path.
  Otherwise the failure may be in turning position into direction.

**Matched budget.** The in-context agent's training, the in-weights agents'
pretraining and the meta-learned in-weights agents' meta-training use the
same number of environment steps as Agent-HaSH's own training **[recipe]**
(d0_base u725: 725 updates of 1,280 episodes, 928k episodes and about 186M
environment steps; both its regimes run every episode to the 200-step cap),
stated in the methods.

**Recipe choices from earlier runs** (lessons, not results):
1. Train whole lifetimes in protocol order, with the state carried across
   trials and arenas. Storing a goal pays off only on a later trial in that
   arena, and holding it pays off only on returns after other arenas, so the
   gradient has to cross trial boundaries back to the store.
2. Start every trial at a random cell and move the agent after each goal
   touch. A walker that heads to a found goal lets the network re-read the
   goal from its own path instead of holding it.
3. Let the student drive from the start. Teacher-driven stages left a gap
   between the teacher's states and the student's.
4. Redraw walls and move arenas across the scaffold every update. A fixed set
   of arenas was memorised.
5. Recall fell with arrival order. Balanced pretraining fixed this on
   synthetic recall but was no better on the protocol; balancing the loss
   in real-task lifetimes is untested.
6. Use a curriculum on arenas per lifetime. Under a strict gate, recurrent
   memories held about as many goals as they were trained on.
7. Use Adam at 3e-4. At 1e-3 no recurrent memory passed about 4 goals.
8. Use two or more seeds, scored at four or more checkpoints and reported as
   a series; scores swung 0.2 to 0.3 between checkpoints.

### 2.6 Protocol

Fig 3's schedule at 20 arenas: per update, one store-allowed episode in the
current arena (200-step cap), then one held-out episode from a random start
in every arena seen so far (100-step cap). Results at 5 arenas are the first
five blocks of the same run.
- Schedules of 10, 50 and 200 store-allowed episodes per arena, for every
  model. The short ones measure sample efficiency at test. Cloning updates
  once per episode, as in Fig 3; PPO groups episodes into its own updates,
  and the schedule counts episodes, so every model gets the same experience.
- Scoring at short schedules: Fig 3's final-20% window is 2 updates at 10
  per arena, too few. Score every schedule the same way: after each arena's
  block, a fixed number of held-out episodes (20) in every arena seen.
- The in-context agent changes no weights in an update. Its state carries
  through the store-allowed episodes, and each held-out episode runs from a
  copy of the state, so evaluation does not change its memory, as
  Agent-HaSH's held-out episodes do not store.
- The in-context agent's long test changes two things at once: more arenas
  (20 against 6) and much longer stays (200 trials per arena against about
  4). Two extra test conditions change one at a time, both cheap since its
  weights do not change:
  1. the training lifetime structure at N = 20 and 50 (only N changes);
  2. Fig 3's 200 episodes per arena at N = 6 (only the stay changes).

### 2.7 Readouts

- Final success (ACC), plasticity (P) and forgetting (F) from the success
  matrix a[k, j].
- Success weighted by path length (SPL), in place of path ratio on successful
  trials, which rewards a model for succeeding only on easy trials.
- Success on each arena by the order it arrived.
- Forgetting curve: success on arena j against the number of arenas learned
  since. In one schedule, time and new arenas move together, so this curve
  does not separate fading from overwriting; the comparison across schedules
  that can is in the supplement (S5).
- Sample efficiency at test: final success against episodes per arena (10,
  50, 200), and the per-update learning curve in a new arena (from the
  per-update series, not the final-window a[k, k]).
- Success against training experience: final success on the continual
  protocol at checkpoints along each model's training, against environment
  steps (log axis). It shows whether each curve has flattened within the
  matched budget, so a failure cannot be put down to too little training.
  - The models train differently (PPO, cloning, DAgger, meta-training) but
    share the currency (environment steps) and the budget, which allows one
    axis. The supervised models get a label every step against a reward,
    which favours them; the caption says so.
  - At least 5 log-spaced checkpoints per run, with seeds.
  - Agent-HaSH and the in-context agent: score their own training
    checkpoints directly (evaluation only).
  - In-weights agents and meta-learned in-weights agents: each point is a
    full test-time run from that pretraining checkpoint; the best method per
    family at 5 arenas, and 20 arenas only at the final checkpoint.
- Success against N for every model. A 20-arena run gives N = 1 to 20.
  Agent-HaSH and the in-context agent change no weights at test, so they
  also run to N = 50; the in-weights agents stop at 20. The curve means
  different things:
  - the in-context agent and the meta-learned in-weights agents:
    generalisation beyond the lifetime length they were trained on (marked);
  - Agent-HaSH: its controller using a memory fuller than it trained with
    (marked; the memory itself has no N in training);
  - the in-weights agents: no training N; the curve shows forgetting as
    arenas pile up.

### 2.8 Outcomes and how to read them

- **The in-weights agents and the in-context agent fail, Agent-HaSH
  succeeds.** The expected result: without a memory prior, neither weights
  nor activity keeps the goals.
- **The in-weights agents with ξ forget much less.** Nearly orthogonal inputs
  send each arena's gradient into weight directions the others do not use,
  the reason a Hebbian memory on these keys does not interfere. Then the
  scaffold alone prevents interference, and Agent-HaSH's edge is sample
  efficiency at test: one write per arena against many updates. The short
  schedules carry this result.
- **The meta-learned in-weights agents stop forgetting.** Untested in
  continuous navigation, and the plastic-network memory failed offline on
  view keys; ξ makes success more likely. If they succeed, learning in
  weights is possible here, and Agent-HaSH's edge is sample efficiency at
  test and generalisation in N beyond their training length.
- **The in-context agent with ξ matches Agent-HaSH at 5 arenas but not
  beyond.** Read it through the two one-variable conditions (§2.6): failure
  under condition 1 is about N, failure under condition 2 is about long
  stays.
- **The in-context agent matches Agent-HaSH at every N and schedule.** Then a
  network with no memory prior can do the task, and the claim narrows to
  cost: training (panel F) and the model's reliance on a matched training
  structure. This would be the result that hurts, and it should be reported
  as such.

---

## 3. Part 2: Agent-HaSH's memory prior, only the storage varied

### 3.1 Questions

1. Given scaffold keys, a separate memory, the store at the goal and the
   same number of neurons, must the goal be stored in synapses, or could
   activity hold it?
2. Could a learned memory make its own keys, from the raw grid code without
   the encoder, or from the senses without the scaffold?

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

**Neurons matched.** Every memory gets the same population, 1,024 neurons in
the main runs. Each has two kinds of numbers, both reported:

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
- **Neuron sweep:** 256, 512, 1,024 and 2,048 neurons for all three; goals
  held against neurons. The Hebbian memory at fewer neurons uses fixed random
  projections of its keys and values down to that size. This answers
  "Hebbian wins by being bigger": at each population size, the question is
  which storage holds more.

**Hebbian memory (Agent-HaSH's).** At the flag, add value × keyᵀ to the
matrix W; each step, read W × key(x). On ξ keys the key is the value:
W += ξ(s) ξ(s)ᵀ, read W ξ(x), the sum of the stored goal patterns, each
weighted by its similarity to the current cell. On grid and view keys it pairs
the key with the value: W += ξ(s) key(s)ᵀ, read W key(x). Nothing is trained.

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

### 3.4 Three key conditions

Each condition gives every memory one key format and nothing else, so within
a condition only the storage varies.

| condition | key input, every step | value at the flag | what it asks |
|---|---|---|---|
| ξ keys | ξ(x), the encoder's pattern | ξ(s) | storage alone: all three memories get identical input |
| grid keys | the grid code the encoder reads | ξ(s) | can a learned memory replace the encoder? |
| view keys | the live view as a direction-aligned canvas (below) | ξ(s) | can a learned memory do without the scaffold? |

In the grid and view conditions the activity memory sees ξ only at the flag,
as the value; a ξ input every step would hand it the encoder's keys.

- **Grid keys.** ξ is computed from the grid code, so the grid code carries
  all of ξ's information, but not its separation: the raw code is periodic,
  so different arenas are not nearly orthogonal in it. Making them so is the
  encoder's job. A learned memory here has everything the scaffold knows and
  has to learn its own keys.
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

This makes a 3 × 3 grid. Its Hebbian cells on grid keys and on view keys are
the keys experiment from the earlier section ("why the encoder?" and "why the
scaffold?"), shown again for reference.

### 3.5 Data

Everything in part 2 is synthetic: scripted movement through simulated
arenas, with no agent. That is what "offline" means here.

- **Arenas.** `EnvPool` (`analysis/idea2/lifetimes.py`): 20 × 20 arenas, each
  with its own walls (wall resolution 4, 60 rays) and panorama. A training
  pool of 4,000 and a held-out pool of at least 1,000 for tests (the default
  is 300, below the Hebbian memory's N = 1000). Each lifetime places its
  arenas at random offsets on the scaffold, with random goal cells. Training
  placements avoid one region of the scaffold; test arenas come from both the
  trained and the held-out region.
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
  The learning curve (panel G) is read inside it: the training step at which
  the curriculum passes the gate at each N.
- **Arms**, for the fast-weight and activity memories, in all three key
  conditions: training lifetimes of N_train = 3, 6 and 12 arenas, no
  curriculum; a curriculum on lifetime length, two seeds; Adam 3e-4. At
  1,024 neurons, plus the neuron sweep for the curriculum arm.

### 3.7 The offline test

Two regimes, because one cannot do both jobs:

| regime | what is written and read | N | measures |
|---|---|---|---|
| capacity | N held-out arenas, each written once by a search; then reads at random cells and headings of every arena, each from a copy of the final state | 1 to 300; Hebbian to 1000 | generalisation in N and in place |
| use | the full lifetime structure of §3.5 on held-out arenas, scored on every step of the revisits with the state carried | up to about 20 to 50 | reading in sequence; whether new goals still get in after long reading |

- The use regime grows as N²: block i revisits i arenas, so N = 300 would be
  about 45,000 visits. The capacity regime stays cheap.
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
- Goals held against neurons (the sweep), per memory.
- Generalisation in place: test arenas in the held-out scaffold region
  against the trained region.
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
  moves to the main text.
- **The neuron sweep:** synaptic storage should hold more goals per neuron at
  every size. If the activity memory closes the gap as neurons grow, the
  claim becomes one of cost and size, not of kind.
- **Learned memories succeed on grid keys while Hebbian fails there:** the
  encoder exists to make a fixed one-shot write work; a learned memory can
  make its own keys from the grid code.
- **Learned memories fail on grid keys too:** the encoder's separation of
  arenas matters even for learned memories.
- **The fast-weight memory succeeds on view keys:** the claim becomes "the
  scaffold supplies separated keys for free, where views need a learned key
  map". Weaker, but true, and better found by us than by a reviewer.
- **Learned memories fail on view keys:** the scaffold is necessary.

---

## 4. Figures

### Figure: part 1, no memory prior

Main text shows the representatives chosen by the rule in §1; the full sets
are in the supplement.

| panel | content | readout |
|---|---|---|
| A | schematic of how each model takes in a new goal: weights, activity, memory | |
| B | final success and forgetting at 5 and 20 arenas: one in-weights agent per family and the in-context agent, each without and with ξ; Agent-HaSH | ACC, F |
| C | final success against episodes per arena (10, 50, 200), same models | sample efficiency at test |
| D | success against N, same models; N to 50 for Agent-HaSH and the in-context agent; training N marked for the in-context agent and Agent-HaSH | generalisation in N |
| E | forgetting curve: success on an arena against the number of arenas learned since | where goals are lost |
| F | final success against environment steps of training, one curve per model, at 5 arenas | sample efficiency in training; whether more training would help |

Panel F is a learning curve per model on a shared axis, not a comparison of
total costs: the models' training does different jobs, so only the shape
(where each curve flattens, and at what level) is read across models.

### Figure: part 2, the storage

| panel | content | readout |
|---|---|---|
| A | schematic of the shared interface and the three memories, with neurons, store and fixed weights | |
| B | accuracy and q error against N on ξ keys at 1,024 neurons; training lengths marked | generalisation in N |
| C | goals held against neurons (256 to 2,048), per memory | storage per neuron |
| D | the 3 × 3 grid: ξ, grid-code and view keys for each memory, at fixed N | keys |
| E | held-out scaffold region against trained region | generalisation in place |
| F | use regime: accuracy against steps since the write; new writes after long reading | use |
| G | learning curve: goals held (largest N passing the gate) against training steps, log x axis; Hebbian a flat line at its capacity from step 0; fast weights and activity memory as staircases from the curriculum's gate crossings | sample efficiency in training |

---

## 5. Supplement

Supplement numbers follow the ground rule: rerun in the paper's setting, or
left out.

**S1. The learned memories inside the agent.** Drop the activity memory (and
the fast-weight memory) into Agent-HaSH's controller in place of the Hebbian
memory, possible because all output a goal pattern. Agent-HaSH's controller
reads the size of q as its confidence (about 0.30 for the stored goal against
0.07 for another arena's), so the dropped-in memory needs a unit-norm output,
its confidence mapped to q's size, and a target before the store (ξ(x) or the
Hebbian read). Freeze the memory during any PPO fine-tune of the controller
(PPO at the controller's learning rate erased the activity memory before).
Moves to the main text if the activity memory holds up offline (§3.9).

**S2. The lookup-table memory.** Rerun in the paper's setting. Key: the
panorama view at the goal; value: the goal's grid code; read by best match;
direction from the frozen grid MLP. It works on views because it picks one row
instead of summing all stored goals, so overlap between keys matters only when
a wrong row wins. Not the main model: it needs a dedicated unit per goal, a
winner-take-all read and a separately trained direction network.

**S3. The grid MLP against the encoder.** Both trained from random walks with
odometry, without goals: training data, sample cost and direction precision.
Agent-HaSH gets its direction from the memory's geometry with no separate
decoder. Source: `NN_CONTROL_PLAN.md` §1.8 and §6.4, on branch
`worktree-nn-generalization-control` (commit 9050eaf).

**S4. In-context agent in detail.** The two one-variable test conditions
(§2.6); the k = 20 arm; GRU against LSTM; the auxiliary goal-vector loss; the
grid-decode pretraining; PPO training; the full size and depth curves.

**S5. Part 1 in detail.**
- Every continual-learning method, cloning and PPO, both pretrainings, every
  input arm, with per-arena success matrices and configuration selection.
- The meta-learned in-weights agents, both arms, with meta-training curves.
- Fading against overwriting: success on an arena against the number of
  arenas learned since, one curve per schedule (10, 50, 200). Learning 5 more
  arenas takes 50 updates at 10 per arena and 1,000 at 200. If the curves lie
  on top of each other, each new arena costs the same however long it took;
  if the 200 curve falls faster, forgetting also grows with the experience
  since.

**S6. Room for activity.** The activity and fast-weight memories on the
exact-keys task (random keys, identical at write and read), with 1024-number
keys and values to match part 2, at 1,024 neurons. If the activity memory
holds most goals there, its limit is learning to write, not state size.

**S7. Part 2 in detail.** Accuracy and q error by distance; confidence on
unwritten arenas; every arm's training curve; the full neuron sweep.

**S8. The plastic-network memory as a separate module (open, §7).** A
meta-learned plastic network on views. Its question is now asked in part 1 by
the meta-learned in-weights agents. The module's own failure came from overlap
between view keys, so it supports the keys experiment, not a claim about
write rules.

---

## 6. Runs and build

Time one run of each model type before launching batches: the rebuilt
in-weights agents use Agent-HaSH's controller (width 1024 under d0_base),
much larger than the old controls' GRU of width 128.

### Part 1

| item | kind | notes |
|---|---|---|
| Agent-HaSH retrained with the panorama, 3+ seeds, checkpoints saved along training | run | **[recipe]**; pre-loaded goals below the largest test N |
| in-weights agents rebuilt as Agent-HaSH's controller: network, polar head with step bounds, current-reward and previous-displacement channels | build | the existing continual-learning controls' code lacks both channels and bounds |
| ξ for the in-weights agents: arenas placed on the full scaffold (lambdas 11/12/13), per-arena ξ tables precomputed | build | the full ξ table is about 12 GB; parallel workers cannot each load it |
| identical arenas across the in-weights agents, agenthash.py and train_navigate | build and check | placement differs today |
| PPO path with a value head in the continual-learning controls' code; CLEAR with V-trace restored | build | |
| schedules counted in episodes; scoring by 20 held-out episodes after each block; per-update series; tuning stream per schedule | build | §2.6 |
| in-weights agents, cloning: every method × 2 pretrainings × 2 arms (without, with ξ) × 3 schedules × 8 seeds | run | about 860 runs |
| in-weights agents, random-projection arm: best method per family × 2 pretrainings × 3 schedules × 8 seeds | run | about 190 runs |
| in-weights agents, PPO: 4 methods × native pretraining × 2 arms × 3 schedules × 8 seeds | run | about 190 runs |
| meta-learning loops: two-layer trunk split, and a fully adapting meta-learned start; first-order | build | reuses the continual-learning controls' code |
| meta-learned in-weights agents: 2 arms × 2 input arms × 8 seeds, plain steps and the best regular method at test | run | 10-episode schedule as main readout |
| in-context agent lifetimes with k consecutive trials per new arena, then a pass over the earlier ones | build | `rollout/lifetime.py` protocol order |
| in-context agent: DAgger recipe; GRU and LSTM; 4 sizes; 3 layers at one size; k = 4 and k = 20; 2 input arms; 2 seeds | run | §2.5 |
| in-context agent on the protocol: held-out episodes from state copies; the two one-variable test conditions | build | §2.6 |
| Agent-HaSH and the in-context agent at N = 50 | run | no weight updates at test |
| training-curve evaluations: 5+ log-spaced checkpoints per model and seed | run | panel F; checkpoints must be saved along training |
| `run_agenthash_heldout.sh` on the new Agent-HaSH, with the held-out flags from main | build | it hardcodes d0_base and lacks `--heldout_eval_steps` on this branch |

### Part 2

| item | kind | notes |
|---|---|---|
| new interface in `train_experience.py`: key input, value ξ(s) at the flag, pattern and confidence outputs, cell-softmax loss with learned temperature, decode gate | build | |
| ξ in the part 2 pipeline: the encoder on GPU for all cells of each arena | build | `train_experience.py` works in 12 grid phases today |
| `motion.py` movement with non-pursuing revisits, the §3.5 lifetime structure and copy reads, in `train_experience.py` and `eval_many.py` | build | replaces the one-cell walks |
| training placements that avoid a held-out scaffold region; held-out arena pool of 1,000+ | build | `--n_eval_envs` defaults to 300 |
| fast-weight cell ported from `recall_probe.py`, readout from y only, 1024 × 1024 | build | |
| `eval_many.py`: the Hebbian and fast-weight memories (both key forms, random projections for the sweep), the capacity and use regimes, q error, confidence AUC, held-out region | build | |
| fast-weight and activity memories, three key conditions, N_train 3, 6, 12 and curriculum, at 1,024 neurons; neuron sweep for the curriculum arm | run | |
| Hebbian on the test, three key conditions, N to 1000, neuron sweep | run | minutes |
| exact-keys control with 1024-number keys and values (S6) | run | `recall_grid.py` change |
| lookup-table memory rerun (S2) | run | |

## 7. Open decisions

1. Agent-HaSH's retraining recipe: d0_base's or `task3r_k2_h128`'s, with the
   panorama. On hold. It sets the items marked **[recipe]**: Agent-HaSH's
   training trial structure, the in-weights agents' width and training
   arenas, and the matched budget.
2. The reward function carried by the reward channels, fixed with decision 1.
3. The in-weights agents' labels: keep the oracle's goal-directed labels from
   the first episode (conservative), or give search labels before the find,
   as the in-context agent's teacher does.
4. S1 in the main text or the supplement: decide after part 2's offline
   results.
5. S8, the plastic-network memory as a separate module: keep (rerun) or drop,
   now that its question is asked in part 1.

## 8. Checks for the Agent-HaSH section (not this one)

Checks a reviewer will ask for, which belong with the main Agent-HaSH results:
- Memory lesion: Agent-HaSH on the protocol with its memory cleared. If it
  drops to search level, the memory is doing the work.
- Goal swap: after a store, replace the stored goal with another location.
  If the agent goes to the new place, it follows the memory, not its weights.
- Retention against time since the arena was last seen.
- First-find rates: how fast the agent finds a goal it has never stored.
- Hebbian capacity: the memory alone to N = 1000.
- Generalisation to new places on the scaffold for the whole agent.
- Seeds: three or more training seeds for every Agent-HaSH result.
