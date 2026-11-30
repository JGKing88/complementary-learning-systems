# Paper section plan: why this memory

Revision 7, 2026-11-30. One section of the Agent-HaSH paper, written for a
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
| 2. Agent-HaSH's memory prior | how the goal is stored, with keys and store moment fixed | Hebbian memory, fast-weight memory, activity memory; ξ, grid-code and view keys | the memory alone, offline |

**Names.** Five models carry over from earlier work, where they had other
names:

| name here | earlier name | what it is |
|---|---|---|
| lookup-table memory | idea 1 (`GRID_MLP_NAV_PLAN.md`) | a row per goal, keyed by the panorama view at the goal |
| plastic-network memory | idea 2 (`GRID_MLP_NAV_PLAN.md`) | a small network that stores goals by gradient steps |
| in-context agent | idea 3 (`GRID_MLP_NAV_PLAN.md`) | one recurrent network that navigates and holds goals in its activity |
| activity memory | idea 4 (`GRID_MLP_NAV_PLAN.md`) | a separate recurrent module (an LSTM) that holds goals in its activity |
| in-weights agents | the continual-learning controls (`CONTINUAL_CONTROLS_PLAN.md`, Cosyne Fig 3) | a controller that learns each new arena by gradient steps on its weights, with a continual-learning method (naive, EWC, replay, ...) |

**Two named readouts in both parts.**
- Generalisation: to new arenas, to more arenas than training showed, and
  to new places on the scaffold.
- Sample efficiency: experience needed to learn a new goal at test, and
  training needed to build the ability beforehand.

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
view keys. It uses part 2's offline test, so one test runs through both. The
positive case for Agent-HaSH (scaffold keys that separate arenas, a direction
read from the memory's geometry) also comes from those sections. This section
opens by pointing back to them; on its own it argues by elimination.

**Agent-HaSH.** Retrained with the panorama view (decided; which recipe is on
hold, §7), with at least three seeds. Every other result in the paper moves to
the same model, so the paper has one Agent-HaSH. Its controller trains with
other arenas' goals pre-loaded in memory (d0_base: 0 to 10, so up to 11 goals
stored). Keep that count below the largest test N, so the tests show the
controller using a fuller memory than it trained with. The memory itself has
no N in training.

**Trial structure.**

| | what happens at the goal | what comes next |
|---|---|---|
| Agent-HaSH's training | teleport to a random cell of the same arena; the controller's state carries | more search and revisits in the same rollout, so a store pays off on the next touch |
| the in-context agent's and the meta-learned in-weights agents' training | the trial ends | k consecutive trials in the new arena, then a pass over the earlier arenas (§2.5) |
| every test | the trial ends on arrival (`evaluation/protocols.py`, ENDS_ON_ARRIVAL) | the next trial starts at a random cell |

For the in-context agent, teleporting and starting a new trial in the same arena are the
same experience: its state carries either way, and supervised training has no
returns. What matters is consecutive trials in the new arena.

**Environment, the same for every model.**
- View: the near-wall code (60 rays, wall resolution 4) plus the distal
  panorama (`--distal_amp 1.0`).
- Continuous movement, steps of 0.5 to 1.0 cells, polar action head.
- Goal radius 1. Sampled actions at evaluation.

**The panorama gives every view an arena identity.** Each arena's panorama is
a fixed random pattern, the same from every cell, so one view tells a model
which arena it is in. This holds for every model, Agent-HaSH included. It
removes one excuse from part 1: a model that knows its arena and still loses
the goal fails at storing, not at recognising.

**The encoded state ξ(x).** The scaffold encoder's pattern at the agent's
true cell, 1024 numbers: the pattern Agent-HaSH's memory stores and reads.
Different arenas get nearly orthogonal patterns. The raw grid code is not used,
because it is periodic and does not separate arenas as well. When fed to a
network, ξ is scaled to unit variance per element (as stored it has unit norm,
about 0.03 per element).

---

## 2. Part 1: alternatives with no memory prior

### 2.1 Question

Does the task need a memory prior at all, or can a network that is free to
store anything, in weights or in activity, solve it?

### 2.2 Models

| model | where a new goal goes | input arms |
|---|---|---|
| in-weights agents | the controller's weights, by gradient steps at test | without ξ; with ξ; with ξ through a fixed random projection |
| meta-learned in-weights agents | the controller's weights, by gradient steps at test; pretraining meta-learned so that sequential steps do not interfere | without ξ; with ξ |
| in-context agent, a plain GRU | its activity; weights frozen at test | without ξ; with ξ |
| Agent-HaSH | its memory's synapses, one Hebbian write per arena | (none) |

Part 1 then crosses where goals live with how the network was prepared:

| | plain pretraining | meta-learned across lifetimes |
|---|---|---|
| weights | in-weights agents | meta-learned in-weights agents |
| activity | (not meaningful) | in-context agent |

**In-weights agents.** Every behaviour-cloning method in the suite (naive, EWC, SI,
XdG + SI, replay, CLEAR, multi-head, ...), plus PPO versions with one method
per family:
- naive;
- EWC (regularisation);
- CLEAR with V-trace restored (replay; the repo's CLEAR has it stripped);
- XdG + SI (isolation).

**Meta-learned in-weights agents** are the strongest form of learning in weights: a
network whose starting point is trained so that gradient steps on a new arena
leave the earlier ones intact. The plan for the continual-learning controls names this its
strongest control (`CONTINUAL_CONTROLS_PLAN.md` §5.1, OML and ANML), never run. It is
also the original question of the plastic-network memory (can meta-learning make gradient writes in
weights stop interfering?), asked of the controller's own weights instead of
a separate module on view keys.

**The in-context agent** answers one objection: the task might not need explicit goal
storage. It is judged only on behaviour and decides for itself what to
keep. Every trial starts at a random cell, so whatever it keeps has to locate
the goal from anywhere.

**The ξ arms** give a network the scaffold's position code with no memory.
The panorama already supplies arena identity, so ξ adds position and the
scaffold's separation of arenas. The random-projection arm (ξ to about 128
numbers, arenas still nearly orthogonal) checks that any gain comes from the
information, not from the extra input weights (about 400k at hidden 128).

### 2.3 How each model learns across arenas

| | before the test | during the test | a new goal goes into |
|---|---|---|---|
| in-weights agents | pretraining on many arenas (§2.5) | gradient steps on each new arena in turn, with each method's protection against forgetting | the weights |
| meta-learned in-weights agents | meta-trained across short lifetimes of arenas learned in sequence (§2.5) | plain gradient steps on each new arena in turn, plus the best regular method | the weights |
| in-context agent | trained across many lifetimes of several arenas, gradient through whole lifetimes; then frozen | no weight updates; the state carries through the test | the activity |
| Agent-HaSH | controller trained by RL across many arenas; then frozen | no weight updates; one Hebbian write per arena | the memory's synapses |

The plan for the continual-learning controls already names this setup as its in-context control
(`CONTINUAL_CONTROLS_PLAN.md` §5.2), "the one result that would genuinely
hurt" the claim. The in-context agent extends it by carrying the state across arenas instead
of resetting it for each.

**The in-weights agents learn the goal without finding it.** An in-weights agent never sees
its labels; they are the oracle's moves and enter only the loss. But every oracle
move points toward the goal from the first episode in an arena, so each
gradient step writes the goal into the weights whether or not the network
reached it. The in-context agent and Agent-HaSH get the goal only when they reach it. This
favours the in-weights agents (open decision, §7).

### 2.4 Inputs

Every part 1 model gets Agent-HaSH's controller inputs, minus the memory
readout:
- the view (§1);
- current reward, which carries the at-goal signal (previous reward resets
  at each goal, so it never carries it);
- previous reward, previous action, previous displacement.

The reward channels carry one reward function for every model, fixed when
Agent-HaSH is retrained (§7). The ξ arms add ξ.

### 2.5 Training

**In-weights agents: Agent-HaSH's controller without its memory.** The same network
and action head as the retrained Agent-HaSH's controller (d0_base's is a
vanilla RNN of width 1024), the same inputs, and the same training arenas,
redrawn every update (the existing continual-learning controls pretrain on a fixed pool of 32).
Two pretrainings, and each method reports the better:

| pretraining | what it answers |
|---|---|
| native: the suite's behaviour cloning, with the matched network, inputs and arenas | "you gave them a prior that suits your model": here the network finds its own solution |
| from Agent-HaSH's trained controller, memory input zeroed | "they were trained differently": here pretraining is identical |

Test-time learning is the same for both: behaviour cloning on oracle moves
with each method, and the PPO rows. Each method's configuration is reselected
under sampled evaluation by the suite's own rule.

**Meta-learned in-weights agents.** The same network, inputs and arenas as the
in-weights agents.
- Outer loop: learns the controller's starting weights, and optionally a
  learning rate per weight (the plastic-network memory's α), across many lifetimes.
- Inner loop: one lifetime of a few arenas learned in sequence, a few cloning
  steps per arena on oracle moves, in the trial structure of the in-context agent's
  lifetimes.
- Outer loss: the cloning loss on every arena of the lifetime, measured at
  its end, so forgetting is in the loss.
- First version: OML's split (meta-learn the representation, update only the
  head in the inner loop) with first-order gradients. Backpropagating through
  200 steps per arena is out of reach, so this is trained short and tested
  long, like the in-context agent.
- At test: plain gradient steps on each new arena (OML's claim is that plain
  steps stop interfering), and the best regular method on top.

**In-context agent: train short, test long.** No network can be trained on a whole test
lifetime (at 20 arenas, Fig 3's schedule is about 4,000 episodes), so the in-context agent
trains on short lifetimes and the test measures length generalisation.
- Supervised DAgger: the teacher searches (toward the nearest unvisited cell)
  before the arena's goal is found and goes straight to it after; the
  student drives from the start and the teacher only labels.
- Training lifetimes: up to 6 arenas, a curriculum from 2 to 6. Block i is k
  consecutive trials in the new arena (k about 3 to 5), then one pass over
  the earlier arenas: 39 trials at 6 arenas with k = 4. The gradient runs
  through each whole lifetime. Consecutive trials make a store pay off on the
  next trial, as Agent-HaSH's teleports do and as the test's back-to-back
  episodes in the current arena do; returns to earlier arenas train holding
  several goals.
- No auxiliary goal-vector loss in the main arms (it imposes goal storage, the
  prior this baseline must lack); it goes to the supplement.
- One layer at hidden 256, 512, 1024 and 2048, plus three layers at one size;
  two seeds each. An optional arm adds the single-arena grid-decode
  pretraining.
- One-goal pass check: before reading a multi-arena failure as memory, the
  model must reach a goal it has found reliably and by a near-straight path.
  Otherwise the failure may be in turning position into direction.
- Reported twice: on held-out lifetimes of the training length, and on the
  long test schedules.

**Matched budget.** The in-context agent's training, the in-weights agents' pretraining and the
meta-learned in-weights agents' meta-training use the same number of environment
steps, stated in the methods.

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
5. Weight the loss so each arrival position gets equal gradient. In
   protocol-order lifetimes the last goal gets a small share; balancing fixed
   this on synthetic recall and is untested on the protocol.
6. Use a curriculum on arenas per lifetime. Under a strict gate, recurrent
   memories held about as many goals as they were trained on.
7. Use Adam at 3e-4. At 1e-3 no recurrent memory passed about 4 goals.
8. Use two or more seeds, scored at four or more checkpoints and reported as
   a series; scores swung 0.2 to 0.3 between checkpoints.

### 2.6 Protocol

Fig 3's schedule at 5 and 20 arenas: per update, one store-allowed episode in
the current arena (200-step cap), then one held-out episode from a random
start in every arena seen so far (100-step cap).
- 200 updates per arena, as in Fig 3, plus short schedules of 10 and 50 for
  every model. The short schedules measure sample efficiency at test.
- The in-context agent changes no weights in an update. Its state carries through the
  store-allowed episodes, and each held-out episode runs from a copy of the
  state, so evaluation does not change its memory, as Agent-HaSH's held-out
  episodes do not store.

### 2.7 Readouts

- Final success (ACC), plasticity (P) and forgetting (F) from the success
  matrix a[k, j].
- Success weighted by path length (SPL), in place of path ratio on successful
  trials, which rewards a model for succeeding only on easy trials.
- Success on each arena by the order it arrived.
- Retention against time since the arena was last seen, in episodes. This
  separates decay from interference.
- Sample efficiency at test: final success against episodes per arena (10,
  50, 200), and the per-update learning curve in a new arena (from the
  per-update series, not the final-window a[k, k]).
- Success against training experience: final success on the continual
  protocol at checkpoints along each model's training, against environment
  steps (log axis). It shows whether each curve has flattened within the
  matched budget, so a failure cannot be put down to too little training.
  - The models train differently (PPO, cloning, DAgger, meta-training) but
    share the currency (environment steps) and the budget, which is what
    allows one axis. The supervised models get a label every step against a
    reward, which favours them; the caption says so.
  - At least 5 log-spaced checkpoints per run, with seeds; single
    evaluations swing too much to read a trend from fewer.
  - Agent-HaSH and the in-context agent: score their own training checkpoints directly
    (evaluation only).
  - In-weights agents and meta-learned in-weights agents: each point is a full test-time run
    of sequential learning from that pretraining checkpoint. To bound the
    cost, the best method per family at 5 arenas on Fig 3's schedule; 20
    arenas only at the final checkpoint.
- Success against N for every model. A 20-arena run's success matrix gives
  the final success after each block, so N = 1 to 20 comes from one run.
  Agent-HaSH and the in-context agent change no weights at test, so they also run to N =
  50; the in-weights agents stop at 20 (50 × 200 gradient updates per run). The curve
  means different things:
  - the in-context agent and the meta-learned in-weights agents: generalisation beyond the lifetime
    length they were trained on (marked);
  - Agent-HaSH: its controller using a memory fuller than it trained with
    (marked; the memory itself has no N in training);
  - the in-weights agents: no training N; the curve shows forgetting as arenas pile
    up.

### 2.8 Outcomes and how to read them

- **The in-weights agents and the in-context agent fail, Agent-HaSH succeeds.** The expected result:
  without a memory prior, neither weights nor activity keeps the goals.
- **The in-weights agents with ξ forget much less.** Nearly orthogonal inputs send each
  arena's gradient into weight directions the others do not use, the reason a
  Hebbian memory on these keys does not interfere. Then the scaffold alone
  prevents interference, and Agent-HaSH's edge is sample efficiency at test:
  one write per arena against many updates. The short schedules carry this
  result.
- **The meta-learned in-weights agents stop forgetting.** OML and ANML worked on
  classification; continuous navigation is untested, and the plastic-network memory failed
  offline on view keys. With ξ, nearly orthogonal inputs make it more likely.
  If they succeed, learning in weights is possible here, and Agent-HaSH's edge
  is sample efficiency at test (one write against many gradient steps) and
  generalisation in N beyond their training length.
- **The in-context agent with ξ matches Agent-HaSH at 5 arenas.** Read it through
  generalisation in N: it is trained on up to 6 arenas, so 20 and 50
  arenas and retention against time decide it.

---

## 3. Part 2: Agent-HaSH's memory prior, only the storage varied

### 3.1 Questions

1. Given scaffold keys, a separate memory and the store at the goal, must
   the goal be stored in synapses, or could activity hold it?
2. Could a learned memory make its own keys, from the raw grid code without
   the encoder, or from the senses without the scaffold?

### 3.2 The shared interface

All three memories fill the slot Agent-HaSH's memory fills.

- **In, each step:** the key input (§3.4), and the store flag, which is 1 at
  the first arrival at the arena's goal. At the flag the agent stands on the
  goal, so ξ(x) there is ξ(goal), the value to store.
- **Out, each step:** an estimate of the current arena's goal pattern, in the
  1024-number space of ξ, normalised.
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

The fast-weight memory against the activity memory changes only where the
goal is stored. The Hebbian memory against the fast-weight memory changes
only designed against learned. Without the middle row, a failure of the
activity memory could mean only that learned memories are hard.

**Hebbian memory (Agent-HaSH's).** At the flag, add ξ(goal) ξ(goal)ᵀ to the
matrix W. Each step, read W ξ(x): the sum of the stored goal patterns, each
weighted by its similarity to the current cell, so the current arena's goal
dominates. Nothing is trained. W is 1024 × 1024.

**Fast-weight memory.** A matrix M, zero at the start of each lifetime, and three
learned maps. Each step:
1. Key: k = normalise(W_k · key input).
2. Write, only at the flag: M ← M + k vᵀ, with v = W_v ξ(x).
3. Read: y = Mᵀ k; output = normalise(W_r y).

W_k, W_v and W_r are trained exactly as the activity memory is (same data, loss,
optimiser, curriculum), then frozen; at test only M changes. M has 4,096
numbers, the size of the activity memory's state. The cell exists in
`analysis/idea4/recall_probe.py` and has to be ported to the arena trainer.

**Activity memory.** An LSTM steps on [key input, flag, value input], and a
linear readout of its state gives the output. Trained, then frozen, so at test a goal lives
only in its state. Width 2048 (state 4,096 numbers), with a width sweep (1024,
2048, 4096).

**Size.** Hebbian's matrix has about a million numbers, 256 times the
activity memory's state. The fast-weight memory at matched size and the LSTM width sweep answer
"Hebbian wins by being bigger".

### 3.4 Three key conditions

Each condition gives every memory one key format and nothing else, so within
a condition only the storage varies.

| condition | key input, every step | value at the flag | what it asks |
|---|---|---|---|
| ξ keys | ξ(x), the encoder's pattern | ξ(goal) | storage alone: all three memories get identical input |
| grid keys | the grid code the encoder reads | ξ(goal) | can a learned memory replace the encoder? |
| view keys | the live view (near-wall code plus panorama) | ξ(goal) | can a learned memory do without the scaffold? |

In the grid and view conditions the activity memory sees ξ only at the flag, as the
value; a ξ input every step would hand it the encoder's keys.

- **Grid keys.** ξ is computed from the grid code, so the grid code carries
  all of ξ's information, but not its separation: the raw code is periodic,
  so different arenas are not nearly orthogonal in it. Making them so is the
  encoder's job. A learned memory here has everything the scaffold knows and
  has to learn its own keys.
- **View keys.** The panorama gives every view an arena identity, so a
  learned key map on views might succeed.

This makes a 3 × 3 grid. Its Hebbian cells on grid keys and on view keys are
the keys experiment from the earlier section ("why the encoder?" and "why the
scaffold?"), shown again for reference.

### 3.5 Data

Everything in part 2 is synthetic: scripted movement through simulated
arenas, with no agent. That is what "offline" means here.

- **Arenas.** `EnvPool` (`analysis/idea2/lifetimes.py`): 20 × 20 arenas, each
  with its own walls (wall resolution 4, 60 rays) and panorama. A training
  pool of 4,000 and a separate held-out pool for tests. Each lifetime places
  its arenas at random offsets on the scaffold, with random goal cells.
  Training placements avoid one region of the scaffold; test arenas come from
  both the trained and the held-out region.
- **Movement.** Agent-like continuous movement (`analysis/idea4/motion.py`):
  unit steps in any direction from a float position, snapped to the nearest
  cell, facing the direction travelled, as the agent moves.
  - A search is a wander from a random start, then an approach to the goal.
    Its last step is the first arrival, where the flag is 1.
  - A revisit is an approach from a random start, flag 0.

  Earlier memories trained on one-cell steps along an axis broke on the
  agent's own movement, where about a quarter of steps change cell
  diagonally and a tenth do not change cell (`GRID_MLP_NAV_PLAN.md` §7b.14).
- **Lifetime structure.** The same as the in-context agent's training lifetimes (§2.5):
  block i is k consecutive trials in the new arena (the first a search, the
  rest revisits), then one revisit to each earlier arena. Part 1 and part 2
  share a trial structure, with scripted paths in place of the agent.
- **Each step's input.** The condition's key at the current cell and heading
  (ξ, the grid code or the view; §3.4), and the flag. At the flag, ξ(x) is
  ξ(goal), the value. The Hebbian memory writes ξ(goal) at the flag and reads
  on every step.

### 3.6 Training the learned memories

`analysis/idea4/train_experience.py`, with the new interface and the data of
§3.5. Its current one-cell walks and lifetime structure both change.
- **Loss: score against the arena's cells.** A softmax over the similarity
  of the output to every cell's pattern in the current arena, cross-entropy to
  the goal cell.
  - Applied on every step once the current arena's goal is stored, at cells
    more than 1.5 cells from the goal. Closer than that, the cell's own
    pattern is nearly the answer, so a memory could score without
    remembering.
  - A confidence term on every step: 1 once the current arena's goal is
    stored, 0 before.
  - Not a plain cosine to ξ(goal), which is too flat: the encoder's cosine is
    0.985 two cells away, so a cosine gate of 0.95 passes outputs about 4
    cells off.
- **Gate on decode accuracy** within 1.5 cells, not on cosine.
- **Arms**, for the fast-weight and activity memories, in all three key conditions:
  training lifetimes of N_train = 3, 6 and 12 arenas, no curriculum; a
  curriculum on lifetime length, two seeds; Adam 3e-4.

### 3.7 The offline test

Two regimes, because one cannot do both jobs:

| regime | what is written and read | N | measures |
|---|---|---|---|
| capacity | N held-out arenas, each written once by a search; then reads at random cells of every arena, each from a copy of the final state | 1 to 300; Hebbian to 1000 | generalisation in N and in place |
| use | the full lifetime structure of §3.5 on held-out arenas, scored on every step with the state carried | up to about 20 to 50 | reading in sequence; whether new goals still get in after long reading |

- The use regime grows as N²: block i revisits i arenas, so N = 300 would be
  about 45,000 trials. The capacity regime stays cheap.
- Only the use regime shows what reading does. A Hebbian read leaves W
  unchanged; a recurrent memory's state changes on every step, reads
  included. Each new arena's write in the use regime also comes after long
  reading, so it shows whether new goals still get in.
- A read is correct when the decoded goal is within 1.5 cells (chance about
  0.02). Also measured: q's direction error, and confidence on held-out
  arenas never written.

What the test is for: it removes the agent's failure modes (exploration,
drift onto its own paths, a controller learning to use the readout). It is
not an upper bound on agent success, since navigation needs only a direction
and reads get easier near the goal.

### 3.8 Readouts

- Generalisation in N: accuracy and q direction error against N, with the
  training length marked.
- Generalisation in place: test arenas in the held-out scaffold region
  against the trained region.
- Use (use regime): accuracy against steps since the arena's write, state
  carried; success of each new arena's write after long reading.
- Sample efficiency in training: steps to reach the decode criterion at each
  N, per learned memory. Hebbian needs none.
- Accuracy and q error by distance from the goal.

### 3.9 Outcomes and how to read them

- **The fast-weight memory succeeds and the activity memory fails** (same training): storage in
  activity is the problem.
- **Both learned memories fail:** learning a memory is the problem, and
  Hebbian's advantage is that its write is designed and its keys come from
  the scaffold.
- **The activity memory holds most goals at its trained N** on ξ keys (they are
  nearly orthogonal, close to the exact-keys case): the decision rests on
  generalisation beyond the trained N, sequential reads and training cost.
  If the activity memory holds up on all of these offline, the agent test (S1) moves to the
  main text.
- **Learned memories succeed on grid keys while Hebbian fails there:** the
  encoder exists to make a fixed one-shot write work; a learned memory can
  make its own keys from the grid code.
- **Learned memories fail on grid keys too:** the encoder's separation of
  arenas matters even for learned memories.
- **The fast-weight memory succeeds on view keys:** the claim becomes "the scaffold
  supplies separated keys for free, where views need a learned key map".
  Weaker, but true, and better found by us than by a reviewer.
- **Learned memories fail on view keys:** the scaffold is necessary.

---

## 4. Figures

### Figure: part 1, no memory prior

| panel | content | readout |
|---|---|---|
| A | schematic of how each model takes in a new goal: weights, activity, memory | |
| B | final success and forgetting at 5 and 20 arenas: every continual-learning method (cloning and PPO, each input arm), the meta-learned in-weights agents, the in-context agent (each arm), Agent-HaSH | ACC, F |
| C | final success against episodes per arena (10, 50, 200): best in-weights agent per family, meta-learned in-weights agents, in-context agent, Agent-HaSH | sample efficiency at test |
| D | success against N, every model; N to 50 for Agent-HaSH and the in-context agent; training N marked for the in-context agent, the meta-learned in-weights agents and Agent-HaSH | generalisation in N |
| E | success against time since the arena was last seen | where goals are lost |
| F | final success against environment steps of training, one curve per model (best method per family for the in-weights agents), at 5 arenas | sample efficiency in training; whether more training would help |

Panel F is a learning curve per model on a shared axis, not a comparison of
total costs: the models' training does different jobs, so only the shape
(where each curve flattens, and at what level) is read across models.

### Figure: part 2, the storage

| panel | content | readout |
|---|---|---|
| A | schematic of the shared interface and the three memories | |
| B | accuracy and q error against N on ξ keys; Hebbian, fast-weight and activity memories; training lengths marked | generalisation in N |
| C | the 3 × 3 grid: ξ, grid-code and view keys for each memory, at fixed N | keys |
| D | held-out scaffold region against trained region | generalisation in place |
| E | accuracy against reads since the write (state carried); new writes after long reading | use |
| F | training steps to reach the criterion against N, log axis | sample efficiency in training |

---

## 5. Supplement

Supplement numbers follow the ground rule: rerun in the paper's setting, or
left out.

**S1. The learned memories inside the agent.** Drop the activity memory (and the fast-weight memory)
into Agent-HaSH's controller in place of the Hebbian memory, possible because
all output a goal pattern. Needs a unit-norm output, a target before the store
(ξ(x) or the Hebbian read), and the memory frozen during any PPO fine-tune of
the controller (PPO at the controller's learning rate erased the activity memory before).
Moves to the main text if the activity memory holds up offline (§3.9).

**S2. The lookup-table memory.** Rerun in the paper's setting. Key: the panorama
view at the goal; value: the goal's grid code; read by best match; direction
from the frozen grid MLP. It works on views because it picks one row instead
of summing all stored goals, so overlap between keys matters only when a wrong
row wins. Not the main model: it needs a dedicated unit per goal, a
winner-take-all read and a separately trained direction network.

**S3. The grid MLP against the encoder.** Both trained from random walks with
odometry, without goals: training data, sample cost and direction precision.
Agent-HaSH gets its direction from the memory's geometry with no separate
decoder. Source: `NN_CONTROL_PLAN.md` §1.8 and §6.4, which exists only at
commit 9050eaf.

**S4. In-context agent variants.** With the auxiliary goal-vector loss; with the
grid-decode pretraining; under PPO; the full size and depth curves.

**S5. Part 1 in detail.** Per-arena success matrices for every model and arm;
each continual-learning method's configuration selection; both pretrainings per method;
the random-projection arm; the meta-learned in-weights agents' meta-training curves and
their OML split against full meta-learning, if both are run.

**S6. Room for activity.** The activity and fast-weight memories on the exact-keys task
(random keys, identical at write and read), with 1024-number keys and values
to match part 2. If the activity memory holds most goals there, its limit is learning to
write, not state size.

**S7. Part 2 in detail.** Accuracy and q error by distance; confidence on
unwritten arenas; every arm's training curve.

**S8. The plastic-network memory as a separate module (open, §7).** A meta-learned plastic
network on views. Its question is now asked in part 1 by the meta-learned
in-weights agents. The module's own failure came from overlap between view keys, so it
supports the keys experiment, not a claim about write rules.

---

## 6. Runs and build

### Part 1

| item | kind | notes |
|---|---|---|
| Agent-HaSH retrained with the panorama, 3+ seeds | run | recipe on hold (§7); pre-loaded goals below the largest test N |
| in-weights agents rebuilt as Agent-HaSH's controller: network, polar head with step bounds, current-reward and previous-displacement channels | build | the existing continual-learning controls' code lacks both channels and bounds |
| ξ for the in-weights agents: arenas placed on the full scaffold (lambdas 11/12/13), per-arena ξ tables precomputed | build | the full ξ table is about 12 GB; parallel workers cannot each load it |
| identical arenas across the in-weights agents, agenthash.py and train_navigate | build and check | placement differs today |
| PPO path with a value head in the continual-learning controls' code; CLEAR with V-trace restored | build | |
| in-weights agents: two pretrainings × three input arms; every cloning method and the four PPO methods; 5 and 20 arenas; 10, 50, 200 episodes per arena; 8 seeds | run | |
| meta-training loop around the in-weights agents' cloning step: lifetimes of arenas in sequence, outer loss over all arenas, OML split, first-order | build | reuses the continual-learning controls' code |
| meta-learned in-weights agents: both input arms, 8 seeds, plain steps and the best regular method at test | run | |
| in-context agent lifetimes with k consecutive trials per new arena, then a pass over the earlier ones | build | `rollout/lifetime.py` protocol order |
| in-context agent: DAgger recipe, sizes, depth, two seeds, both arms | run | §2.5 |
| Agent-HaSH and the in-context agent at N = 50 | run | no weight updates at test |
| training-curve evaluations: 5+ log-spaced checkpoints per model and seed on the protocol; for the in-weights agents and meta-learned in-weights agents, a test-time run per checkpoint (best method per family, 5 arenas) | run | panel F; checkpoints must be saved along training |
| in-context agent on the protocol: held-out episodes from state copies | build | |
| short schedules and per-update series in the protocol for every model | build | |
| `run_agenthash_heldout.sh` on the new Agent-HaSH, with the held-out flags from main | build | it hardcodes d0_base and lacks `--heldout_eval_steps` on this branch |

### Part 2

| item | kind | notes |
|---|---|---|
| new interface in `train_experience.py`: key input, value at the flag, goal-pattern output, cell-softmax loss, decode gate | build | |
| `motion.py` movement and the §3.5 lifetime structure in `train_experience.py` and `eval_many.py` | build | replaces the one-cell walks |
| fast-weights cell ported from `recall_probe.py` | build | |
| `eval_many.py`: the Hebbian and fast-weight memories, the capacity and use regimes (§3.7), q error, confidence on unwritten arenas, held-out region | build | |
| fast-weight and activity memories, all three key conditions, N_train 3, 6, 12 and curriculum; LSTM width sweep | run | |
| Hebbian on the test, all three key conditions, N to 1000 | run | minutes |
| exact-keys control with 1024-number keys and values (S6) | run | `recall_grid.py` change |
| lookup-table memory rerun (S2) | run | |

## 7. Open decisions

1. Agent-HaSH's retraining recipe: d0_base's or `task3r_k2_h128`'s, with the
   panorama. On hold.
2. The reward function carried by the reward channels, fixed with decision 1.
3. The in-weights agents' labels: keep the oracle's goal-directed labels from the
   first episode (conservative), or give search labels before the find, as
   the in-context agent's teacher does.
4. S1 in the main text or the supplement: decide after part 2's offline
   results.
5. S8, the plastic-network memory as a separate module: keep (rerun) or drop, now that its
   question is asked in part 1.

## 8. Checks for the Agent-HaSH section (not this one)

Checks a reviewer will ask for, which belong with the main Agent-HaSH results:
- Memory lesion: Agent-HaSH on the protocol with its memory cleared. If it
  drops to search level, the memory is doing the work.
- Goal swap: after a store, replace the stored goal with another location.
  If the agent goes to the new place, it follows the memory, not its weights.
- Retention against time since the arena was last seen.
- First-find rates: how fast the agent finds a goal it has never stored.
- Hebbian capacity: the memory alone to N = 1000.
- Seeds: three or more training seeds for every Agent-HaSH result.
