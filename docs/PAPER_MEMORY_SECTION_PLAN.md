# Paper section plan: why this memory (2026-11-29, revision 2)

One section of the Agent-HaSH paper, for a neuroscience audience. It answers
the question a reader asks after the main results: is Agent-HaSH's memory the
right solution, or would another memory do as well? Agreed with Jack on
2026-11-29; the design discussion is in `GRID_MLP_NAV_PLAN.md` §7 and §7b.

Every number in the paper comes from runs in the paper's setting. Earlier runs
in other settings set the training recipes and say what to expect; they are
not cited as results.

## 0. The argument

The task asks a memory to store a new goal from one experience, keep every
earlier goal as new arenas keep arriving, and do this with no retraining at
test. The number of goals is open-ended.

1. Networks with no memory prior fail. The continual-learning controls keep
   goals in their weights, and a plain recurrent network (idea 3) keeps them
   in activity. Neither matches Agent-HaSH.
2. With Agent-HaSH's memory prior (scaffold keys, a separate memory, the
   store at the goal), only the write varies. Storing the goal in synapses
   with one Hebbian write works for any number of goals. Holding it in a
   recurrent module's activity (idea 4) works only up to the number of goals
   it was trained on, and each extra goal costs more training than the last.

The claim covers these memory classes. It does not claim that no memory could
do better.

## 1. Where the section sits

- Before it, in the main results: the keys experiment. A Hebbian memory works
  with scaffold keys and fails with non-scaffold keys (views). It runs on the
  offline test of §3.4, so one test runs through both.
- The positive case for Agent-HaSH (scaffold keys that separate arenas, a
  direction read from the memory's geometry) comes from those earlier
  sections. This section opens by pointing back to them; on its own it argues
  by elimination.

## 2. Part 1: alternatives with no memory prior

### 2.1 Question

Does the task need a memory prior at all, or can a network that is free to
store anything, in weights or in activity, solve it?

### 2.2 Models

| model | where goals live | status |
|---|---|---|
| continual-learning controls (naive, EWC, SI, XdG + SI, replay, CLEAR, multi-head, ...) | slow weights | rerun, §2.6 |
| the same controls with the encoded state as an extra input | slow weights | new |
| idea 3, a plain GRU | activity | new, recipe in §2.6 |
| idea 3 with the encoded state as an extra input | activity | new |
| Agent-HaSH, trained with the panorama (§6, decision 3) | Hebbian memory on scaffold keys | goal radius 1 (Fig 3 scored d0_base at 0.5 to match the controls; it trained at 1.0) |

The encoded state is ξ(x), the scaffold encoder's pattern at the agent's
true cell, the same pattern Agent-HaSH's memory stores and reads. The arms
with it ask whether the scaffold alone, without a fast memory, rescues a
network with no memory prior. Arenas sit at different places on the scaffold
and the encoder makes them nearly orthogonal, so ξ(x) tells the network which
arena it is in, much as XdG's oracle task id does. It could cut interference
for the controls, and it gives idea 3 its position without learning path
integration. Use the encoder's output, not the raw grid code, which is
periodic and does not separate arenas as well.

Three safeguards for the 1024-number input:

- It enters through one linear layer into the recurrent core, so the core's
  width is unchanged. It has unit norm, so it does not swamp the other inputs
  in scale, but at hidden 128 it adds about 400k input weights.
- Check plasticity P for the arm. If the network still learns each new arena,
  the input did not break learning, and a failure cannot be put down to
  optimisation.
- One extra arm feeds ξ through a fixed random projection to about 128
  numbers (arenas stay nearly orthogonal). If the effect holds there, it comes
  from the arena information, not from the extra parameters.

A possible outcome to plan for: for the controls, nearly orthogonal inputs per
arena send each arena's gradient into weight directions the other arenas do
not use, which is why a Hebbian memory on these keys does not interfere. The
controls with ξ may then forget much less. If so, the scaffold alone prevents
interference even in slow weights, and what Agent-HaSH adds is speed: one
write per arena against 200 updates of oracle labels, with no change to the
controller. §2.7's cost readout carries that result.

Idea 3 answers a specific objection: the task might not need explicit goal
storage (a path memory, say). Idea 3 is judged only on behaviour and decides
for itself what to keep. Every trial starts at a random cell, so whatever it
keeps has to locate the goal from anywhere.

### 2.3 How each model learns across arenas

This is the main difference between the models, and the section should make
it explicit.

| | before the test | during the test | where a new goal goes |
|---|---|---|---|
| controls | behaviour cloning on a pool of training arenas | gradient steps on each new arena in turn (200 updates per arena), with each method's protection against forgetting | the weights |
| idea 3 | trained across many lifetimes of several arenas each, by backpropagation through whole lifetimes; then frozen | no weight updates; the state carries through the whole test | the activity |
| Agent-HaSH | controller trained by RL across many arenas; then frozen | no weight updates; one Hebbian write per arena | the memory's synapses |

Idea 3 and Agent-HaSH share a structure: everything is trained beforehand and
frozen, and only the memory changes at test. The controls instead learn at
test.

The controls also learn the goal without finding it. A control never sees its
labels as input; the labels are the oracle's moves and enter only the loss.
But every oracle move points toward the goal, from the first episode in an
arena, so each gradient step writes the goal's location into the weights
whether or not the network ever reached it. Idea 3 and Agent-HaSH get the
goal only when they reach it. This favours the controls, so it is kept: it
makes their failure a conservative result. (A version with search labels
before the find, as idea 3's teacher gives, would remove the advantage; no
such fix was found in the controls' docs.) The controls plan
already defines idea 3's setup as its "in-context adaptation with zero weight
updates" control (`CONTINUAL_CONTROLS_PLAN.md` §5.2), called there the one
result that would hurt the claim. Idea 3 extends it by carrying the state
across arenas instead of resetting it for each.

### 2.4 Task and protocol

Fig 3's schedule: 5 and 20 arenas, 200 updates per arena; each update is one
store-allowed episode in the current arena (200-step cap), then one held-out
episode from a random start in every arena seen so far (100-step cap). Goal
radius 1, as Agent-HaSH trains. Sampled actions. Metrics: P (plasticity),
ACC (final success) and F (forgetting) from the success matrix a[k, j], and
path ratio on successful trials.

For idea 3 an "update" changes no weights. Its state carries through the
store-allowed episodes, and each held-out episode runs from a copy of the
state, so evaluation does not change its memory, as Agent-HaSH's held-out
episodes do not store.

### 2.5 Inputs

Every part 1 model gets the inputs Agent-HaSH's controller gets, minus the
memory readout: the 60-ray foveal view at wall resolution 4, the previous
action, the previous displacement and the previous reward (d0_base has all
four on). The second arm of the controls and of idea 3 adds the encoded
state. Two changes from Fig 3:

- The controls ran at wall resolution 1 and without previous reward (the
  suite turned it off on the grounds that the Hopfield agent does not get it,
  but d0_base does). Both are matched to Agent-HaSH here.
- The previous reward also gives idea 3 its at-goal signal, the same moment
  Agent-HaSH's memory stores, so it needs no separate store flag.

The view (decided 2026-11-29): the near-wall code at wall resolution 4 plus
the distal panorama (`--distal_amp 1.0`), for every part 1 model and for
Agent-HaSH. The panorama also gives a single view its absolute heading, so it
changes the task for everyone; the comparison is fair only on identical envs.
d0_base was trained without the panorama, so Agent-HaSH needs a panorama-
trained model (§6, decision 3). Part 2 is unaffected: its memories read the
encoded state, not views. The encoder maps grid codes to patterns and does not
see the view either.

### 2.6 Training

Best case for both: behaviour cloning on oracle moves, an exact target every
step and no exploration problem.

**Controls.** The existing suite (`CONTINUAL_CONTROLS_PLAN.md`): pretraining
on the training pool, then sequential cloning on each test arena with each
method. Rerun at goal radius 1 with Agent-HaSH's inputs (§2.5), without and
with the encoded state; the pretraining is redone with the same inputs. 8
seeds, each method's configuration reselected by the suite's own rule.

**Idea 3.** Supervised DAgger on lifetimes laid out as the protocol. The
teacher searches (toward the nearest unvisited cell) before the arena's goal
is found and goes straight to it after; the student drives from the start and
the teacher only labels. No auxiliary goal-vector loss: it would impose goal
storage, the prior this baseline must lack. Hidden 256, 512, 1024 and 2048,
the same env-step budget per size, two seeds each.

Earlier idea 3 and idea 4 runs, in a different protocol, taught several
things about training a recurrent network on revisits. They are recipe
choices here:

1. Train whole lifetimes in protocol order, with the state carried across
   trials and arenas and the gradient running through the whole lifetime.
   Storing a goal pays only many steps later.
2. Start every trial at a random cell and move the agent after each goal
   touch. A walker that heads to a found goal lets the network re-read the
   goal from its own path instead of holding it.
3. Let the student drive from the start. Teacher-driven stages left a gap
   between the teacher's states and the student's.
4. Redraw walls and move arenas across the scaffold every update, with many
   arenas per update. A fixed set of arenas was memorised.
5. Weight the loss so each arrival position gets equal gradient. In
   protocol-order lifetimes the last-arriving goal gets a small share, and
   recall fell with arrival order.
6. Use a curriculum on the number of arenas per lifetime. Recurrent memories
   held about as many goals as they were trained on.
7. Use Adam at 3e-4. At 1e-3 no recurrent memory passed about 3 goals.
8. Two or more seeds, scored at four or more checkpoints and reported as a
   series; scores swung 0.2 to 0.3 between checkpoints.

**RL rows.** Under Agent-HaSH's own training (PPO, reward only): idea 3
(earlier checkpoints exist, GRU 128 and 512, but come from another protocol,
so rerun) and the strongest controls: naive, EWC, XdG + SI and CLEAR. EWC and
SI add a penalty to the PPO loss; CLEAR is an RL method already. Report P and
ACC separately: under RL a control must also find each new goal from reward,
so a low final score can mean it never learned the arena rather than that it
forgot it.

### 2.7 Where each model fails

The main figure shows every control method, both input arms, 5 and 20
arenas, cloning and PPO, beside idea 3 and Agent-HaSH. It has to locate each
failure, not only score it.

- Learning a new arena against keeping old ones: P against F.
- Which goals are lost: success on each arena by the order it arrived.
- Holding against searching: path ratio on held-out trials. A model that
  holds the goal goes nearly straight; one that searches does not.
- Cost of learning an arena: the episodes and gradient updates each model
  needs before it reaches the goal reliably in a new arena (from a[k, k]
  over the arena's 200 updates). Agent-HaSH and idea 3 change no weights at
  test; the controls need gradient updates on oracle labels.

Expected from earlier runs (other settings, not cited): the controls lose
earlier arenas; idea 3 holds the first two or three goals and later ones
poorly; under RL idea 3 never uses a found goal.

## 3. Part 2: Agent-HaSH's memory prior, only the write varied

### 3.1 Question

Given scaffold keys, a separate memory and the store at the goal, must the
goal be stored in synapses, or could activity hold it?

### 3.2 The shared interface

Both memories plug into the same slot as Agent-HaSH's memory.

- In, each step: ξ(x), the scaffold encoder's pattern at the current cell
  (d0_base's encoder, 1024 numbers), and the store flag, which is 1 at the
  first arrival at the arena's goal. Use the encoder's output, not the raw
  grid code: the raw code is periodic, and only the encoder makes arenas
  nearly orthogonal.
- Out, each step: an estimate of the current arena's goal pattern, ξ(goal),
  in the same 1024-number space.
- From the output to a goal and a direction, the same for both: the goal is
  the cell of the arena whose pattern is nearest the output; the direction is
  Agent-HaSH's q, the output minus ξ(x) projected onto the encoder's local
  map. Because the output lives in Agent-HaSH's space, idea 4 can drop into
  Agent-HaSH's controller unchanged (supplement S1).

### 3.3 The two memories

- Synapses (Agent-HaSH's memory). At the flag, add ξ(goal) ξ(goal)ᵀ to the
  weight matrix W. At every step, read W ξ(x): the sum of the stored goal
  patterns, each weighted by its similarity to the current cell, so the
  current arena's goal dominates. Nothing is trained.
- Activity (idea 4). An LSTM steps on [ξ(x), flag], and a linear readout of
  its state gives the goal estimate. Its weights are trained (§3.5) and then
  frozen, so at test a goal can live only in the state.

### 3.4 The offline test

N held-out arenas at random places on the scaffold. Each is written once: a
walk through the arena that passes the goal, with the flag on at the first
arrival. Then reads at random cells of every arena, from copies of the final
state. A read is correct when the decoded goal is within 1.5 cells (chance
about 0.02). Also reported: the direction error of q, and the confidence on
arenas never written. N from 1 to 100. `analysis/idea4/eval_many.py` runs
this for idea 4 and reports accuracy by visit position; it needs the
encoder-pattern inputs and the Hebbian memory added.

This test is easier than the agent: supervised, an exact target on every read,
no exploration and no drift from the agent's own behaviour. It bounds from
above what a memory can do inside the agent.

### 3.5 Training idea 4

`analysis/idea4/train_experience.py`, with the new inputs and output. Each
training lifetime visits several arenas, each by a walk through its goal.
Loss on every read: 1 − cos(output, ξ(goal of the current arena)) once that
arena's goal is stored, plus a confidence loss (1 once stored, 0 before).
Adam 3e-4 with the strict gate of `GRID_MLP_NAV_PLAN.md` §7b.11. Arms, all at
width 2048:

- fixed lifetime length N_train = 3, 6 and 12, no curriculum;
- a curriculum on lifetime length, as far as it gets in the budget, two seeds;
- the curriculum arm at width 1024, as a size check.

### 3.6 Where activity fails

The main risk is that idea 4 on scaffold keys holds most goals at the N it
was trained on. The keys are nearly orthogonal, close to the exact-keys test
in which an earlier LSTM at width 2048 held 17.5 of 20. A plot of goals held
at one N could then show a near tie. The figure rests on what is structural.

1. Capacity follows the training length. Train at N_train and test at 2N,
   5N and beyond. Hebbian storage has no N in its training.
2. Which goals are lost: accuracy by visit position.
3. Cost: training steps to pass the strict gate at each N, on a log axis.
   Hebbian costs nothing.
4. Room, as a control: the same LSTM on the exact-keys task (random keys,
   identical at write and read) at the same N. If it holds most goals there,
   the limit is learning to write, not state size.

## 4. Supplement

**S1. Idea 4 inside the agent.** Drop the retrained idea 4 into Agent-HaSH's
controller in place of the Hebbian memory, possible because both output a
goal pattern, and run the continual protocol. Two controllers: Agent-HaSH's
as trained, and the same fine-tuned by PPO around idea 4. Expected from
earlier runs (idea 1's controller, view inputs; §7b.14 and §7b.15): the memory
breaks along the agent's own paths, PPO cannot train it, training it on
recorded agent paths (DAgger) helps for 2 or 3 goals, and every final agent
searches. Decide whether to rerun in the new interface or report the earlier
runs as they are, labelled as a different setting.

**S2. Idea 1, the table.** Model: key = the panorama view at the goal, value
= the goal's grid code, read by best match to the live view; direction from
the frozen grid MLP. Result to show: it matches or beats Agent-HaSH on the
continual protocol and on navigation speed. Why it is not the main model: a
dedicated unit per goal, a winner-take-all read and a separately trained
direction network. Why it works on views when a Hebbian memory does not: it
picks one row instead of summing all stored goals, so overlap between keys
matters only if a wrong row wins. This links to the keys experiment.

**S3. The grid MLP against the encoder.** Both are trained from random walks
with odometry and see no goals. Show their training data, sample cost and the
precision of the direction they give (`NN_CONTROL_PLAN.md` §1.8 and §6.4), and
that Agent-HaSH gets its direction from the memory's geometry with no
separate decoder.

**S4. Idea 2, a meta-learned plastic network.** A small network that stores
each goal with a few gradient steps on views, its starting weights and write
rate meta-learned. Retention falls with N, and it does worse than an untrained
delta rule on centred views. The cause is overlap between view keys: each
write leaks into every goal. On nearly orthogonal keys a linear gradient write
is the delta rule, which belongs with the Hebbian family. So idea 2 supports
the keys experiment, not a separate claim about write rules. Earlier runs,
labelled as such, or dropped.

**S5. Idea 3 variants.** With the auxiliary goal-vector loss (goal storage
imposed): how much it helps. Under RL: the curve of a network that never uses
a found goal. Hidden-size curve in full.

**S6. Per-arena detail for part 1.** The full success matrices a[k, j] for
every model and arm (the main figure carries the summaries), and each control
method's configuration selection.

**S7. The exact-keys control for activity.** The §3.6 item 4 runs in full:
goals held against N for the LSTM, with and without a curriculum, beside the
Hebbian memory on the same random keys.

**S8. Training cost in full.** For idea 4, the strict-gate steps at every N
and width; for idea 3, steps to reach each P and ACC level.

## 5. Runs needed

| run | for | status |
|---|---|---|
| Hebbian on the offline test, scaffold and view keys | keys experiment, part 2 | add to `eval_many.py`; minutes |
| idea 4 on encoder-pattern inputs and outputs, the §3.5 arms | part 2 | new input and output path in `train_experience.py` |
| exact-keys control for the LSTM at matching N | part 2 item 4, S7 | `recall_grid.py` with goal-pattern values |
| controls pretraining with Agent-HaSH's inputs, without and with the encoded state | part 1 | suite exists; new input channels |
| controls, every method, goal radius 1, both arms, 5 and 20 arenas | part 1 | suite exists |
| Agent-HaSH retrained with the panorama (§6, decision 3) | part 1 and the rest of the paper | retrain (decided); recipe on hold |
| controls and idea 3 with ξ through a fixed random projection to ~128 | part 1, attribution check | new arm |
| Agent-HaSH on Fig 3's schedule at goal radius 1 | part 1 | evaluation, `run_agenthash_heldout.sh GOAL_RADIUS=1` |
| idea 3, DAgger recipe, 4 sizes × 2 seeds × both arms | part 1 | recipe in §2.6 |
| idea 3 on Fig 3's schedule (held-out episodes from state copies) | part 1 | protocol change |
| idea 3 under PPO on Fig 3's setup | part 1 | rerun |
| PPO controls (naive, EWC, XdG + SI, CLEAR), both arms | part 1 | penalties added to the PPO loss; CLEAR as is |
| idea 4 in Agent-HaSH's controller | S1 | if rerun |

## 6. Open decisions

Decided 2026-11-29: PPO controls run; the controls are main text; the view is
the near-wall code plus the distal panorama.

1. S1: rerun idea 4 in the agent with the new interface, or report the earlier
   runs as a different setting.
2. S4: keep idea 2 as supplementary evidence for the keys experiment, or drop
   it.
3. Which Agent-HaSH sees the panorama. d0_base, the paper's model so far, was
   trained without it. The panorama runs that exist all use the `task3r_k2_h128`
   recipe (search, store once, continue; hidden 128; oracle store), wall
   resolution 4, goal radius 1:
   - `task3r_k2_h128_distal` (raw q, Hebbian storage; seed 42, two runs);
   - `task3r_k2_h128_distal_qmag` (unit q plus its magnitude, Hebbian storage;
     seed 42);
   - `task3r_k2_h128_distal_qmag_proj` (projection storage, which is not a
     Hebbian sum; seeds 42 and 43).

   Jack, 2026-11-29: retrain an Agent-HaSH with the panorama; which recipe is
   on hold. Options: retrain the d0_base recipe with the panorama, keeping the paper's
   recipe; or adopt a Hebbian `task3r` panorama run, which matches this
   section's store-at-the-goal protocol but differs from d0_base. Either way,
   the paper's other results (Fig 3, the keys experiment) should move to the
   same model, so the paper has one Agent-HaSH.
4. The controls' labels: keep the oracle's goal-directed labels from the first
   episode (an advantage to the controls, so conservative), or give them
   search labels before the find, as idea 3's teacher does.
