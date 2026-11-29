# Paper section plan: why this memory (2026-11-29)

One section of the Agent-HaSH paper, for a neuroscience audience. It answers
the question a reader asks after the main results: is Agent-HaSH's memory the
right solution, or would another memory do as well? Agreed with Jack on
2026-11-29; the design discussion is in `GRID_MLP_NAV_PLAN.md` §7 and §7b.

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
  offline test of §3, so one test runs through both.
- The positive case for Agent-HaSH (scaffold keys that separate arenas, a
  direction read from the memory's geometry) comes from those earlier
  sections. This section opens by pointing back to them; on its own it argues
  by elimination.

## 2. Part 1: alternatives with no memory prior

**Question.** Does the task need a memory prior at all, or can a network that
is free to store anything, in weights or in activity, solve it?

**Models.**

| model | where goals live | status |
|---|---|---|
| continual-learning controls (naive, EWC, SI, XdG + SI, replay, CLEAR, multi-head, ...) | slow weights, learned by SGD across updates | run (Cosyne Fig 3, 8 seeds, 5 and 20 arenas) |
| idea 3, a plain GRU | activity; weights fixed at test | to run with the recipe below |
| Agent-HaSH (d0_base u725) | Hebbian memory on scaffold keys | run (Fig 3) |

Idea 3 answers a specific objection: the task might not need explicit goal
storage (a path memory, say). Idea 3 is judged only on behaviour and decides
for itself what to keep. Every trial starts at a random cell, so whatever it
keeps has to locate the goal from anywhere.

**Protocol.** Fig 3's schedule, so the controls' runs are reused: 5 and 20
arenas, 200 updates per arena; each update is one store-allowed episode in the
current arena (200-step cap), then one held-out episode from a random start in
every arena seen so far (100-step cap). Goal radius 0.5, sampled actions,
metrics P (plasticity), ACC (final success) and F (forgetting) from the
success matrix a[k, j]. For idea 3, nothing updates its weights: its state
carries through the store-allowed episodes, and each held-out episode runs
from a copy of the state, so evaluation does not change its memory (as
Agent-HaSH's held-out episodes do not store).

**Inputs.** The controls' observation (foveal ray-cast view, previous action;
no previous reward, which leaks goal proximity). Idea 3 also gets the store
flag, the same at-goal signal Agent-HaSH's memory gets, in place of reward.
Recommended: give idea 3 the agent's grid code as well, so it need not learn
path integration, and state it as an advantage over the controls.

**Training, best case.** Behaviour cloning on oracle moves, as the controls are
trained (`CONTINUAL_CONTROLS_PLAN.md` §1.2): an exact target every step and no
exploration problem, so a failure is strong evidence.

- Idea 3 recipe: the generic recipe of `GRID_MLP_NAV_PLAN.md` §7.6 (agreed
  2026-11-12, never run), with the auxiliary goal-vector loss removed, since it
  imposes goal storage, the prior this baseline must lack. Supervised DAgger
  on protocol-order lifetimes, the student driving from the start and the
  teacher only labelling. Hidden 256, 512, 1024, 2048, the same env-step budget
  per size, two seeds. One arm with the single-arena grid-decode pretraining
  and one without, if compute allows.
- Secondary rows, RL under Agent-HaSH's own training: idea 3 already has PPO
  runs (GRU 128 and 512, 4000 updates, 154M env steps; `GRID_MLP_NAV_PLAN.md`
  §10.13). Their checkpoints can be scored on Fig 3's schedule without
  retraining. PPO versions of the strongest controls (naive, EWC, XdG + SI,
  CLEAR) are optional.

**Where each model fails.** The figure must locate the failure, not only score
it.

- Learning a new arena against keeping old ones: P against F, per model.
- Which goals are lost: success on each arena by the order it arrived.
- Recall against re-search: steps per revisit against steps per first search.
  A model that revisits as slowly as it searches holds nothing.

Existing evidence: the controls lose earlier arenas (ACC 0.07 to 0.36 at 20
arenas against Agent-HaSH's 0.98). Idea 3 trained with a teacher (and the
auxiliary loss) holds about two goals well and later ones poorly, 0.45 to 0.82
after the find against 1.0; under RL it never uses a found goal, revisiting at
its search rate (0.32 to 0.40) in search time (70 to 87 steps).

## 3. Part 2: Agent-HaSH's memory prior, only the write varied

**Question.** Given scaffold keys, a separate memory and the store at the
goal, must the goal be stored in synapses, or could activity hold it?

**Models.**

- Hebbian: Agent-HaSH's memory. W = Σ ξ(goal) ξ(goal)ᵀ over the encoder
  patterns of each arena's goal; a read multiplies W by the current cell's
  pattern.
- Activity: idea 4's LSTM, weights frozen after training, so goals live only
  in its state.

Same inputs for both: each step, the scaffold encoder's pattern at the current
cell (d0_base's encoder) and the store flag. Idea 4's earlier runs used views
plus its own grid phases, so it is retrained. Use the encoder's output, not the
raw grid code: the raw code is periodic, and only the encoder makes arenas
nearly orthogonal.

**Test, offline.** N held-out arenas, each written once (a walk through the
goal, flag on the first arrival), then reads at random cells of every arena
from copies of the final state. A read is correct when the decoded goal is
within 1.5 cells (chance about 0.02). For Hebbian, decode the recalled pattern
to the nearest cell's pattern in that arena; also report the direction error
of q, which is what the controller uses. N from 1 to 100.
`analysis/idea4/eval_many.py` runs this for idea 4 and already reports
accuracy by visit position; Hebbian has to be added.

This test is easier than the agent: supervised, an exact target on every
read, no exploration and no drift from the agent's own behaviour. It bounds
from above what a memory can do inside the agent.

**Training.** Hebbian: none. Idea 4: `analysis/idea4/train_experience.py`,
the §7b.11 recipe (Adam 3e-4, strict gate), loss on decoded goal phases at
reads away from the goal plus confidence. Arms:

- fixed training length N_train = 3, 6, 12, no curriculum;
- a curriculum on lifetime length, as far as it gets;
- width 2048 for all arms, 1024 for the curriculum arm as a size check; two
  seeds for the curriculum arm.

**Where activity fails.** The main risk is that idea 4 on scaffold keys holds
most goals at the N it was trained on: the keys are nearly orthogonal, close to
the exact-keys test in which an LSTM at width 2048 held 17.5 of 20
(`GRID_MLP_NAV_PLAN.md` §7b.10). A plot of goals held at one N could then show
a near tie. The figure rests instead on what is structural.

1. Capacity follows the training length. Train at N_train, test at 2N, 5N and
   beyond. Earlier networks trained on 6 goals held about 6 or fewer when
   tested on 20 (§7b.10). Hebbian storage has no N in its training.
2. Which goals are lost: accuracy by visit position (the arena runs held the
   first two and the newest, §7b.14).
3. Cost: training steps to pass the strict gate at each N, on a log axis.
   Earlier, each extra goal cost 2 to 3 times the training of the last
   (§7b.11). Hebbian costs nothing.
4. Room, as one line: with exact keys the same network can hold most of 20
   goals, so the limit is learning to write, not state size.

## 4. Supplement

- Idea 4 inside the agent (§7b.14 and §7b.15): controllers trained around it,
  the memory trained by PPO, and DAgger on the agent's paths. Every final
  agent searches (0.37 to 0.585 against 1.000).
- Idea 1, the table: a different design that also works. It needs a dedicated
  unit per goal, a winner-take-all read and a separately trained grid MLP. It
  works on view keys because it picks one row instead of superimposing.
- Idea 2, if kept: a meta-learned plastic network on view keys interferes,
  doing worse than an untrained delta rule on centred views.
- The grid MLP's training compared with the encoder's.
- Idea 3 with the auxiliary goal loss: even with goal supervision it holds
  about two goals.

## 5. Runs needed

| run | for | status |
|---|---|---|
| Hebbian on the offline test, scaffold and view keys | keys experiment, part 2 reference | to add to `eval_many.py`; minutes |
| idea 4 retrained on scaffold-pattern inputs, arms of §3 | part 2 | new input path in `train_experience.py`; scale of the §7b.11 arms |
| idea 3, generic recipe without the auxiliary loss, 4 sizes × 2 seeds | part 1 | recipe planned in §7.6, never run |
| idea 3 scored on Fig 3's schedule (new runs and the existing PPO checkpoints) | part 1 | needs held-out episodes from state copies in the protocol |
| PPO controls (naive, EWC, XdG + SI, CLEAR) | part 1, secondary | optional |

## 6. Open decisions

1. Idea 3's inputs: add the grid code (recommended, stated as an advantage),
   or match the controls exactly.
2. Idea 4's output: goal phases decoded to a cell (as now) or the goal's
   encoder pattern (as Hebbian stores).
3. Whether the PPO controls are worth running, or the idea 3 PPO rows suffice
   for "the ordering holds under Agent-HaSH's training".
