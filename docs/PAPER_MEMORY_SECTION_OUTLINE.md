# Paper section outline: why this memory

2026-12-01. The outline of the section, for writing; the full design, runs
and decisions are in `PAPER_MEMORY_SECTION_PLAN.md`. It assumes wave 1 plus
the priority-1 grid-code arm. No result here has been run in the paper's
setting yet: every result is **expected**, and brackets mark numbers or
outcomes to fill in.

---

## Why a fast synaptic memory on the grid scaffold?

### Opening: the question

- An animal in a water maze learns where a new platform is in one visit and
  keeps the locations from earlier mazes. Agent-HaSH does the same with one
  Hebbian write per goal, keyed by a grid-cell scaffold.
- Is that the right design, or would a more familiar mechanism do as well?
  There are three standard proposals:
  - slow learning in synapses, as in neocortex;
  - persistent activity in a network trained across many tasks, as in
    prefrontal meta-reinforcement learning;
  - a dedicated circuit that holds goals in activity.
- Our approach: take Agent-HaSH apart one component at a time and give the
  pieces to these alternatives.
  - **Step 1:** remove the memory, and let networks with no memory prior
    store goals however they can.
  - **Step 2:** keep the scaffold and a separate memory, and vary only how
    the goal is stored.
- Every model trains on exactly the same arenas, and every test arena is
  entirely new: unseen walls and panorama, an unseen goal, and a part of the
  scaffold no model trained in.
- Two readouts throughout:
  - **generalisation:** to new arenas, new places, and more arenas than
    training showed;
  - **sample efficiency:** experience needed to learn a goal, and training
    needed to build the ability.

---

### 1. Without a memory, neither weights nor activity keeps the goals

**The ablation ladder.** Each rung removes one more component of Agent-HaSH:

| what the model has | input | what is removed |
|---|---|---|
| Agent-HaSH | grid scaffold, metric encoder, memory | nothing |
| scaffold and encoder | ξ, the encoder's pattern | the memory |
| scaffold only | the raw grid code | the encoder and the memory |
| senses only | the view | the scaffold, the encoder and the memory |

The panorama tells every model which arena it is in, so a failure is about
keeping goals, not recognising arenas.

**The learners on each rung**
- **In-weights agents:** Agent-HaSH's controller without its memory, learning
  each new arena by gradient steps, with the standard continual-learning
  toolbox: naive, EWC, SI, XdG + SI, replay, CLEAR and others.
- **Meta-learned in-weights agent:** the same controller, but its starting
  point is trained so that learning arenas in sequence interferes less. This
  is the strongest case for learning in weights.
- **In-context agent:** one recurrent network trained across many lifetimes
  of arenas, then frozen, so goals can live only in its activity.
- **Training length:** the in-context agent, the meta-learned agent and
  Agent-HaSH share a training length of 10 arenas. Testing goes to 30.

**Results (expected)**
- **Agent-HaSH:** keeps every goal at 10 arenas and at 30, with final
  success near [1.0]. It learns each new arena from 10 episodes as well as
  from 200.
- **In-weights agents:** learn each new arena, then lose earlier ones. The
  scaffold as input [reduces] forgetting, but they still need many episodes
  per arena: at 10 they have not learned the arena.
- **Meta-learned agent:** [less forgetting than the plain agents], still
  short of Agent-HaSH, and it degrades beyond its training length.
- **In-context agent:** holds goals up to about its training length of 10,
  then declines. The two one-variable tests show whether more arenas or
  longer stays cause it. Trained by PPO instead, it [never uses a found
  goal].
- **Training curves:** every model's curve flattens within the shared budget,
  so none of these failures comes from too little training.

**Figure 6. Without a memory prior.**

Panels B and C are scored at 10 arenas, the shared training length, so every
model is inside what it was trained for: they show forgetting and sample
efficiency only. Panels D and E go beyond 10.

The protocol runs 100 or 200 episodes per arena (a pilot picks the default,
the shortest at which the in-weights agents still learn each arena), with
10 and 50 added for panel C. Scores come from 20 evaluation episodes per
seen arena at the end of each block; success after every update is recorded
too.

Colours: Agent-HaSH black; one hue per continual-learning family, the
meta-learned agent, and the in-context agent. Line style follows the ladder:
view only solid, grid code dotted, ξ dashed. Means over seeds, with ±1
standard error.

- **A. Schematic.**
  - Left, the ladder: four stacked rungs, each showing which of scaffold,
    encoder and memory the model has.
  - Right, where a new goal goes in each learner: into weights (a controller
    with a gradient arrow), into activity (a recurrent loop), or into memory
    synapses (Agent-HaSH's controller reading a Hebbian matrix).
- **B. Who keeps what they learn.**
  - x: plasticity, success on each arena at the end of its own block.
    y: final success over all 10 arenas, the shared training length.
  - The y = x line marks no forgetting; the drop below it is the amount
    forgotten, as in Cosyne Fig 3.
  - One point per model and rung, with error bars both ways: every in-weights
    method (cloning and PPO), the meta-learned agent, the in-context agent
    (DAgger and PPO), and Agent-HaSH.
  - The best in-weights agent is ringed; it is the one carried into C to F.
  - What to read: only Agent-HaSH sits on the diagonal near the top-right
    corner.
- **C. Sample efficiency at test.**
  - x: episodes allowed per arena (10, 50, 100, 200, log). y: final success
    at 10 arenas.
  - What to read: Agent-HaSH flat and high from 10; the in-weights agent
    rising with episodes and staying below; the in-context agent flat at its
    own level, or falling at 100 and 200 if long stays erode its activity.
- **D. Generalisation in the number of arenas.**
  - x: arenas learned (1 to 30), every model on the same schedule. y: success
    over all arenas seen.
  - A shared tick at the training length of 10.
  - What to read: Agent-HaSH flat past the tick; the in-context and
    meta-learned agents falling after it; the in-weights agents falling
    steadily.
- **E. Where goals are lost.**
  - x: arenas learned since arena j. y: success on arena j.
  - What to read: Agent-HaSH flat; each new arena costs the in-weights agents
    some of every earlier one.
  - Inset: the in-context agent's two one-variable tests as two bars, more
    arenas against longer stays.
- **F. Is it training?**
  - x: environment steps of training (log). y: final success at 10 arenas,
    one curve per model, checkpoints as dots.
  - The shared budget as a vertical line.
  - What to read: every curve flattens before the line.

---

### 2. With the scaffold and a separate memory, storing in synapses beats storing in activity (parked)

Parked on 2026-12-01: designed, but not planned to run, since it would mostly
confirm what is known. The section is part 1. Agent-HaSH's memory capacity
and scaffold crowding go to the main Agent-HaSH results, and the in-context
agent with ξ covers activity storage given the scaffold, in the agent. Kept
here for reference.

**Setup**
- Step 1 says a memory module is needed. Here every model gets one, with
  Agent-HaSH's scaffold keys and store moment, and the same 1,024 neurons.
  Only how the goal is stored varies:
  - **Hebbian memory** (Agent-HaSH's): synapses, fixed write.
  - **Fast-weight memory:** synapses, with learned maps around them.
  - **Activity memory:** an LSTM, holding goals in its state.
- The two comparisons:
  - Hebbian against fast weights changes only designed against learned.
  - Fast weights against activity changes only synapses against activity.
- The memory is tested alone, offline, on scripted agent-like paths through
  new arenas. Two tests:
  - **capacity:** write N arenas once, read anywhere;
  - **use:** full lifetimes, read on every step.
- A second key condition replaces ξ with the view, to ask whether a learned
  memory could do without the scaffold.

**Results (expected)**
- **Capacity:** the Hebbian memory holds goals to about 100 arenas, the most
  that fit on the test half of the scaffold, with no training at all. The
  activity memory holds about as many as it was trained on (6 or 12) and
  falls beyond. The fast-weight memory [matches Hebbian], since its learned
  maps can recover Hebbian's.
- **Use:** reading in sequence erodes the activity memory's goals, and after
  long reading new goals stop getting in. Hebbian reads change nothing.
- **Training cost:** the activity memory climbs one goal at a time, each step
  costing more training than the last. Fast weights level off high. Hebbian
  holds its full capacity from the start.
- **Keys:** on view keys the learned memories [fail / partly succeed]. Since
  the panorama already gives arena identity, the scaffold's unique
  contribution is position within the arena and a metric that turns the
  stored goal into a direction.

**Figure 7. Storage given the scaffold prior.**

Colours: Hebbian black, fast weights one hue, activity another. Line style
marks training length (6, 12, curriculum). Means over seeds and test
lifetimes, with bands.

- **A. Schematic.**
  - Top, the shared slot: ξ(x) and the store flag go in; a goal pattern comes
    out; the nearest cell gives the goal and q gives the direction.
  - Bottom, the three memories, each labelled with neurons (1,024), changing
    store (1M, 1M, about 2,000) and fixed weights (none, about 3M, about
    10M).
  - A side note: synapses give N² numbers to store into, activity N.
- **B. Capacity.**
  - x: arenas written (1 to about 100, log). y: fraction of reads decoded
    within 1.5 cells, with chance (0.02) dotted.
  - Triangles on the x-axis mark training lengths; q direction error on a
    twin axis.
  - What to read: Hebbian stays high across the range; the activity memory
    drops just after its triangle.
- **C. Use.**
  - x: steps since an arena was written, reading in sequence. y: accuracy on
    that arena.
  - Inset: success of a new write against how much reading came before it.
  - What to read: Hebbian flat; the activity memory decays and stops taking
    new goals.
- **D. The cost of learning to store.**
  - x: training steps (log). y: goals held, the largest N whose gate the
    memory has passed.
  - Hebbian is a flat line at full capacity from step 0, labelled "no
    training". The learned memories are staircases from their gate crossings,
    seeds thin and mean bold, with the budget dashed.
  - What to read: fast weights rise and level off; the activity memory climbs
    in ever-longer steps.
- **E. Keys.**
  - Grouped bars at 20 arenas: each memory on ξ keys against view keys.
  - The Hebbian view-key bar is outlined, as the keys experiment's result from
    the earlier section.

---

### 3. Summary

**Each alternative fails in a named way:**

| model | where it falls short |
|---|---|
| in-weights agents | sample efficiency at test, and forgetting |
| meta-learned in-weights agent | generalisation beyond its training length |
| in-context agent | generalisation beyond its training length |
| activity memory (parked) | capacity beyond its training length; erosion by reading; training cost that grows with each goal |
| Agent-HaSH | none of these: one write per goal, no training to N, unchanged by reading, works on new arenas anywhere on the scaffold |

**The design needs two things together:**
- a grid scaffold, which gives position and a metric (earlier section, and the
  ladder's lower rungs);
- fast synaptic writes, which give one-visit learning that never has to be
  trained to N (this section).

**Biological reading.** Fast hippocampal plasticity on an entorhinal grid
scaffold does what neither slow cortical learning nor prefrontal persistent
activity does in this task.

**Limits, stated plainly**
- The claim covers these memory classes.
- The panorama is an idealised cue that makes arenas easy to tell apart.
- The offline tests remove the agent's own failure modes.

---

### Supplement

- Every continual-learning method in full, including PPO and the pretraining
  started from Agent-HaSH's controller.
- Panel B's scatter at 30 arenas, and B, D, E and F on the non-default
  schedule.
- The meta-learned agent's training curves.
- The in-context agent's pilot sizes and its one-variable tests in full.
- Forgetting across schedules, which separates fading from overwriting.
- Results in the trained part of the scaffold: does familiarity with
  positions help?
- Part 2 in detail: accuracy by distance, confidence on unwritten arenas,
  capacity beyond 100 arenas with closer spacing (scaffold crowding).
- Agent-HaSH without the panorama.
- If run: the arena-diversity test (20 fixed arenas against the stream).

---

### What could change the story

- **ξ stops the in-weights agents forgetting.** Then step 1's message becomes
  sample efficiency and generalisation, carried by panels C and D.
- **The fast-weight memory fails on ξ keys (parked).** Then step 2 becomes
  designed against learned writes.
- **The in-context agent matches Agent-HaSH at every N and schedule.** That is
  the result that would hurt, and the paper would report it as such.
