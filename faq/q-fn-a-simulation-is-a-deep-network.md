# Q-FN: Why is fitting through a simulation like training a deep network?

*[Guides and other uses](README.md#guides-and-other-uses) · previous: [Q-FL](q-fl-guides-for-people-and-agents.md) · last in the theme*

## The question

`examples/fit_trajectory.cr` recovers a ball's drag by differentiating through 120 time steps of its flight. Why is that the same kind of computation as training a 120-layer network, and which of tensomite's limits would bite first as the simulation grows?

> **Hint:** what is a time step, seen as a function from one state to the next?

<details>
<summary><strong>Answer</strong></summary>

### In short

Each time step is a layer: a function from the state (positions and velocities) to the next state, with the drag and speed as weights that every layer shares, as in a recurrent network. The gradient flows back through every step, so the backward pass keeps every step's intermediate values, and its memory grows with the number of steps. As the simulation grows, the first limit to bite is that one: thousands of steps keep thousands of steps' values, and tensomite has no checkpointing to recompute them. Next come the graph rebuilt each iteration, and `F32` rounding accumulating over long horizons, with no `F64` to fall back on.

### An analogy

A relay race run backwards. To know how much the first runner's start mattered, you pass the blame back through every handover, and you need each runner's split to do it.

### Worked example

The example's graph, per iteration:

Part                     |Ops
-------------------------|-----------------------------------
one time step            |about 10: drag, velocity, position
120 steps                |about 1,200
cost on the CPU          |8 ms an iteration, forward and back

At 120 steps all of it is cheap. At 100,000 steps, the same graph would hold 1,000,000 ops and every step's state, and `F32` positions would have rounded 100,000 times.

```mermaid
flowchart LR
    s0["state 0"] --> l1["step 1: weights drag, speed"] --> s1["state 1"] --> dots["..."] --> s120["state 120"] --> loss["error against sightings"]
    loss -. "gradient, back through every step" .-> s0
    style loss stroke:#c92a2a,stroke-width:3px
```

### Where it shows up in tensomite

`examples/fit_trajectory.cr`, and the limits listed in `skills/use-tensomite/SKILL.md`.

</details>

## See also

- [Q-FL](q-fl-guides-for-people-and-agents.md): the guide that covers this kind of work.
