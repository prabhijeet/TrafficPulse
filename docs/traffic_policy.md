# TrafficPulse — Traffic Signal Policy Document

This document describes the signal-control rules of the TrafficPulse simulation.
Every rule is labelled either [IMPLEMENTED] (it is in the code and runs in the
simulation) or [NOT IMPLEMENTED] (a proposal only; it does not happen in the
simulation). This document contains no performance numbers. Measured results
are produced by the evaluation step and are available through the
get_agent_comparison tool and results/evaluation_report.txt. All results come
from simulated traffic, not from real intersections.

---

## 1. Network Overview

The TrafficPulse network consists of 3 intersections in a T-shaped layout:

- **INT_1** — Western entry/exit point. 2-phase signal (NS and EW).
- **INT_2** — Central junction. 3-phase signal (NS, EW, BRANCH).
- **INT_3** — Southern branch entry/exit. 2-phase signal (NS and EW).

All roads between intersections are bidirectional.

[IMPLEMENTED] INT_2 is the only junction where cars choose a direction.
Arriving from the west: 60% continue east, 40% turn south.
Arriving from the south: 50% go east, 50% go west.
Arriving from the east: 60% go west, 40% turn south.

---

## 2. Signal Phase Definitions

### INT_1 and INT_3 — 2-Phase Cycle
[IMPLEMENTED]
- **Phase NS**: North and South approaches get green. Base duration: 30 seconds.
- **Phase EW**: East and West approaches get green. Base duration: 30 seconds.
- Fixed-timer cycle time: 60 seconds.

### INT_2 — 3-Phase Cycle
[IMPLEMENTED]
- **Phase NS**: North and South approaches get green. Base duration: 30 seconds.
- **Phase EW**: East and West approaches get green. Base duration: 30 seconds.
- **Phase BRANCH**: South and North approaches get green. Base duration: 20 seconds.
- Fixed-timer cycle time: 80 seconds.

Note that the NS and BRANCH phases at INT_2 give green to the same two
approaches (North and South), so their predicted scores are always equal.

---

## 3. Green Time Constraints

[IMPLEMENTED] The adaptive controller keeps every green time within these limits:

| Constraint | Value |
|---|---|
| Minimum green time (all phases) | 10 seconds |
| Maximum green time (all phases) | 90 seconds |
| INT_2 BRANCH phase minimum | 15 seconds |
| Maximum bonus green time | 10 seconds above the base duration |

The minimum is intended to leave pedestrians enough time to cross.
These limits are applied in code when the green time is calculated.

---

## 4. Rush Hour Definitions

[IMPLEMENTED] Arrival rates in the simulation are higher in two periods:
the morning rush (07:00–09:00) and the evening rush (16:00–19:00).
All other hours use lower arrival rates.

[IMPLEMENTED] The adaptive controller applies a rush-hour bias only when two
or more phases have equal predicted scores (see the tie-breaking policy):
- Hours 7 to 9 (07:00–09:59): the EW phase is preferred.
- Hours 16 to 19 (16:00–19:59): the NS phase is preferred.

---

## 5. The 6 Traffic Flows

[IMPLEMENTED] The flow ID is a label assigned by the simulator to each logged
event, based on the intersection and on where the car came from:

| Flow | Where the label is assigned |
|---|---|
| FLOW_1 | At INT_1 for a car entering from outside the network, and at INT_2 for a car that came from INT_1 |
| FLOW_2 | At INT_1 for a car that came from INT_2 |
| FLOW_3 | At INT_2 for a car that came from INT_3 |
| FLOW_4 | At INT_2 for a car entering from outside the network |
| FLOW_5 | At INT_3 for a car entering from outside the network |
| FLOW_6 | At INT_3 for a car that came from INT_2 |

The flows are defined by this labelling rule in the simulator. They are not
discovered by process mining.

---

## 6. Adaptive Agent Policy

### How the Agent Makes Decisions

[IMPLEMENTED] The adaptive agent replaces the fixed timer with ML-informed,
rule-based signal timing. It is not a reinforcement learning agent. Each
intersection is controlled independently; there is no coordination between
intersections. At each signal decision it:

1. Uses a trained Random Forest model to predict a queue length for each approach.
   The model predicts the queue at the next arrival at that approach. It uses
   the current queue, recent rolling averages and time features.
2. Scores each phase as the sum of the predicted queues of the approaches that
   get green in that phase.
3. Selects the phase with the highest score.
4. Applies the tie-breaking policy when scores are equal (within 0.01).

### Green Time Calculation

[IMPLEMENTED]
base_duration  = the phase's fixed duration (30 s for NS/EW, 20 s for BRANCH)
load_ratio     = chosen phase score / average score across the phases
bonus          = (load_ratio - 1) * 5, limited to the range 0 to 10 seconds
final_duration = base_duration + bonus, limited to the minimum and maximum green time

### Tie-Breaking Policy

[IMPLEMENTED] The agent breaks ties between phases with four tie-breaking
rules. They apply when two or more phases have equal predicted scores, and
they run in this order. Later rules can override earlier ones.

**[IMPLEMENTED] Tie-breaking Level 1 — INT_2 only: prefer BRANCH, then NS.**
To break a tie at INT_2, if the BRANCH phase is among the tied phases it is chosen; otherwise
the NS phase is chosen if it is tied. This does not give INT_2 priority over
other intersections.

**[IMPLEMENTED] Tie-breaking Level 2 — INT_1 and INT_3: longest wait since last green.**
To break a tie at INT_1 and INT_3, the tied phase whose approach has gone longest since it
last had green is chosen.

**[IMPLEMENTED] Tie-breaking Level 3 — Rush-hour bias (can override Level 1 or 2).**
To break a tie in rush hours: in hours 7 to 9, the EW phase is chosen if it is tied. In hours 16 to 19, the
NS phase is chosen if it is tied.

**[IMPLEMENTED] Tie-breaking Level 4 — Avoid repeating the phase.**
To break a tie, if the chosen phase is the one that just ran and another phase is tied,
the first other tied phase is chosen instead.

---

## 7. Performance Results

[IMPLEMENTED] This document does not contain performance numbers, because they
change whenever the simulation is rerun. For fixed-timer versus adaptive results,
use the get_agent_comparison tool or results/evaluation_report.txt.

Results come from simulated traffic. Reasons for differences between
individual intersections have not been analysed.

---

## 8. Proposed Rules That Are NOT Implemented

The following rules appeared in earlier drafts as intended policy. They are
proposals only. They do not run in the simulation and must not be described as
behaviour of the system.

### Emergency Vehicle Priority
[NOT IMPLEMENTED] The simulation has no emergency vehicles. The proposal was
to give immediate green to an emergency vehicle's approach and hold all other
phases.

### Maximum Wait Constraint
[NOT IMPLEMENTED] No rule forces a green light after an approach has waited
for a number of signal cycles. The controller has no maximum-wait override.

### Starvation Prevention
[NOT IMPLEMENTED] The controller records how long each approach has waited since
its last green, but only uses this value in the Level 2 tie-break. It does not
flag or override starving approaches.

### Network-Level Coordination
[NOT IMPLEMENTED] Intersections are controlled independently. No rule gives INT_2
priority over INT_1 or INT_3, and the simulator does not model queues backing up
from one intersection into another.

---

## 9. Glossary

| Term | Definition |
|---|---|
| Approach | A direction of traffic entering an intersection (N/S/E/W) |
| Phase | A signal state where specific approaches get green |
| Queue length | Number of cars waiting at one approach |
| Wait time | Seconds between a car's arrival and its departure at an intersection |
| Bottleneck | An intersection with the highest average wait times |
| Spillback | Congestion at one intersection backing up into adjacent ones (not modelled in this simulator) |
| Flow | A label the simulator assigns to events, based on the intersection and the car's previous intersection (6 labels in total) |
| Tie-breaking | Rules used when predicted scores are equal across phases |
| Starvation | When an approach is repeatedly denied green (no explicit rule prevents it in this implementation) |
