# Model quality and evaluation integrity

This document records what the reported numbers used to measure, what they
measure now, and why the two differ. It exists because the original results
table was not wrong by a little. It was measuring something other than what it
claimed, and the gap is worth writing down rather than quietly closing.

Every number here is a CPU and simulation number produced on an Apple M3 Pro.
None of it is a GPU measurement and none of it should be quoted beside one.

---

## What the old table said

```
| Task    | Success Rate | Avg Steps | Episodes |
| pickup  | 80.0%        | 13.6      | 20       |
| push    | 0.0%         | 0.0       | 15       |
| stack   | 0.0%         | 0.0       | 25       |
| Overall | 26.7%        | 13.6      | 60       |
```

Four separate problems sat behind those numbers.

**The evaluation replayed the training scenes.** The environment seeds one
generator when it is constructed and never reseeds it on reset. Collection ran
with seed 42 and evaluation ran with seed 42, so evaluation episode k started
from the same layout as collection attempt k. Fifty nine of the sixty
evaluation episodes began from an observation byte identical to a training
trajectory.

**The grasp did not require finding the block.** A branch that ran only without
pybullet attached the task's own target colour whenever the gripper was within
0.25 metres in xy. The workspace is 0.44 metres wide, so that condition held
everywhere on the table. Pickup success reduced to whether the gripper output
ever crossed 0.5 while high enough, and the target colour was read off the task
object rather than out of the image.

**Two of three tasks were structurally unlearnable.** Actions mix three
Cartesian deltas with a variance near 5e-4 and one binary gripper command with a
variance near 0.24. Under a plain MSE over all four dimensions about 99 percent
of the loss and of the gradient was the gripper bit. The motion head received
almost nothing, early stopping selected on gripper entropy, and per dimension
R squared on the shipped checkpoint was negative for dx and dz, meaning the
policy did worse than predicting the training mean.

**The gripper marker hid the thing being carried.** The marker was drawn last,
filled, and up to nine pixels across, while a block is four. A carried block
sits at the end effector position, so it was completely occluded. Grasped and
not grasped produced identical frames, which makes the grasp state unobservable
from one image and the release action in the stack task impossible to learn.

Two smaller reporting faults compounded it. A task with no successes printed as
`0.0` average steps, which reads as finishing instantly rather than never
finishing. And the vision tower was never actually a ResNet. The encoder falls
back to a hand written colour blob detector when the torchvision weights are not
cached, and they were not cached, so every artifact in the repository was
produced by a 342,852 parameter feature extractor whose colour thresholds are
hard matched to the simulator's own constants.

---

## What changed

**Evaluation runs on held out scenes.** The evaluation seed differs from the
collection seed and `scripts/evaluate.py` refuses to run when they match.

**One grasp rule in both modes.** The proximity branch is gone. A grasp needs
the gripper within 0.055 metres in xy and in z of the block, so the policy has
to locate it.

**One success rule in both modes.** Pickup requires the target block to be held
and lifted past the documented `lift_height` of 0.11. The old code used 0.065
with a grasp in one mode and 0.11 with no grasp at all in the other.

**A scale aware loss.** Deltas are divided by their per dimension training
standard deviation before the squared error and the gripper is scored with
binary cross entropy. Both terms are logged separately, because watching only
the sum is how the imbalance stayed invisible. The statistics are fitted on the
training split alone and stored in the checkpoint.

**The gripper marker is an outline.** It keeps the size cue that encodes height
and lets a carried block show through, so the grasp state is observable.

**The real ResNet-18 loads.** `scripts/fetch_weights.py` caches the torchvision
weights, and `--backbone resnet18` makes training fail loudly rather than
silently substituting the fallback. The checkpoint records which backbone built
it and `scripts/evaluate.py` loads strictly, so a checkpoint can no longer be
evaluated inside the wrong architecture with every vision weight quietly
dropped.

**Frozen vision features are cached.** The tower is frozen, so recomputing it
every epoch produces no gradient and dominates the wall clock. Caching it once
is the same computation with the redundant part removed.

---

## Reference policies

A success rate on its own is not interpretable, so every run reports four
references measured on identical held out scenes.

Random weights measures what the environment gives away for free. Constant
action catches a task solvable without looking. Instruction only replays the
mean expert action for the instruction with the image discarded, and it is the
important one, because a learned policy that does not beat it is not using
vision whatever its success rate looks like. Scripted expert is the waypoint
controller that generated the data and is the ceiling imitation is aiming at.

---

## Results

All figures below are 60 held out episodes, evaluation seed 20260827 against
collection seed 42, on an Apple M3 Pro. Intervals are Wilson score intervals at
95 percent. Sixty episodes split across three tasks gives roughly sixteen to
twenty six per task, so the per task intervals are wide and small differences
between rows are not real.

### The published table against the same policy measured honestly

| Configuration | pickup | push | stack | Overall |
|---|---|---|---|---|
| As published, training scenes, grasp cheat on, fallback vision | 80.0% | 0.0% | 0.0% | 26.7% |
| Same idea measured on held out scenes with the cheats removed | 0.0% | 31.2% | 0.0% | 8.3% |

The 80 percent pickup number required neither finding the block nor lifting it.

### Ablation

Every row is the same 3,000 demonstrations, the same frozen ResNet-18, and the
same held out scenes. Only the named factor changes.

| Run | Readout | Demonstrations | pickup | push | stack | Overall | 95% CI |
|---|---|---|---|---|---|---|---|
| v5 | avgpool | clean | 0.0% | 31.2% | 0.0% | 8.3% | 3.6 to 18.1 |
| v6 | spatial softmax | clean | 0.0% | 18.8% | 0.0% | 5.0% | 1.7 to 13.7 |
| v9 | avgpool | noise injected | 5.6% | 62.5% | 0.0% | **18.3%** | 10.6 to 29.9 |
| v7 | spatial softmax | noise injected | 0.0% | 68.8% | 0.0% | **18.3%** | 10.6 to 29.9 |
| v8 | spatial softmax | noise injected, gripper weight 3 | 0.0% | 62.5% | 0.0% | 16.7% | 9.3 to 28.0 |

### Reference policies, identical held out scenes

| Policy | pickup | push | stack | Overall | 95% CI |
|--------|------|------|------|---------|--------|
| Random weights | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 to 6.0 |
| Constant action | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 to 6.0 |
| Instruction only, image discarded | 0.0% | 50.0% | 0.0% | 13.3% | 6.9 to 24.2 |
| MiniVLA as shipped | 5.6% | 62.5% | 0.0% | 18.3% | 10.6 to 29.9 |
| Scripted expert | 100.0% | 100.0% | 100.0% | 100.0% | 94.0 to 100.0 |

### The result that matters

**The entire closed loop gain came from fixing the data distribution, not from
improving the model.** Noise injected demonstrations took overall success from
8.3 percent to 18.3 percent, and that is the only change that moved it.

**A better visual representation and a better offline fit bought nothing.** A
linear probe predicting the gripper to block offset from the same frozen
ResNet-18 scores R squared 0.66 through global average pooling and 0.91 through
a spatial softmax keypoint readout. The spatial softmax model also fit the
actions better, with validation delta error 0.45 against 0.51. Its closed loop
success was 5.0 percent against 8.3 percent on clean demonstrations and 18.3
percent against 18.3 percent on noise injected ones. Neither difference clears
the interval.

That is the behaviour cloning lesson stated plainly. Single step action error is
a poor proxy for closed loop success, because a policy trained only on states
the expert visits has no data for the states its own small errors lead to.
Fixing the state distribution beat every improvement to the model.

**Weighting the gripper term more heavily did not help.** Tripling it moved
overall success from 18.3 to 16.7 percent, inside the interval, and pickup
stayed at zero. The idea is recorded here because it failed.

For reference the linear probe numbers, predicting the gripper to red block
offset with the target colour held fixed so the quantity is a function of the
image alone.

| Feature | R squared |
|---|---|
| Hand coded colour centroids, 18 dimensions | 0.999 |
| ResNet-18 spatial softmax, 1024 dimensions | 0.907 |
| ResNet-18 global average pool, 512 dimensions | 0.659 |
| Raw pixels at 16 by 16, 768 dimensions | 0.303 |

### Why pickup and stack are still near zero

Instrumented over 25 pickup episodes, the shipped policy grasps the target in
5 and lifts it past the threshold in 1. It reaches a median closest approach of
0.047 metres in xy against a grasp radius of 0.055, so it gets there. What it
does not do reliably is close the gripper at the moment it is simultaneously
within range in xy and in z.

Push is the task a memoryless single frame policy can express, and it is the one
that works. Pickup and stack are sequential, and a policy with no memory has no
way to represent which stage it is in. Making the held block visible removed the
observability blocker, but it did not supply the missing state.

The honest reading is that this is now a working demonstration of one task, a
measured diagnosis of why the other two fail, and a clean harness for testing
fixes. Action chunking and a history conditioned policy are the obvious next
steps, and neither has been measured here, so neither is claimed.

---

## What is still wrong

**There is no physics in either mode.** Blocks are created with zero mass, so
`stepSimulation` is a no op and every block motion is a teleport. The pybullet
path is a renderer and a scene graph, not a simulator. Calling this a robotics
result overstates it, and the honest description is a scripted kinematic
tabletop with a rendered observation.

**pybullet does not build on Apple Silicon here.** The wheel fails to compile,
so the fallback renderer is what runs, and that renderer is a flat drawing of
coloured squares rather than a camera image.

**The policy is memoryless and single frame.** Stack needs the agent to know it
is already carrying something. That is now visible in the frame, but a single
frame policy still has no way to represent progress through a multi stage task,
which is the main structural reason stack lags the other two.
