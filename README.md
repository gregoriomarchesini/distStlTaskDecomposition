![Static Badge](https://img.shields.io/badge/signal%20temporal%20logic-formal%20methods-blue) ![Static Badge](https://img.shields.io/badge/KTH-DHSG-Green) ![Static Badge](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-pink)

# Distributed Signal Temporal Logic Task Decomposition Under Communication Constraints :robot:

Code accompanying the paper **"Decentralized Control of Multi-Agent Systems Under Acyclic Spatio-Temporal Task Dependencies"**.

A team of agents receives a set of collaborative Signal Temporal Logic (STL) tasks, and some of those tasks couple agents that cannot talk to each other. This package rewrites the tasks so that every agent only has tasks with its **neighbours in the communication graph**. Each such task is decomposed along the communication path into a chain of subtasks, computed by a **distributed optimization** that runs over the edges of the graph. Decentralized barrier-function controllers then satisfy the new tasks, **without distributed state estimation**.

<p align="center">
  <a href="assets/media/martian_mission.mp4">
    <img src="assets/media/martian_mission.gif" alt="Martian mission: task decomposition followed by the decentralized execution of the mission" width="100%">
  </a>
  <br>
  <em>The Martian mission: 15 rovers over the Thira crater region. Click the animation for the full-quality video.</em>
</p>

**What you see in the video**

- **Part 0: Distributed task decomposition.** Each task between agents that cannot communicate (dashed) is split into subtasks along the communication path. These are chained one after the other on the map. Over the iterations, the composition of the chain (filled) shrinks and slides until it fits inside the original task. The inclusion violation then drops to zero.
- **Part 1: Far from home.** The rovers reach the formations and the craters required by the decomposed tasks. Only communication-graph neighbours (white links) share tasks.
- **Part 2: The come back.** All rovers regather around the leader (gold).

## Installation

The package only depends on standard scientific packages (`numpy`, `scipy`, `casadi`, `networkx`, `matplotlib`, `tqdm`). It is tested with Python 3.11, 3.12 and 3.13, including numpy 2.5.

```bash
python3 -m venv .venv && source .venv/bin/activate   # recommended
pip install -e .
```

For more on virtual environments, see [Anaconda](https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html) or [pip](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/).

## Quick start: the Martian mission

```bash
cd simulations/publication
python martian_mission.py
```

The script defines the communication graph (a tree) and the task graph, runs the task decomposition, and simulates the agents for 40 s.

- Set `SAVE_SIMULATION = True` to store the trajectories in `states/`.
- Set `USE_SAVED_TASK_GRAPH = True` to skip the decomposition and reuse the last result.
- The evolution of the decomposition is always saved to `decomposition_result/decomposition_history.pkl`.

### Rendering the video

The 3D video is rendered with [pybullet](https://pybullet.org) and replays the saved trajectories, so the simulation is not run again. `ffmpeg` must be on the `PATH`.

```bash
pip install pybullet
python render_video.py                        # -> martian_mission.mp4 (~10 min on CPU)
python render_video.py --preview 15           # single frame of the mission at t = 15 s -> preview.png
python render_video.py --preview-iteration 50 # single frame of the decomposition -> preview.png
python render_video.py --no-intro --speed 1 --width 1920 --height 1080
```

## Using the package

```python
import numpy as np
from dist_stl_dec.stl.stl               import CollaborativePredicate, regular_2D_polytope, F
from dist_stl_dec.stl.graphs            import TaskGraph, CommunicationGraph
from dist_stl_dec.stlddec.decomposition import run_task_decomposition, DecompositionParameters

comm_graph = CommunicationGraph()
comm_graph.add_edges_from([(1, 2), (2, 3)])          # must be a tree

task_graph = TaskGraph()                             # agents 1 and 3 cannot communicate
predicate  = CollaborativePredicate(polytope_0=regular_2D_polytope(5, 0.4), center=np.array([4., 0.]),
                                    source_agent_id=1, target_agent_id=3)
task_graph.attach(F(10, 15) @ predicate)

new_task_graph, *_ = run_task_decomposition(communication_graph=comm_graph, task_graph=task_graph,
                                            parameters=DecompositionParameters(number_of_optimization_iterations=500),
                                            n_workers=4)   # local problems solved in parallel
```

`new_task_graph` only contains tasks along edges of the communication graph. It can be passed to `MultiAgentSystem` and `simulate_agents` in `dist_stl_dec.simulator.sim`, as `martian_mission.py` does.

**Performance notes**

- The local problem of each edge agent is compiled once into a CasADi function. The local problems are solved in parallel processes (`n_workers`), and the result does not depend on the number of workers.
- The decomposition is deterministic, so runs are bitwise reproducible.
- The controllers solve their quadratic programs with qpOASES and fall back to IPOPT if needed.

## Repository structure

```
dist_stl_dec/
├── stl/          STL tasks, polytopic predicates, dynamics, task and communication graphs
├── stlddec/      distributed task decomposition (edge computing agents, conflict sets, consensus)
├── stlcont/      decentralized STL controllers (barrier functions + QP)
└── simulator/    multi-agent simulation loop
simulations/publication/   Martian mission of the paper, plots and video rendering
tests/                     unit tests (python -m pytest tests/test_conflict_sets.py)
assets/                    map of the Thira region and media
```

## Citation

If you use this code, please cite the paper *Decentralized Control of Multi-Agent Systems Under Acyclic Spatio-Temporal Task Dependencies*.

## Developers

[Gregorio Marchesini](mailto:gremar@kth.se?subject=[GitHub]%20distributed%20stl%20decomposition%20code), Ph.D. student, **KTH Royal Institute of Technology**

Happy Coding! :rocket:
