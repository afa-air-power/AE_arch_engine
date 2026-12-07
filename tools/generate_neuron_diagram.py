#!/usr/bin/env python3
"""Generate a Mermaid overview of the project's wave-neuron topology.

The diagram is derived from the public C++ topology constructors, not from a
trained checkpoint.  It is therefore a deterministic, representative view of
the default architecture (the real graph can be sparse and runtime-sized).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "include" / "wave_architecture.hpp"
CORE = ROOT / "include" / "wave_neural_core.hpp"
TRAINER = ROOT / "include" / "wave_trainer.hpp"


def _constant(text: str, name: str, default: int) -> int:
    match = re.search(rf"{name}\s*=\s*(\d+)", text)
    return int(match.group(1)) if match else default


def topology(nodes: int, group_size: int) -> tuple[int, int, int]:
    groups = (nodes + group_size - 1) // group_size
    return groups, min(group_size, nodes), _constant(ARCH.read_text(), "branch_size", 8)


def render(nodes: int = 32, group_size: int = 16) -> str:
    if nodes < 1 or group_size < 5:
        raise ValueError("nodes must be positive and group_size must be at least five")
    groups, first_size, branch_size = topology(nodes, group_size)
    lines = [
        "%% GENERATED FILE — run tools/generate_neuron_diagram.py",
        "%% Sources: include/wave_architecture.hpp, include/hierarchical_wave_graph.hpp,",
        "%%          include/wave_neural_core.hpp, include/wave_trainer.hpp",
        "%% This is a representative default topology, not a checkpoint dump.",
        "flowchart LR",
        "  input_node[Input injection] --> temperature_node[\"Temperature clamp - sum times gain\"]",
        "  temperature_node --> tick_node[Synchronous tick]",
        "  tick_node --> activation_node[Per-neuron activation<br/>polynomial over base]",
        "  activation_node --> dynamics_node[Temporal dynamics<br/>d1 / d2 + damping + limits]",
        "  dynamics_node --> state_node[Neuron state]",
        "  state_node --> pending_node[Next-tick sparse pending buffer]",
        "  pending_node -. delayed feedback .-> tick_node",
        "  context_controller[Context controller] --> context_node[Global context vector]",
        "  context_node --> context_reader[Context reader]",
        "  context_reader --> state_node",
    ]
    for group in range(groups):
        begin = group * group_size
        end = min(nodes, begin + group_size)
        label = f"G{group}\\n{end - begin} neurons"
        lines.append(f'  subgraph g{group}["Leaf group {group}: {label}"]')
        ids = []
        for offset, node in enumerate(range(begin, end)):
            role = "INPUT" if offset == 0 else "CONTROLLER" if offset == 1 else "READER" if offset == 2 else "OUTPUT" if node == end - 1 else "INTEGRATOR"
            ident = f"n{node}"
            ids.append(ident)
            lines.append(f'    {ident}["N{node} {role}"]')
        if len(ids) > 1:
            lines.append(f"    {ids[0]} -->|0.75 lane A| {ids[1]}")
        if len(ids) > 2:
            lines.append(f"    {ids[0]} -->|0.7 lane B| {ids[2]}")
        lane_begin = 3
        output = len(ids) - 1
        for offset in range(lane_begin, output):
            lines.append(f"    {ids[offset - 2]} -->|0.75 local lane| {ids[offset]}")
        if output >= lane_begin:
            for offset in range(1, output):
                cross_destination = offset + 1 if offset % 2 == 0 else offset + 3
                if cross_destination < output:
                    lines.append(f"    {ids[offset]} -->|1.175494e-38 cross-lane| {ids[cross_destination]}")
            lines.append(f"    {ids[output - 1]} -->|0.75 merge| {ids[output]}")
            lines.append(f"    {ids[output - 2]} -->|0.7 merge| {ids[output]}")
        if len(ids) > 1:
            lines.append(f"    {ids[-1]} -.->|0.2 feedback| {ids[0]}")
        lines.append("  end")
        lines.append(f"  n{begin} --> tick")
        lines.append(f"  n{end - 1} --> state")
        if group:
            lines.append(f"  n{begin - 1} -->|0.5 bridge| n{begin}")
            lines.append(f"  n{begin} -.->|0.2 feedback| n{(group - 1) * group_size}")
        if group > (group // branch_size) * branch_size + 1:
            lines.append(f"  n{begin} -.->|0.15 branch feedback| n{(group // branch_size) * branch_size * group_size}")
    lines += [
        "  classDef controller fill:#ffd166,stroke:#9a6700",
        "  classDef reader fill:#bde0fe,stroke:#246",
        "  class n1 controller",
        "  class n2 reader",
        "  diagram_note[Representative only: runtime WaveNeuralCore accepts arbitrary sparse edges; WaveTrainer trains parameters on a fixed topology]",
        "  diagram_note -.-> tick_node",
        f"  %% Parameters: nodes={nodes}, vector_dimension=1, group_size={group_size}, branch_size={branch_size}",
        "  %% Mermaid identifiers use unique names to avoid collisions with generated node IDs.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "neuron_structure.mmd")
    parser.add_argument("--check", action="store_true", help="fail when output is not current")
    args = parser.parse_args()
    generated = render(args.nodes, args.group_size)
    if args.check:
        try:
            current = args.output.read_text()
        except FileNotFoundError:
            current = None
        if current != generated:
            print(f"{args.output} is stale; regenerate it")
            return 1
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
