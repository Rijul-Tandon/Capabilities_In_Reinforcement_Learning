# Time per environment step on DoorKey 20x20 and the size of the saved networks, before the edit (two hidden layers of
# 256 units) and after it (64 -> 256 -> one more 256 with a skip connection), from the runs of run_latent_smoke.sh.
# usage: python time_per_step.py <scratch folder of run_latent_smoke.sh>
import re
import sys
from pathlib import Path

import torch

folder = Path(sys.argv[1])


def elapsed_seconds_at(log_path, steps_wanted):
    # the progress bar writes "<step>/<total> [MM:SS<..." many times; keep the first time each wanted step is passed
    progress = re.findall(r"(\d+)/\d+ \[(?:(\d+):)?(\d+):(\d+)<", log_path.read_text(encoding="utf-8", errors="replace"))
    found = {}
    for step_text, hours, minutes, seconds in progress:
        step = int(step_text)
        elapsed = int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
        for wanted in steps_wanted:
            if step >= wanted and wanted not in found:
                found[wanted] = (step, elapsed)
    return found


print("DoorKey 20x20, milliseconds per environment step (six runs at the same time, one thread each)")
phases = {
    "baseline": [("training (after the first 2,000 steps)", 2000, 8000)],
    "learned_penalty": [("warm-up, critic and actor train", 2000, 3000), ("penalty network's turn", 3000, 8000),
                        ("actor's turn", 8000, 9000), ("actor alone", 9000, 12000)],
}
for agent, agent_phases in phases.items():
    for phase_name, first_step, last_step in agent_phases:
        cells = []
        for version in ("before", "after"):
            marks = elapsed_seconds_at(folder / "time_20x20" / version / f"log_{agent}.txt", [first_step, last_step])
            (start_step, start_seconds), (end_step, end_seconds) = marks[first_step], marks[last_step]
            cells.append(f"{version}: {1000 * (end_seconds - start_seconds) / (end_step - start_step):6.1f} ms")
        print(f"   {agent:16} {phase_name:40} {'   '.join(cells)}")

print()
print("DoorKey 20x20, number of weights and biases of each saved network")
for version in ("before", "after"):
    run_dir = sorted((folder / "time_20x20" / version / "results").glob("*ddqn_learned_penalty__1__*"))[-1]
    for weights_name in ("q_net.pt", "penalty_net.pt"):
        weights = torch.load(run_dir / weights_name, map_location="cpu", weights_only=True)
        print(f"   {version:7} {weights_name:15} {sum(value.numel() for value in weights.values()):9,d}")
