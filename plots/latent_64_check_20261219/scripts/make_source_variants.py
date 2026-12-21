# Writes the two source variants of run_latent.sh next to it: copies of the project's src/ with one change each.
#   src_extra_layer/   the extra hidden layer of the large grids, switched on for every grid size
#   src_layer_norm/    layer normalisation after the first two layers of the Q-network as well (no extra layer)
# usage: python make_source_variants.py <repository src folder> <scratch folder of run_latent.sh>
import shutil
import sys
from pathlib import Path

source_folder, scratch_folder = Path(sys.argv[1]), Path(sys.argv[2])
for variant in ("src_extra_layer", "src_layer_norm"):
    (scratch_folder / variant).mkdir(parents=True, exist_ok=True)
    for script in source_folder.glob("*.py"):
        shutil.copy(script, scratch_folder / variant / script.name)

path = scratch_folder / "src_extra_layer" / "dqn_common.py"
data = path.read_bytes()
old = b"args.extra_hidden_layer = False"
assert data.count(old) == 3                 # the three grid sizes up to 10x10 in parse_args
path.write_bytes(data.replace(old, b"args.extra_hidden_layer = True "))

path = scratch_folder / "src_layer_norm" / "dqn_common.py"
data = path.read_bytes()
old_encoder = b"self.state_encoder = nn.Sequential(nn.Linear(observation_dim, LATENT_SIZE), nn.ReLU())"
old_hidden = b"self.hidden_layer = nn.Sequential(nn.Linear(LATENT_SIZE, hidden_size), nn.ReLU())"
assert data.count(old_encoder) == 1 and data.count(old_hidden) == 1      # both lines of QNetwork
data = data.replace(old_encoder, b"self.state_encoder = nn.Sequential(nn.Linear(observation_dim, LATENT_SIZE), nn.LayerNorm(LATENT_SIZE), nn.ReLU())")
data = data.replace(old_hidden, b"self.hidden_layer = nn.Sequential(nn.Linear(LATENT_SIZE, hidden_size), nn.LayerNorm(hidden_size), nn.ReLU())")
path.write_bytes(data)
print("two source variants written")
