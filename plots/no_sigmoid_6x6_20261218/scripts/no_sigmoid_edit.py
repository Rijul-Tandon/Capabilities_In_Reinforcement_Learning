# Makes the "no sigmoid" trial copy of the trainer: the penalty size is the score itself (any real number).
import sys
path = sys.argv[1]
raw = open(path, "rb").read()
text = raw.decode("utf-8")

old_size = "    penalty_sizes = torch.sigmoid(scores)                                                           # (batch, num_actions)"
new_size = "    penalty_sizes = scores                      # TRIAL: no sigmoid, the score itself is the penalty size (any real number)"
assert text.count(old_size) == 1
text = text.replace(old_size, new_size)

# the same starting penalty as with the sigmoid: sigmoid(-2) = 0.1192, so every penalty starts at -0.1192
old_bias = "PENALTY_INITIAL_SCORE = -2.0"
new_bias = "PENALTY_INITIAL_SCORE = 0.11920292202211755     # TRIAL: sigmoid(-2), the starting size the sigmoid version has"
assert text.count(old_bias) == 1
text = text.replace(old_bias, new_bias)

open(path, "wb").write(text.encode("utf-8"))
print("edited", path, "CRLF lines:", text.count("\r\n"), "of", text.count("\n"))
