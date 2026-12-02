import sys

import gymnasium as gym

sys.path.insert(0, "src")   # dqn_common.py lives in the src folder, so Python must be told to look there
import dqn_common           # registers the 8x8 / 10x10 sizes MiniGrid does not ship

for env_id in ["MiniGrid-Empty-Random-6x6-v0", "MiniGrid-Empty-Random-8x8-v0", "MiniGrid-Empty-Random-10x10-v0",
               "MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0", "MiniGrid-DoorKey-10x10-v0"]:
    env = gym.make(env_id)
    print(env_id, "max_steps =", env.unwrapped.max_steps)




'''

MiniGrid-Empty-Random-6x6-v0 max_steps = 144
MiniGrid-Empty-Random-8x8-v0 max_steps = 256
MiniGrid-Empty-Random-10x10-v0 max_steps = 400
MiniGrid-DoorKey-6x6-v0 max_steps = 360
MiniGrid-DoorKey-8x8-v0 max_steps = 640
MiniGrid-DoorKey-10x10-v0 max_steps = 1000

'''