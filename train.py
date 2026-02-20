import asyncio
import os
import random
import numpy as np
import torch
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "custom_agents"))

from rooms.room import Room
from agents.random_agent import RandomAgent
from custom_agents.ppo_agent import PPOAgent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


async def train_one_seed(seed=42, matches=10):

    print(f"\n===== TRAINING STARTED (Seed {seed}) =====")

    set_seed(seed)

    room = Room(
        run_remote_room=False,
        room_name=f"train_seed_{seed}",
        max_matches=matches
    )

    ppo_agent = PPOAgent(
        name="PPO_Agent",
        log_directory=room.room_dir,
        verbose_log=False,
    )

    players = [
        ppo_agent,
        RandomAgent("R1", log_directory=room.room_dir, verbose_log=False),
        RandomAgent("R2", log_directory=room.room_dir, verbose_log=False),
        RandomAgent("R3", log_directory=room.room_dir, verbose_log=False),
    ]

    for p in players:
        room.connect_player(p)

    await room.run()

    os.makedirs("models", exist_ok=True)
    model_path = f"models/ppo_seed_{seed}.pth"
    ppo_agent.save_model(model_path)

    print("Training completed.")
    print("Final Scores:", room.final_scores)
    print(f"Model saved at: {model_path}")


async def main():
    for seed in [42, 123]:
        await train_one_seed(seed=seed, matches=10)


if __name__ == "__main__":
    asyncio.run(main())
