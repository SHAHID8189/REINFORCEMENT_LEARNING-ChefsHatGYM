import asyncio
import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "custom_agents"))

from rooms.room import Room
from agents.random_agent import RandomAgent
from custom_agents.ppo_agent import PPOAgent


# ==============================
# Single Evaluation Run
# ==============================

async def evaluate_once(model_path, matches=5):

    room = Room(
        run_remote_room=False,
        room_name="evaluation_room",
        max_matches=matches
    )

    ppo_agent = PPOAgent(
        name="PPO_Agent",
        log_directory=room.room_dir,
        verbose_log=False,
    )

    ppo_agent.load_model(model_path)

    players = [
        ppo_agent,
        RandomAgent("R1", room.room_dir, verbose_log=False),
        RandomAgent("R2", room.room_dir, verbose_log=False),
        RandomAgent("R3", room.room_dir, verbose_log=False),
    ]

    for p in players:
        room.connect_player(p)

    await room.run()

    return room.final_scores["PPO_Agent"]


# ==============================
# Robust Evaluation (Multiple Runs)
# ==============================

async def evaluate_model(model_path, runs=3, matches=5):

    print(f"\n===== Evaluating {model_path} =====")

    scores = []

    for i in range(runs):
        score = await evaluate_once(model_path, matches)
        print(f"Run {i+1} Score: {score}")
        scores.append(score)

    mean_score = np.mean(scores)
    std_score = np.std(scores)

    print(f"Average Score: {mean_score:.2f}")
    print(f"Std Deviation: {std_score:.2f}")

    return mean_score, std_score


# ==============================
# Main Comparison
# ==============================

async def main():

    models = [
        "models/ppo_seed_42.pth",
        "models/ppo_seed_123.pth",
    ]

    results = {}

    for model in models:
        mean_score, std_score = await evaluate_model(
            model,
            runs=3,       # number of evaluation repetitions
            matches=5     # matches per evaluation
        )
        results[model] = (mean_score, std_score)

    print("\n===== ROBUSTNESS COMPARISON =====")

    for model, (mean, std) in results.items():
        print(f"{model}")
        print(f"  Mean PPO Score: {mean:.2f}")
        print(f"  Std Dev: {std:.2f}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
