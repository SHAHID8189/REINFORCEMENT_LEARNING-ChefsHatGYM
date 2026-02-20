import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import asyncio
from rooms.room import Room
from agents.random_agent import RandomAgent

async def test_game():
    room = Room(run_remote_room=False, room_name="local_test", max_matches=1)

    players = [RandomAgent(name=f"P{i}", log_directory=room.room_dir) for i in range(4)]

    for p in players:
        room.connect_player(p)

    await room.run()
    print("Final Scores:", room.final_scores)

asyncio.run(test_game())
