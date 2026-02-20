import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from agents.base_agent import BaseAgent


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class PPOAgent(BaseAgent):

    def __init__(
        self,
        name,
        log_directory="",
        verbose_log=False,
        run_remote=False,
        host="localhost",
        port=8765,
        room_name="room",
        room_password="password",
        state_dim=20,
        action_dim=200,
        lr=1e-3,
    ):
        super().__init__(
            name,
            log_directory,
            verbose_log,
            run_remote,
            host,
            port,
            room_name,
            room_password,
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.policy = PolicyNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.memory = []
        self.all_actions = []
        self.hand = []

    # ===============================
    # UPDATE METHODS
    # ===============================

    def update_game_start(self, payload):
        self.all_actions = list(payload["actions"].values())

    def update_start_match(self, payload):
        self.hand = payload["hand"]

    def update_match_over(self, payload):
        reward = payload.get("score", 0)
        self.store_reward(reward)
        self.update_policy()

    # ===============================
    # ACTION SELECTION
    # ===============================

    def request_action(self, payload):

        valid_actions = payload["possible_actions"]

        state = self.encode_state(self.hand)
        state_tensor = torch.FloatTensor(state).to(self.device)

        logits = self.policy(state_tensor)

        mask = torch.zeros(self.action_dim).to(self.device)

        for action in valid_actions:
            idx = self.all_actions.index(action)
            mask[idx] = 1

        masked_logits = logits * mask

        probs = torch.softmax(masked_logits, dim=0)

        action_index = torch.multinomial(probs, 1).item()

        if self.all_actions[action_index] not in valid_actions:
            action_index = self.all_actions.index(valid_actions[0])

        self.memory.append((state, action_index))

        return action_index

    # ===============================
    # HELPERS
    # ===============================

    def encode_state(self, hand):
        state = np.zeros(self.state_dim)
        for card in hand:
            if card < self.state_dim:
                state[card] += 1
        return state

    def store_reward(self, reward):
        for i in range(len(self.memory)):
            state, action = self.memory[i]
            self.memory[i] = (state, action, reward)

    def update_policy(self):

        if len(self.memory) == 0:
            return

        states, actions, rewards = zip(*self.memory)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)

        logits = self.policy(states)
        log_probs = torch.log_softmax(logits, dim=1)
        selected_log_probs = log_probs[range(len(actions)), actions]

        loss = -(selected_log_probs * rewards).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.memory = []

    def save_model(self, path):
        torch.save(self.policy.state_dict(), path)

    def load_model(self, path):
        self.policy.load_state_dict(torch.load(path))
