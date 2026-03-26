import math
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


Transition = namedtuple('Transition', ("state", "action", "reward", "next_state", "done"))

class ReplayBuffer:
    """
    Standard experience replay buffer.
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self) -> int:
        return len(self.buffer)
    
    
class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay buffer.
    Uses proportional prioritization.
    """
    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.pos = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.buffer = [None] * capacity

    def push(self, state, action, reward, next_state, done):
        max_prio = self.priorities.max() if self.buffer[self.pos] is not None else 1.0
        self.buffer[self.pos] = Transition(state, action, reward, next_state, done)
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        if len(self) == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]
        probs = prios ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(probs), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        total    = len(probs)
        weights  = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights  = np.array(weights, dtype=np.float32)

        batch = Transition(*zip(*samples))
        return batch, indices, weights

    def update_priorities(self, indices, priorities):
        for idx, prio in zip(indices, priorities):
            self.priorities[idx] = prio

    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
    
    
class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        # Value stream
        self.fc_value = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)
        # Advantage stream
        self.fc_adv = nn.Linear(hidden_dim, hidden_dim)
        self.adv = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        v = F.relu(self.fc_value(x))
        v = self.value(v)
        a = F.relu(self.fc_adv(x))
        a = self.adv(a)
        # Combine streams
        return v + (a - a.mean(dim=1, keepdim=True))

class QRDQNNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, num_quantiles: int = 51, hidden_dim: int = 128):
        super().__init__()
        self.num_quantiles = num_quantiles
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim * num_quantiles)

    def forward(self, x):
        batch_size = x.size(0)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x.view(batch_size, -1, self.num_quantiles)
    
    

# =========================
# Agents
# =========================
class DQNAgent:
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 buffer_capacity: int = 10000,
                 batch_size: int = 64,
                 gamma: float = 0.99,
                 lr: float = 1e-3,
                 sync_freq: int = 1000,
                 double: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.gamma = gamma
        self.sync_freq = sync_freq
        self.double = double
        self.learn_step_counter = 0
        self.action_dim = action_dim

    def select_action(self, state, epsilon: float):
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.policy_net(state)
        return q.argmax().item()

    def push(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        transitions = self.replay_buffer.sample(self.batch_size)
        states = torch.FloatTensor(np.array(transitions.state)).to(self.device)
        actions = torch.LongTensor(transitions.action).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(transitions.reward).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(transitions.next_state)).to(self.device)
        dones = torch.FloatTensor(transitions.done).unsqueeze(1).to(self.device)

        q_eval = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            if self.double:
                next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                q_next = self.target_net(next_states).gather(1, next_actions)
            else:
                q_next = self.target_net(next_states).max(1, keepdim=True)[0]
            q_target = rewards + self.gamma * q_next * (1 - dones)

        loss = F.mse_loss(q_eval, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step_counter += 1
        if self.learn_step_counter % self.sync_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def state_dict(self):
        return self.policy_net.state_dict()
    
    def load_state_dict(self, sd):
        self.policy_net.load_state_dict(sd)
        self.target_net.load_state_dict(self.policy_net.state_dict())

class DDQNAgent(DQNAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, double=True, **kwargs)

class DuelingDQNAgent(DQNAgent):
    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        super().__init__(state_dim, action_dim, **kwargs)
        # replace networks with dueling architecture
        self.policy_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=kwargs.get('lr',1e-3))
        self.action_dim = action_dim
    def state_dict(self):
        """체크포인트 저장용: policy_net 가중치만 반환"""
        return self.policy_net.state_dict()

    def load_state_dict(self, sd):
        """체크포인트 로드용"""
        self.policy_net.load_state_dict(sd)
        # 타깃 네트도 동기화해두면 안정적
        self.target_net.load_state_dict(self.policy_net.state_dict())

class QRDQNAgent:
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 num_quantiles: int = 51,
                 buffer_capacity: int = 10000,
                 batch_size: int = 64,
                 gamma: float = 0.99,
                 lr: float = 1e-3,
                 sync_freq: int = 1000):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_quantiles = num_quantiles
        self.policy_net = QRDQNNetwork(state_dim, action_dim, num_quantiles).to(self.device)
        self.target_net = QRDQNNetwork(state_dim, action_dim, num_quantiles).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.gamma = gamma
        self.sync_freq = sync_freq
        self.learn_step_counter = 0
        self.action_dim = action_dim

        self.taus = torch.linspace(0.0 + 1.0/(2*num_quantiles),
                                   1.0 - 1.0/(2*num_quantiles),
                                   num_quantiles).to(self.device)

    def select_action(self, state, epsilon: float):
        if random.random() < epsilon:
            return random.randrange(self.policy_net.fc3.out_features // self.num_quantiles)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            quantiles = self.policy_net(state)  # [1, action, quantile]
            q_values = quantiles.mean(dim=2)
        return q_values.argmax().item()

    def push(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        transitions = self.replay_buffer.sample(self.batch_size)
        states = torch.FloatTensor(np.array(transitions.state)).to(self.device)
        actions = torch.LongTensor(transitions.action).unsqueeze(-1).unsqueeze(-1).expand(-1,1,self.num_quantiles).to(self.device)
        rewards = torch.FloatTensor(transitions.reward).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(transitions.next_state)).to(self.device)
        dones = torch.FloatTensor(transitions.done).unsqueeze(1).to(self.device)

        # current quantiles
        current_q = self.policy_net(states).gather(1, actions)  # [B,1,N]
        with torch.no_grad():
            next_q_values = self.policy_net(next_states).mean(dim=2)
            next_actions = next_q_values.argmax(1).unsqueeze(-1).unsqueeze(-1).expand(-1,1,self.num_quantiles)
            next_quantiles = self.target_net(next_states).gather(1, next_actions)
            target = rewards + self.gamma * next_quantiles * (1 - dones)

        # Quantile Huber loss
        td_error = target - current_q  # [batch_size, 1, num_quantiles]
        huber = F.smooth_l1_loss(current_q, target, reduction='none')  # unsqueeze 없이 그대로
        tau = self.taus.view(1, 1, self.num_quantiles)
        loss = (torch.abs(tau - (td_error.detach() < 0).float()) * huber).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step_counter += 1
        if self.learn_step_counter % self.sync_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            
    def state_dict(self):
        """체크포인트 저장용: policy_net 가중치만 반환"""
        return self.policy_net.state_dict()

    def load_state_dict(self, sd):
        """체크포인트 로드용"""
        self.policy_net.load_state_dict(sd)
        # 타깃 네트도 동기화해두면 안정적
        self.target_net.load_state_dict(self.policy_net.state_dict())
