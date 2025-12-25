import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        self.value = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
    
    def forward(self, x):
        feat = self.feature(x)
        value = self.value(feat)
        advantage = self.advantage(feat)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)).to(device),
            torch.LongTensor(actions).to(device),
            torch.FloatTensor(rewards).to(device),
            torch.FloatTensor(np.array(next_states)).to(device),
            torch.FloatTensor(dones).to(device)
        )
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.action_dim = action_dim
        self.q_net = DuelingQNetwork(state_dim, action_dim).to(device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=5e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=100, gamma=0.95)
        self.buffer = ReplayBuffer()
        self.gamma = 0.99
        self.tau = 0.005
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 64
        self.train_freq = 4
        self.step_count = 0
    
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            return self.q_net(state).argmax(1).item()
    
    def soft_update(self):
        for target_param, param in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return None
        
        self.step_count += 1
        if self.step_count % self.train_freq != 0:
            return None
        
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_actions = self.q_net(next_states).argmax(1, keepdim=True)
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * next_q_values * (1 - dones)
        
        loss = nn.SmoothL1Loss()(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()
        
        self.soft_update()
        return loss.item()
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

class LivePlotter:
    def __init__(self):
        plt.ion()
        plt.style.use('dark_background')
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(14, 5))
        self.fig.patch.set_facecolor('#0a0a0a')
        self.ax1.set_facecolor('#0a0a0a')
        self.ax2.set_facecolor('#0a0a0a')
        
        self.scores = []
        self.avg_scores = []
        self.epsilons = []
        self.losses = []
        
        self.score_line, = self.ax1.plot([], [], alpha=0.6, color='#00d4ff', linewidth=0.8, label='Score')
        self.avg_line, = self.ax1.plot([], [], color='#ff6b6b', linewidth=2.5, label='Avg Score')
        self.ax1.axhline(y=200, color='#4ade80', linestyle='--', linewidth=2, label='Solved')
        self.ax1.set_xlabel('Episode', fontsize=11, fontweight='bold')
        self.ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
        self.ax1.set_title('Training Progress', fontsize=14, fontweight='bold', color='#00d4ff')
        self.ax1.legend(loc='lower right', fontsize=9)
        self.ax1.grid(True, alpha=0.2)
        
        self.eps_line, = self.ax2.plot([], [], color='#fbbf24', linewidth=2, label='Epsilon')
        self.ax2.set_xlabel('Episode', fontsize=11, fontweight='bold')
        self.ax2.set_ylabel('Epsilon', fontsize=11, fontweight='bold', color='#fbbf24')
        self.ax2.tick_params(axis='y', labelcolor='#fbbf24')
        self.ax2.set_ylim(0, 1.05)
        self.ax2.grid(True, alpha=0.2)
        self.ax2.set_title('Exploration Rate', fontsize=14, fontweight='bold', color='#fbbf24')
        
        plt.tight_layout()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def update(self, score, avg_score, epsilon):
        self.scores.append(score)
        self.avg_scores.append(avg_score)
        self.epsilons.append(epsilon)
        
        episodes = range(1, len(self.scores) + 1)
        
        self.score_line.set_data(episodes, self.scores)
        self.avg_line.set_data(episodes, self.avg_scores)
        self.ax1.set_xlim(0, len(self.scores) + 1)
        min_score = min(self.scores) - 20
        max_score = max(max(self.scores), 200) + 20
        self.ax1.set_ylim(min_score, max_score)
        
        self.eps_line.set_data(episodes, self.epsilons)
        self.ax2.set_xlim(0, len(self.scores) + 1)
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def save(self, filename='training_results.png'):
        self.fig.savefig(filename, dpi=150, facecolor='#0a0a0a')
    
    def close(self):
        plt.ioff()
        plt.close(self.fig)

def train(episodes=500, render_freq=50, live_plot=True):
    env = gym.make("LunarLander-v3")
    render_env = gym.make("LunarLander-v3", render_mode="human")
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    
    scores = []
    avg_scores = []
    best_avg = -float('inf')
    
    plotter = LivePlotter() if live_plot else None
    
    for ep in range(episodes):
        use_render = (render_freq > 0) and ((ep + 1) % render_freq == 0)
        current_env = render_env if use_render else env
        
        state, _ = current_env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = current_env.step(action)
            done = terminated or truncated
            agent.buffer.push(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward
        
        agent.decay_epsilon()
        agent.scheduler.step()
        scores.append(total_reward)
        avg_score = np.mean(scores[-100:])
        avg_scores.append(avg_score)
        
        if avg_score > best_avg:
            best_avg = avg_score
            torch.save(agent.q_net.state_dict(), "dqn_lunarlander_best.pth")
        
        print(f"Episode {ep+1}/{episodes} | Score: {total_reward:.1f} | Avg: {avg_score:.1f} | ε: {agent.epsilon:.3f}")
        
        if plotter:
            plotter.update(total_reward, avg_score, agent.epsilon)
        
        if avg_score >= 200:
            print(f"\n环境已解决! Episode {ep+1}")
            break
    
    env.close()
    render_env.close()
    torch.save(agent.q_net.state_dict(), "dqn_lunarlander.pth")
    
    if plotter:
        plotter.save()
        plotter.close()
    
    return scores, avg_scores

def plot_results(scores, avg_scores):
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.fill_between(range(len(scores)), scores, alpha=0.3, color='#00d4ff')
    ax.plot(scores, alpha=0.6, color='#00d4ff', linewidth=0.8, label='Score')
    ax.plot(avg_scores, color='#ff6b6b', linewidth=2.5, label='Avg Score (100 ep)')
    ax.axhline(y=200, color='#4ade80', linestyle='--', linewidth=2, label='Solved (200)')
    
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Dueling Double DQN - LunarLander-v3', fontsize=16, fontweight='bold', color='#00d4ff')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_facecolor('#0a0a0a')
    fig.patch.set_facecolor('#0a0a0a')
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, facecolor='#0a0a0a')
    plt.show()

if __name__ == "__main__":
    scores, avg_scores = train(episodes=500, render_freq=50, live_plot=True)