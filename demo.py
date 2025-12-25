import gymnasium as gym
import torch
import torch.nn as nn
import argparse
import time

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

def demo(model_path="dqn_lunarlander_best.pth", episodes=10, delay=0.02):
    env = gym.make("LunarLander-v3", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    model = DuelingQNetwork(state_dim, action_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    print(f"\n{'='*50}")
    print(f"  LunarLander DQN Demo")
    print(f"  Model: {model_path}")
    print(f"  Device: {device}")
    print(f"{'='*50}\n")
    
    total_scores = []
    landings = 0
    
    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = model(state_tensor).argmax(1).item()
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            
            if delay > 0:
                time.sleep(delay)
        
        total_scores.append(total_reward)
        landed = total_reward >= 200
        if landed:
            landings += 1
        
        status = "✓ 成功着陆" if landed else "✗ 失败"
        print(f"Episode {ep+1:2d} | Score: {total_reward:7.1f} | Steps: {steps:3d} | {status}")
    
    env.close()
    
    print(f"\n{'='*50}")
    print(f"  统计结果")
    print(f"  平均分数: {sum(total_scores)/len(total_scores):.1f}")
    print(f"  最高分数: {max(total_scores):.1f}")
    print(f"  最低分数: {min(total_scores):.1f}")
    print(f"  成功率: {landings}/{episodes} ({100*landings/episodes:.0f}%)")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LunarLander DQN Demo")
    parser.add_argument("--model", type=str, default="dqn_lunarlander_best.pth", help="模型路径")
    parser.add_argument("--episodes", type=int, default=5, help="演示回合数")
    parser.add_argument("--delay", type=float, default=0.02, help="每步延迟(秒)")
    args = parser.parse_args()
    
    demo(model_path=args.model, episodes=args.episodes, delay=args.delay)

