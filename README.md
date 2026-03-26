# Custom CartPole RL Agent 🛒

A sophisticated reinforcement learning project demonstrating a custom-trained agent solving the CartPole (inverted pendulum) environment using Q-Learning techniques.

## 📊 Training Performance

The agent's learning performance over time is captured in the following learning curve visualization. It showcases the reward progression and stability as the model converged towards optimum policies.

![Learning Curves](learning_curves.png)

## 🎥 Agent in Action

Below are recorded snippets showcasing the agent's progressive learning capability:

- **Episode 200** *(Early Stage)*: [Watch Execution](videos/cartpole_qlearning-episode-200.mp4) (Struggling to balance)
- **Episode 800** *(Midway)*: [Watch Execution](videos/cartpole_qlearning-episode-800.mp4) (Significant improvement)
- **Episode 1800** *(Mastery)*: [Watch Execution](videos/cartpole_qlearning-episode-1800.mp4) (Optimum stability)

## 💻 Technical Details

- **Algorithm**: Q-Learning / Tabular RL Custom Implementation
- **Architecture**: `agent.py` contains the RL policy logic, while `train.py` handles the main training loop and hyperparameter scheduling.

---
*Created for portfolio demonstration (`libok03`).*
