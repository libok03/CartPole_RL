import gymnasium as gym
from gymnasium import Env

class InvertedPendulumEnv(Env):
    """
    Wrapper for MuJoCo InvertedPendulum-v2 environment.
    """
    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, **env_kwargs):
        # Create underlying MuJoCo environment
        self.env = gym.make('InvertedPendulum-v4', **env_kwargs)
        # Expose action and observation spaces
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        # Use MuJoCo metadata (render modes, etc.)
        self.metadata = getattr(self.env, 'metadata', self.metadata)

    def reset(self, *, seed=None, options=None):
        # Reset and return initial observation and info dict
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action):
        # Step through underlying environment
        obs, reward, terminated, truncated, info = self.env.step([action])
        return obs, reward, terminated, truncated, info

    def render(self):
        # Delegate rendering to MuJoCo environment
        return self.env.render()

    def close(self):
        # Close MuJoCo environment
        self.env.close()

    def seed(self, seed=None):
        # Seed underlying environment's RNG
        self.env.reset(seed=seed)


