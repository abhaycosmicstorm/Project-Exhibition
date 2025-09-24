"""
Abhay - Action Planner (DQN) for Proactive Safety Autonomous Agent
- PyTorch DQN implementation
- CARLA environment wrapper (skeleton) to be connected to Nandine's scenarios
- TakeoverManager which listens for Pankaj's threat score and overrides Ankit

Notes:
- Fill CARLA sensor reading and Ankit control API in the marked places.
- This code is written for clarity and straightforward integration; you can optimize later.
"""

import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, List, Dict

# ---------- Hyperparameters ----------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GAMMA = 0.99
LR = 1e-4
BATCH_SIZE = 64
REPLAY_SIZE = 100000
MIN_REPLAY_SIZE = 1000
TARGET_UPDATE_FREQ = 1000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 10000
ACTION_REPEAT = 1  # how many sim steps to repeat chosen action
# ---------- End hyperparams ----------

# ---------- DQN network ----------
class DQN(nn.Module):
    def __init__(self, input_dim: int, n_actions: int):
        super().__init__()
        # Simple MLP — state is assumed to be a flattened feature vector (e.g., threat+vehicle-state)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions)
        )

    def forward(self, x):
        return self.net(x)

# ---------- Replay buffer ----------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.uint8),
        )

    def __len__(self):
        return len(self.buffer)

# ---------- DQN Agent ----------
class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int):
        self.state_dim = state_dim
        self.n_actions = n_actions

        self.online_net = DQN(state_dim, n_actions).to(DEVICE)
        self.target_net = DQN(state_dim, n_actions).to(DEVICE)
        self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=LR)
        self.replay = ReplayBuffer(REPLAY_SIZE)
        self.steps_done = 0
        self.eps = EPS_START

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        # state: numpy array shape (state_dim,)
        self.steps_done += 1
        if evaluate:
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                qvals = self.online_net(s)
                return int(torch.argmax(qvals, dim=1).item())

        # epsilon-greedy
        self.eps = EPS_END + (EPS_START - EPS_END) * np.exp(-1.0 * self.steps_done / EPS_DECAY)
        if random.random() < self.eps:
            return random.randrange(self.n_actions)
        else:
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                qvals = self.online_net(s)
                return int(torch.argmax(qvals, dim=1).item())

    def push_transition(self, *args):
        self.replay.push(*args)

    def train_step(self):
        if len(self.replay) < max(MIN_REPLAY_SIZE, BATCH_SIZE):
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(BATCH_SIZE)

        states_v = torch.tensor(states, dtype=torch.float32, device=DEVICE)
        actions_v = torch.tensor(actions, dtype=torch.int64, device=DEVICE).unsqueeze(-1)
        rewards_v = torch.tensor(rewards, dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        next_states_v = torch.tensor(next_states, dtype=torch.float32, device=DEVICE)
        dones_v = torch.tensor(dones, dtype=torch.float32, device=DEVICE).unsqueeze(-1)

        q_values = self.online_net(states_v).gather(1, actions_v)
        with torch.no_grad():
            next_qs = self.target_net(next_states_v).max(1)[0].unsqueeze(-1)
            target_q = rewards_v + GAMMA * next_qs * (1.0 - dones_v)

        loss = nn.functional.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # periodic target network update
        if self.steps_done % TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    def save(self, path: str):
        torch.save(self.online_net.state_dict(), path)

    def load(self, path: str):
        state = torch.load(path, map_location=DEVICE)
        self.online_net.load_state_dict(state)
        self.target_net.load_state_dict(state)

# ---------- CARLA Environment wrapper (skeleton) ----------
class CarlaEnv:
    """
    Minimal CARLA wrapper to provide the interface Abhay expects.
    Nandine should implement / run scenarios and create the CARLA world.
    """

    def __init__(self, carla_client, vehicle, sensors_config: Dict = None):
        """
        carla_client: instance of carla.Client
        vehicle: actor controlling vehicle
        sensors_config: mapping to configure camera, lidar etc.
        """
        self.client = carla_client
        self.vehicle = vehicle
        self.sensors = {}
        self.sensors_config = sensors_config or {}
        # Register sensors here (camera / state). Assumes Nandine sets up and attaches sensors.
        # e.g., self.sensors['camera'] = CameraSensorWrapper(...)
        # e.g., self.sensors['vehicle_state'] = ...
        # Implementation depends on your CARLA setup.

    def get_state(self, image=None, vehicle_state=None, threat_score: float = 0.0) -> np.ndarray:
        """
        Build a compact state vector Abhay will use for DQN.
        Could combine:
          - threat_score (float)
          - vehicle state: speed, yaw, lateral offset
          - optionally high-level encoded info from camera (e.g., embedding from a pretrained CNN)
        For initial version, we will use: [threat_score, speed, yaw, lane_offset]
        """
        # Placeholder: replace with actual sensor reads
        speed = 0.0
        yaw = 0.0
        lane_offset = 0.0
        if vehicle_state is not None:
            # expected vehicle_state is dict with keys: speed, yaw, lane_offset (tweak if needed)
            speed = float(vehicle_state.get("speed", 0.0))
            yaw = float(vehicle_state.get("yaw", 0.0))
            lane_offset = float(vehicle_state.get("lane_offset", 0.0))

        state = np.array([threat_score, speed, yaw, lane_offset], dtype=np.float32)
        return state

    def step(self, control_cmd: Dict):
        """
        Apply control to CARLA vehicle.
        control_cmd should be dict with keys: steer, throttle, brake
        """
        # Example:
        # carla_control = carla.VehicleControl()
        # carla_control.steer = float(control_cmd['steer'])
        # carla_control.throttle = float(control_cmd['throttle'])
        # carla_control.brake = float(control_cmd['brake'])
        # self.vehicle.apply_control(carla_control)
        pass

    def reset(self):
        """
        Reset scenario. Nandine's scripts should manage resets of CARLA world.
        Return initial state vector.
        """
        # Nandine's scenario manager should place vehicle at start and return initial sensor readings
        return self.get_state()

    def get_vehicle_state(self):
        """
        Return a dict like {'speed':..., 'yaw':..., 'lane_offset':...}
        Implement reading from CARLA vehicle transform and velocity.
        """
        return {"speed": 0.0, "yaw": 0.0, "lane_offset": 0.0}

# ---------- Takeover Manager ----------
class TakeoverManager:
    """
    Listens for Pankaj's threat score. If threat >= threshold, request Abhay takeover.
    Uses Ankit API to override commands while Abhay is in control.
    """

    def __init__(self, abhay_agent: DQNAgent, env: CarlaEnv, ankit_api, takeover_threshold: float = 70.0):
        """
        ankit_api: an object with an interface that provides:
            - get_current_control() -> dict (steer, throttle, brake)
            - override_control(control_dict) -> None
            - release_control() -> None
        (Ankit should implement these; if not present, adapt to your control interface.)
        """
        self.agent = abhay_agent
        self.env = env
        self.ankit_api = ankit_api
        self.takeover_threshold = takeover_threshold
        self.in_control = False

    def update(self, threat_score: float, vehicle_state: Dict):
        """
        Called each control loop iteration.
        - threat_score: numeric 0-100 from Pankaj
        - vehicle_state: latest vehicle state dict
        """
        state = self.env.get_state(threat_score=threat_score, vehicle_state=vehicle_state)
        # If threat is high and not already in control -> takeover
        if threat_score >= self.takeover_threshold and not self.in_control:
            self.in_control = True
            print(f"[TakeoverManager] High threat {threat_score} -> Abhay taking control.")
        elif threat_score < self.takeover_threshold and self.in_control:
            # hand back to Ankit
            self.in_control = False
            self.ankit_api.release_control()
            print(f"[TakeoverManager] Threat dropped {threat_score} -> hand back to Ankit.")
            return

        if self.in_control:
            action_idx = self.agent.select_action(state, evaluate=True)
            control = self.action_to_control(action_idx)
            # tell Ankit's API to accept override
            self.ankit_api.override_control(control)
            # optionally step environment for training or evaluation
            # env.step(control)  # Uncomment if you want Abhay to directly step env here

    def action_to_control(self, action_idx: int) -> Dict:
        """
        Map discrete action index to continuous control commands.
        Example action set (n_actions=5):
        0: brake hard
        1: brake medium
        2: maintain
        3: swerve left + small throttle
        4: swerve right + small throttle
        Adjust as needed.
        """
        # Example mapping:
        mapping = {
            0: {"steer": 0.0, "throttle": 0.0, "brake": 1.0},
            1: {"steer": 0.0, "throttle": 0.0, "brake": 0.6},
            2: {"steer": 0.0, "throttle": 0.0, "brake": 0.0},
            3: {"steer": -0.7, "throttle": 0.2, "brake": 0.0},
            4: {"steer": 0.7, "throttle": 0.2, "brake": 0.0},
        }
        return mapping.get(action_idx, mapping[2])

# ---------- Example Ankit API stub ----------
class AnkitAPIStub:
    """
    Simple stub to show required API from Ankit.
    Replace with actual implementation from Ankit's module.
    """
    def __init__(self):
        self.override_mode = False
        self.override_control_cmd = None

    def get_current_control(self):
        # The control Ankit would normally send
        return {"steer": 0.0, "throttle": 0.2, "brake": 0.0}

    def override_control(self, ctrl: Dict):
        # Accept override
        self.override_mode = True
        self.override_control_cmd = ctrl
        # In real integration: forward this control to CARLA vehicle
        # e.g., self.vehicle.apply_control(...)
        print(f"[AnkitAPI] Override control: {ctrl}")

    def release_control(self):
        self.override_mode = False
        self.override_control_cmd = None
        print("[AnkitAPI] Released override - back to normal control")

# ---------- Training helper (simplified) ----------
def train_abhy_agent(agent: DQNAgent, env: CarlaEnv, num_episodes: int = 500):
    """
    Example training loop skeleton. For real training, Nandine should run scenario episodes
    that present threats; Pankaj should label them and provide threat scores to the env.
    This function demonstrates basic RL loop and uses agent.train_step() for updates.
    """
    for ep in range(num_episodes):
        vehicle_state = env.get_vehicle_state()
        # Example initial threat (0) for normal start
        state = env.get_state(threat_score=0.0, vehicle_state=vehicle_state)
        done = False
        total_reward = 0.0
        step_count = 0

        while not done and step_count < 200:  # limit episode length
            action = agent.select_action(state, evaluate=False)
            control = TakeoverManager.action_to_control  # static mapping not bound to instance here (we'll map below)

            # Convert action to control using mapping
            # To use the mapping defined earlier, create mapping locally
            mapping = {
                0: {"steer": 0.0, "throttle": 0.0, "brake": 1.0},
                1: {"steer": 0.0, "throttle": 0.0, "brake": 0.6},
                2: {"steer": 0.0, "throttle": 0.0, "brake": 0.0},
                3: {"steer": -0.7, "throttle": 0.2, "brake": 0.0},
                4: {"steer": 0.7, "throttle": 0.2, "brake": 0.0},
            }
            ctrl = mapping[action]

            # env.step(ctrl)  # apply to CARLA
            # get next sensors and reward from environment (Nandine's env should compute reward)
            # For skeleton, random next_state:
            next_vehicle_state = env.get_vehicle_state()
            # For training we assume the environment provides the threat score and reward (Nandine/Pankaj collaboration).
            # Placeholder:
            threat_score = random.uniform(0, 100)
            reward = 1.0 if threat_score < 50 else -10.0  # simplistic reward: negative if threat high and collision likely
            done = False  # set to True if collision or succeeded

            next_state = env.get_state(threat_score=threat_score, vehicle_state=next_vehicle_state)
            agent.push_transition(state, action, reward, next_state, float(done))
            loss = agent.train_step()

            total_reward += reward
            state = next_state
            step_count += 1

        print(f"Episode {ep} total_reward={total_reward}")

# ---------- Usage example ----------
def example_runtime_loop(abhay_agent: DQNAgent, env: CarlaEnv, ankit_api, takeover_threshold: float = 70.0):
    """
    Example how the system runs in real-time:
    - CARLA loop runs every tick
    - Lakshya (Anomaly Detector) and Pankaj produce anomaly flag and threat_score
    - TakeoverManager decides to hand control to Abhay or let Ankit continue
    """
    takeover_mgr = TakeoverManager(abhay_agent, env, ankit_api, takeover_threshold)

    # This is a pseudo-loop; Nandine's CARLA loop should call this each tick with real data
    for tick in range(1000):
        vehicle_state = env.get_vehicle_state()
        # Pankaj's module should provide a threat score here (0-100). For now, random for demo:
        threat_score = random.uniform(0, 100)  # replace with Pankaj output

        takeover_mgr.update(threat_score, vehicle_state)

# ---------- If run as script ----------
if __name__ == "__main__":
    # Example: instantiate agent for state_dim=4 and n_actions=5
    state_dim = 4
    n_actions = 5
    agent = DQNAgent(state_dim, n_actions)

    # env and ankit_api should be provided by Nandine and Ankit respectively.
    # Here we pass stubs / None to illustrate call patterns.
    carla_client = None
    vehicle = None
    env = CarlaEnv(carla_client, vehicle)
    ankit_api = AnkitAPIStub()

    # Example runtime (demo only)
    example_runtime_loop(agent, env, ankit_api, takeover_threshold=70.0)