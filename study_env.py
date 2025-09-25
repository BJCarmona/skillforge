"""
Study Environment for Reinforcement Learning.
Simulates a study schedule with adaptive forgetting and per-topic weights/difficulty.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from course_data import COURSE_MATRIX, DIFFICULTY_INDEX


class StudyEnvironment(gym.Env):
    """Custom environment for optimizing study schedules.

    State per course: [understanding, weeks_since, selection_count, weight, difficulty].
    Action: Discrete(course_index). For convenience, step also accepts an iterable of
    courses and applies them sequentially (useful for custom sims). SB3 uses scalar actions.
    """

    def render(self, mode="human"):
        """Placeholder for rendering (not used)."""
        return None

    def __init__(self, total_blocks=3, q=0.5, horizon_weeks=100):
        super().__init__()
        self.total_blocks = total_blocks
        self.q = q
        self.course_attributes = COURSE_MATRIX
        self.num_courses = len(COURSE_MATRIX)
        self.current_week = 0
        self.horizon_weeks = horizon_weeks

        # Initial forgetting rates (lambda) scaled by difficulty and user factor q
        a = 0.1
        self.lambda_values = a * (self.course_attributes[:, DIFFICULTY_INDEX] / (1 + q))

        # --- State Space ---
        self.state = np.zeros((self.num_courses, 5), dtype=np.float32)
        self.state[:, 3] = self.course_attributes[:, 1]  # weight
        self.state[:, 4] = self.course_attributes[:, DIFFICULTY_INDEX]  # difficulty

        # --- Observation Space ---
        # Weeks_since and selection_count can grow; set finite, generous bounds
        low = np.zeros((self.num_courses, 5), dtype=np.float32)
        high = np.ones((self.num_courses, 5), dtype=np.float32)
        high[:, 1] = 1000.0  # weeks_since
        high[:, 2] = 1000.0  # selection_count
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # --- Action Space ---
        self.action_space = spaces.Discrete(self.num_courses)

    def _apply_forgetting(self):
        for i in range(self.num_courses):
            self.update_lambda(i)
            self.state[i, 0] *= np.exp(-self.lambda_values[i] * self.state[i, 1])

    def _study_course(self, course_idx: int):
        self.state[course_idx, 0] = 1.0
        self.state[course_idx, 1] = 0
        self.state[course_idx, 2] += 1

    def _advance_time(self, studied_indices):
        studied_set = set(studied_indices)
        for i in range(self.num_courses):
            if i not in studied_set:
                self.state[i, 1] += 1

    def step(self, action):
        """Process study choice(s) and update the state."""
        # Accept scalar or iterable of courses; SB3 passes scalar
        if isinstance(action, (np.integer, int)):
            actions = [int(action)]
        else:
            try:
                actions = [int(a) for a in action]
            except Exception:
                actions = [int(action)]

        # 1) Apply forgetting based on time since last studied
        self._apply_forgetting()

        # 2) Study selected course(s)
        for course in actions:
            self._study_course(course)

        # 3) Advance time for other courses
        self._advance_time(actions)

        # 4) Reward = current mastery after update
        weights = self.course_attributes[:, 1]
        reward = float(np.sum(weights * self.state[:, 0]))

        self.current_week += 1
        done = self.current_week >= self.horizon_weeks

        return self.state, reward, done, False, {}

    def update_lambda(self, course):
        """Update forgetting rate (lambda) using understanding-sensitive factor."""
        d = self.course_attributes[course, DIFFICULTY_INDEX]
        k = 0.5 + 0.3 * (self.q / (2 * d))
        m = 0.025
        alpha = 0.25
        c = m / (max(self.lambda_values[course], 1e-6) ** alpha)
        ui = 0.7
        u_t = self.state[course, 0]
        f_u = 1 - k * np.exp(-((u_t - ui) ** 2) / c)
        self.lambda_values[course] = min(self.lambda_values[course] * f_u, 0.1)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.zeros((self.num_courses, 5), dtype=np.float32)
        self.state[:, 3] = self.course_attributes[:, 1]
        self.state[:, 4] = self.course_attributes[:, DIFFICULTY_INDEX]
        self.current_week = 0
        return self.state, {}

