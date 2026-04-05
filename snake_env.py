import random
import numpy as np
from collections import namedtuple

Point = namedtuple('Point', ['x', 'y'])

GRID = 20

# Directions as (dx, dy)
RIGHT = (1, 0)
LEFT  = (-1, 0)
UP    = (0, -1)
DOWN  = (0, 1)

# Clockwise order for turning
CLOCKWISE = [RIGHT, DOWN, LEFT, UP]


class SnakeEnv:
    """Headless Snake environment for RL training."""

    def __init__(self, grid=GRID, max_steps_factor=100):
        self.grid = grid
        self.max_steps_factor = max_steps_factor
        self.reset()

    def reset(self):
        mid = self.grid // 2
        self.head = Point(mid, mid)
        self.body = [self.head, Point(mid - 1, mid), Point(mid - 2, mid)]
        self.direction = RIGHT
        self.score = 0
        self.steps = 0
        self.max_steps = self.max_steps_factor * self.grid
        self._spawn_food()
        return self._get_state()

    def _spawn_food(self):
        body_set = set(self.body)
        while True:
            f = Point(random.randint(0, self.grid - 1), random.randint(0, self.grid - 1))
            if f not in body_set:
                self.food = f
                break

    def step(self, action):
        """
        action: 0 = straight, 1 = turn right, 2 = turn left
        Returns: state, reward, done
        """
        self.steps += 1
        self._move(action)

        reward = 0
        done = False

        # Wall or self collision
        if self._is_collision(self.head):
            reward = -10
            done = True
            return self._get_state(), reward, done

        # Eat food
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._spawn_food()
            self.max_steps = self.max_steps_factor * len(self.body)
        else:
            self.body.pop()

        # Timeout (prevent infinite loops)
        if self.steps > self.max_steps:
            done = True

        return self._get_state(), reward, done

    def _move(self, action):
        idx = CLOCKWISE.index(self.direction)
        if action == 1:    # turn right
            self.direction = CLOCKWISE[(idx + 1) % 4]
        elif action == 2:  # turn left
            self.direction = CLOCKWISE[(idx - 1) % 4]
        # action == 0: straight, keep direction

        self.head = Point(
            self.head.x + self.direction[0],
            self.head.y + self.direction[1],
        )
        self.body.insert(0, self.head)

    def _is_collision(self, point):
        return (
            point.x < 0 or point.x >= self.grid or
            point.y < 0 or point.y >= self.grid or
            point in set(self.body[1:])
        )

    def _get_state(self):
        head = self.head
        dir_r = self.direction == RIGHT
        dir_l = self.direction == LEFT
        dir_u = self.direction == UP
        dir_d = self.direction == DOWN

        # Points in each relative direction from head
        pt_r = Point(head.x + 1, head.y)
        pt_l = Point(head.x - 1, head.y)
        pt_u = Point(head.x, head.y - 1)
        pt_d = Point(head.x, head.y + 1)

        state = [
            # Danger straight
            (dir_r and self._is_collision(pt_r)) or
            (dir_l and self._is_collision(pt_l)) or
            (dir_u and self._is_collision(pt_u)) or
            (dir_d and self._is_collision(pt_d)),

            # Danger right (relative)
            (dir_r and self._is_collision(pt_d)) or
            (dir_l and self._is_collision(pt_u)) or
            (dir_u and self._is_collision(pt_r)) or
            (dir_d and self._is_collision(pt_l)),

            # Danger left (relative)
            (dir_r and self._is_collision(pt_u)) or
            (dir_l and self._is_collision(pt_d)) or
            (dir_u and self._is_collision(pt_l)) or
            (dir_d and self._is_collision(pt_r)),

            # Current direction
            dir_l, dir_r, dir_u, dir_d,

            # Food direction
            self.food.x < head.x,  # food left
            self.food.x > head.x,  # food right
            self.food.y < head.y,  # food up
            self.food.y > head.y,  # food down
        ]

        return np.array(state, dtype=np.float32)
