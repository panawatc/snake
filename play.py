"""
Watch the trained Snake AI play using pygame.

Usage:
  python play.py                     # watch forever
  python play.py --fps 20            # speed up
  python play.py --episodes 10       # run 10 games then exit
  python play.py --model model.pth   # specify model file
"""

import argparse
import time
import sys

try:
    import pygame
except ImportError:
    print("pygame not installed. Run: pip install pygame")
    sys.exit(1)

from snake_env import SnakeEnv, RIGHT, LEFT, UP, DOWN
from agent import DQNAgent

# ── Colors (match index.html theme) ──────────────────────────────────────────
BG        = (15,  15,  15)
CANVAS_BG = (26,  26,  46)
GRID_LINE = (255, 255, 255, 10)
SNAKE_BODY= (74,  222, 128)
SNAKE_HEAD= (134, 239, 172)
FOOD_COL  = (248, 113, 113)
TEXT_COL  = (255, 255, 255)
DIM_COL   = (107, 114, 128)
ACCENT    = (74,  222, 128)

CELL      = 24          # px per grid cell
HEADER_H  = 56          # px for top info bar
GRID      = 20

WIN_W = CELL * GRID
WIN_H = CELL * GRID + HEADER_H


def draw_rounded_rect(surf, color, rect, radius):
    pygame.draw.rect(surf, color, rect, border_radius=radius)


def render(surf, font_sm, font_lg, env, episode, best_score):
    surf.fill(BG)

    # ── Header ──────────────────────────────────────────────────────────────
    pygame.draw.rect(surf, (20, 20, 36), (0, 0, WIN_W, HEADER_H))
    pygame.draw.line(surf, (40, 40, 60), (0, HEADER_H), (WIN_W, HEADER_H), 1)

    labels = [
        ("EPISODE", str(episode)),
        ("SCORE",   str(env.score)),
        ("BEST",    str(best_score)),
    ]
    col_w = WIN_W // len(labels)
    for i, (label, val) in enumerate(labels):
        cx = col_w * i + col_w // 2
        lbl_surf = font_sm.render(label, True, DIM_COL)
        val_surf = font_lg.render(val,   True, TEXT_COL)
        surf.blit(lbl_surf, lbl_surf.get_rect(centerx=cx, centery=14))
        surf.blit(val_surf, val_surf.get_rect(centerx=cx, centery=36))

    # ── Canvas background ────────────────────────────────────────────────────
    canvas_rect = pygame.Rect(0, HEADER_H, WIN_W, WIN_H - HEADER_H)
    pygame.draw.rect(surf, CANVAS_BG, canvas_rect)

    # Grid lines
    grid_surf = pygame.Surface((WIN_W, WIN_H - HEADER_H), pygame.SRCALPHA)
    for i in range(GRID + 1):
        pygame.draw.line(grid_surf, (255, 255, 255, 8), (i * CELL, 0), (i * CELL, WIN_H - HEADER_H))
        pygame.draw.line(grid_surf, (255, 255, 255, 8), (0, i * CELL), (WIN_W, i * CELL))
    surf.blit(grid_surf, (0, HEADER_H))

    # ── Snake ────────────────────────────────────────────────────────────────
    for idx, seg in enumerate(env.body):
        color = SNAKE_HEAD if idx == 0 else SNAKE_BODY
        pad = 2
        rect = pygame.Rect(
            seg.x * CELL + pad,
            seg.y * CELL + HEADER_H + pad,
            CELL - pad * 2,
            CELL - pad * 2,
        )
        draw_rounded_rect(surf, color, rect, max(3, CELL // 5))

        # Eyes on head
        if idx == 0:
            d = env.direction
            ew = max(2, CELL // 7)
            off = CELL // 4
            x0, y0 = seg.x * CELL, seg.y * CELL + HEADER_H
            if d == RIGHT:   e1=(x0+CELL-off-ew, y0+off);     e2=(x0+CELL-off-ew, y0+CELL-off-ew)
            elif d == LEFT:  e1=(x0+off, y0+off);              e2=(x0+off, y0+CELL-off-ew)
            elif d == UP:    e1=(x0+off, y0+off);              e2=(x0+CELL-off-ew, y0+off)
            else:            e1=(x0+off, y0+CELL-off-ew);      e2=(x0+CELL-off-ew, y0+CELL-off-ew)
            pygame.draw.rect(surf, CANVAS_BG, (*e1, ew, ew))
            pygame.draw.rect(surf, CANVAS_BG, (*e2, ew, ew))

    # ── Food ─────────────────────────────────────────────────────────────────
    if env.food:
        fx = env.food.x * CELL + CELL // 2
        fy = env.food.y * CELL + CELL // 2 + HEADER_H
        fr = CELL // 3
        pygame.draw.circle(surf, FOOD_COL, (fx, fy), fr)
        pygame.draw.circle(surf, (255, 255, 255, 90),
                           (fx - fr // 3, fy - fr // 3), max(2, fr // 3))

    pygame.display.flip()


def play(fps=10, max_episodes=0, model_path='model.pth'):
    pygame.init()
    surf  = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption('Snake AI')
    clock = pygame.time.Clock()

    font_sm = pygame.font.SysFont('Courier New', 10, bold=False)
    font_lg = pygame.font.SysFont('Courier New', 18, bold=True)

    env   = SnakeEnv()
    agent = DQNAgent()
    agent.load(model_path)

    episode    = 0
    best_score = 0

    while True:
        state    = env.reset()
        episode += 1
        running  = True

        while running:
            # ── Events ──────────────────────────────────────────────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        return
                    if event.key == pygame.K_UP:
                        fps = min(fps + 5, 60)
                    if event.key == pygame.K_DOWN:
                        fps = max(fps - 5, 1)

            # ── AI step ─────────────────────────────────────────────────────
            action = agent.get_action(state, training=False)
            state, _, done = env.step(action)

            if env.score > best_score:
                best_score = env.score

            render(surf, font_sm, font_lg, env, episode, best_score)
            clock.tick(fps)

            if done:
                running = False

        # Brief pause between games
        time.sleep(0.6)

        if max_episodes and episode >= max_episodes:
            print(f"Done. {episode} episodes | Best: {best_score}")
            pygame.quit()
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fps',      type=int,   default=10,         help='Frames per second (default: 10)')
    parser.add_argument('--episodes', type=int,   default=0,          help='Number of episodes (0 = infinite)')
    parser.add_argument('--model',    type=str,   default='model.pth',help='Path to model file')
    args = parser.parse_args()

    play(fps=args.fps, max_episodes=args.episodes, model_path=args.model)
