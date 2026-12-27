import math, random, sys
import cv2
import numpy as np
import pygame

IMAGE = "ai.png"   # your image, in the same folder as this file
HEIGHT = 900               # window height (lower it for small screens)
SS = 2                     # draw at 2x size, then shrink: smooth edges and motion


def load_points(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not open '{path}'. Keep it in the same folder.")
    s = HEIGHT / img.shape[0]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    pts = []

    if np.median(gray) < 50:
        # Dot design: find each white dot (skips grey watermark and yellow text)
        sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
        mask = ((gray > 150) & (sat < 80)).astype(np.uint8)
        n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 3:
                pts.append((cent[i][0], cent[i][1], 255, 2.6))
    else:
        # Normal photo: grid of dots, brighter area = bigger dot
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        step = 6
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                v = int(gray[y, x])
                if v > 30:
                    pts.append((x, y, v, 0.6 + 2.6 * v / 255))
    return pts, w, h


def make_dot(radius, level, color=(255, 215, 140)):
    radius *= SS
    size = int(radius * 6) + 2
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size // 2
    k = level / 255
    gold = tuple(int(v * k) for v in color)
    pygame.draw.circle(surf, (*gold, 45), (c, c), int(radius * 2.4))   # glow
    pygame.draw.circle(surf, (*gold, 255), (c, c), max(1, round(radius)))
    return surf


class Particle:
    def __init__(self, x, y, level, radius, w, h):
        self.tx, self.ty = x, y
        self.dot = make_dot(radius, level)
        self.light = make_dot(radius, level, (255, 252, 240))
        self.w, self.h = w, h
        self.half = self.dot.get_width() / 2
        self.delay = (1 - y / h) * 0.3 + (y / h) * 2.5 * 0.6 + random.random() * 0.8
        self.phase = random.random() * math.tau
        self.scatter(w, h)

    def scatter(self, w, h):
        self.sx, self.sy = random.uniform(0, w), random.uniform(0, h)

    def draw(self, screen, t):
        p = min(max((t - 0.5 - self.delay) / 3.5, 0), 1)
        e = p * p * p * (p * (p * 6 - 15) + 10)      # very gentle start and stop
        drift = (1 - e) * 12
        x = self.sx + (self.tx - self.sx) * e + math.sin(t * 1.2 + self.phase) * drift
        y = self.sy + (self.ty - self.sy) * e + math.cos(t * 1.2 + self.phase) * drift
        screen.blit(self.dot, (round(x * SS - self.half), round(y * SS - self.half)))

        # one soft band of light sweeping diagonally, every 6 seconds
        if t > 7:
            band = ((t - 7) % 6) / 3 * 1.6 - 0.3     # position of the band
            d = (self.tx / self.w + self.ty / self.h) / 2 - band
            shine = math.exp(-(d / 0.07) ** 2)
            if shine > 0.02:
                self.light.set_alpha(int(220 * shine))
                screen.blit(self.light, (round(x * SS - self.half), round(y * SS - self.half)))


def main():
    pts, w, h = load_points(IMAGE)
    pygame.init()
    screen = pygame.display.set_mode((w, h))
    canvas = pygame.Surface((w * SS, h * SS)).convert()
    pygame.display.set_caption("Radha Raman Ji  |  SPACE = replay, ESC = quit")
    clock = pygame.time.Clock()
    particles = [Particle(*p, w, h) for p in pts]
    start = pygame.time.get_ticks()

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                for p in particles:
                    p.scatter(w, h)
                start = pygame.time.get_ticks()

        t = (pygame.time.get_ticks() - start) / 1000
        canvas.fill((8, 6, 12))
        for p in particles:
            p.draw(canvas, t)
        pygame.transform.smoothscale(canvas, (w, h), screen)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
