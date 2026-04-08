"""
3D Tiled Matrix Multiplication Visualizer
==========================================
Requires: pip install pygame PyOpenGL PyOpenGL_accelerate numpy

Controls:
  Mouse drag     - Orbit camera
  Scroll wheel   - Zoom in/out
  SPACE          - Start / Pause animation
  RIGHT ARROW    - Step one tile forward
  R              - Reset
  N / M          - Decrease / Increase matrix size
  T / Y          - Decrease / Increase tile size
  1              - Mode: Standard A×B = C
  2              - Mode: Tiled A×B = C
  3              - Mode: Triple A×B×C = D
  A              - Toggle auto-rotate
  +/-            - Speed up / slow down
  ESC            - Quit
"""

import sys
import math
import time
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

# ── Color palette ──────────────────────────────────────────────────────────────
COL_A        = (0.29, 0.56, 0.85, 0.55)
COL_B        = (0.91, 0.63, 0.13, 0.55)
COL_C        = (0.31, 0.72, 0.48, 0.22)
COL_D        = (0.56, 0.38, 0.82, 0.22)
COL_ACTIVE_A = (0.91, 0.31, 0.38, 0.95)
COL_ACTIVE_B = (1.00, 0.38, 0.56, 0.95)
COL_COMPUTED = (1.00, 0.88, 0.25, 0.92)
COL_COMPUTED_D=(0.82, 0.63, 1.00, 0.92)
COL_EDGE     = (1.0,  1.0,  1.0,  0.18)
COL_BG       = (0.09, 0.09, 0.11, 1.0)
COL_TEXT_A   = (0.29, 0.56, 0.85)
COL_TEXT_B   = (0.91, 0.63, 0.13)
COL_TEXT_C   = (0.31, 0.72, 0.48)
COL_TEXT_D   = (0.56, 0.38, 0.82)

# ── Cube geometry ───────────────────────────────────────────────────────────────
CUBE_VERTS = np.array([
    [-0.41,-0.41,-0.41], [ 0.41,-0.41,-0.41],
    [ 0.41, 0.41,-0.41], [-0.41, 0.41,-0.41],
    [-0.41,-0.41, 0.41], [ 0.41,-0.41, 0.41],
    [ 0.41, 0.41, 0.41], [-0.41, 0.41, 0.41],
], dtype=np.float32)

CUBE_FACES = [
    ([4,5,6,7], ( 0, 0, 1)),
    ([0,1,2,3], ( 0, 0,-1)),
    ([0,4,7,3], (-1, 0, 0)),
    ([1,5,6,2], ( 1, 0, 0)),
    ([3,2,6,7], ( 0, 1, 0)),
    ([0,1,5,4], ( 0,-1, 0)),
]

CUBE_EDGES = [
    (0,1),(1,2),(2,3),(3,0),
    (4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7),
]


def draw_cube(x, y, z, color, wire=True):
    r, g, b, a = color
    glPushMatrix()
    glTranslatef(x, y, z)

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # Faces
    glColor4f(r, g, b, a)
    glBegin(GL_QUADS)
    for face_idx, normal in CUBE_FACES:
        nx, ny, nz = normal
        bright = 0.6 + 0.4 * max(0, nx*0.4 + ny*0.7 + nz*0.3)
        glColor4f(r*bright, g*bright, b*bright, a)
        glNormal3f(nx, ny, nz)
        for vi in face_idx:
            glVertex3fv(CUBE_VERTS[vi])
    glEnd()

    # Edges
    if wire:
        glColor4f(*COL_EDGE)
        glLineWidth(0.8)
        glBegin(GL_LINES)
        for i, j in CUBE_EDGES:
            glVertex3fv(CUBE_VERTS[i])
            glVertex3fv(CUBE_VERTS[j])
        glEnd()

    glPopMatrix()


def draw_text_3d(font, text, x, y, z, color, screen_w, screen_h):
    """Project 3D position to screen and blit text."""
    modelview  = glGetDoublev(GL_MODELVIEW_MATRIX)
    projection = glGetDoublev(GL_PROJECTION_MATRIX)
    viewport   = glGetIntegerv(GL_VIEWPORT)
    try:
        wx, wy, _ = gluProject(x, y, z, modelview, projection, viewport)
        sx = int(wx)
        sy = screen_h - int(wy)
        surf = font.render(text, True, tuple(int(c*255) for c in color))
        return (surf, (sx - surf.get_width()//2, sy - surf.get_height()//2))
    except:
        return None


# ── Main Visualizer class ───────────────────────────────────────────────────────
class MatMulViz:
    def __init__(self, W=1100, H=650):
        self.W, self.H = W, H
        pygame.init()
        pygame.display.set_caption("3D Tiled Matrix Multiplication Visualizer")
        self.screen = pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL | RESIZABLE)
        self.font_lg = pygame.font.SysFont("Consolas", 24, bold=True)
        self.font_sm = pygame.font.SysFont("Consolas", 16)
        self.font_md = pygame.font.SysFont("Consolas", 19, bold=True)
        self.hud_surf = pygame.Surface((W, H), pygame.SRCALPHA)

        self._init_gl()

        # Camera
        self.theta = 0.55
        self.phi   = 1.05
        self.radius= 28.0
        self.target= [4.0, 1.0, 0.0]
        self.dragging = False
        self.prev_mouse = (0, 0)

        # Sim state
        self.N    = 4
        self.T    = 2
        self.mode = 'tiled'   # standard | tiled | triple
        self.auto_rotate = True
        self.speed = 4        # 1..10
        self.animating = True
        self.paused    = False
        self.step_idx  = 0
        self.tile_steps= []
        self.computed_C= set()
        self.computed_D= set()
        self.last_step_time = 0.0
        self.anim_t = 0.0

        self._compute_tile_steps()
        self.last_step_time = 0.0
        self.animating = True

    def _init_gl(self):
        glClearColor(*COL_BG)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glShadeModel(GL_SMOOTH)
        glEnable(GL_LINE_SMOOTH)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
        self._set_projection()

    def _set_projection(self):
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, self.W / self.H, 0.1, 200.0)
        glMatrixMode(GL_MODELVIEW)

    def _update_camera(self):
        ex = self.radius * math.sin(self.phi) * math.sin(self.theta)
        ey = self.radius * math.cos(self.phi)
        ez = self.radius * math.sin(self.phi) * math.cos(self.theta)
        glLoadIdentity()
        gluLookAt(
            ex + self.target[0], ey + self.target[1], ez + self.target[2],
            self.target[0], self.target[1], self.target[2],
            0, 1, 0
        )
        # Lighting
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_POSITION, [10, 15, 10, 1])
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  [1, 1, 1, 1])
        glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.4, 0.4, 0.4, 1])
        glDisable(GL_LIGHTING)

    def _compute_tile_steps(self):
        N, T = self.N, self.T
        # Standard mode uses T=N (one big tile = no tiling), tiled uses actual T
        eff_T = N if self.mode == 'standard' else T
        num = math.ceil(N / eff_T)
        steps = []
        phases = ['AB'] if self.mode != 'triple' else ['AB', 'CD']
        for phase in phases:
            for ti in range(num):
                for tj in range(num):
                    for tk in range(num):
                        cells = []
                        for i in range(ti*eff_T, min((ti+1)*eff_T, N)):
                            for j in range(tj*eff_T, min((tj+1)*eff_T, N)):
                                for k in range(tk*eff_T, min((tk+1)*eff_T, N)):
                                    cells.append((i, j, k))
                        steps.append({'tI': ti, 'tJ': tj, 'tK': tk,
                                       'eff_T': eff_T, 'cells': cells, 'phase': phase})
        self.tile_steps = steps
        self.step_idx  = 0
        self.computed_C= set()
        self.computed_D= set()
        self.animating = False
        self.paused    = False

    def _gap(self):
        return self.N + 2.5

    def _cell_color(self, group, r, c):
        """Return color for a cell in a matrix group."""
        key = (r, c)
        if group == 'C':
            if key in self.computed_C: return COL_COMPUTED
            return COL_C
        if group == 'D':
            if key in self.computed_D: return COL_COMPUTED_D
            return COL_D
        return COL_A if group == 'A' else COL_B

    def _active_tile(self, step):
        """Return sets of (r,c) active in A and B for this step."""
        tI, tJ, tK = step['tI'], step['tJ'], step['tK']
        N = self.N
        T = step.get('eff_T', self.T)
        a_cells = set()
        b_cells = set()
        for i in range(tI*T, min((tI+1)*T, N)):
            for k in range(tK*T, min((tK+1)*T, N)):
                a_cells.add((i, k))
        for k in range(tK*T, min((tK+1)*T, N)):
            for j in range(tJ*T, min((tJ+1)*T, N)):
                b_cells.add((k, j))
        return a_cells, b_cells

    def _draw_tile_outline(self, ox, tRow, tCol, eff_T, color=(1.0, 1.0, 0.0, 0.9)):
        """Draw a bright wireframe box around the active tile region."""
        N = self.N
        r0 = tRow * eff_T
        c0 = tCol * eff_T
        r1 = min(r0 + eff_T, N)
        c1 = min(c0 + eff_T, N)
        x0 = ox + c0 - 0.5
        x1 = ox + c1 - 0.5
        y0 = -r0 + 0.5
        y1 = -r1 + 0.5
        z  = 0.55  # render in front of cubes

        glDisable(GL_DEPTH_TEST)
        r, g, b, a = color
        glColor4f(r, g, b, a)
        glLineWidth(3.0)
        glBegin(GL_LINE_LOOP)
        glVertex3f(x0, y0, z)
        glVertex3f(x1, y0, z)
        glVertex3f(x1, y1, z)
        glVertex3f(x0, y1, z)
        glEnd()
        glLineWidth(1.0)
        glEnable(GL_DEPTH_TEST)

    def draw_frame(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._update_camera()

        gap = self._gap()
        N   = self.N

        # Determine active tiles
        cur_step = None
        active_a, active_b = set(), set()
        cur_c, cur_d = set(), set()
        if self.step_idx > 0 and self.step_idx <= len(self.tile_steps):
            cur_step = self.tile_steps[self.step_idx - 1]
            active_a, active_b = self._active_tile(cur_step)
            for (i, j, k) in cur_step['cells']:
                if cur_step['phase'] == 'CD':
                    cur_d.add((i, j))
                else:
                    cur_c.add((i, j))

        label_draws = []

        # ── Matrix A ─────────────────────────────────────────────────────────
        for r in range(N):
            for c in range(N):
                key = (r, c)
                if key in active_a:
                    col = COL_ACTIVE_A
                else:
                    col = COL_A
                # Float computed result slightly
                zoff = math.sin(self.anim_t * 2 + r + c) * 0.06 if key in self.computed_C else 0
                draw_cube(c, -r, zoff, col)

        # ── Matrix B ─────────────────────────────────────────────────────────
        for r in range(N):
            for c in range(N):
                key = (r, c)
                col = COL_ACTIVE_B if key in active_b else COL_B
                draw_cube(gap + c, -r, 0, col)

        # ── Matrix C ─────────────────────────────────────────────────────────
        for r in range(N):
            for c in range(N):
                key = (r, c)
                if key in cur_c or key in self.computed_C:
                    col = COL_COMPUTED
                else:
                    col = COL_C
                zoff = math.sin(self.anim_t * 2 + r + c) * 0.08 if key in self.computed_C else 0
                draw_cube(gap*2 + c, -r, zoff, col)

        # ── Matrix D (triple mode) ────────────────────────────────────────────
        if self.mode == 'triple':
            for r in range(N):
                for c in range(N):
                    key = (r, c)
                    if key in cur_d or key in self.computed_D:
                        col = COL_COMPUTED_D
                    else:
                        col = COL_D
                    draw_cube(gap*3 + c, -r, 0, col)

        # ── Tile outlines (highlight active tile boundaries) ─────────────────
        if cur_step is not None and self.mode != 'standard':
            eff_T = cur_step.get('eff_T', self.T)
            tI, tJ, tK = cur_step['tI'], cur_step['tJ'], cur_step['tK']
            # A tile: rows=tI, cols=tK
            self._draw_tile_outline(0,     tI, tK, eff_T, color=(0.91, 0.31, 0.38, 1.0))
            # B tile: rows=tK, cols=tJ
            self._draw_tile_outline(gap,   tK, tJ, eff_T, color=(1.00, 0.38, 0.56, 1.0))
            # C tile: rows=tI, cols=tJ
            self._draw_tile_outline(gap*2, tI, tJ, eff_T, color=(1.00, 0.88, 0.25, 1.0))
            if self.mode == 'triple' and cur_step['phase'] == 'CD':
                self._draw_tile_outline(gap*3, tI, tJ, eff_T, color=(0.82, 0.63, 1.00, 1.0))

        # ── Grid lines between matrices ───────────────────────────────────────
        glDisable(GL_DEPTH_TEST)
        glColor4f(0.5, 0.5, 0.5, 0.2)
        glLineWidth(0.5)
        offsets = [0, gap, gap*2] + ([gap*3] if self.mode == 'triple' else [])
        for ox in offsets:
            glBegin(GL_LINES)
            glVertex3f(ox - 0.5, 0.5, 0)
            glVertex3f(ox + N - 0.5, 0.5, 0)
            glVertex3f(ox - 0.5, -N + 0.5, 0)
            glVertex3f(ox + N - 0.5, -N + 0.5, 0)
            glVertex3f(ox - 0.5, 0.5, 0)
            glVertex3f(ox - 0.5, -N + 0.5, 0)
            glVertex3f(ox + N - 0.5, 0.5, 0)
            glVertex3f(ox + N - 0.5, -N + 0.5, 0)
            glEnd()
        glEnable(GL_DEPTH_TEST)

        # Collect label positions for HUD
        mid = (N - 1) / 2
        label_draws.append(('A', 0 + mid, 1.8, 0, COL_TEXT_A))
        label_draws.append(('B', gap + mid, 1.8, 0, COL_TEXT_B))
        label_draws.append(('C', gap*2 + mid, 1.8, 0, COL_TEXT_C))
        if self.mode == 'triple':
            label_draws.append(('D', gap*3 + mid, 1.8, 0, COL_TEXT_D))

        return label_draws

    def _surf_to_gl(self, surf, x, y):
        """Render a pygame Surface at (x,y) screen coords via OpenGL texture."""
        tw, th = surf.get_width(), surf.get_height()
        # Pad to power-of-two
        pw, ph = 1, 1
        while pw < tw: pw <<= 1
        while ph < th: ph <<= 1
        if pw != tw or ph != th:
            padded = pygame.Surface((pw, ph), pygame.SRCALPHA)
            padded.blit(surf, (0, 0))
            surf = padded
        tex_data = pygame.image.tostring(surf, "RGBA", True)
        tid = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, pw, ph, 0, GL_RGBA, GL_UNSIGNED_BYTE, tex_data)
        u, v = tw/pw, th/ph
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(1, 1, 1, 1)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 1); glVertex2f(x,    y)
        glTexCoord2f(u, 1); glVertex2f(x+tw, y)
        glTexCoord2f(u, 0); glVertex2f(x+tw, y+th)
        glTexCoord2f(0, 0); glVertex2f(x,    y+th)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        glDeleteTextures([tid])

    def draw_hud(self, label_draws):
        """Render 2D HUD via OpenGL textures (pygame blit doesnt work in OPENGL mode)."""
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, self.W, self.H, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)

        # 3D-projected matrix name labels
        for text, x, y, z, color in label_draws:
            res = draw_text_3d(self.font_lg, text, x, y, z, color, self.W, self.H)
            if res:
                surf, pos = res
                self._surf_to_gl(surf, pos[0], pos[1])

        # ── Info panel bottom-left ─────────────────────────────────────────
        eff_T_display = self.N if self.mode == 'standard' else self.T
        total    = len(self.tile_steps)
        pct      = int(self.step_idx / total * 100) if total > 0 else 0
        cur      = self.tile_steps[self.step_idx-1] if 0 < self.step_idx <= total else None
        tile_str = f"({cur['tI']},{cur['tJ']},{cur['tK']})" if cur else '-'
        phase_str= cur['phase'] if cur else '-'
        if self.animating and not self.paused: status = 'RUNNING'
        elif self.paused: status = 'PAUSED'
        else: status = 'DONE - press R'

        lines = [
            (f"Step:  {self.step_idx}/{total}  [{status}]",               (220,220,220)),
            (f"Tile:  {tile_str}   Phase: {phase_str}",                    (200,200,200)),
            (f"Prog:  {'#'*int(pct/5):<20} {pct}%",                       (200,200,200)),
            (f"Mode:  {self.mode.upper()}   N={self.N}   T={eff_T_display}",(200,200,200)),
            (f"Speed: {self.speed}   AutoRot: {'ON' if self.auto_rotate else 'OFF'}", (180,180,180)),
        ]
        lh = 22
        px, py = 14, self.H - 14 - len(lines)*lh
        pw2, ph2 = 400, len(lines)*lh + 14
        panel = pygame.Surface((pw2, ph2), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 160))
        pygame.draw.rect(panel, (140,140,140,100), (0,0,pw2,ph2), 1)
        self._surf_to_gl(panel, px-6, py-6)
        for i, (line, col) in enumerate(lines):
            self._surf_to_gl(self.font_sm.render(line, True, col), px, py+i*lh)

        # ── Key hints top-left ─────────────────────────────────────────────
        hints = [
            "SPACE=Start/Pause   RIGHT=Step   R=Reset",
            "N/M=Matrix size   T/Y=Tile size",
            "1=Standard   2=Tiled   3=Triple",
            "A=Auto-rotate   +/-=Speed   Drag=Orbit",
        ]
        hp = pygame.Surface((360, len(hints)*20+10), pygame.SRCALPHA)
        hp.fill((0,0,0,120))
        self._surf_to_gl(hp, 8, 8)
        for i, h in enumerate(hints):
            self._surf_to_gl(self.font_sm.render(h, True, (160,160,160)), 14, 14+i*20)

        # ── Legend top-right ───────────────────────────────────────────────
        legend = [
            ("Matrix A",      COL_TEXT_A),
            ("Matrix B",      COL_TEXT_B),
            ("Result C",      COL_TEXT_C),
            ("Active tile A", (0.91, 0.31, 0.38)),
            ("Active tile B", (1.0,  0.38, 0.56)),
            ("Computed C",    (1.0,  0.88, 0.25)),
        ]
        if self.mode == 'triple':
            legend.append(("Matrix D", COL_TEXT_D))
        lx = self.W - 190
        lg_bg = pygame.Surface((188, len(legend)*22+10), pygame.SRCALPHA)
        lg_bg.fill((0,0,0,120))
        self._surf_to_gl(lg_bg, lx-4, 8)
        for i, (lbl, col) in enumerate(legend):
            dot = pygame.Surface((12,12), pygame.SRCALPHA)
            dot.fill(tuple(int(c*255) for c in col)+(220,))
            self._surf_to_gl(dot, lx, 14+i*22+2)
            self._surf_to_gl(self.font_sm.render(lbl, True, (200,200,200)), lx+18, 14+i*22)

        # ── Title top-center ──────────────────────────────────────────────
        title = {'standard':'Standard  A x B = C',
                 'tiled':   'Tiled  A x B = C',
                 'triple':  'Triple  A x B x C = D'}[self.mode]
        ts = self.font_md.render(title, True, (240,240,240))
        self._surf_to_gl(ts, self.W//2 - ts.get_width()//2, 14)

        glEnable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()

    def tick_animation(self):
        if not self.animating or self.paused:
            return
        delay = max(0.08, 1.2 - self.speed * 0.1)
        if time.time() - self.last_step_time >= delay:
            if self.step_idx < len(self.tile_steps):
                step = self.tile_steps[self.step_idx]
                for (i, j, k) in step['cells']:
                    if step['phase'] == 'CD':
                        self.computed_D.add((i, j))
                    else:
                        self.computed_C.add((i, j))
                self.step_idx += 1
            else:
                self.animating = False
            self.last_step_time = time.time()

    def handle_event(self, event):
        if event.type == QUIT:
            return False
        if event.type == VIDEORESIZE:
            self.W, self.H = event.w, event.h
            self.hud_surf = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
            glViewport(0, 0, self.W, self.H)
            self._set_projection()

        # Mouse
        if event.type == MOUSEBUTTONDOWN:
            if event.button == 1:
                self.dragging = True
                self.prev_mouse = event.pos
            elif event.button == 4:
                self.radius = max(6, self.radius - 1.0)
            elif event.button == 5:
                self.radius = min(60, self.radius + 1.0)
        if event.type == MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        if event.type == MOUSEMOTION and self.dragging:
            dx = event.pos[0] - self.prev_mouse[0]
            dy = event.pos[1] - self.prev_mouse[1]
            self.theta -= dx * 0.01
            self.phi = max(0.15, min(math.pi - 0.1, self.phi + dy * 0.01))
            self.prev_mouse = event.pos

        # Keyboard
        if event.type == KEYDOWN:
            k = event.key
            if k == K_ESCAPE:
                return False
            elif k == K_SPACE:
                if not self.animating:
                    if self.step_idx >= len(self.tile_steps):
                        self._compute_tile_steps()
                    self.animating = True
                    self.paused = False
                    self.last_step_time = time.time()
                else:
                    self.paused = not self.paused
            elif k == K_RIGHT:
                if self.step_idx < len(self.tile_steps):
                    step = self.tile_steps[self.step_idx]
                    for (i, j, _) in step['cells']:
                        if step['phase'] == 'CD': self.computed_D.add((i,j))
                        else: self.computed_C.add((i,j))
                    self.step_idx += 1
            elif k == K_r:
                self._compute_tile_steps()
            elif k == K_a:
                self.auto_rotate = not self.auto_rotate
            elif k == K_n:
                self.N = max(2, self.N - 1)
                self.T = min(self.T, self.N)
                self._compute_tile_steps()
            elif k == K_m:
                self.N = min(8, self.N + 1)
                self._compute_tile_steps()
            elif k == K_t:
                self.T = max(1, self.T - 1)
                self._compute_tile_steps()
            elif k == K_y:
                self.T = min(self.N, self.T + 1)
                self._compute_tile_steps()
            elif k == K_1:
                self.mode = 'standard'; self._compute_tile_steps()
            elif k == K_2:
                self.mode = 'tiled'; self._compute_tile_steps()
            elif k == K_3:
                self.mode = 'triple'; self._compute_tile_steps()
            elif k == K_EQUALS or k == K_PLUS:
                self.speed = min(10, self.speed + 1)
            elif k == K_MINUS:
                self.speed = max(1, self.speed - 1)
        return True

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if not self.handle_event(event):
                    running = False

            self.anim_t += 0.016
            if self.auto_rotate and not self.dragging:
                self.theta += 0.004

            self.tick_animation()
            label_draws = self.draw_frame()

            self.draw_hud(label_draws)
            pygame.display.flip()
            clock.tick(60)

        pygame.quit()
        sys.exit()


if __name__ == '__main__':
    viz = MatMulViz(W=1100, H=650)
    viz.run()
