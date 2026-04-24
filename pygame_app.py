import pygame
import heapq
import sys
import random
import json

# Default Config
WIDTH, HEIGHT = 900, 800
GRID_SIZE = 20
COLS, ROWS = WIDTH // GRID_SIZE, (HEIGHT - 180) // GRID_SIZE
FPS = 25

# Colors
WHITE, BLACK = (240, 240, 240), (35, 35, 35)
ROBOT_CLR = (0, 200, 255)
NPC_CLR = (160, 80, 200)
GATE_CLR = (0, 100, 255)
SHELF_CLR = (180, 40, 40)
GOLD = (255, 215, 0)
UI_BG = (210, 210, 210)

class AStar:
    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_path(self, grid, start, goal, other_agents):
        neighbors = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        oheap = []
        heapq.heappush(oheap, (0, start))
        came_from = {}
        g_score = {start: 0}
        obstacle_set = set(other_agents)

        while oheap:
            current = heapq.heappop(oheap)[1]
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                return path[::-1]

            for i, j in neighbors:
                nb = (current[0] + i, current[1] + j)
                if 0 <= nb[0] < COLS and 0 <= nb[1] < ROWS:
                    if grid[nb[1]][nb[0]] == 1 or (nb in obstacle_set and nb != goal):
                        continue
                else: continue

                tentative_g = g_score[current] + 1
                if tentative_g < g_score.get(nb, float('inf')):
                    came_from[nb] = current
                    g_score[nb] = tentative_g
                    f_score = tentative_g + self.heuristic(nb, goal)
                    heapq.heappush(oheap, (f_score, nb))
        return []

class NPCAgent:
    def __init__(self, grid, pos):
        self.pos = pos
        self.grid = grid
        self.path = []
        self.goal = None

    def update(self, all_agent_positions):
        if not self.path:
            while True:
                tx, ty = random.randint(0, COLS-1), random.randint(0, ROWS-1)
                if self.grid[ty][tx] == 0:
                    self.goal = (tx, ty)
                    break
            self.path = AStar().get_path(self.grid, self.pos, self.goal, all_agent_positions)
        
        if self.path:
            next_step = self.path[0]
            if next_step not in all_agent_positions:
                self.pos = self.path.pop(0)
            else:
                self.path = []

def create_maps():
    m1 = [[0 for _ in range(COLS)] for _ in range(ROWS)]
    for c in [8, 9, 18, 19, 28, 29, 38, 39]:
        for r in range(2, ROWS-2):
            if r != ROWS // 2: 
                m1[r][c] = 1
    
    m2 = [[0 for _ in range(COLS)] for _ in range(ROWS)]
    for r_start in [3, 12]:
        for c_start in [5, 15, 25, 35]:
            for r in range(r_start, r_start + 6):
                for c in range(c_start, c_start + 3):
                    if 0 <= r < ROWS and 0 <= c < COLS:
                        m2[r][c] = 1
                        
    m3 = [[0 for _ in range(COLS)] for _ in range(ROWS)]
    for c in range(4, COLS-4):
        m3[2][c] = 1
        m3[ROWS-3][c] = 1
    for r in range(6, ROWS-6):
        if r % 2 == 0:
            for c in range(10, 35):
                if (c // 5) % 2 == 0: m3[r][c] = 1

    gates = [
        (0, ROWS//2),        
        (COLS-1, ROWS//2),   
        (COLS//2, 0),        
        (COLS//2, ROWS-1)    
    ]
    return [m1, m2, m3], gates

def load_custom_map(filepath):
    """Loads a Streamlit-generated grid and adjusts window bounds dynamically."""
    global WIDTH, HEIGHT, GRID_SIZE, COLS, ROWS
    with open(filepath, "r") as f:
        grid = json.load(f)
    
    ROWS = len(grid)
    COLS = len(grid[0])
    
    # Scale screen size to fit the blueprint automatically
    max_w, max_h = 1600, 900
    GRID_SIZE = max(4, min(max_w // max(1, COLS), (max_h - 180) // max(1, ROWS)))
    WIDTH = COLS * GRID_SIZE
    HEIGHT = ROWS * GRID_SIZE + 180
    
    gates = []
    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c] == 2:
                gates.append((c, r))
    
    if not gates: 
        gates.append((0, 0)) # Fallback if no boundary gaps were found
        
    return [grid], gates

def main():
    global WIDTH, HEIGHT
    pygame.init()
    
    is_custom_grid = len(sys.argv) > 1

    if is_custom_grid:
        maps, gates = load_custom_map(sys.argv[1])
        initial_state = "SELECT_GATE"
    else:
        maps, gates = create_maps()
        initial_state = "SELECT_MAP"

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    font = pygame.font.SysFont("Arial", 16, bold=True)
    
    def reset_state():
        return initial_state, None, None, None, None, [], 0, [], False, 0, 0

    state, sel_gate, shelf_node, pickup_target, robot_pos, path, idx, npcs, has_pkg, wait_end, move_time = reset_state()
    current_map_idx = 0
    grid = maps[current_map_idx]

    while True:
        screen.fill(WHITE)
        m_pos = pygame.mouse.get_pos()
        gx, gy = m_pos[0]//GRID_SIZE, m_pos[1]//GRID_SIZE

        if state != "SELECT_MAP" and not npcs:
            # Scale NPC count relative to the grid size
            npc_count = min(30, max(5, (COLS * ROWS) // 100))
            while len(npcs) < npc_count:
                rx, ry = random.randint(0, COLS-1), random.randint(0, ROWS-1)
                if grid[ry][rx] == 0: npcs.append(NPCAgent(grid, (rx, ry)))

        for event in pygame.event.get():
            if event.type == pygame.QUIT: pygame.quit(); sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN:
                if WIDTH-120 < m_pos[0] < WIDTH-20 and HEIGHT-60 < m_pos[1] < HEIGHT-20:
                    state, sel_gate, shelf_node, pickup_target, robot_pos, path, idx, npcs, has_pkg, wait_end, move_time = reset_state()
                elif state == "SELECT_MAP" and not is_custom_grid:
                    for i in range(3):
                        x_pos = 50 + i * 260
                        if x_pos < m_pos[0] < x_pos + 230 and HEIGHT-80 < m_pos[1] < HEIGHT-40:
                            current_map_idx = i
                            grid = maps[current_map_idx]
                            state = "SELECT_GATE"
                elif state == "SELECT_GATE" and (gx, gy) in gates:
                    sel_gate = (gx, gy); state = "SELECT_SHELF"
                elif state == "SELECT_SHELF" and gy < ROWS and grid[gy][gx] == 1:
                    shelf_node = (gx, gy)
                    for dx, dy in [(0,1),(0,-1),(1,0),(-1,0)]:
                        nx, ny = gx+dx, gy+dy
                        if 0<=nx<COLS and 0<=ny<ROWS and grid[ny][nx] == 0:
                            pickup_target = (nx, ny); break
                    state = "DROP_ROBOT"
                elif state == "DROP_ROBOT" and gy < ROWS and grid[gy][gx] == 0:
                    robot_pos = (gx, gy); state = "RUNNING"
                    path = AStar().get_path(grid, robot_pos, pickup_target, [n.pos for n in npcs])

        # Update Logic 
        now = pygame.time.get_ticks()
        if state == "RUNNING" or (state != "SELECT_MAP" and state != "FINISHED"):
            if now > move_time:
                move_time = now + 150
                all_pos = [n.pos for n in npcs] + ([robot_pos] if robot_pos else [])
                for n in npcs:
                    other_positions = [p for p in all_pos if p != n.pos]
                    n.update(other_positions)

                if state == "RUNNING" and now > wait_end and idx < len(path):
                    next_step = path[idx]
                    if next_step in [n.pos for n in npcs]:
                        goal = sel_gate if has_pkg else pickup_target
                        path = AStar().get_path(grid, robot_pos, goal, [n.pos for n in npcs])
                        idx = 0
                    else:
                        robot_pos = next_step
                        idx += 1
                        if robot_pos == pickup_target and not has_pkg:
                            has_pkg = True
                            wait_end = now + 1000
                            path = AStar().get_path(grid, robot_pos, sel_gate, [n.pos for n in npcs])
                            idx = 0
                        elif robot_pos == sel_gate and has_pkg:
                            has_pkg = False; state = "FINISHED"

        # Drawing 
        for r in range(ROWS):
            for c in range(COLS):
                if grid[r][c] == 1: pygame.draw.rect(screen, SHELF_CLR, (c*GRID_SIZE, r*GRID_SIZE, GRID_SIZE, GRID_SIZE))
                pygame.draw.rect(screen, (225, 225, 225), (c*GRID_SIZE, r*GRID_SIZE, GRID_SIZE, GRID_SIZE), 1)
        
        for g in gates:
            pygame.draw.rect(screen, GATE_CLR, (g[0]*GRID_SIZE, g[1]*GRID_SIZE, GRID_SIZE, GRID_SIZE))
            if g == sel_gate: pygame.draw.rect(screen, GOLD, (g[0]*GRID_SIZE, g[1]*GRID_SIZE, GRID_SIZE, GRID_SIZE), 2)

        if shelf_node and not has_pkg and state != "FINISHED":
            pygame.draw.circle(screen, GOLD, (shelf_node[0]*GRID_SIZE+GRID_SIZE//2, shelf_node[1]*GRID_SIZE+GRID_SIZE//2), max(3, GRID_SIZE//4))

        for n in npcs: pygame.draw.circle(screen, NPC_CLR, (n.pos[0]*GRID_SIZE+GRID_SIZE//2, n.pos[1]*GRID_SIZE+GRID_SIZE//2), max(3, GRID_SIZE//3))
        
        if robot_pos:
            pygame.draw.circle(screen, ROBOT_CLR, (robot_pos[0]*GRID_SIZE+GRID_SIZE//2, robot_pos[1]*GRID_SIZE+GRID_SIZE//2), max(4, GRID_SIZE//2.2))
            if has_pkg: pygame.draw.circle(screen, GOLD, (robot_pos[0]*GRID_SIZE+GRID_SIZE//2, robot_pos[1]*GRID_SIZE+GRID_SIZE//2), max(2, GRID_SIZE//5))

        # UI Panel
        pygame.draw.rect(screen, UI_BG, (0, HEIGHT-180, WIDTH, 180))
        pygame.draw.rect(screen, (70, 70, 70), (WIDTH-120, HEIGHT-60, 100, 40))
        screen.blit(font.render("REPLAY", True, WHITE), (WIDTH-95, HEIGHT-48))
        screen.blit(font.render(f"STATUS: {state}", True, BLACK), (30, HEIGHT-140))
        
        if state == "SELECT_MAP" and not is_custom_grid:
            for i, txt in enumerate(["Distribution Center", "Sorting Hub", "Deep Storage"]):
                x_pos = 50 + i * 260 
                pygame.draw.rect(screen, BLACK, (x_pos, HEIGHT-80, 230, 40), 2)
                screen.blit(font.render(txt, True, BLACK), (x_pos + 20, HEIGHT-68))

        pygame.display.flip()
        pygame.time.Clock().tick(FPS)

if __name__ == "__main__":
    main()