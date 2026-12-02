# ------------------------ FILL HERE ----------------------------------
from simpleai.search import astar as _simpleai_astar, SearchProblem  # simpleai의 원래 astar를 다른 이름으로 가져옴 (아래에서 같은 이름의 astar를 새로 정의하기 위해)

# =====================================================================
# [astar 래퍼를 넣은 이유: 힌트가 나오는 속도]
# - 아래 게임 코드는 "Show me the solution" 버튼을 누르면 astar(problem)을 호출한다.
# - simpleai의 astar 기본값은 graph_search=False(트리 탐색)라서, 이미 본 보드도 경로가
#   다르면 계속 다시 펼친다. (예: B를 오른쪽 1칸 -> 다시 왼쪽 1칸 같은 왕복도 새로 탐색)
# - 그 결과 해 길이 10 이하 퍼즐도 오래 걸려서, 버튼을 누르면 게임 창이 멈춘 것처럼 보인다.
#   (측정: 트리 탐색은 10문제를 10분 안에 못 끝냄)
# - graph_search=True(그래프 탐색)는 한 번 펼친 보드를 기억해 다시 펼치지 않으므로 빠르다.
#   (측정: 무작위 500문제 중앙값 0.02초, 99%가 1.7초 이내, 최악 약 15초)
#   최악의 경우가 남는 이유: simpleai의 그래프 탐색이 새 보드마다 대기 목록(fringe) 전체를 훑어
#   중복을 검사하기 때문에, 대기 목록이 큰 퍼즐에서는 느려진다.
# - 두 방식 모두 최적해(최소 이동 수)를 찾는다. 그래프 탐색은 휴리스틱이 consistent해야
#   최적해가 보장되는데, 아래 heuristic은 consistent하다. (500문제 모두 min move와 일치)
# - 게임 코드는 수정하지 않기 위해, FILL HERE 구간 안에서 같은 이름(astar)으로 덮어써
#   기본값만 graph_search=True로 바꿨다.
# =====================================================================
def astar(problem, graph_search=True, viewer=None):                    # 게임 코드의 astar(problem) 호출이 이 함수로 들어옴
    return _simpleai_astar(problem, graph_search=graph_search, viewer=viewer)  # 그래프 탐색을 켜고 simpleai의 진짜 A*를 실행
# astar 함수를 따로 만든 이유 = graph_search=True로 만들어야 이미 해 본 경로를 다시 펼치치 않아 시간이 단축된다 

class RushHour(SearchProblem):  
    """
    state  : 36글자 보드 문자열 (행 우선, 'o' = 빈칸)
             예) "ooFoooBBFoCCoAAoGHooooGHDDEEEHoooooo"
             보드의 (행, 열) 칸은 문자열 인덱스 행*6 + 열 에 해당
    action : (차 문자, 이동 거리) 튜플
             거리 > 0 이면 오른쪽/아래, 거리 < 0 이면 왼쪽/위
             예) ('A', 2), ('F', -1)
             몇 칸을 움직이든 한 번의 이동 = 비용 1
    """
    SIZE = 6  # 보드 한 변의 길이 (6x6)

    def __init__(self, initial_state):
        self.initial_state = initial_state 
# 현재 보드판 전체를 문자열로 파악함 

    def _cars(self, state):
        cells = {}                                       # {차 문자: [차가 차지한 인덱스들]}
        for idx, c in enumerate(state):                  # 보드를 왼->오, 위->아래 순서로 한 칸씩 훑음
            if c != 'o' and c != 'x':                    # 빈칸('o')과 벽('x')이 아니면 차
                cells.setdefault(c, []).append(idx)      # 치기 맞으면 그에 해당하는 문자열과 인덱스 위치를 같이 저장함
        cars = {}                                        # 결과: {'F': [2, 8] 이런식으로 구성
        
        for c, idxs in cells.items():                    # 차마다
            step = idxs[1] - idxs[0]                     # 두 번째 칸 - 첫 칸 = 1이면 가로, 6이면 세로
            cars[c] = (idxs[0], len(idxs), step)         # 첫 칸(왼쪽/위 끝), 길이(2 또는 3), 방향
        return cars
    # 'F': (2, 2, 6) 최종 출력 예상값
    # 여기서 2,2,6이 의미하는건 2는 차의 앞부분, 그 다음 2는 차의 길이 총 
    # 즉 차가 차지하는 인덱스의 수, 6은 차의 방향(가로인지 세로인지)임

    def actions(self, state):
        acts = []                                                    # 가능한 action 목록
        for c, (start, length, step) in self._cars(state).items():  # 보드 위의 차 하나씩 꺼냄
            row, col = divmod(start, self.SIZE)                     # 첫 칸의 인덱스를 사이즈로 나눠 행과 열에 저장
#divmod(13, 6)  →  (2, 1)     # 13 = 6 × 2 + 1
#row, col = 2, 1
            # 실제 차를 움직여서 빈칸이 이어지는 만큼 action 추가
            d = 1                                                    # 이동 거리 1칸부터 시작
            while True:
                if step == 1:                                        # 가로 차:
                    if col + length - 1 + d >= self.SIZE:            #   차 끝이 d칸 가면 보드 밖(열 6 이상)이면 중단
                        break
                else:                                                # 세로 차:
                    if row + length - 1 + d >= self.SIZE:            #   차 끝이 d칸 가면 보드 밖(행 6 이상)이면 중단
                        break
                if state[start + (length - 1 + d) * step] != 'o':    # 한 칸 이동하면 새로 들어갈 칸(start + (length - 1 + d) * step)이 비어 있지 않으면 중단
                    break
                acts.append((c, d))                                  # (차, +d) 이동 가능
                d += 1                                               # 한 칸 더 가 볼 수 있는지 확인

            # 뒤쪽(왼쪽/위)으로 빈칸이 이어지는 만큼 action 추가
            d = 1
            while True:
                if step == 1:                                        # 가로 차:
                    if col - d < 0:                                  #   첫 칸이 d칸 가면 보드 밖(열 -1 이하)이면 중단 (첫칸의 의미 =-> 차의 왼쪽 끝)
                        break
                else:                                                # 세로 차:
                    if row - d < 0:                                  #   첫 칸이 d칸 가면 보드 밖(행 -1 이하)이면 중단
                        break
                if state[start - d * step] != 'o':                   # 새로 들어갈 칸이 비어 있지 않으면 중단
                    break
                acts.append((c, -d))                                 # (차, -d) 이동 가능
                d += 1
        return acts                                                  # 예: [('A', 1), ('B', -1), ('B', -2), ...] - A가 오른쪽(가로 차)이나 아래(세로 차)로 1칸 이동할 수 있다는 의미를 가짐

    def result(self, state, action):
        c, dist = action                                 # 움직일 차(믄자열)과 움직일 수 있는 거리
        start, length, step = self._cars(state)[c]       # 그 차의 현재 첫 칸, 길이, 방향
        board = list(state)                              # 문자열은 수정 불가하기 때문에 현재칸의 위치를 -> 리스트로 복사
        for k in range(length):                          # 원래 자리를 모두 빈칸으로 비우기
            board[start + k * step] = 'o'                # 시작점에서 길이만큼 더하고 step을 곱해서 인덱스 번호을 찾음 그리고그 인덱스 번호에 'o'를 넣음
        new_start = start + dist * step                  # 이동 후 첫 칸 인덱스
        for k in range(length):                          # 새 자리에 차 문자 다시 쓰기
            board[new_start + k * step] = c
        return ''.join(board)                            # 새 보드 문자열 반환 (원래 state는 그대로)

    def is_goal(self, state):
        # state.rindex('A') = 빨간 차의 마지막(가장 오른쪽) 칸 인덱스
        # 그 칸의 열(인덱스 % 6)이 5(가장 오른쪽 열)이면 탈출 성공 -> 게임 코드의 game_over()와 같은 기준
        # 왜 행은 고려하지 않는가? - 빨간차는 가로 차이므로 행은 변하지 않음. 열만 5인지 확인하면 됨
        return state.rindex('A') % self.SIZE == self.SIZE - 1

    # --- 보조 함수: A의 길을 막는 세로 차(blocker)가 A의 행 r을 완전히 비우려면,
    #     최소 몇 대의 "다른 차"가 먼저 비켜 줘야 하는지 센다.
    #     blocker는 위로 가거나 아래로 가야 하므로 두 방향 중 더 적은 쪽을 반환한다.
    def _need(self, state, col, top, bottom, r): # state: 현재 보드, col: 막는 차의 열, top/bottom: 막는 차의 맨 위·맨 아래 행, r: A가 있는 행 (예: G → col=4, top=2, bottom=3, r=2)

        best = None                                                      # 아직 가능한 방향을 못 찾음
        k = bottom - r + 1                                               # 위로 갈 때: 아래 끝이 r-1에 오려면 k칸 이동
        if top - k >= 0:                                                 # 위로 k칸 가도 보드 안이면
            cars = set(state[(top - i) * self.SIZE + col]
                       for i in range(1, k + 1)) - {'o'}                 #   지나갈 칸들에 있는 서로 다른 차 (빈칸 문자열은 빼고) 
            best = len(cars)                                             #   그 차들은 모두 먼저 비켜야 함
        k = r - top + 1                                                  # 아래로 갈 때: 위 끝이 r+1에 오려면 k칸 이동
        if bottom + k <= self.SIZE - 1:                                  # 아래로 k칸 가도 보드 안이면
            cars = set(state[(bottom + i) * self.SIZE + col]
                       for i in range(1, k + 1)) - {'o'}                 #   지나갈 칸들에 있는 서로 다른 차
            best = len(cars) if best is None else min(best, len(cars))   #   두 방향 중 움직여야하는 차의 수가 더 적은 쪽으로 이동하는 것
        return best or 0                                                 # 갈 수 있는 방향이 없으면 0 (안전하게)
# 차의 길이는 왜 반영하지 않았는가? - 차의 길이는 이미 top/bottom에 반영되어 있음. (top/bottom은 차의 맨 위/맨 아래 행이므로, 차의 길이가 2이면 top=2, bottom=3)
    def heuristic(self, state):
        # 목표까지 가려면 최소 몇번을 더 움직여야하는지를 계산하는 휴리스틱 함수
        # h  = 1(빨간 차는 무조건 한번은 이동해야 함)+len(blockers)(오른쪽 길을 막는 차 수) + extra(막는 차를 비키게 하려고 먼저 움직일 차 수)
        if self.is_goal(state):                                          # 이미 목표면 남은 이동 0
            return 0
        end = state.rindex('A')                                          # 빨간 차의 오른쪽 끝 인덱스 번호
        r = end // self.SIZE                                             # 빨간 차가 있는 행
        row_end = (r + 1) * self.SIZE                                    # 그 행이 끝나는 인덱스 번호(다음 행 시작)
        blockers = set(ch for ch in state[end + 1:row_end] if ch != 'o') # A 오른쪽 칸들에 있는 서로 다른 차
        cars = self._cars(state)                                         # 차별 (첫 칸, 길이, 방향)
        extra = 0                                                        # 막는 차를 비키게 하려고 먼저 움직일 차 수
        for b in blockers:                                               # 막는 차마다
            start, length, step = cars[b]
            if step != self.SIZE:                                        # 가로 차는 위/아래로 못 가므로 건너뜀(스텝이 6이 아니면 가로차임)
                continue
            top, col = divmod(start, self.SIZE)                          # 막는 차의 맨 위 행과 열
            extra = max(extra, self._need(state, col, top, top + length - 1, r))  # 가장 많이 필요한 경우를 채택
        return 1 + len(blockers) + extra                                 # A 1번 + 막는 차마다 1번 + 비켜 줄 차들
# ---------------------------------------------------------------------



import pygame, sys
pygame.init()

import numpy as np

# global variables (should be multiples of 6)
WIDTH, HEIGHT = 540, 540
MESSAGE_MARGIN = 40
red = (180, 10, 0)
blue = (0, 20, 245)
yellow = (255, 227, 56)
green = (0, 128, 0)
gray = (105, 105, 105)
purple = (160, 32, 240)
brown = (165,42,42)
scarlet = (17, 169,1)
white = (255, 255, 255)
black = (0, 0, 0)
boardcolor = [white, black]
playercolor = [ None, red, blue, yellow, green ] # border color of selected cells
font = pygame.font.SysFont("comicsans",18)
linecolor = white
prime_car = red
second_car = blue

# create window
screen = pygame.display.set_mode((WIDTH, HEIGHT+MESSAGE_MARGIN*3))
pygame.display.set_caption("RUSH HOUR")

state_input = "EBBCCCEooFGHAAoFGHooooGIoooooIoooDDI"

#with open("rush12.txt", "r") as f:
#    with open("rush12nox.txt", "w") as o:
#        lines = f.readlines()
#        for line in lines:
#            if 'x' not in line:
#                o.write(line)

import random
with open("rush10nox.txt", "r") as f:
    lines = f.readlines()
    min_move, state_input, _ = random.choice(lines).split()
    min_move = int(min_move)
    print("min move: {}, board: {}".format(min_move, state_input))


# game state
# 0: empty
# 1/2: red/blue of player 1
# 3/4: yellow/green of player 2
state = np.array([
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
    [  0,  0,  0,  0,  0,  0  ],
], dtype=np.int16)

car_alphabet = [ 'o', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R' ]
car_idx      = { c:idx for idx, c in enumerate(car_alphabet) }
car_info     = {} # dictionary of car_num:{"cells":list of cell positions, "direction":tuple, "len":int }
red_car      = 1
selected_car = None

# winner at game over
winner = None
is_gameover = False
move_cnt = 0

# create a surface object, image is drawn on it.
CELL_WIDTH, CELL_HEIGHT = WIDTH/6, HEIGHT/6
hint_action = None
button_rect = None  # 버튼 영역을 저장할 변

def _button(txt, backgr, butcol, textcol):
    # button background
    rect = pygame.Rect( (0, HEIGHT), (WIDTH, MESSAGE_MARGIN) )
    pygame.draw.rect(screen, backgr, rect)
    # draw a rect button
    rect = pygame.Rect( (0 + 4, HEIGHT + 4), (WIDTH-8, MESSAGE_MARGIN-8))
    pygame.draw.rect(screen, butcol, rect, border_radius=8)
    # button message
    pos_text = font.render(txt, True, textcol)
    pos_rect = pos_text.get_rect()
    pos_rect.center = ( WIDTH/2, HEIGHT + MESSAGE_MARGIN/2 )
    screen.blit(pos_text, pos_rect)
    # 버튼 영역 반환
    button_rect = pygame.Rect( (0 + 4, HEIGHT + 4), (WIDTH - 8, MESSAGE_MARGIN - 8))
    return button_rect

def _message_margin(txt, backgr, textcol, y_offset=None):
    if y_offset is None:
        y_offset = HEIGHT + MESSAGE_MARGIN
    rect = pygame.Rect( (0, y_offset), (WIDTH, MESSAGE_MARGIN) )
    pygame.draw.rect(screen, backgr, rect)
    pos_text = font.render(txt, True, textcol)
    pos_rect = pos_text.get_rect()
    pos_rect.center = ( WIDTH/2, y_offset + MESSAGE_MARGIN/2 )
    screen.blit(pos_text, pos_rect)

def show_msg():
    global button_rect
    txt = "Show me the solution"
    button_rect = _button(txt, black, white, black)

    if is_gameover:
        txt = "Game over ({} moves / min move = {})".format(move_cnt, min_move)
    else:
        txt = "# of moves = {} (min move = {})".format(move_cnt, min_move)
    _message_margin(txt, black, white, y_offset=HEIGHT + MESSAGE_MARGIN)

    if hint_action is not None:
        car_char, delta = hint_action
        txt = f"Hint: Move car {car_char} by {delta} step(s)"
        _message_margin(txt, black, white, y_offset=HEIGHT + MESSAGE_MARGIN * 2)

def decode_board(code: str):
    state = np.zeros(shape=(6, 6), dtype=np.int16)
    car_info = dict()

    # translate the code string to 6x6 board
    for idx, c in enumerate(code):
        state[(idx // 6), (idx % 6)] = car_idx[c]
        if car_idx[c] > 0:
            if car_idx[c] in car_info.keys():
                car_info[car_idx[c]]["cells"].append(np.array(((idx // 6), (idx % 6)), dtype=np.int64))
            else:
                car_info[car_idx[c]] = dict()
                car_info[car_idx[c]]["cells"] = [ np.array(((idx // 6), (idx % 6)), dtype=np.int64) ]
    # compute the direction of cars ((1, 0): vertical, (0, 1): horizontal)
    # and their length
    for c, info in car_info.items():
        delta = np.array(info["cells"][1], dtype=np.int64) - np.array(info["cells"][0], dtype=np.int64)
        info["len"] = len(info["cells"])
        info["direction"] = delta
    
    return state, car_info

def encode_board(_state):
    ret = ''
    for i in range(6):
        for j in range(6):
            ret += car_alphabet[_state[i][j]]
    return ret

def draw_board(surf):
    # black background
    rect = pygame.Rect((0, 0), (WIDTH, HEIGHT))
    pygame.draw.rect(surf, black, rect)

    for i in range(6):
        for j in range(6):
            rect = pygame.Rect(
                (j * CELL_WIDTH, i * CELL_HEIGHT), (CELL_WIDTH, CELL_HEIGHT))
            pygame.draw.rect(surf, gray, rect, width=1)

    for c, info in car_info.items():
        # 빈 셀인지 체크
        if c > 0:
            col = prime_car if c == 1 else second_car
            # 힌트 차라면 다른 색으로 표시
            if hint_action is not None and c == car_idx[hint_action[0]]:
                col = purple
            # vertical
            if info["direction"][0] == 1:
                rect = pygame.Rect(
                        (info["cells"][0][1] * CELL_WIDTH + 5, info["cells"][0][0] * CELL_HEIGHT + 5), 
                        (CELL_WIDTH - 10, CELL_HEIGHT * info["len"] - 10))
                pygame.draw.rect(surf, col, rect, border_radius=8)
            # horizontal
            else:
                rect = pygame.Rect(
                        (info["cells"][0][1] * CELL_WIDTH + 5, info["cells"][0][0] * CELL_HEIGHT + 5), 
                        (CELL_WIDTH * info["len"] - 10, CELL_HEIGHT - 10))
                pygame.draw.rect(surf, col, rect, border_radius=8)
    
    if selected_car is not None:
        # vertical
        if car_info[selected_car]["direction"][0] == 1:
            rect = pygame.Rect(
                    (car_info[selected_car]["cells"][0][1] * CELL_WIDTH, car_info[selected_car]["cells"][0][0] * CELL_HEIGHT), 
                    (CELL_WIDTH, CELL_HEIGHT * car_info[selected_car]["len"]))
            pygame.draw.rect(surf, yellow, rect, width=3)
        # horizontal
        else:
            rect = pygame.Rect(
                    (car_info[selected_car]["cells"][0][1] * CELL_WIDTH, car_info[selected_car]["cells"][0][0] * CELL_HEIGHT), 
                    (CELL_WIDTH * car_info[selected_car]["len"], CELL_HEIGHT))
            pygame.draw.rect(surf, yellow, rect, width=3)

# given the selected car and clicked target cell,
# move the car
# return false if it is an invalid move
def make_move(selected_car: int, cell_pos: tuple):
    global state, car_info, move_cnt

    if state[tuple(cell_pos)] > 0:
        return False
    
    tar_pos = np.array(cell_pos, dtype=np.int64)
    car_pos, direction, car_len = car_info[selected_car]["cells"][0], \
                                  car_info[selected_car]["direction"], \
                                  car_info[selected_car]["len"]
    delta = tar_pos - car_pos

    # if tar_pos is not aligned with the car (horizontally or vertically)
    if delta[0] != 0 and delta[1] != 0:
        return False
    if delta[0] != 0 and direction[0] == 0:
        return False
    if delta[1] != 0 and direction[1] == 0:
        return False
    
    # if vertically downward,
    if delta[0] > 0:
        for i in range(car_len, delta[0]+1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * (delta[0] - car_len + 1)
            state[tuple(car_cell)] = selected_car
    # if vertically upward
    elif delta[0] < 0:
        for i in range(-1, delta[0]-1, -1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * delta[0]
            state[tuple(car_cell)] = selected_car
    # if horizontally rightward
    elif delta[1] > 0:
        for i in range(car_len, delta[1]+1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * (delta[1] - car_len + 1)
            state[tuple(car_cell)] = selected_car
    # if horizontally leftward
    elif delta[1] < 0:
        for i in range(-1, delta[1]-1, -1):
            if state[tuple(car_pos + i * direction)] > 0:
                return False
        for car_cell in car_info[selected_car]['cells']:
            state[tuple(car_cell)] = 0
        for car_cell in car_info[selected_car]['cells']:
            car_cell += direction * delta[1]
            state[tuple(car_cell)] = selected_car
    move_cnt += 1
    return True


def cell_coord(pos: tuple):
    # get row and col & return
    # note that y -> row number, x -> col number
    return (int(pos[1] / CELL_HEIGHT), int(pos[0] / CELL_WIDTH))

# game over if there is a 3 combo and each piece cannot be flipped anymore
def game_over():
    # last cell of red car is on the rightmost column of the board
    if car_info[red_car]['cells'][car_info[red_car]['len']-1][1] == 5:
        return True
    return False

state, car_info = decode_board(state_input)

running = True
while running:
    pygame.time.delay(100)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            break
        elif event.type == pygame.MOUSEBUTTONDOWN:
            pos = pygame.mouse.get_pos()
            if button_rect is not None and button_rect.collidepoint(pos):
                # 버튼이 클릭되었을 때
                current_state_str = encode_board(state)
                problem = RushHour(current_state_str)
                result = astar(problem)
                solution_actions = result.path()
                if len(solution_actions) > 1:
                    next_action = solution_actions[1][0]
                    hint_action = next_action
                else:
                    hint_action = None
            elif not is_gameover:
                if selected_car is None:
                    # calculate the clicked piece
                    cell_pos = cell_coord(pygame.mouse.get_pos())

                    # clicked out of board such as message box
                    if (cell_pos[0] <  0 or cell_pos[0] >= 6) or (cell_pos[1] < 0 or cell_pos[1] >= 6):
                        continue
                    selected_car = state[cell_pos] if state[cell_pos] != 0 else None
                    # 힌트 액션이 있고, 플레이어가 움직였다면 힌트 초기화
                    if hint_action is not None:
                        hint_action = None
                break
        elif event.type == pygame.MOUSEBUTTONUP and not is_gameover:
            if selected_car is not None:
                 # calculate the clicked piece
                cell_pos = cell_coord(pygame.mouse.get_pos())

                # clicked out of board such as message box
                if (cell_pos[0] <  0 or cell_pos[0] >= 6) or (cell_pos[1] < 0 or cell_pos[1] >= 6):
                    continue
                
                if make_move(selected_car, cell_pos):
                    if game_over():
                        is_gameover = True
                selected_car = None
                # 힌트 액션이 있고, 플레이어가 움직였다면 힌트 초기화
                if hint_action is not None:
                    hint_action = None
                break

    draw_board(screen)
    show_msg()
    pygame.display.update()


pygame.quit()
sys.exit()