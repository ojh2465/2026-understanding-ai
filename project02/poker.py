# =====================================================================
# poker.py : 포커 게임(pygame) + 분류기로 콜/폴드를 결정하는 predict_call()
#
# [실행 방법]  python poker.py
#   같은 폴더에 아래 파일이 있어야 한다.
#     poker-model3.sav, poker-model4.sav : train.py 를 실행하면 생기는 모델 파일
#     poker-hand-testing.csv             : 게임에 쓸 손패와 상대 점수를 여기서 뽑는다
#     cards.jpg, flipcard.wav            : 카드 무늬 그림, 카드 뒤집는 소리
#
# [파일 구성]
#   1) FILL HERE 블록 : 직접 구현한 부분 (전처리 + 예측 + 콜/폴드 판단)
#   2) 그 아래 게임 코드 : 교수님이 제공한 템플릿.
#      Windows 절대 경로 3개를 상대 경로로 바꾸고, 이해를 돕는 한국어 주석만 추가했다.
#
# [게임 규칙] (PDF)
#   - 시작 금액 $1,000. 판마다 참가비 $1 을 내고 카드 3장을 받는다.
#   - CALL : $1 을 더 내고 카드를 1장 더 연다.   FOLD : 이번 판을 포기한다 (낸 돈은 못 돌려받음).
#   - 5장이 다 열리면 내 족보 점수와 상대 점수를 비교한다.
#     이기면 건 돈의 2배($6)를 받고, 비기면 건 돈($3)을 돌려받고, 지면 아무것도 못 받는다.
#   - AUTO : predict_call() 이 대신 콜/폴드를 결정한다.
#
# [족보 점수]  0 없음, 1 원페어, 2 투페어, 3 트리플, 4 스트레이트, 5 플러시,
#              6 풀하우스, 7 포카드, 8 스트레이트 플러시, 9 로열 플러시
# =====================================================================
from pydoc import cli  # (템플릿에 원래 있던 줄. 이 코드에서는 쓰이지 않는다)
import pygame, sys     # pygame: 게임 창, 그림, 글자, 소리, 마우스 입력을 다루는 라이브러리
pygame.init()          # pygame 의 기능(화면, 폰트, 소리 등)을 쓸 수 있게 초기화한다

# NOTE: The following implementation is a sample and will not run without
# the necessary model files (e.g., SAV files).
## ---------------- FILL HERE ---------------------------------
# =====================================================================
# [이 블록이 하는 일]
#   게임이 카드 3장 또는 4장을 보여 준 상태에서 AUTO 를 누르면 predict_call() 이 호출된다.
#   predict_call() 은 아래 3단계로 콜(True) / 폴드(False) 를 결정한다.
#
#     1단계 전처리 : 보이는 카드 3~4장을 족보 판단용 특징 4개로 바꾼다          -> hand_features()
#     2단계 예측   : 분류기가 "5장이 다 나왔을 때 최종 족보가 0~9점일 확률" 을 낸다 -> predict_proba()
#     3단계 판단   : 상대 점수보다 높을 확률/낮을 확률로 기대 손익을 계산해서,
#                    콜했을 때가 지금 접을 때보다 이득이면 콜한다
#
# ※ 이 블록은 혼자서도 실행되어야 한다.
#   교수님이 이 블록만 복사해서 poker-eval.py 에 붙여 채점하기 때문이다.
#   그래서 필요한 import, 전처리 함수, 모델 불러오기를 전부 이 블록 안에 둔다.
# =====================================================================
import pickle
import pandas as pd

# 특징 4개의 이름. train.py 에서 학습할 때 쓴 열 이름과 같아야 한다.
FEATURES = ['max_same_rank', 'pair_count', 'max_same_suit', 'straight_ways']


# ---------------------------------------------------------------------
# 1단계: 전처리 함수 (train.py 의 hand_features 와 완전히 같은 코드)
# ---------------------------------------------------------------------
def hand_features(hand):
    """카드 목록을 족보 판단에 필요한 특징 4개로 바꾼다.

    입력 hand : [(무늬, 숫자), (무늬, 숫자), ...]  (3장 또는 4장)
                무늬 1~4 = 하트, 스페이드, 다이아몬드, 클럽
                숫자 1~13 = A, 2, ..., 10, J(11), Q(12), K(13)
    출력      : [max_same_rank, pair_count, max_same_suit, straight_ways]

    [왜 원본 숫자를 그대로 쓰지 않는가]
    족보는 "같은 숫자가 몇 장 겹쳤나, 무늬가 전부 같은가, 숫자가 연속인가" 처럼
    카드 사이의 관계로 정해진다. 그런데 원본 값 (3, 10, 1, 10, 3, 4) 에는 그 관계가 드러나지 않는다.
      - 숫자 10 과 11 은 값이 가깝지만 족보에서는 아무 관계가 없다.
      - 같은 카드를 순서만 바꿔 넣어도 입력이 완전히 달라진다.
    그래서 관계를 직접 계산한 특징 4개를 분류기에 넣는다. (4주차 feature engineering)

    예시) ♦10, ♥10, ♦4  ->  [2, 1, 2, 0]
      max_same_rank = 2  (10 이 두 장 -> 페어)
      pair_count    = 1  (겹친 숫자는 10 한 종류)
      max_same_suit = 2  (다이아몬드 두 장. 세 장이 다 같은 무늬가 아니므로 플러시 불가)
      straight_ways = 0  (숫자가 겹쳐서 스트레이트 불가)

    ※ poker.py 와 train.py 의 hand_features 는 완전히 같아야 한다.
      학습할 때와 예측할 때 전처리가 다르면 모델이 엉뚱한 입력을 받기 때문이다.

    [예상 질문] 왜 import 하지 않고 두 파일에 똑같이 복사했나?
      -> PDF 조건상 poker.py 의 FILL HERE 블록만 떼어 poker-eval.py 에 붙여도 실행되어야 한다.
         train.py 에서 import 하면 train.py 가 없는 곳에서는 실행되지 않으므로 블록 안에 복사해 두었다.
    """
    # (무늬, 숫자) 목록을 무늬 목록과 숫자 목록으로 나눈다.
    # 예: [(3, 10), (1, 10), (3, 4)] -> suits = [3, 1, 3], ranks = [10, 10, 4]
    suits = [suit for suit, rank in hand]
    ranks = [rank for suit, rank in hand]

    # [특징 1] 같은 숫자가 가장 많이 겹친 장수
    #   ranks.count(r) = 숫자 r 이 몇 장 있는지.  예: [10, 10, 4] -> [2, 2, 1] -> 최댓값 2
    #   1 = 겹침 없음, 2 = 페어, 3 = 트리플, 4 = 포카드
    max_same_rank = max([ranks.count(r) for r in ranks])

    # [특징 2] 두 장 이상 겹친 숫자의 종류 수
    #   set(ranks) = 중복을 뺀 숫자들.  예: 10, 10, 4, 4 -> {10, 4} 둘 다 2장씩 -> 2 (투페어)
    #   max_same_rank 만으로는 "페어 하나" 와 "페어 둘" 을 구분할 수 없어서 따로 센다.
    # [예상 질문] set 을 왜 썼나?
    #   -> set 없이 ranks 를 그대로 돌면 [10, 10, 4] 에서 10 을 두 번 세서 2 가 된다.
    #      중복을 뺀 set {10, 4} 를 돌아야 겹친 숫자의 "종류" 를 1 로 바르게 센다.
    pair_count = len([r for r in set(ranks) if ranks.count(r) >= 2])

    # [특징 3] 같은 무늬가 가장 많은 장수
    #   플러시는 5장이 전부 같은 무늬여야 하므로,
    #   이 값이 보이는 카드 수(3 또는 4)와 같을 때만 플러시 가능성이 남아 있다.
    max_same_suit = max([suits.count(s) for s in suits])

    # [특징 4] 앞으로 스트레이트가 될 수 있는 "연속된 숫자 5개 구간" 의 개수
    #   스트레이트가 될 수 있는 구간은 아래 10개뿐이다.
    #     A-2-3-4-5, 2-3-4-5-6, 3-4-5-6-7, ..., 9-10-J-Q-K, 10-J-Q-K-A
    #   보이는 카드가 전부 들어가는 구간이 많을수록 남은 카드로 스트레이트가 될 가능성이 크다.
    #   예: 5, 6, 7  -> 3~7, 4~8, 5~9 구간에 모두 들어가므로 3
    #       2, 7, 12 -> 한 구간에 다 들어갈 수 없으므로 0
    straight_ways = 0
    # [예상 질문] 이 조건으로 왜 "숫자가 모두 다르다" 를 알 수 있나?
    #   -> set 은 중복을 뺀다. 중복을 뺐는데도 개수가 그대로면 겹친 숫자가 없다는 뜻이다.
    #      예: [5, 6, 7] -> {5, 6, 7} 3개 = 3개 (모두 다름),  [10, 10, 4] -> {10, 4} 2개 != 3개 (겹침)
    if len(set(ranks)) == len(ranks):           # 숫자가 하나라도 겹치면 스트레이트 불가 -> 0 유지
        for low in range(1, 11):                # low = 구간의 시작 숫자 (1 = A 부터 10 까지)
            window = list(range(low, low + 5))  # 예: low = 3 -> [3, 4, 5, 6, 7]
            if low == 10:
                # 에이스(1)는 A-2-3-4-5 에서는 가장 낮은 카드, 10-J-Q-K-A 에서는 가장 높은 카드다.
                # 데이터에서도 두 경우 모두 스트레이트로 인정되므로, 마지막 구간에만 1 을 추가한다.
                # [예상 질문] 왜 low == 10 일 때만 1 을 넣나?
                #   -> A-2-3-4-5 구간(low = 1)은 range(1, 6) = [1, 2, 3, 4, 5] 라서 이미 1 이 들어 있다.
                #      10-J-Q-K-A 구간은 range(10, 15) = [10, 11, 12, 13, 14] 인데,
                #      데이터에서 에이스는 항상 1 로 적혀 있으므로 1 을 따로 넣어야 한다.
                window.append(1)
            # [예상 질문] all 은 무엇인가?
            #   -> 리스트가 전부 True 일 때만 True 를 돌려준다. 예: all([True, True, False]) = False
            if all([rank in window for rank in ranks]):  # 보이는 숫자가 전부 이 구간 안에 있으면
                straight_ways += 1                        # 아직 이 구간으로 스트레이트가 될 수 있다

    return [max_same_rank, pair_count, max_same_suit, straight_ways]


# ---------------------------------------------------------------------
# 학습된 모델 불러오기 (PDF 샘플 코드와 같은 방식)
# ---------------------------------------------------------------------
# train.py 가 만든 파일 두 개를 이 파일과 같은 폴더에서 불러온다. 'rb' = 바이너리 읽기
#   poker-model3.sav : 카드 3장의 특징을 보고 최종 족보 점수(0~9)별 확률을 예측하는 결정 트리
#   poker-model4.sav : 카드 4장의 특징을 보고 최종 족보 점수(0~9)별 확률을 예측하는 결정 트리
filename = 'poker-model3.sav'
model3 = pickle.load(open(filename, 'rb'))

filename = 'poker-model4.sav'
model4 = pickle.load(open(filename, 'rb'))


# given parameters:
#   hand: list of tuples (suit, rank); length is 3 or 4
#   opposite_score: the score of opposite player
#
# return:
#   True if you want to call,
#   False if you want to fold
def predict_call(hand, opposite_score):
    # 보이는 카드 수에 맞는 모델을 고르고, 지금 접으면 잃는 돈을 정한다.
    #   카드 3장에서 접으면 참가비 $1 만 잃는다.
    #   카드 4장에서 접으면 참가비 $1 + 콜 $1 = $2 를 잃는다.
    # [예상 질문] 이미 낸 돈인데 왜 -1, -2 를 계산에 넣나?
    #   -> 아래에서 콜했을 때의 결과(+3 / 0 / -3)도 참가비와 콜 비용을 모두 포함한 "판 전체의 손익" 이다.
    #      그래서 접을 때도 판 전체의 손익(-1 또는 -2)으로 맞춰야 같은 기준으로 비교할 수 있다.
    if len(hand) == 3:
        model = model3
        fold_money = -1
    else:
        model = model4
        fold_money = -2

    # -----------------------------------------------------------------
    # 1단계 + 2단계: 특징 4개로 바꾸고, 최종 족보별 확률을 예측한다
    # -----------------------------------------------------------------
    # 학습할 때와 같은 열 이름의 DataFrame 으로 만들어서 넣는다 (PDF 샘플 코드와 같은 방식).
    # [예상 질문] 대괄호가 왜 두 겹인가?
    #   -> DataFrame 은 "행들의 목록" 을 받는다. hand_features(hand) 는 행 하나(특징 4개)이고,
    #      그것을 [ ] 로 한 번 더 감싸야 "행이 1개인 목록" 이 된다. 결과: 1행 4열 표
    # [예상 질문] 왜 열 이름(columns)을 붙이나?
    #   -> train.py 에서 열 이름이 붙은 표로 학습했기 때문이다.
    #      이름 없이 넣으면 scikit-learn 이 학습 때와 입력 형식이 다르다는 경고를 낸다.
    X_test = pd.DataFrame([hand_features(hand)], columns=FEATURES)
    #   model.classes_ = [0,    1,    2,    3,    ...]   <- 각 칸이 몇 점인지
    #   y_pred[0]      = [0.61, 0.36, 0.02, 0.01, ...]   <- 그 점수가 나올 확률 (다 더하면 1)
    # [예상 질문] 왜 y_pred 가 아니라 y_pred[0] 을 쓰나?
    #   -> predict_proba 는 손패 여러 개를 한 번에 받는 함수라 결과가 [[손패1의 확률들], [손패2의 확률들], ...] 이다.
    #      손패를 하나만 넣었으므로 첫 번째 줄 y_pred[0] 이 이 손패의 확률이다.
    y_pred = model.predict_proba(X_test)

    # -----------------------------------------------------------------
    # 3단계: 이길 확률과 질 확률로 기대 손익을 계산한다
    # -----------------------------------------------------------------
    # zip 으로 (점수, 확률) 을 짝지어서, 상대보다 높은 점수의 확률만 더하면 이길 확률이 된다.
    #   예: 상대 점수가 1 이면  p_win = P(2) + P(3) + ... + P(9),  p_lose = P(0)
    # 템플릿 샘플처럼 enumerate 의 칸 번호를 점수로 쓰지 않고 classes_ 를 쓰는 이유:
    #   학습 데이터에 없는 점수가 있으면 칸 번호와 점수가 어긋나는데, classes_ 는 항상 정확하다.
    # [예상 질문] zip 은 무엇을 만드나?
    #   -> 두 목록을 같은 위치끼리 짝짓는다.
    #      zip([0, 1, 2], [0.61, 0.36, 0.02]) -> (0, 0.61), (1, 0.36), (2, 0.02)
    #      for score, p in ... 로 하나씩 꺼내서, score 가 상대보다 높을 때의 p 만 리스트에 모아 sum 으로 더한다.
    # [예상 질문] 비길 확률은 왜 계산하지 않나?
    #   -> 비기면 건 돈을 돌려받아 판 전체 손익이 0 이므로, 기대 손익에서 0 x (비길 확률) = 0 이 되기 때문이다.
    p_win = sum([p for score, p in zip(model.classes_, y_pred[0]) if score > opposite_score])
    p_lose = sum([p for score, p in zip(model.classes_, y_pred[0]) if score < opposite_score])

    # [돈 계산] PDF 규칙: 판마다 참가비 $1, 콜할 때마다 $1, 이기면 건 돈의 2배를 받는다.
    #
    #   결정 시점 | 지금 접으면 | 끝까지 콜하면 (총 $3 을 걸게 됨)
    #   ----------+-------------+-----------------------------------
    #   카드 3장  |    -$1      | 이기면 +$3 / 비기면 $0 / 지면 -$3
    #   카드 4장  |    -$2      | 이기면 +$3 / 비기면 $0 / 지면 -$3
    #
    # 콜했을 때의 기대 손익 = (+3) x 이길 확률 + 0 x 비길 확률 + (-3) x 질 확률
    call_money = 3 * p_win - 3 * p_lose

    # 콜했을 때의 기대 손익이 접을 때의 손해보다 크면 콜(True), 아니면 폴드(False).
    #   예1) 상대 0점: 내 점수는 최소 0점이라 질 수 없다 (p_lose = 0)
    #        -> 기대 손익 >= 0 > -1 -> 항상 콜
    #   예2) 상대 1점, 내 카드 2, 7, 12 (아무것도 없음): p_win ≈ 0.03, p_lose ≈ 0.61
    #        -> 기대 손익 ≈ 3 x 0.03 - 3 x 0.61 = -1.74 < -1 -> 폴드
    #   예3) 상대 1점, 내 카드 10, 10, 4 (이미 페어): 최소 비기므로 p_lose = 0 -> 콜
    #
    # PDF 샘플은 "기대 점수 >= 상대 점수" 로 판단했지만, 점수의 평균은 돈과 직접 관계가 없다.
    # 그래서 PDF 의 돈 규칙으로 "콜하면 평균 얼마를 벌거나 잃는가" 를 계산해서 판단한다.
    # [예상 질문] 3장일 때는 4장째에 한 번 더 접을 기회가 있는데 왜 고려하지 않았나?
    #   -> 계산을 단순하게 하려고 "끝까지 콜한다" 고 가정했다.
    #      남은 카드의 모든 경우를 직접 계산해서 4장째 선택까지 반영한 방식과 비교했을 때 수익이 같았다.
    #      (이 비교 코드는 제출물에 넣지 않았다)
    #      또 PDF 평가 코드(poker-eval.py)는 두 번째 호출에도 카드 3장을 넣으므로, 평가에서는 3장 판단만 쓰인다.
    # [예상 질문] return 뒤에 왜 True / False 가 아니라 비교식이 있나?
    #   -> 비교식(call_money > fold_money)의 결과가 그 자체로 True 또는 False 이기 때문이다.
    return call_money > fold_money
## -------------------------------------------------

# =====================================================================
# 여기부터 교수님 템플릿 (게임 코드)
# =====================================================================

# 게임에 쓸 손패를 테스트 데이터에서 무작위로 뽑는다.
import pandas as pd
cand_hands = pd.read_csv("poker-hand-testing.csv")

# 상대 점수: 테스트 데이터에서 아무 줄이나 하나 골라 그 손패의 족보 점수를 쓴다.
# (상대의 카드는 보여 주지 않고 점수만 알려 준다)
def pick_opposite_score():
    return cand_hands['Poker Hand'].sample().values[0]

# 내 카드 5장: 테스트 데이터에서 한 줄을 골라 (카드 5장 목록, 최종 족보 점수) 로 돌려준다.
#   sam = [무늬1, 숫자1, ..., 무늬5, 숫자5, 족보점수]
#   lis[::2]  = 짝수 칸 = 무늬들,  lis[1::2] = 홀수 칸 = 숫자들
#   zip 으로 묶으면 [(무늬1, 숫자1), (무늬2, 숫자2), ...] 가 된다.
def pick_five_cards():
    sam = cand_hands.sample().values[0]
    score = sam[-1]
    lis = sam[:-1]
    return (
        [ (a, b) for a, b in zip(lis[::2], lis[1::2]) ],
        score)


# game money: initially, $1000
money = 1000   # 시작 금액

# game count
#game_count = 1000

# initially, pick five cards
# 첫 판의 카드 5장과 최종 점수를 미리 뽑아 둔다. (터미널에 정답이 출력된다)
full_hand, hand_score = pick_five_cards()
print(full_hand, hand_score)

# currently, three flipped cards
# 처음에는 앞의 3장만 공개한다.
flipped = 3
current_cards = full_hand[:flipped]

# current game's opposite hand score
opposite_hand_score = pick_opposite_score()

#game_count = game_count - 1
money = money - 1   # 참가비 $1

# ---------------------------------------------------------------------
# 화면 설정: 글꼴, 창 크기, 카드/무늬 그림 크기
# ---------------------------------------------------------------------
font = pygame.font.SysFont("comicsans",20)
SCREEN_WIDTH, SCREEN_HEIGHT = 512, 512

# create window
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("POKER")

CARD_WIDTH, CARD_HEIGHT = 60, 100
SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT = 32, 64

# create a surface object, image is drawn on it.
# cards.jpg 에는 무늬 4개가 가로로 나란히 그려져 있다. 무늬 하나 크기에 맞게 줄인다.
imp = pygame.image.load("cards.jpg")
imp = pygame.transform.scale(imp, (SUIT_ICON_WIDTH*4, SUIT_ICON_HEIGHT))

# list of suit icons (0: hear, 1: spade, 2: diamond, 3: club)
# cards.jpg 에서 무늬를 하나씩 잘라 suits 목록에 넣는다.
# 데이터의 무늬 번호 1~4 (하트, 스페이드, 다이아몬드, 클럽) 를 1 빼서 0~3 칸에 대응시킨다.
suits = list()

# 0: heart  (그림의 네 번째 칸)
surf = pygame.Surface((SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT))
surf.blit(imp, (0, 0), (SUIT_ICON_WIDTH*3, 0, SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT) )
suits.append(surf)

# 1: spade  (그림의 첫 번째 칸)
surf = pygame.Surface((SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT))
surf.blit(imp, (0, 0), (0, 0, SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT) )
suits.append(surf)

# 2: diamond  (그림의 두 번째 칸)
surf = pygame.Surface((SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT))
surf.blit(imp, (0, 0), (SUIT_ICON_WIDTH, 0, SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT) )
suits.append(surf)

# 3: club  (그림의 세 번째 칸)
surf = pygame.Surface((SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT))
surf.blit(imp, (0, 0), (SUIT_ICON_WIDTH*2, 0, SUIT_ICON_WIDTH, SUIT_ICON_HEIGHT) )
suits.append(surf)

# colors  (R, G, B)
white = (255, 255, 255)
black = (0, 0, 0)
gray = (128, 128, 128)

# ---------------------------------------------------------------------
# 그리기 함수들
# ---------------------------------------------------------------------
# 카드 한 장 그리기: pos 위치에 흰 사각형을 그리고, 위쪽에 숫자, 아래쪽에 무늬 그림을 넣는다.
def draw_card(suit, rank, pos):
    # white card
    rect = pygame.Rect( pos, (CARD_WIDTH, CARD_HEIGHT) )
    pygame.draw.rect(screen, white, rect)

    # suit icon
    screen.blit(
        suits[suit],
        (pos[0] + CARD_WIDTH/2 - SUIT_ICON_WIDTH/2,
            pos[1] + CARD_HEIGHT*2/3 - SUIT_ICON_HEIGHT/2))

    # rank
    rank_text = font.render("{}".format(rank), True, black)
    rank_rect = rank_text.get_rect()
    rank_rect.center = (pos[0] + CARD_WIDTH/2, pos[1] + CARD_HEIGHT/4)
    screen.blit(rank_text, rank_rect)

# 화면 위쪽에 "Your money: $..." 표시
def gamemoney_text():
    text = font.render("Your money: ${}".format(money), True, white)
    rank_rect = text.get_rect()
    rank_rect.center = (SCREEN_WIDTH/2, SCREEN_HEIGHT/6)
    screen.blit(text, rank_rect)

# 그 아래에 "The opposite's hand score: ..." (상대 점수) 표시
def opposite_hand_text():
    text = font.render(
        "The opposite's hand score: {}".format(opposite_hand_score),
        True, white)
    rank_rect = text.get_rect()
    rank_rect.center = (SCREEN_WIDTH/2, SCREEN_HEIGHT/6 + rank_rect.height)
    screen.blit(text, rank_rect)

BUTTON_WIDTH, BUTTON_HEIGHT = 120, 50

# 버튼 하나 그리기: center_pos 를 중심으로 사각형을 그리고 가운데에 글자를 쓴다.
def draw_button(center_pos, button_text, button_color):
    # rect button
    #rect = pygame.Rect(
    #    (center_pos[0] - BUTTON_WIDTH/2, center_pos[1] - BUTTON_HEIGHT/2),
    #    (BUTTON_WIDTH, BUTTON_HEIGHT) )
    rect = pygame.Rect((0, 0, BUTTON_WIDTH, BUTTON_HEIGHT))
    rect.center = center_pos
    pygame.draw.rect(screen, button_color, rect)

    # button text
    text = font.render(button_text, True, black)
    text_rect = text.get_rect()
    text_rect.center = rect.center
    screen.blit(text, text_rect)

# 화면 맨 위 흰 띠에 안내 문구(Win, Lose, AI calls 등)를 표시한다. None 이면 표시하지 않는다.
msg = None
MESSAGE_HEIGHT = 40
def display_message(_msg):
    if _msg is not None:
        # white message board at the top of screen
        rect = pygame.Rect( (0, 0), (SCREEN_WIDTH, MESSAGE_HEIGHT) )
        pygame.draw.rect(screen, white, rect)

        # display message text
        text = font.render(_msg, True, black)
        rect = text.get_rect()
        rect.center = (SCREEN_WIDTH/2, MESSAGE_HEIGHT/2)
        screen.blit(text, rect)

# ---------------------------------------------------------------------
# 버튼 3개: CALL(왼쪽), FOLD(가운데), AUTO(오른쪽)
#   draw_xxx_button() : 버튼을 그린다
#   on_xxx_button(pos): 마우스로 클릭한 위치 pos 가 그 버튼 안인지 True/False 로 알려 준다
#                       (클릭 위치와 버튼 중심의 거리가 가로/세로 모두 버튼 크기의 절반 이하이면 버튼 안)
# ---------------------------------------------------------------------
# bet and die buttons at the bottom of screen
BET_BUTTON_CENTER = (SCREEN_WIDTH/4, SCREEN_HEIGHT*4/5)
bet_button_color = white

def draw_bet_button():
    draw_button(BET_BUTTON_CENTER, "CALL", bet_button_color)

# answer if pos is on the button
def on_bet_button(pos):
    return (abs(pos[0] - BET_BUTTON_CENTER[0]) <= BUTTON_WIDTH/2) \
        and (abs(pos[1] - BET_BUTTON_CENTER[1]) <= BUTTON_HEIGHT/2)

DIE_BUTTON_CENTER = (SCREEN_WIDTH/2, SCREEN_HEIGHT*4/5)
die_button_color = white

def draw_die_button():
    draw_button(DIE_BUTTON_CENTER, "FOLD", die_button_color)

def on_die_button(pos):
    return (abs(pos[0] - DIE_BUTTON_CENTER[0]) <= BUTTON_WIDTH/2) \
        and (abs(pos[1] - DIE_BUTTON_CENTER[1]) <= BUTTON_HEIGHT/2)

# auto play with classifier
CLS_BUTTON_CENTER = (SCREEN_WIDTH*3/4, SCREEN_HEIGHT*4/5)
cls_button_color = white

def draw_cls_button():
    draw_button(CLS_BUTTON_CENTER, "AUTO", cls_button_color)

def on_cls_button(pos):
    return (abs(pos[0] - CLS_BUTTON_CENTER[0]) <= BUTTON_WIDTH/2) \
        and (abs(pos[1] - CLS_BUTTON_CENTER[1]) <= BUTTON_HEIGHT/2)

# play sound when cards are revealed
# 카드를 뒤집는 소리. rep 번 반복 재생한다 (loops 는 "추가" 반복 횟수라서 rep-1).
flip_sound = pygame.mixer.Sound("flipcard.wav")
def play_cardflip_sound(rep):
    pygame.mixer.Sound.play(flip_sound, loops=rep-1)

# 지금 공개된 카드(current_cards)를 왼쪽부터 차례로 그린다.
# 데이터의 무늬는 1~4 인데 suits 목록의 칸 번호는 0~3 이라서 suit-1 을 넘긴다.
def draw_current_cards():
    for i, (suit, rank) in enumerate(current_cards):
        draw_card(
            suit-1, rank, # suit and rank
            ((i+1)*SCREEN_WIDTH/7, SCREEN_HEIGHT*2/5))

# game state for updating screen
# 0: beginning of game - three cards are flipped
# 1: bet - one more card is flipped
# 2: bet & game over - the last card is flipped and
#    win/tie/lose messages are shown
#    then, go to the next game after 5 secs
# 3: die & game over - message shown then,
#    go to the next game after 5 secs
# 9: wait for the next action
# [화면 상태 번호]
#   0: 새 판 시작 - 카드 3장을 공개한다
#   1: 콜 - 카드 1장을 더 공개한다
#   2: 콜해서 5장이 다 열림 - 승/무/패 문구를 보여 주고 다음 판으로 넘어간다
#   3: 폴드 - 문구를 보여 주고 다음 판으로 넘어간다
#   9: 다음 버튼 클릭을 기다린다
update_state = 0

# 화면 전체를 다시 그린다: 배경 -> 상대 점수 -> 내 돈 -> 버튼 3개 -> 카드 -> 안내 문구
def draw_items_on_screen():
    screen.fill(black)
    opposite_hand_text()
    gamemoney_text()
    draw_bet_button()
    draw_die_button()
    draw_cls_button()
    draw_current_cards()

    if msg is not None:
        display_message(msg)

    pygame.display.flip()       # 그린 내용을 실제 화면에 반영한다
    pygame.time.delay(200)      # 0.2초 기다린다

# drawing cards and playing sound
# update_state 에 따라 화면을 다시 그리고 소리를 낸다.
# 판이 끝났으면(상태 2, 3) 다음 판을 준비한다.
def update_cards_and_sounds():
    # global: 함수 밖에서 만든 변수를 이 함수 안에서 바꾸겠다는 선언
    global flipped, update_state, full_hand, hand_score,\
        money, msg, current_cards, opposite_hand_score

    if update_state == 0:
        # at the beginning of game, three cards are flipped
        play_cardflip_sound(3)
        draw_items_on_screen()

        # then, the screen of waiting the next action
        update_state = 9

    elif update_state == 1:
        # check button clicked and now four cards revealed
        play_cardflip_sound(1)
        draw_items_on_screen()

        # then, the screen of waiting the next action
        update_state = 9

    elif update_state == 2 or update_state == 3:
        # the last cards are revealed
        play_cardflip_sound(1)
        draw_items_on_screen()

        # delay another 1 sec for showing message
        pygame.time.delay(1000)
        msg = None
        draw_items_on_screen()

        # a new poker hand is drawn
        # 다음 판: 새 카드 5장과 새 상대 점수를 뽑고, 참가비 $1 을 낸다.
        full_hand, hand_score = pick_five_cards()
        print(full_hand, hand_score)

        # three flipped cards
        flipped = 3
        current_cards = full_hand[:flipped]

        # opposite's hand score
        opposite_hand_score = pick_opposite_score()
        money = money - 1
        update_state = 0


# ---------------------------------------------------------------------
# 메인 루프: 창을 닫을 때까지 마우스 클릭을 처리하고 화면을 갱신한다.
# ---------------------------------------------------------------------
game_stop = False   # (템플릿에서 True 로 바뀌는 곳이 없어서 실제로는 쓰이지 않는다)
running = True
while running:
    for event in pygame.event.get():          # 그동안 일어난 입력(클릭, 창 닫기 등)을 하나씩 꺼낸다
        if event.type == pygame.QUIT:         # 창의 X 버튼 -> 게임 종료
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and not game_stop:
            click_pos = pygame.mouse.get_pos()   # 클릭한 위치 (x, y)

            # AUTO 버튼을 눌렀으면 predict_call() 에게 콜/폴드를 물어본다.
            # 그 결과를 auto_bet / auto_die 에 담아 두면, 아래에서 CALL / FOLD 버튼을 누른 것과 똑같이 처리된다.
            # 카드 3장일 때 AUTO -> 콜이면 4장째가 열리고, 다시 AUTO 를 누르면 4장을 보고 한 번 더 판단한다.
            auto_bet = False
            auto_die = False
            if on_cls_button(click_pos):
                if predict_call(current_cards, opposite_hand_score):   # <- FILL HERE 에서 구현한 함수
                    print("auto call!")
                    auto_bet = True
                    display_message("AI calls")
                    pygame.display.update()
                    pygame.time.delay(800)
                else:
                    print("auto fold!")
                    auto_die = True
                    display_message("AI folds")
                    pygame.display.update()
                    pygame.time.delay(800)

            # CALL (직접 클릭 또는 AUTO 가 콜을 선택): $1 을 내고 카드 1장을 더 연다.
            if on_bet_button(click_pos) or auto_bet:
                flipped = flipped + 1
                current_cards = full_hand[:flipped]
                money = money - 1

                # if game over,
                # 5장이 다 열렸으면 승부를 가린다. (지금까지 낸 돈: 참가비 1 + 콜 2번 = $3)
                if flipped == 5:
                    # case 1: win  -> 건 돈의 2배 $6 를 받는다 (순이익 +$3)
                    if hand_score > opposite_hand_score:
                        money = money + 6
                        msg = "Win"
                        update_state = 2
                    # case 2: tie  -> 건 돈 $3 을 돌려받는다 (순이익 $0)
                    elif hand_score == opposite_hand_score:
                        money = money + 3
                        msg = "Tie"
                        update_state = 2
                    # case 3: lose -> 아무것도 못 받는다 (순이익 -$3)
                    else:
                        msg = "Lose"
                        update_state = 2
                # if cards can be flipped more,
                # 아직 4장이면 다음 선택을 기다린다.
                else:
                    update_state = 1

            # FOLD (직접 클릭 또는 AUTO 가 폴드를 선택): 이번 판을 포기하고 다음 판으로 넘어간다.
            elif on_die_button(click_pos) or auto_die:
                msg = "Fold, go on to the next"
                update_state = 3

    # show cards and info message including sound
    update_cards_and_sounds()

    pygame.time.delay(200)
