## ---------------- FILL HERE ---------------------------------
import pickle
import pandas as pd

FEATURES = ['max_same_rank', 'pair_count', 'max_same_suit', 'straight_ways']


def hand_features(hand):
    suits = [suit for suit, rank in hand]
    ranks = [rank for suit, rank in hand]

    max_same_rank = max([ranks.count(r) for r in ranks])

    pair_count = len([r for r in set(ranks) if ranks.count(r) >= 2])

    max_same_suit = max([suits.count(s) for s in suits])

    straight_ways = 0
    if len(set(ranks)) == len(ranks):
        for low in range(1, 11):
            window = list(range(low, low + 5))
            if low == 10:
                window.append(1)
            if all([rank in window for rank in ranks]):
                straight_ways += 1

    return [max_same_rank, pair_count, max_same_suit, straight_ways]


filename = 'poker-model3.sav'
model3 = pickle.load(open(filename, 'rb'))

filename = 'poker-model4.sav'
model4 = pickle.load(open(filename, 'rb'))


def predict_call(hand, opposite_score):
    if len(hand) == 3:
        model = model3
        fold_money = -1
    else:
        model = model4
        fold_money = -2

    X_test = pd.DataFrame([hand_features(hand)], columns=FEATURES)
    y_pred = model.predict_proba(X_test)

    p_win = sum([p for score, p in zip(model.classes_, y_pred[0]) if score > opposite_score])
    p_lose = sum([p for score, p in zip(model.classes_, y_pred[0]) if score < opposite_score])

    call_money = 3 * p_win - 3 * p_lose

    return call_money > fold_money
## -------------------------------------------------


import pickle
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np
import random

test = pd.read_csv('poker-hand-testing.csv')

money = [1000] * 10
for i in range(10):
    samp = np.random.randint(0, len(test), size=1000)

    X_test = test.iloc[samp, :-5].to_numpy()
    y_test = test.iloc[samp, -1].to_numpy()

    for test_hand, test_score in zip(X_test, y_test):
        test_input = [ (suit, rank) for suit, rank in zip(test_hand[::2], test_hand[1::2]) ]
        oppo_score = y_test[random.randrange(len(y_test))]

        if not predict_call(test_input[:3], oppo_score):
            money[i] -= 1
            continue

        if not predict_call(test_input[:4], oppo_score):
            money[i] -= 2
            continue

        if test_score > oppo_score:
            money[i] += 3

        elif test_score < oppo_score:
            money[i] -= 3

print('average of money= {}'.format(round(np.mean(money), 3)))
