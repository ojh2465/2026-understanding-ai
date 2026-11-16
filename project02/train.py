import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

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


df = pd.read_csv('poker-hand-training.csv')
y = df.iloc[:, -1]

for n_cards in [3, 4]:

    X = []
    for row in df.iloc[:, :2 * n_cards].to_numpy():
        hand = [(row[i], row[i + 1]) for i in range(0, 2 * n_cards, 2)]
        X.append(hand_features(hand))
    X = pd.DataFrame(X, columns=FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print('카드 {}장 모델 정확도 = {}'.format(n_cards, (y_pred == y_test).sum() / y_test.count()))

    print(pd.Series(model.feature_importances_, index=FEATURES))

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    pickle.dump(model, open('poker-model{}.sav'.format(n_cards), 'wb'))
