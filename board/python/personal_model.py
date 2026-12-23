# 개인 판정기: 사용자가 대시보드에서 확인·수정한 일기 구간으로, 이 사람에게 맞는 음성·문장 결합을 보드에서 학습한다.
# Personal classifier: using diary segments the user confirmed or corrected on the dashboard, learn on the board the voice/sentence fusion that fits this person.
#
#   입력 14개 = log(보정 전 음성 확률 7개) + log(문장 확률 7개)   (구간마다 recordings/personal_features.csv에 저장)
#   14 inputs = log(7 uncalibrated voice probabilities) + log(7 sentence probabilities)   (saved per segment to recordings/personal_features.csv)
#   출력      = 7감정 (로지스틱 회귀: 점수 = A·log 음성 + B·log 문장 + c)
#   output     = 7 emotions (logistic regression: score = A*log voice + B*log sentence + c)
#
# 처음 값은 지금 규칙과 같게 둔다: A = 결합 가중치 w, B = 1 − w, c = w × (데이터셋 보정 + 개인 보정).
# Initial values equal the current rule: A = fusion weight w, B = 1 - w, c = w x (dataset offsets + personal offsets).
# 학습은 이 처음 값에서 멀어질수록 벌점(L2)을 주므로, 라벨이 적을 때는 지금 규칙과 거의 같고 쌓일수록 이 사람에게 맞춰진다.
# Training penalizes (L2) moving away from these initial values, so with few labels it stays close to the current rule and adapts to this person as labels accumulate.
# 새로 학습한 판정기는 가장 최근에 확인한 구간(20%)으로 따로 채점해서 지금 방식보다 나을 때만 바꾼다.
# A newly trained classifier is scored separately on the most recently confirmed segments (20%) and replaces the current method only if it is better.
import os, csv, json, datetime
import numpy as np

EPS = 1e-6


def features(ar, pt):
    return np.concatenate([np.log(np.asarray(ar, float) + EPS), np.log(np.asarray(pt, float) + EPS)])


def softmax(Z):
    Z = Z - Z.max(-1, keepdims=True); P = np.exp(Z); return P / P.sum(-1, keepdims=True)


class PersonalModel:
    def __init__(self, labels, w, shift, reg=0.05, min_labels=30, retrain_every=10, holdout=0.2):
        self.labels, self.K = list(labels), len(labels)
        self.reg, self.min_labels, self.retrain_every, self.holdout = reg, min_labels, retrain_every, holdout
        self.set_prior(w, shift)
        self.theta = None              # 쓰는 중인 판정기 (None이면 지금 규칙 그대로) / Classifier in use (None = keep the current rule)
        self.info = {}

    def set_prior(self, w, shift):
        K = self.K
        A, B = w * np.eye(K), (1 - w) * np.eye(K)
        self.theta0 = np.concatenate([A, B, (w * np.asarray(shift, float)).reshape(K, 1)], 1)   # (K, 2K+1)

    # ---------- 판정 ----------
    # ---------- Classification ----------
    def probs(self, ar, pt, theta=None):
        th = self.theta if theta is None else theta
        x = np.append(features(ar, pt), 1.0)
        return softmax(th @ x)

    # ---------- 학습 ----------
    # ---------- Training ----------
    def fit(self, X, y, iters=600, lr=0.5):
        """X: (n, 2K) 특징, y: (n,) 감정 번호. 처음 값 근처에서 평균 교차 엔트로피 + reg·|θ−θ0|² 최소화 (볼록)
        X: (n, 2K) features, y: (n,) emotion ids. Minimize mean cross-entropy + reg*|theta - theta0|^2 near the initial values (convex)"""
        n, K = len(y), self.K
        Xb = np.hstack([X, np.ones((n, 1))])
        Y = np.zeros((n, K)); Y[np.arange(n), y] = 1
        cnt = Y.sum(0); wts = (n / (K * np.maximum(cnt, 1)))[y]                 # 감정별 개수 차이 보정 (중립이 많아도 묻히지 않게) / Correct for different counts per emotion (so emotions are not buried even with many neutral samples)
        th = self.theta0.copy()
        for _ in range(iters):
            P = softmax(Xb @ th.T)
            g = ((P - Y) * wts[:, None]).T @ Xb / n + 2 * self.reg * (th - self.theta0)
            th -= lr * g
        return th

    def train(self, X, y, base_pred, order):
        """X·y: 확인된 구간 전체, base_pred: 그 구간들의 지금 방식 판정, order: 시간순 정렬 키.
        최근 holdout 비율로 지금 방식과 비교해 나을 때만 바꾼다. 결과 요약(dict)을 돌려줌
        X, y: all confirmed segments, base_pred: current-method predictions for them, order: chronological sort key.
        Compare with the current method on the most recent holdout ratio and replace only if better. Returns a result summary (dict)"""
        n = len(y)
        idx = np.argsort(order)
        n_te = max(5, int(round(n * self.holdout)))
        tr, te = idx[:-n_te], idx[-n_te:]
        th_tr = self.fit(X[tr], y[tr])
        Xb = np.hstack([X, np.ones((n, 1))])
        pred_new = (Xb[te] @ th_tr.T).argmax(1)
        acc_base, acc_new = float(np.mean(base_pred[te] == y[te])), float(np.mean(pred_new == y[te]))
        f1_base, f1_new = macro_f1(y[te], base_pred[te], self.K), macro_f1(y[te], pred_new, self.K)
        adopt = (acc_new, f1_new) > (acc_base, f1_base)
        if adopt:
            self.theta = self.fit(X, y)              # 채점이 끝났으니 전체로 다시 학습 / Scoring is done, so retrain on everything
        self.info = {'n_labels': int(n), 'n_test': int(n_te), 'acc_base': round(acc_base, 3), 'acc_new': round(acc_new, 3),
                     'f1_base': round(f1_base, 3), 'f1_new': round(f1_new, 3), 'adopted': bool(adopt),
                     'active': self.theta is not None, 'time': datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}
        return self.info

    # ---------- 저장 ----------
    # ---------- Save ----------
    def save(self, path):
        json.dump({'labels': self.labels, 'theta': None if self.theta is None else self.theta.round(5).tolist(),
                   'theta0': self.theta0.round(5).tolist(), 'reg': self.reg, **self.info},
                  open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    def load(self, path):
        if not os.path.exists(path):
            return False
        j = json.load(open(path, encoding='utf-8'))
        if j.get('labels') != self.labels:
            return False
        self.theta = None if j.get('theta') is None else np.array(j['theta'])
        self.info = {k: v for k, v in j.items() if k not in ('labels', 'theta', 'theta0', 'reg')}
        return self.theta is not None


def macro_f1(y, p, K):
    f = []
    for k in range(K):
        tp = np.sum((p == k) & (y == k)); fp = np.sum((p == k) & (y != k)); fn = np.sum((p != k) & (y == k))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def read_csv(path):
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path, encoding='utf-8')))


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
