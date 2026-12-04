import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

from src.dataset import split_ids, inject_anomalies, make_windows, window_labels
from src.rnn_model import LSTMLanguageModel, GRUClassifier
from src.trainer import train_lm, train_classifier, predict_lm, predict_classifier

WINDOW = 10
VOCAB_SIZE = 811      

BEST_K = 100    
BEST_TH = 0.2    

torch.manual_seed(42)


def report(name, y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0)
    print(f"{name}: precision {p:.3f}, recall {r:.3f}, F1 {f1:.3f}")
    return p, r, f1


def size_kb(model):
    return sum(p.numel() for p in model.parameters()) * 4 / 1024


ids = pd.read_csv('data/syslog_events.csv')['event_id'].tolist()
train_ids, val_ids, test_ids = split_ids(ids)

X_train, y_train = make_windows(train_ids, WINDOW)

train_bad, train_pos = inject_anomalies(train_ids, VOCAB_SIZE, rate=0.02, seed=0)
val_bad,   val_pos   = inject_anomalies(val_ids,   VOCAB_SIZE, rate=0.02, seed=2)
test_bad,  test_pos  = inject_anomalies(test_ids,  VOCAB_SIZE, rate=0.02, seed=1)

Xc_train, yc_next = make_windows(train_bad, WINDOW)
yc_train = window_labels(train_pos, WINDOW)
Xc_train = np.concatenate([Xc_train, yc_next[:, None]], axis=1)


Xv, yv_next = make_windows(val_bad, WINDOW)
yv = window_labels(val_pos, WINDOW)
Xv_clf = np.concatenate([Xv, yv_next[:, None]], axis=1)

Xt, yt_next = make_windows(test_bad, WINDOW)
yt = window_labels(test_pos, WINDOW)
Xt_clf = np.concatenate([Xt, yt_next[:, None]], axis=1)

print(f"anomalous windows: train {sum(yc_train) / len(yc_train):.3%}, "
      f"val {sum(yv) / len(yv):.3%}, test {sum(yt) / len(yt):.3%}")

lm = LSTMLanguageModel(VOCAB_SIZE)
lm_kb = size_kb(lm)
t0 = time.perf_counter()
train_lm(lm, X_train, y_train, epochs=12)
lm_ms = (time.perf_counter() - t0) * 1000
report("LM (k=3)", yt, predict_lm(lm, Xt, yt_next, k=3))

clf = GRUClassifier(VOCAB_SIZE)
clf_kb = size_kb(clf)
t0 = time.perf_counter()
train_classifier(clf, Xc_train, yc_train, epochs=12)
clf_ms = (time.perf_counter() - t0) * 1000
report("GRU", yt, predict_classifier(clf, Xt_clf))

for k in [50, 100, 150, 200, 300]:
    report(f"LM val k={k}", yv, predict_lm(lm, Xv, yv_next, k=k))

for th in [0.05, 0.1, 0.2, 0.3, 0.5]:
    report(f"GRU val th={th}", yv, predict_classifier(clf, Xv_clf, threshold=th))

p1, r1, f1_1 = report("LM (best k)", yt, predict_lm(lm, Xt, yt_next, k=BEST_K))
p2, r2, f1_2 = report("GRU (best th)", yt, predict_classifier(clf, Xt_clf, threshold=BEST_TH))


print()
print(f"{'Model':<14}| {'Precision':<10}| {'Recall':<8}| {'F1':<7}| {'Time (ms)':<10}| Size (KB)")
print("-" * 68)
print(f"{'LSTM LM':<14}| {p1:<10.3f}| {r1:<8.3f}| {f1_1:<7.3f}| {lm_ms:<10.0f}| {lm_kb:.1f}")
print(f"{'GRU classifier':<14}| {p2:<10.3f}| {r2:<8.3f}| {f1_2:<7.3f}| {clf_ms:<10.0f}| {clf_kb:.1f}")