import re
from collections import Counter
import pandas as pd
import numpy as np
import random

LINE_RE = re.compile(r'^\w{3}\s+\d+\s[\d:]{8}\s\S+\s([^\[:\s]+)(?:\[\d+\])?:\s?(.*)$')

def to_template(program, msg):
    msg = re.sub(r'0x[0-9a-fA-F]+', '<HEX>', msg)
    msg = re.sub(r'\d+', '<N>', msg)
    msg = re.sub(r'\s+', ' ', msg).strip()
    return f"{program}: {msg}"

def parse_log(path):
    events = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = LINE_RE.match(line)
            if m:                     
                events.append(to_template(m.group(1), m.group(2)))
    return events
    


PAD, UNK = 0, 1

def build_vocab(events, min_count=5):
    cnt = Counter(events)
    vocab = {'<PAD>': PAD, '<UNK>': UNK}
    for t, c in cnt.most_common():
        if c >= min_count:
            vocab[t] = len(vocab)
    return vocab

def encode(events, vocab):
    return [vocab.get(t, UNK) for t in events]

def save_csv(ids, path):
    pd.DataFrame({'event_id': ids, 'label': 0}).to_csv(path, index=False)

def make_windows(ids, window=10):
    X = []
    y_next = []
    for i in range(0, len(ids) - window):
        X.append(ids[i : i + window])
        y_next.append(ids[i + window])
    return np.array(X, dtype=np.int64), np.array(y_next, dtype=np.int64)
 
def inject_anomalies(ids, vocab_size, rate=0.03, seed=0):
    rng = random.Random(seed)
    new_ids = list(ids)               
    pos_labels = [0] * len(ids)      
    for i in range(len(ids)):
        if rng.random() < rate:       
            new_ids[i] = rng.randrange(2, vocab_size)   
            pos_labels[i] = 1
    return new_ids, pos_labels
        
def split_ids(ids, train=0.7, val=0.15):
    n = len(ids)
    a, b = int(n * train), int(n * (train + val))
    return ids[:a], ids[a:b], ids[b:]

def window_labels(pos_labels, window=10):
    return [pos_labels[i + window] for i in range(len(pos_labels) - window)]
    
    
if __name__ == '__main__':
    ev = parse_log('data/raw.log')
    vocab = build_vocab(ev, min_count=5)
    ids = encode(ev, vocab)
    unk_share = sum(i == UNK for i in ids) / len(ids)
    print(len(ev), 'events,', len(vocab), 'vocab size,', f'{unk_share:.1%} mapped to UNK')
    save_csv(ids, 'data/syslog_events.csv')
    
    ids = pd.read_csv('data/syslog_events.csv')['event_id'].tolist()
    X, y = make_windows(ids, window=10)
    print(X.shape, y.shape)
    test_bad, test_pos = inject_anomalies(ids, vocab_size=811, rate=0.005, seed=1)
    print(sum(test_pos), 'damaged positions out of', len(test_pos))
    X_test, y_test = make_windows(test_bad, window=10)
    print(sum(window_labels), 'anomalous windows out of', len(window_labels))