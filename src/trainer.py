import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def make_loader(X, y, batch_size=128, shuffle=True, label_dtype=torch.long):
    ds = TensorDataset(torch.as_tensor(X), torch.as_tensor(y, dtype=label_dtype))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_lm(model, X, y, epochs=5, lr=1e-3):
    loader = make_loader(X, y)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()              
            logits = model(xb)           
            loss = loss_fn(logits, yb)   
            loss.backward()             
            opt.step()                   
            total += loss.item() * len(xb)
        print(f"epoch {epoch + 1}: loss {total / len(loader.dataset):.4f}")
        
def train_classifier(model, X, y, epochs=5, lr=1e-3):
    loader = make_loader(X, y, label_dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()              
            logits = model(xb)         
            loss = loss_fn(logits, yb)   
            loss.backward()              
            opt.step()                  
            total += loss.item() * len(xb)
        print(f"epoch {epoch + 1}: loss {total / len(loader.dataset):.4f}")
        
def predict_lm(model, X, y_next, k=3, batch_size=512):
    model.eval()                                  
    preds = []
    with torch.no_grad():                          
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size])
            yb = torch.as_tensor(y_next[i:i + batch_size])
            topk = model(xb).topk(k, dim=1).indices       
            hit = (topk == yb.unsqueeze(1)).any(dim=1)     
            preds.extend((~hit).int().tolist())            
    return preds
  
def predict_classifier(model, X, threshold=0.5, batch_size=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size])
            probs = torch.sigmoid(model(xb))         
            preds.extend((probs > threshold).int().tolist())
    return preds