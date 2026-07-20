"""Ultra-fast FL simulation — tiny CNN, 200-sample subset, 5 rounds."""
import json, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN, STD = (0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)
tr_tf = transforms.Compose([transforms.RandomCrop(32,4),transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
te_tf = transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Dropout(0.4),nn.Linear(128*4*4,256),nn.ReLU(),nn.Linear(256,10))
    def forward(self,x): return self.net(x)

def get_loaders(n_clients=5, n_per_client=1200, n_test=2000):
    full_tr = datasets.CIFAR10("~/.cache/cifar10",train=True,download=True,transform=tr_tf)
    full_te = datasets.CIFAR10("~/.cache/cifar10",train=False,download=True,transform=te_tf)
    parts = []
    for i in range(n_clients):
        idx = list(range(i*n_per_client,(i+1)*n_per_client))
        parts.append(DataLoader(Subset(full_tr,idx),batch_size=64,shuffle=True))
    tl = DataLoader(Subset(full_te,list(range(n_test))),batch_size=256)
    return parts, tl

def train(m,loader,lr,epochs,dev):
    m.train(); opt=torch.optim.SGD(m.parameters(),lr=lr,momentum=0.9,weight_decay=5e-4)
    crit=nn.CrossEntropyLoss()
    for _ in range(epochs):
        for X,y in loader:
            X,y=X.to(dev),y.to(dev); opt.zero_grad(); crit(m(X),y).backward(); opt.step()

def test_acc(m,loader,dev):
    m.to(dev).train(False); crit=nn.CrossEntropyLoss(); loss,ok=0.,0
    with torch.no_grad():
        for X,y in loader:
            X,y=X.to(dev),y.to(dev); out=m(X)
            loss+=crit(out,y).item(); ok+=(out.argmax(1)==y).sum().item()
    return loss/len(loader), ok/len(loader.dataset)

def fedavg(gs, css, sizes):
    total=sum(sizes); agg={}
    for k in gs:
        agg[k]=sum(cs[k].float()*(n/total) for cs,n in zip(css,sizes))
    return agg

def main():
    N,R,E,LR,PAT=5,10,2,0.05,3; MIN=0.005; dev=torch.device("cpu")
    print(f"FL-TinyCNN | {R} rounds {N} clients lr={LR} local_epochs={E}")
    parts,tl=get_loaders(N)
    gm=TinyCNN().to(dev); results=[]; best,pat=0.,0
    for r in range(1,R+1):
        css,sizes=[],[]
        for tr in parts:
            c=TinyCNN().to(dev); c.load_state_dict(gm.state_dict())
            train(c,tr,LR,E,dev); css.append(c.state_dict()); sizes.append(len(tr.dataset))
        gm.load_state_dict(fedavg(gm.state_dict(),css,sizes))
        loss,acc=test_acc(gm,tl,dev)
        imp=acc>best+MIN
        if imp: best,pat=acc,0; fl="improved"
        else: pat+=1; fl=f"no improve {pat}/{PAT}"
        print(f"Round {r:2d}/{R}  loss={loss:.4f}  acc={acc*100:.2f}%  {fl}",flush=True)
        results.append({"round":r,"loss":round(loss,4),"acc_pct":round(acc*100,2),"patience":pat,"early_stop":pat>=PAT})
        if pat>=PAT:
            print(f"\nEarly stop @ round {r}. Best={best*100:.2f}%"); break
    with open("fl_cnn_results.json","w") as f: json.dump(results,f,indent=2)
    print("\nSaved fl_cnn_results.json")
    print(f"\n{'Rnd':>4}  {'Loss':>7}  {'Acc%':>8}")
    for row in results:
        stop=" STOP" if row["early_stop"] else ""
        print(f"{row['round']:>4}  {row['loss']:>7.4f}  {row['acc_pct']:>7.2f}%{stop}")

if __name__=="__main__": main()
