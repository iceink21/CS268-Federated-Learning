"""Fast FL simulation using HuggingFace cached CIFAR-10."""
import json, torch, torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Normalize, RandomCrop, RandomHorizontalFlip, ToTensor

MEAN, STD = (0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)
tr_tf = Compose([RandomCrop(32,4),RandomHorizontalFlip(),ToTensor(),Normalize(MEAN,STD)])
te_tf = Compose([ToTensor(),Normalize(MEAN,STD)])

def apply_tr(batch): batch["img"]=[tr_tf(x) for x in batch["img"]]; return batch
def apply_te(batch): batch["img"]=[te_tf(x) for x in batch["img"]]; return batch

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Dropout(0.4),nn.Linear(128*4*4,256),nn.ReLU(),nn.Linear(256,10))
    def forward(self,x): return self.net(x)

def fedavg(gs, css, sizes):
    total=sum(sizes); agg={}
    for k in gs:
        agg[k]=sum(cs[k].float()*(n/total) for cs,n in zip(css,sizes))
    return agg

def main():
    N,R,E,LR,PAT=5,10,2,0.05,3; MIN=0.005; dev=torch.device("cpu")
    print(f"FL-CNN | {R} rounds {N} clients lr={LR} local_epochs={E} (HF cache)", flush=True)

    # Load from HuggingFace cache
    ds = load_dataset("uoft-cs/cifar10")
    train_ds = ds["train"]
    test_ds  = ds["test"].with_transform(apply_te)
    test_loader = DataLoader(test_ds, batch_size=256, collate_fn=lambda x: (
        torch.stack([b["img"] for b in x]), torch.tensor([b["label"] for b in x])))

    # IID partition: split 50000 training samples among N clients
    n_total = len(train_ds)
    part_size = n_total // N
    partitions = []
    for i in range(N):
        idx = list(range(i*part_size, (i+1)*part_size if i<N-1 else n_total))
        sub = train_ds.select(idx).with_transform(apply_tr)
        loader = DataLoader(sub, batch_size=64, shuffle=True, collate_fn=lambda x: (
            torch.stack([b["img"] for b in x]), torch.tensor([b["label"] for b in x])))
        partitions.append((loader, len(idx)))

    gm = CNN().to(dev); results=[]; best,pat=0.,0
    crit = nn.CrossEntropyLoss()

    for r in range(1,R+1):
        css, sizes = [], []
        for loader, n_samples in partitions:
            c = CNN().to(dev); c.load_state_dict(gm.state_dict())
            c.train()
            opt = torch.optim.SGD(c.parameters(),lr=LR,momentum=0.9,weight_decay=5e-4)
            for _ in range(E):
                for imgs,labels in loader:
                    imgs,labels=imgs.to(dev),labels.to(dev)
                    opt.zero_grad(); crit(c(imgs),labels).backward(); opt.step()
            css.append(c.state_dict()); sizes.append(n_samples)
        gm.load_state_dict(fedavg(gm.state_dict(),css,sizes))

        gm.train(False); loss,ok=0.,0
        with torch.no_grad():
            for imgs,labels in test_loader:
                imgs,labels=imgs.to(dev),labels.to(dev); out=gm(imgs)
                loss+=crit(out,labels).item(); ok+=(out.argmax(1)==labels).sum().item()
        loss/=len(test_loader); acc=ok/len(test_ds)

        improved = acc>best+MIN
        if improved: best,pat=acc,0; fl="improved"
        else: pat+=1; fl=f"no improve {pat}/{PAT}"
        print(f"Round {r:2d}/{R}  loss={loss:.4f}  acc={acc*100:.2f}%  {fl}",flush=True)
        results.append({"round":r,"loss":round(loss,4),"acc_pct":round(acc*100,2),
                        "patience":pat,"early_stop":pat>=PAT})
        if pat>=PAT:
            print(f"\nEarly stop @ round {r}. Best={best*100:.2f}%",flush=True); break

    with open("fl_cnn_results.json","w") as f: json.dump(results,f,indent=2)
    print("\nSaved fl_cnn_results.json")
    print(f"\n{'Rnd':>4}  {'Loss':>7}  {'Acc%':>8}")
    for row in results:
        stop=" STOP" if row["early_stop"] else ""
        print(f"{row['round']:>4}  {row['loss']:>7.4f}  {row['acc_pct']:>7.2f}%{stop}")

if __name__=="__main__": main()
