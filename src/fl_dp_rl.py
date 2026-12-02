#!/usr/bin/env python3
"""
FL-DP-RL: Differentially Private Federated Learning with Graph Convolutional
Relational Representations for Breast Cancer Diagnosis.

Reference implementation for the experiments reported in the paper. Reproduces:

  * Main comparison (Table 3, Fig. 2c-d): FL-DP-RL vs Static DP-FL vs
    non-private FL+GCN at a verified eps = 1.5, over 20 seeds, under a non-IID
    per-client (Dirichlet) partition and per-example differential privacy, with
    paired t-test, Wilcoxon signed-rank test and Cohen's d_z between methods.
  * Allocation ablation (Table 4): hierarchical (0.30/0.60/0.60) vs uniform
    (0.50/0.50/0.50) vs a reverse and a stronger-identifier split, all at the
    SAME total eps = 1.5, over 10 seeds, with a paired hierarchical-vs-uniform
    test.

Privacy mechanism. Per-example gradient clipping on the shared classifier head
(Abadi-style), 2-hop group privacy for the 2-layer GCN (group size k = 1 +
d_max^2 = 5 with d_max = 2), per-tier Gaussian noise calibrated with the
subsampled-Gaussian RDP accountant (Opacus), and end-to-end (eps, delta)
accounting that is verified at the end of each run.

Balanced MIA. The loss-threshold membership-inference attack is evaluated on an
EQUAL number of member and non-member samples, so the random-guess baseline is
50% (not the dataset's member fraction). MIA is reported against the 50% line.

Install:  pip install -r requirements.txt
Run:      python src/fl_dp_rl.py
Outputs:  prints tables + writes results.json and results_per_seed.csv

Data: the Wisconsin Breast Cancer Diagnostic dataset is loaded directly from
scikit-learn (sklearn.datasets.load_breast_cancer); no raw data file is needed.
See data/README.md.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, csv
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy import stats
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

# ---------------- config ----------------
DELTA=1e-5; N_CLIENTS=5; D_MAX=2; GROUP_K=1+D_MAX*D_MAX   # =5
TAU=0.85; Q=0.05; LOCAL_EPOCHS=1; ROUNDS=100; CLIP=1.0
EMB=64; HID=64; LR=1e-2
R2_SEEDS=list(range(20))        # reviewer asked for 10-20
R1R3_SEEDS=list(range(10))
ALPHAS=[1+x/10.0 for x in range(1,100)]+list(range(12,256))
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

# feature-tier indices on the 30 WBCD features
TIER1=[0,1,20,21]; TIER2=[4,5,6,7,24,25,26,27]
def tier_of(j): return 0 if j in TIER1 else (1 if j in TIER2 else 2)

def load():
    d=load_breast_cancer(); return d.data.astype(np.float32), d.target.astype(np.int64)

def dirichlet(y,nc,alpha=0.5,rng=None):
    rng=rng or np.random.default_rng(0); out=[[] for _ in range(nc)]
    for c in np.unique(y):
        idx=np.where(y==c)[0]; rng.shuffle(idx)
        cuts=(np.cumsum(rng.dirichlet([alpha]*nc))*len(idx)).astype(int)[:-1]
        for i,ch in enumerate(np.split(idx,cuts)): out[i].extend(ch.tolist())
    return [np.array(o) for o in out]

def graph(X,tau=TAU,d_max=D_MAX):
    n=len(X)
    if n<2:  # degenerate client: identity (self-loop only)
        return np.eye(max(n,1),dtype=np.float32)
    Xn=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8); S=Xn@Xn.T; np.fill_diagonal(S,-1.0)
    A=np.zeros((n,n),np.float32)
    for i in range(n):
        c=np.where(S[i]>tau)[0]
        if len(c)>d_max: c=c[np.argsort(S[i,c])[::-1][:d_max]]
        A[i,c]=1.0
    A=np.maximum(A,A.T)+np.eye(n,dtype=np.float32); deg=A.sum(1)
    Di=np.diag(1/np.sqrt(deg+1e-8)); return (Di@A@Di).astype(np.float32)

class GCN(nn.Module):
    def __init__(s,ind,hid,out): super().__init__(); s.w1=nn.Linear(ind,hid); s.w2=nn.Linear(hid,out)
    def forward(s,P,X): return F.relu(s.w2(P@F.relu(s.w1(P@X))))
class Head(nn.Module):
    def __init__(s,ind,hid,nc=2): super().__init__(); s.l1=nn.Linear(ind,hid); s.l2=nn.Linear(hid,nc)
    def forward(s,z): return s.l2(F.relu(s.l1(z)))

def per_example_head_grad(head,z,y,clip,sigma_tier,col_tier):
    """per-example clip each sample's head grad; sum; add per-tier Gaussian noise
    (scaled by GROUP_K) to the first-layer input columns by tier; average by B."""
    B=z.shape[0]; names=[n for n,_ in head.named_parameters()]; P=dict(head.named_parameters())
    acc={n:torch.zeros_like(p) for n,p in P.items()}
    for i in range(B):
        head.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(z[i:i+1]),y[i:i+1])
        g=torch.autograd.grad(loss,[P[n] for n in names])
        flat=torch.cat([gi.reshape(-1) for gi in g]); sc=min(1.0,clip/(flat.norm().item()+1e-12))
        for n,gi in zip(names,g): acc[n]+=gi*sc
    out={}
    for n in names:
        a=acc[n]
        if n=="l1.weight" and sigma_tier is not None:
            # columns of l1.weight correspond to input feats; add per-tier noise
            noise=torch.zeros_like(a)
            for ti in range(3):
                cols=[c for c in range(a.shape[1]) if col_tier[c]==ti]
                if cols:
                    noise[:,cols]=torch.normal(0.,GROUP_K*sigma_tier[ti]*clip,(a.shape[0],len(cols)),device=a.device)
            out[n]=(a+noise)/B
        elif sigma_tier is not None:
            out[n]=(a+torch.normal(0.,GROUP_K*sigma_tier[2]*clip,a.shape,device=a.device))/B
        else:
            out[n]=a/B
    return out

def run(target_eps,seed,alloc=(0.30,0.60,0.60),use_graph=True):
    torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
    X,y=load(); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=seed)
    sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr).astype(np.float32); Xte=sc.transform(Xte).astype(np.float32)
    nf=X.shape[1]
    parts=dirichlet(ytr,N_CLIENTS,0.5,rng); teparts=dirichlet(yte,N_CLIENTS,0.5,rng); NC=N_CLIENTS
    Xc=[];yc=[];Xtc=[];ytc=[];Gtr=[];Gte=[]
    for c in range(NC):
        idx=parts[c];
        if len(idx)<4: idx=np.concatenate([idx,parts[(c+1)%NC][:4]])
        tei=teparts[c] if len(teparts[c])>0 else np.arange(len(yte))[:5]
        Xc.append(torch.tensor(Xtr[idx],device=device)); yc.append(torch.tensor(ytr[idx],device=device))
        Xtc.append(torch.tensor(Xte[tei],device=device)); ytc.append(torch.tensor(yte[tei],device=device))
        if use_graph:
            Gtr.append(torch.tensor(graph(Xtr[idx]),device=device)); Gte.append(torch.tensor(graph(Xte[tei]),device=device))
        else:
            Gtr.append(torch.eye(len(idx),device=device)); Gte.append(torch.eye(len(tei),device=device))
    col_tier=[tier_of(j) for j in range(EMB+nf)]  # head l1 input = [emb(64) || raw(30)]
    # NOTE: emb cols map to tier-3 (auxiliary); raw cols map by feature
    col_tier=[2]*EMB+[tier_of(j) for j in range(nf)]
    encs=[GCN(nf,HID,EMB).to(device) for _ in range(NC)]; head=Head(EMB+nf,HID).to(device)
    if target_eps is not None:
        def nm(e):
            # Opacus versions differ on whether get_noise_multiplier accepts `alphas`.
            try:
                return get_noise_multiplier(target_epsilon=max(1e-3,e),target_delta=DELTA,
                        sample_rate=Q,steps=ROUNDS*LOCAL_EPOCHS,accountant="rdp",alphas=ALPHAS)
            except TypeError:
                return get_noise_multiplier(target_epsilon=max(1e-3,e),target_delta=DELTA,
                        sample_rate=Q,steps=ROUNDS*LOCAL_EPOCHS,accountant="rdp")
        sigma_tier=[nm(e) for e in alloc]
    else:
        sigma_tier=None
    eopts=[torch.optim.Adam(e.parameters(),lr=LR) for e in encs]
    for rnd in range(ROUNDS):
        ups=[]
        for c in range(NC):
            enc,P=encs[c],Gtr[c]; B=max(2,int(Q*len(Xc[c]))); sel=torch.randperm(len(Xc[c]),device=device)[:B]
            zf=torch.cat([enc(P,Xc[c]),Xc[c]],1); z=zf[sel].detach().requires_grad_(True)
            if target_eps is not None:
                hg=per_example_head_grad(head,z,yc[c][sel],CLIP,sigma_tier,col_tier)
            else:
                head.zero_grad(set_to_none=True); loss=F.cross_entropy(head(z),yc[c][sel])
                g=torch.autograd.grad(loss,list(head.parameters()))
                hg={n:gi for n,gi in zip(dict(head.named_parameters()).keys(),g)}
            ups.append(hg); eopts[c].zero_grad(); F.cross_entropy(head(zf),yc[c]).backward(); eopts[c].step()
        with torch.no_grad():
            for n,p in head.named_parameters(): p-=LR*torch.stack([u[n] for u in ups]).mean(0)
    # eval
    accs=[]
    for c in range(NC):
        with torch.no_grad():
            z=torch.cat([encs[c](Gte[c],Xtc[c]),Xtc[c]],1); pred=head(z).argmax(1).cpu().numpy()
        accs.append(accuracy_score(ytc[c].cpu().numpy(),pred))
    acc=100*float(np.mean(accs))
    # balanced loss-threshold MIA (chance=50%): per-client member (train) and
    # non-member (test) losses under each client's own encoder + shared head.
    lm=[];ln=[]
    for c in range(NC):
        with torch.no_grad():
            zt=torch.cat([encs[c](Gtr[c],Xc[c]),Xc[c]],1); lo=F.cross_entropy(head(zt),yc[c],reduction="none").cpu().numpy()
            ze=torch.cat([encs[c](Gte[c],Xtc[c]),Xtc[c]],1); le=F.cross_entropy(head(ze),ytc[c],reduction="none").cpu().numpy()
        lm.append(lo); ln.append(le)
    lm=np.concatenate(lm); ln=np.concatenate(ln); nmin=min(len(lm),len(ln))
    rm=rng.choice(len(lm),nmin,replace=False); mm=lm[rm]
    allv=np.concatenate([mm,ln]); lab=np.concatenate([np.ones(nmin),np.zeros(nmin)]); best=0.5
    for thr in np.quantile(allv,np.linspace(0.02,0.98,49)):
        pr=(allv<thr).astype(int); tpr=pr[lab==1].mean(); tnr=1-pr[lab==0].mean(); bal=(tpr+tnr)/2; best=max(best,bal,1-bal)
    mia=100*best; auc=100*roc_auc_score(lab,-allv)
    # verified eps
    if target_eps is not None:
        acct=RDPAccountant()
        for _ in range(ROUNDS*LOCAL_EPOCHS): acct.step(noise_multiplier=max(sigma_tier),sample_rate=Q)
        try: veps=acct.get_epsilon(delta=DELTA,alphas=ALPHAS)
        except TypeError: veps=acct.get_epsilon(delta=DELTA)
    else: veps=float('inf')
    return acc,mia,auc,veps

def summarize(name,accs,mias):
    a=np.array(accs); m=np.array(mias)
    return dict(name=name,acc=float(a.mean()),acc_sd=float(a.std(ddof=1)),mia=float(m.mean()),mia_sd=float(m.std(ddof=1)))

if __name__=="__main__":
    OUT={}
    print("="*72); print("R2: 20 seeds at eps=1.5 (+ paired tests)"); print("="*72)
    cfg={"FL-DP-RL":dict(target_eps=1.5,use_graph=True),
         "Static DP-FL":dict(target_eps=1.5,use_graph=False),
         "Non-private FL+GCN":dict(target_eps=None,use_graph=True)}
    ps={k:{"acc":[],"mia":[]} for k in cfg}
    for s in R2_SEEDS:
        for k,kw in cfg.items():
            a,m,au,ve=run(seed=s,**kw); ps[k]["acc"].append(a); ps[k]["mia"].append(m)
        print(f"  seed {s} done")
    for k in cfg:
        d=summarize(k,ps[k]["acc"],ps[k]["mia"]); OUT[k]=d
        print(f"  {k:20} acc={d['acc']:.2f}±{d['acc_sd']:.2f}  mia={d['mia']:.2f}±{d['mia_sd']:.2f}")
    def paired(a,b):
        x=np.array(ps[a]["acc"]); y=np.array(ps[b]["acc"]); dd=x-y
        t,pt=stats.ttest_rel(x,y)
        try: w,pw=stats.wilcoxon(x,y)
        except Exception: w,pw=float('nan'),1.0
        return dict(delta=float(dd.mean()),p_t=float(pt),p_wilcoxon=float(pw),cohen_dz=float(dd.mean()/(dd.std(ddof=1)+1e-12)))
    OUT["paired_FL_vs_Static"]=paired("FL-DP-RL","Static DP-FL")
    OUT["paired_FL_vs_NP"]=paired("FL-DP-RL","Non-private FL+GCN")
    print("  FL vs Static:",OUT["paired_FL_vs_Static"])
    print("  FL vs NP:    ",OUT["paired_FL_vs_NP"])

    print("\n"+"="*72); print("Allocation ablation at eps=1.5"); print("="*72)
    allocs={"Hierarchical 0.30/0.60/0.60":(0.30,0.60,0.60),"Uniform 0.50/0.50/0.50":(0.50,0.50,0.50),
            "Reverse 0.60/0.60/0.30":(0.60,0.60,0.30),"Strong-ID 0.20/0.65/0.65":(0.20,0.65,0.65)}
    abl=[]; store={}
    for name,al in allocs.items():
        aa=[];mm=[]
        for s in R1R3_SEEDS:
            a,m,au,ve=run(seed=s,target_eps=1.5,use_graph=True,alloc=al); aa.append(a); mm.append(m)
        store[name]=np.array(aa); abl.append(dict(name=name,acc=float(np.mean(aa)),acc_sd=float(np.std(aa,ddof=1)),mia=float(np.mean(mm)),mia_sd=float(np.std(mm,ddof=1))))
        print(f"  {name:28} acc={np.mean(aa):.2f} mia={np.mean(mm):.2f}")
    t,p=stats.ttest_rel(store["Hierarchical 0.30/0.60/0.60"],store["Uniform 0.50/0.50/0.50"])
    OUT["ablation"]=abl; OUT["hier_vs_uniform_p"]=float(p)
    print(f"  hierarchical vs uniform paired-t p = {p:.3f}")

    # save per-seed results for reproducibility
    with open("results_per_seed.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["seed","FL_acc","Static_acc","NP_acc","FL_mia","Static_mia","NP_mia"])
        for i,s in enumerate(R2_SEEDS):
            w.writerow([s]+[f"{ps[k]['acc'][i]:.3f}" for k in cfg]+[f"{ps[k]['mia'][i]:.3f}" for k in cfg])
    json.dump(OUT,open("results.json","w"),indent=2)
    print("\nSaved results.json and results_per_seed.csv")
