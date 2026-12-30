import numpy as np
from sklearn.cross_decomposition import CCA
rng=np.random.default_rng(0); n=20000
a,b=rng.uniform(-1,1,n),rng.uniform(-1,1,n)
def lin(cx,cy):
    cx=(cx-cx.mean(0))/cx.std(0); cy=(cy-cy.mean(0))/cy.std(0)
    m=CCA(n_components=min(cx.shape[1],cy.shape[1],3)).fit(cx[:10000],cy[:10000]); A,B=m.transform(cx[10000:],cy[10000:])
    return np.round([np.corrcoef(A[:,i],B[:,i])[0,1] for i in range(A.shape[1])],3)
def roll(a,b,k=1.5):
    t=k*np.pi*(1+a); return t*np.cos(t),t*np.sin(t)
res={}
# X: scroll in a with b entering as radius scale & height wave (injective via combination); Y: polar view, a->radius, b->angle (<1 turn)
for nm,(cx,cy) in {
 "E: roll(a) + z=8b   | polar(b angle .95pi, a radius)": (np.stack([*roll(a,b),8*b],1), np.stack([(1+.6*a)*np.cos(.95*np.pi*b),(1+.6*a)*np.sin(.95*np.pi*b)],1)),
 "F: roll(a)*(1+.4b), z=cos-ish(b+) | polar": (np.stack([(1+.4*b)*roll(a,b)[0],(1+.4*b)*roll(a,b)[1],6*np.sin(.5*np.pi*b)],1), np.stack([(1+.6*a)*np.cos(.95*np.pi*b),(1+.6*a)*np.sin(.95*np.pi*b)],1)),
 "G: X rolls a, b = radius scale only | Y polar (a radius, b angle)": (np.stack([(1+.5*b)*roll(a,b)[0],(1+.5*b)*roll(a,b)[1]],1), np.stack([(1+.6*a)*np.cos(.95*np.pi*b),(1+.6*a)*np.sin(.95*np.pi*b)],1)),
 "H: X rolls a, b radius; Y folds a zigzag, b angle": (np.stack([(1+.5*b)*roll(a,b)[0],(1+.5*b)*roll(a,b)[1]],1), np.stack([np.cos(.95*np.pi*b)*(1+.6*np.sin(2.2*np.pi*a)),np.sin(.95*np.pi*b)*(1+.6*np.sin(2.2*np.pi*a)),np.cos(2.2*np.pi*a)],1)),
}.items(): print(nm, lin(cx,cy))
print("---")
x,y=roll(a,b)
Y=np.stack([(1+.6*a)*np.cos(.95*np.pi*b),(1+.6*a)*np.sin(.95*np.pi*b)],1)
print("I", lin(np.stack([(1+.5*b)*x,(1+.5*b)*y,3*a],1),Y))
print("J (add Y third dim = bowl of a)", lin(np.stack([(1+.5*b)*x,(1+.5*b)*y,3*a],1),np.c_[Y,.5*np.cos(2.2*np.pi*a)]))
