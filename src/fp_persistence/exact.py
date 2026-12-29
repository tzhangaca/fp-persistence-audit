"""Exact expectations under independent, fixed-count, within-stratum randomization.

For entity i and stratum s, with M_s events of which K_s are flagged and m_is of
the entity's events, the entity's flag count is hypergeometric(M_s, K_s, m_is),
independently across strata. Probabilities are evaluated without differences of
large log-gamma values, which lose absolute accuracy of order eps * M log M:

    p0 = C(M-K, m) / C(M, m) = prod_{t<k} (1 - B / (M - t)),  k = min(m, K),
         B = K if m <= K else m  (each factor via log1p);
    p1 = (m K / M) * p0(M-1, K-1, m-1).
"""
import numpy as np
import pandas as pd


def _log_p0(a, b, m):
    """log P(no flag) for hypergeometric(a, b, m); -inf exactly when m > a - b."""
    zero = m > a - b
    k = np.where(zero, 0, np.minimum(m, b))
    B = np.where(m <= b, b, m).astype(float)
    idx = np.repeat(np.arange(len(k)), k)
    t = np.arange(idx.size) - np.repeat(np.cumsum(k) - k, k)
    # Every factor lies in (0, 1]: for m <= a - b, M - t > B over the product range.
    out = np.bincount(idx, weights=np.log1p(-B[idx] / (a[idx] - t)), minlength=len(k)).astype(float)
    out[zero] = -np.inf
    return out


def exact_expectations(entity,stratum,flag):
    """Return per-entity reach, U2, excess-count and pair expectations.

    Inputs are nonnegative, contiguous integer entity and stratum codes,
    and binary flags on eligible legitimate events. Entities absent from
    the supplied population are intentionally excluded.
    """
    e,s,f=map(np.asarray,(entity,stratum,flag))
    if e.ndim!=1 or s.shape!=e.shape or f.shape!=e.shape or not len(e):
        raise ValueError("nonempty equal-length one-dimensional arrays required")
    for a in (e,s):
        if a.dtype.kind not in "iu" or a.min()!=0 or len(np.unique(a))!=int(a.max())+1:
            raise ValueError("entity and stratum codes must be contiguous integers")
    if not np.isin(f,[0,1]).all(): raise ValueError("flags must be binary")
    N,S=int(e.max())+1,int(s.max())+1
    M=np.bincount(s); K=np.bincount(s,weights=f).astype(np.int64)
    keys,m=np.unique(np.column_stack([e,s]),axis=0,return_counts=True)
    i,j=keys.T; a,b=M[j].astype(np.int64),K[j]; m=m.astype(np.int64)
    l0=_log_p0(a,b,m)
    l1=np.full(len(m),-np.inf)
    pos=b>0
    l1[pos]=np.log(m[pos]*b[pos]/a[pos])+_log_p0(a[pos]-1,b[pos]-1,m[pos]-1)
    zero=~np.isfinite(l0)
    nz=np.bincount(i,weights=zero,minlength=N)
    L=np.bincount(i,weights=np.where(zero,0,l0),minlength=N)   # log of P0 over strata with p0 > 0
    notP0=-np.expm1(L)                                         # 1 - prod p0, without cancellation
    mu=m*b/a
    means=np.bincount(i,weights=mu,minlength=N)
    # nz == 0: P1 = P0 * sum_s p1_s / p0_s;  U2 = (1 - P0) - P1;  E = E[X] - (1 - P0).
    ok=(~zero)&(nz[i]==0)
    P1=np.bincount(i[ok],weights=np.exp(np.minimum(L[i[ok]]+l1[ok]-l0[ok],0)),minlength=N)
    reach=np.where(nz==0,notP0,1.)
    u2=np.where(nz==0,notP0-P1,1.)
    # nz == 1 (one stratum z with p0_z = 0): P(X >= 2) = (1 - p1_z) + p1_z * (1 - P0_rest).
    one=zero&(nz[i]==1)
    p1z=np.bincount(i[one],weights=np.exp(l1[one]),minlength=N)
    u2=np.where(nz==1,(1-p1z)+p1z*notP0,u2)
    # nz >= 1: E = E[X] - 1; take the 1 from the first certain stratum, (m K - M) / M exactly.
    zi=np.flatnonzero(zero); first=zi[np.unique(i[zi],return_index=True)[1]]
    w=mu.copy(); w[first]=(m[first]*b[first]-a[first])/a[first]
    E=np.where(nz==0,means-reach,np.bincount(i,weights=w,minlength=N))
    # E[C(X,2)] = sum_{s<t} mu_s mu_t + sum_s C(m,2) K(K-1)/(M(M-1)); the cross term uses
    # within-entity exclusive prefix sums of positive terms instead of ((sum mu)^2 - sum mu^2)/2.
    before=pd.Series(mu).groupby(i).cumsum().groupby(i).shift(fill_value=0.).to_numpy()
    joint=b*(b-1.)/np.maximum(a*(a-1.),1)
    pairs=np.bincount(i,weights=mu*before+m*(m-1.)/2*joint,minlength=N)
    # Rounding can leave values a few ulps outside [0, 1] (or below 0); this is not a threshold.
    reach=np.clip(reach,0,1); u2=np.clip(u2,0,1); E=np.maximum(E,0); pairs=np.maximum(pairs,0)
    # An entity can receive at most c_i = sum_s min(m_is, K_s) flags. reach = 0 iff c_i = 0, and
    # U2 = E = pairs = 0 iff c_i < 2; these structural zeros are set exactly. Every other
    # expectation is strictly positive.
    cap=np.bincount(i,weights=np.minimum(m,b),minlength=N)
    reach[cap<1]=0.; u2[cap<2]=0.; E[cap<2]=0.; pairs[cap<2]=0.
    return dict(reach=reach,U2=u2,E=E,pairs=pairs,
                movable=(K[s]>0)&(K[s]<M[s]))
