import itertools
import numpy as np
import pandas as pd
import pytest
from fp_persistence.exact import exact_expectations
from fp_persistence.profile import audit_profile

@pytest.mark.parametrize('e,s,f',[
 ([0,0,1,1,2],[0,1,0,1,1],[1,0,0,1,0]),
 ([0,0,1,1],[0,0,0,1],[1,1,1,0]),
 ([0,0,1],[0,0,1],[0,0,0]),
 ([0,0,0,1,1],[0,0,1,0,1],[1,0,1,0,1]),
])
def test_exhaustive(e,s,f):
 e,s,f=map(np.array,(e,s,f)); n=e.max()+1
 options=[]
 for j in np.unique(s):
  idx=np.flatnonzero(s==j); options.append(list(itertools.combinations(idx,int(f[idx].sum()))))
 observations=[]
 for draw in itertools.product(*options):
  q=np.bincount(e[np.array(sum(draw,()),dtype=int)],minlength=n)
  observations.append(np.array([q>0,q>=2,np.maximum(q-1,0),q*(q-1)/2]))
 expected=np.mean(observations,axis=0); a=exact_expectations(e,s,f)
 for i,key in enumerate(['reach','U2','E','pairs']): np.testing.assert_allclose(a[key],expected[i],atol=1e-12)

def test_profile_and_invalid():
 d=pd.DataFrame(dict(event_id=range(5),entity_id=['a','a','b','b','a'],timestamp=['2026-01-01']*5,label=[0,0,0,0,1],x=[1,1,0,0,1],y=[1,0,0,0,0]))
 r=audit_profile(d,flag_columns=['x','y'])
 row=r[(r.decision=='x')&(r.exposure_group=='all')&(r.scheme=='context_whole')].iloc[0]
 assert row.fp==2 and row.tp==1 and row.U2==1
 assert r[(r.decision=='y')&(r.exposure_group=='all')].fp.eq(1).all()
 with pytest.raises(ValueError): audit_profile(d.assign(event_id=1),flag_columns=['x'])
 with pytest.raises(ValueError): audit_profile(d.assign(label=np.nan),flag_columns=['x'])
