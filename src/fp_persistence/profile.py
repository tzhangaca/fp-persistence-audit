"""Event-level, exact conditional burden audit for mature binary labels."""
import numpy as np
import pandas as pd
from .exact import exact_expectations

def audit_profile(events, *, flag_columns, context_columns=(), exposure_edges=(2,5,20)):
    """Audit named precomputed binary decisions at their actual operating points.

    Required columns: event_id, entity_id, timestamp, label (1=fraud),
    and each flag column. Context columns must be supplied by the caller;
    all are conditioned jointly. Only legitimate events enter the null.
    Exposure uses window-wide legitimate opportunities, for retrospective
    auditing only. All input events must have mature labels; this function
    cannot establish maturity. Outputs contain aggregate counts only.
    """
    if isinstance(flag_columns,str) or not flag_columns:
        raise ValueError("flag_columns must be a nonempty sequence")
    if isinstance(context_columns,str): raise ValueError("context_columns must be a sequence")
    flags=list(flag_columns); contexts=list(context_columns)
    if len(set(flags))!=len(flags) or len(set(contexts))!=len(contexts):
        raise ValueError("duplicate columns")
    required=list(dict.fromkeys(['event_id','entity_id','timestamp','label']+flags+contexts))
    if not events.columns.is_unique or not set(required)<=set(events.columns):
        raise ValueError("missing or duplicate required columns")
    d=events[required].copy()
    if d.empty or d.isna().any().any() or not d.event_id.is_unique:
        raise ValueError("nonempty complete input and unique event_id required")
    # Validate explicitly; context construction and timezone choice are caller responsibilities.
    # Datetime columns are kept; strings may mix ISO 8601 forms (date only, time,
    # 'Z' or offsets); naive values are read as UTC. Numeric epochs are rejected
    # because their unit is ambiguous.
    ts=d.timestamp
    if pd.api.types.is_datetime64_any_dtype(ts):
        d['timestamp']=pd.to_datetime(ts,utc=True)
    elif pd.api.types.is_numeric_dtype(ts) or pd.api.types.is_bool_dtype(ts):
        raise ValueError("timestamp must contain ISO 8601 strings or datetime values")
    else:
        try: d['timestamp']=pd.to_datetime(ts,utc=True,format='ISO8601')
        except (ValueError,TypeError) as exc: raise ValueError("timestamp must contain valid ISO 8601 values") from exc
    if d.timestamp.isna().any(): raise ValueError("invalid timestamps")
    for c in ['label']+flags:
        if not d[c].isin([0,1]).all(): raise ValueError(f"{c} must contain numeric binary values")
    edges=np.asarray(exposure_edges)
    if edges.ndim!=1 or (len(edges) and (edges.dtype.kind not in 'iu' or edges[0]<2 or np.any(np.diff(edges)<=0))): 
        raise ValueError("exposure_edges must be increasing integers >=2")
    legit=d.loc[d.label==0]
    if legit.empty: raise ValueError("at least one legitimate event is required")
    e=pd.factorize(legit.entity_id,sort=False)[0]; n=np.bincount(e)
    g=np.searchsorted(edges,n,side='right')
    context=pd.factorize(pd.MultiIndex.from_frame(legit[contexts]),sort=False)[0] if contexts else np.zeros(len(e),int)
    within=pd.factorize(pd.MultiIndex.from_arrays([context,g[e]]),sort=False)[0]
    output=[]
    for col in flags:
        f=legit[col].to_numpy(dtype=int); k=np.bincount(e,weights=f)
        totals=dict(events=len(d),flags=int(d[col].sum()),tp=int(d.loc[d.label==1,col].sum()),fp=int(f.sum()))
        for scheme,st in [('context_whole',context),('context_by_exposure',within)]:
            a=exact_expectations(e,st,f)
            for group in [-1,*range(len(edges)+1)]:
                mask=np.ones(len(n),bool) if group==-1 else g==group
                if not mask.any(): continue
                sel=mask[e]&(f==1); q=k[mask]
                obs=dict(reach=float((q>0).sum()),U2=float((q>=2).sum()),E=float(np.maximum(q-1,0).sum()),pairs=float((q*(q-1)/2).sum()))
                row=dict(decision=col,scheme=scheme,exposure_group='all' if group==-1 else str(group),entities=int(mask.sum()),legitimate_opportunities=int(n[mask].sum()),cohort_fp=int(q.sum()),**totals)
                for metric,v in obs.items():
                    expected=float(a[metric][mask].sum()); row[metric]=v
                    row['expected_'+metric]=expected
                    row['excess_'+metric]=v-expected
                    # The expectation is exactly 0 only for a structural zero (no allocation can
                    # produce the event); the observed value is then 0 too and the ratio is 0/0.
                    # Small positive expectations keep their ratio, however large.
                    if expected==0 and v>0: raise RuntimeError("observed count outside the reference support")
                    row['ratio_'+metric]=v/expected if expected>0 else None
                row['movable_flag_fraction']=float(a['movable'][sel].mean()) if sel.any() else None
                output.append(row)
    return pd.DataFrame(output)
