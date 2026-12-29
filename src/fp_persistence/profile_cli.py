"""Run the aggregate profile audit locally from CSV and JSON configuration."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from .profile import audit_profile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('events',type=Path);p.add_argument('config',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    config=json.loads(a.config.read_text())
    if not set(config)<= {'flag_columns','context_columns','exposure_edges'}:
        raise ValueError('Unrecognized config key')
    d=pd.read_csv(a.events,dtype={'event_id':'string','entity_id':'string'})
    r=audit_profile(d,**config)
    a.output.mkdir(parents=True,exist_ok=False)
    r.to_csv(a.output/'profile.csv',index=False)
    manifest={'config':config,'input_sha256':hashlib.sha256(a.events.read_bytes()).hexdigest(),
              'rows':len(d),'scope':'retrospective model flags; labels and linkage supplied by user; no operational outcomes inferred',
              'ratio_note':'blank only where the expected count is a structural zero (then the observed count is also zero); small positive expectations can give very large ratios; movability blank if no flags'}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    body=r[['decision','scheme','exposure_group','entities','cohort_fp','U2','expected_U2','pairs','expected_pairs','ratio_pairs','movable_flag_fraction']].to_html(index=False,escape=True,float_format=lambda x:f'{x:.6g}',na_rep='undefined')
    (a.output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>PERSIST profile</title><style>body{font:15px system-ui;margin:32px}table{border-collapse:collapse}th,td{padding:8px;border:1px solid #ddd}th{background:#f0f3f6}</style><h1>PERSIST aggregate profile</h1><p>Retrospective flags on supplied mature labels. Conditional point expectations; not a causal effect or hypothesis test. Inspect movability before interpreting excess. Groups are zero-based indices of configured exposure intervals. Totals in CSV repeat across cohort rows. Keep sparse aggregate outputs private.</p>'+body,encoding='utf-8')

if __name__=='__main__':main()
