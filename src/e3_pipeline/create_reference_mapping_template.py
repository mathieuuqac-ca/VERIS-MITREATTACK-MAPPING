
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import pandas as pd

DEFAULT_INPUT=Path('data/processed/incidents_clean.jsonl')
DEFAULT_OUTPUT=Path('data/processed/reference_veris_attack_mapping_template.csv')

def read_jsonl(path: Path, limit: Optional[int]=None) -> List[Dict[str,Any]]:
    rows=[]
    with path.open('r',encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
            if limit is not None and len(rows)>=limit: break
    return rows

def ensure_list(v: Any) -> List[str]:
    if v is None: return []
    if isinstance(v,list): return [str(x) for x in v]
    if isinstance(v,str):
        try:
            parsed=json.loads(v)
            if isinstance(parsed,list): return [str(x) for x in parsed]
        except Exception: pass
        return [v]
    return [str(v)]

def main():
    p=argparse.ArgumentParser(description='Créer un template de mapping VERIS -> ATT&CK')
    p.add_argument('--input',type=Path,default=DEFAULT_INPUT)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--limit',type=int,default=None)
    args=p.parse_args()
    incidents=read_jsonl(args.input,args.limit)
    fields:Set[str]=set()
    for inc in incidents:
        for col in ['veris_actor','veris_action','veris_asset','veris_attribute']:
            fields.update(ensure_list(inc.get(col)))
    rows=[{'veris_field':f,'attack_ids':'','mapping_confidence':'','notes':''} for f in sorted(fields) if f]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False)
    print(f'OK : {len(rows)} champs VERIS exportés')
    print(f'Template : {args.output}')
if __name__=='__main__': main()
