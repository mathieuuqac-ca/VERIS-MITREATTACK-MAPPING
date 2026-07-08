
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import pandas as pd

DEFAULT_INCIDENTS=Path('data/processed/incidents_clean.jsonl')
DEFAULT_OUTPUT=Path('data/processed/ground_truth_attack_mapping.jsonl')

def parse_ids(v: Any) -> List[str]:
    if v is None or str(v).strip().lower() in {'','nan','none'}: return []
    if isinstance(v,list): raw=v
    else: raw=str(v).replace(',', ';').replace('|',';').split(';')
    return sorted({str(x).strip().upper() for x in raw if str(x).strip()})

def read_jsonl(path: Path, limit: Optional[int]=None) -> List[Dict[str,Any]]:
    rows=[]
    with path.open('r',encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
            if limit is not None and len(rows)>=limit: break
    return rows

def write_jsonl(path: Path, rows: List[Dict[str,Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')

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

def from_incident_template(template: Path, output: Path):
    df=pd.read_csv(template)
    if 'incident_id' not in df.columns or 'expert_attack_ids' not in df.columns:
        raise ValueError('Le CSV doit contenir incident_id et expert_attack_ids')
    rows=[]
    for _,r in df.iterrows():
        rows.append({'incident_id':str(r['incident_id']),'expert_attack_ids':parse_ids(r.get('expert_attack_ids','')),'source':'incident_template','matched_reference_rules':[]})
    write_jsonl(output,rows)
    print(f'OK : vérité terrain créée : {output} ({len(rows)} incidents)')

def from_reference_mapping(incidents_path: Path, mapping_path: Path, output: Path, limit: Optional[int]):
    incidents=read_jsonl(incidents_path,limit)
    df=pd.read_csv(mapping_path)
    mapping={}
    for _,r in df.iterrows():
        f=str(r.get('veris_field','')).strip(); ids=parse_ids(r.get('attack_ids',''))
        if f and ids: mapping[f]=ids
    out=[]
    for inc in incidents:
        fields:Set[str]=set()
        for col in ['veris_actor','veris_action','veris_asset','veris_attribute']:
            fields.update(ensure_list(inc.get(col)))
        expert:Set[str]=set(); matched=[]
        for f in fields:
            if f in mapping:
                expert.update(mapping[f]); matched.append({'veris_field':f,'attack_ids':mapping[f]})
        out.append({'incident_id':inc.get('incident_id',''),'expert_attack_ids':sorted(expert),'source':'reference_veris_attack_mapping','matched_reference_rules':matched})
    write_jsonl(output,out)
    print(f'OK : vérité terrain créée depuis mapping : {output} ({len(out)} incidents)')
    print(f'Règles de mapping remplies : {len(mapping)}')

def main():
    p=argparse.ArgumentParser(description='Construire ground_truth_attack_mapping.jsonl')
    p.add_argument('--incidents',type=Path,default=DEFAULT_INCIDENTS)
    p.add_argument('--incident-template',type=Path,default=None)
    p.add_argument('--reference-mapping',type=Path,default=None)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--limit',type=int,default=None)
    args=p.parse_args()
    if args.incident_template: from_incident_template(args.incident_template,args.output)
    elif args.reference_mapping: from_reference_mapping(args.incidents,args.reference_mapping,args.output,args.limit)
    else: raise ValueError('Fournir --incident-template ou --reference-mapping')
if __name__=='__main__': main()
