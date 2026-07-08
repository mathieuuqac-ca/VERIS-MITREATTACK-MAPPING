
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

DEFAULT_INPUT = Path('data/processed/incidents_clean.jsonl')
DEFAULT_OUTPUT = Path('data/processed/ground_truth_attack_mapping_template.csv')

def read_jsonl(path: Path, limit: Optional[int]=None) -> List[Dict[str, Any]]:
    rows=[]
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit: break
    return rows

def short(text: str, n: int=450) -> str:
    return ' '.join(str(text or '').split())[:n]

def main() -> None:
    p=argparse.ArgumentParser(description='Créer un template de vérité terrain incident -> ATT&CK')
    p.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--limit', type=int, default=None)
    args=p.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f'Introuvable: {args.input}. Lancez d’abord ingest_vcdb.')
    incidents=read_jsonl(args.input,args.limit)
    rows=[]
    for inc in incidents:
        rows.append({
            'incident_id': inc.get('incident_id',''),
            'incident_text': short(inc.get('incident_text','')),
            'veris_actor': json.dumps(inc.get('veris_actor',[]), ensure_ascii=False),
            'veris_action': json.dumps(inc.get('veris_action',[]), ensure_ascii=False),
            'veris_asset': json.dumps(inc.get('veris_asset',[]), ensure_ascii=False),
            'veris_attribute': json.dumps(inc.get('veris_attribute',[]), ensure_ascii=False),
            'expert_attack_ids':'',
            'notes':''
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False)
    print(f'OK : template créé avec {len(rows)} incidents')
    print(f'À remplir : {args.output}')
    print('Remplir expert_attack_ids avec des IDs séparés par ; ex: T1566;T1078')
if __name__ == '__main__': main()
