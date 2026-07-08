
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

DEFAULT_DIR=Path('outputs/evaluation')
DEFAULT_OUTPUT=Path('outputs/evaluation/experiments_comparison.csv')

def main():
    p=argparse.ArgumentParser(description='Comparer les expériences évaluées')
    p.add_argument('--summary-dir',type=Path,default=DEFAULT_DIR)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=p.parse_args()
    rows=[]
    for path in sorted(args.summary_dir.glob('*_evaluation_summary.json')):
        d=json.loads(path.read_text(encoding='utf-8'))
        rows.append({'experiment_name':d.get('experiment_name',path.stem),'num_cases':d.get('num_cases'),'exact_match_rate':d.get('exact_match_rate'),'micro_tp':d.get('micro',{}).get('tp'),'micro_fp':d.get('micro',{}).get('fp'),'micro_fn':d.get('micro',{}).get('fn'),'micro_precision':d.get('micro',{}).get('precision'),'micro_recall':d.get('micro',{}).get('recall'),'micro_f1':d.get('micro',{}).get('f1'),'macro_precision':d.get('macro_by_technique',{}).get('precision'),'macro_recall':d.get('macro_by_technique',{}).get('recall'),'macro_f1':d.get('macro_by_technique',{}).get('f1'),'source_file':str(path)})
    if not rows: raise FileNotFoundError(f'Aucun *_evaluation_summary.json trouvé dans {args.summary_dir}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False)
    print(f'OK : {len(rows)} expériences comparées')
    print(f'Sortie : {args.output}')
if __name__=='__main__': main()
