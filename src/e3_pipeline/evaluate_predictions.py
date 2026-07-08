
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict, List, Set
import pandas as pd

DEFAULT_PREDICTIONS=Path('outputs/predictions_zero_shot.jsonl')
DEFAULT_GROUND_TRUTH=Path('data/processed/ground_truth_attack_mapping.jsonl')
DEFAULT_OUTPUT_DIR=Path('outputs/evaluation')

def parse_ids(v: Any) -> List[str]:
    if v is None or str(v).strip().lower() in {'','nan','none'}: return []
    if isinstance(v,list): raw=v
    else:
        text=str(v)
        try:
            parsed=json.loads(text)
            raw=parsed if isinstance(parsed,list) else [text]
        except Exception:
            raw=text.replace(',', ';').replace('|',';').split(';')
    return sorted({str(x).strip().upper() for x in raw if str(x).strip()})

def read_jsonl(path: Path) -> List[Dict[str,Any]]:
    rows=[]
    with path.open('r',encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows

def load_id_map(path: Path, value_col: str) -> Dict[str,List[str]]:
    if not path.exists(): raise FileNotFoundError(f'Introuvable: {path}')
    if path.suffix.lower()=='.csv':
        df=pd.read_csv(path)
        return {str(r['incident_id']):parse_ids(r.get(value_col,'')) for _,r in df.iterrows()}
    rows=read_jsonl(path)
    return {str(r.get('incident_id','')):parse_ids(r.get(value_col,[])) for r in rows}

def div(a: float,b: float)->float: return float(a/b) if b else 0.0

def f1(p: float,r: float)->float: return div(2*p*r,p+r)

def evaluate(preds: Dict[str,List[str]], truth: Dict[str,List[str]], experiment_name: str) -> Dict[str,Any]:
    ids=sorted(set(preds)|set(truth))
    per_case=[]; tech_counts={}
    total_tp=total_fp=total_fn=exact=0
    for incident_id in ids:
        pset:Set[str]=set(preds.get(incident_id,[])); tset:Set[str]=set(truth.get(incident_id,[]))
        tp_s=pset&tset; fp_s=pset-tset; fn_s=tset-pset
        tp,fp,fn=len(tp_s),len(fp_s),len(fn_s)
        total_tp+=tp; total_fp+=fp; total_fn+=fn
        if pset==tset: exact+=1
        prec=div(tp,tp+fp); rec=div(tp,tp+fn); score=f1(prec,rec)
        per_case.append({'experiment_name':experiment_name,'incident_id':incident_id,'predicted_attack_ids':';'.join(sorted(pset)),'expert_attack_ids':';'.join(sorted(tset)),'true_positives':';'.join(sorted(tp_s)),'false_positives':';'.join(sorted(fp_s)),'false_negatives':';'.join(sorted(fn_s)),'tp_count':tp,'fp_count':fp,'fn_count':fn,'precision':round(prec,4),'recall':round(rec,4),'f1':round(score,4),'exact_match':pset==tset})
        for tech in sorted(pset|tset):
            tech_counts.setdefault(tech,{'tp':0,'fp':0,'fn':0})
            if tech in tp_s: tech_counts[tech]['tp']+=1
            elif tech in fp_s: tech_counts[tech]['fp']+=1
            elif tech in fn_s: tech_counts[tech]['fn']+=1
    per_tech=[]
    for tech,c in sorted(tech_counts.items()):
        prec=div(c['tp'],c['tp']+c['fp']); rec=div(c['tp'],c['tp']+c['fn']); score=f1(prec,rec)
        per_tech.append({'experiment_name':experiment_name,'attack_id':tech,'tp':c['tp'],'fp':c['fp'],'fn':c['fn'],'precision':round(prec,4),'recall':round(rec,4),'f1':round(score,4)})
    micro_p=div(total_tp,total_tp+total_fp); micro_r=div(total_tp,total_tp+total_fn); micro_f1=f1(micro_p,micro_r)
    macro_p=sum(x['precision'] for x in per_tech)/len(per_tech) if per_tech else 0
    macro_r=sum(x['recall'] for x in per_tech)/len(per_tech) if per_tech else 0
    macro_f=sum(x['f1'] for x in per_tech)/len(per_tech) if per_tech else 0
    summary={'experiment_name':experiment_name,'num_cases':len(ids),'exact_match_count':exact,'exact_match_rate':round(div(exact,len(ids)),4),'micro':{'tp':total_tp,'fp':total_fp,'fn':total_fn,'precision':round(micro_p,4),'recall':round(micro_r,4),'f1':round(micro_f1,4)},'macro_by_technique':{'precision':round(macro_p,4),'recall':round(macro_r,4),'f1':round(macro_f,4)}}
    return {'per_case':per_case,'per_technique':per_tech,'summary':summary}

def main():
    p=argparse.ArgumentParser(description='Évaluer prédictions vs expert')
    p.add_argument('--predictions',type=Path,default=DEFAULT_PREDICTIONS)
    p.add_argument('--ground-truth',type=Path,default=DEFAULT_GROUND_TRUTH)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--experiment-name',type=str,default='zero_shot')
    args=p.parse_args()
    preds=load_id_map(args.predictions,'predicted_attack_ids')
    truth=load_id_map(args.ground_truth,'expert_attack_ids')
    res=evaluate(preds,truth,args.experiment_name)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    per_case=args.output_dir/f'{args.experiment_name}_per_case_metrics.csv'
    per_tech=args.output_dir/f'{args.experiment_name}_per_technique_metrics.csv'
    summary=args.output_dir/f'{args.experiment_name}_evaluation_summary.json'
    pd.DataFrame(res['per_case']).to_csv(per_case,index=False)
    pd.DataFrame(res['per_technique']).to_csv(per_tech,index=False)
    summary.write_text(json.dumps(res['summary'],indent=2,ensure_ascii=False),encoding='utf-8')
    print('OK : évaluation terminée')
    print(f'Par cas       : {per_case}')
    print(f'Par technique : {per_tech}')
    print(f'Résumé        : {summary}')
    print('Résumé        :', json.dumps(res['summary'],ensure_ascii=False))
if __name__=='__main__': main()
