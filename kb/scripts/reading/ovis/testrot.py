# повёрнутые надписи: 8 рисунков, где они есть (из обучения эти надписи были убраны); python testrot.py paddle|ovis <добавка> <имя>
import sys,json,time
import spotlib as S, torch
from pathlib import Path
from PIL import Image
kind,lora,name=sys.argv[1:4]; I=json.loads((S.R/'work/reading/lines_ds/index2.json').read_text(encoding='utf-8')); W=['гипертония 2024 РКО_p188_img01','ST РКО 2024_p199_img01','ST РКО 2024_p206_img01','гипертония 2024 РКО_p212_img01','обмена 2023 РКО_p099_img01','обмена 2023 РКО_p099_img02','p171_03','SCORE2_p056_r1_h1']; L=[]
for w in W:
    for d in I:
        if not d['test'] and w in Path(d['file']).name and any(b.get('rot') for b in d['blocks']): L.append(d['file'])
print('рисунков',len(L),[Path(f).name for f in L],flush=True); pr,m=S.load(kind); from peft import PeftModel; m=PeftModel.from_pretrained(m,str(S.R/lora)).merge_and_unload().eval(); D={}; t0=time.time(); end={pr.tokenizer.pad_token_id,pr.tokenizer.eos_token_id}
from transformers import StoppingCriteria
class Loop(StoppingCriteria):
    def __init__(s,a): s.a=a; s.n=0; s.x=False
    def __call__(s,ids,z,**_):
        s.n+=1
        if s.n%64==0: q=[v for v in pr.tokenizer.decode(ids[0,s.a:],skip_special_tokens=False).split('\n')[:-1] if len(v)>8]; s.x=bool(q) and max(map(q.count,set(q)))>=3
        return torch.full((len(ids),),s.x,device=ids.device)
for f in L:
    im=Image.open(f).convert('RGB'); x=S.inputs(kind,pr,[im],1536).to('cuda'); a=x['input_ids'].shape[1]
    with torch.inference_mode(): g=m.generate(**x,max_new_tokens=3200 if kind=='paddle' else 4500,do_sample=False,use_cache=True,stopping_criteria=[Loop(a)])
    r=[v for v in g[0,a:].tolist() if v not in end]; D[f]={'raw':pr.tokenizer.decode(r,skip_special_tokens=False),'tokens':len(r),'size':im.size}; (S.R/f'work/reading/rot_{name}.json').write_text(json.dumps(D,ensure_ascii=False),encoding='utf-8'); print(Path(f).name[-22:],len(r),round(time.time()-t0),'с',flush=True)
print('ПОВЁРНУТЫЕ ГОТОВО',name)
