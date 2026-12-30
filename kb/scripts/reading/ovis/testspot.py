# проверка на 27 рисунках: python testspot.py paddle|ovis <добавка|нет> <имя> [prompt-файл]; ответы work/reading/spot_<имя>.json
import sys,json,time
import spotlib as S, torch, eval_five_steps as E
from PIL import Image
kind,lora,name=sys.argv[1:4]; q=open(sys.argv[4],encoding='utf-8').read().strip() if len(sys.argv)>4 else None; pr,m=S.load(kind)
if lora!='нет':
    from peft import PeftModel; m=PeftModel.from_pretrained(m,str(S.R/lora)).merge_and_unload().eval()
n={}
for b in json.load(open(S.R/'work/reading/books/blocks.json',encoding='utf-8')): n[b['book']+'|'+b['fig']]=n.get(b['book']+'|'+b['fig'],0)+1
P=sorted(E.pictures()[::3],key=lambda p:n[p[0]+'|'+p[1]]); O=S.R/f'work/reading/spot_{name}.json'; D=json.loads(O.read_text(encoding='utf-8')) if O.exists() else {}; P=[p for p in P if p[0]+'|'+p[1] not in D]; t0=time.time(); N=2
from transformers import StoppingCriteria
class Loop(StoppingCriteria):                      # одна и та же строка с теми же координатами в третий раз – модель зациклилась, дальше читать нечего
    def __init__(self,a): self.a=a; self.n=0; self.d=None
    def __call__(self,ids,z,**_):
        self.n+=1; self.d=torch.zeros(len(ids),dtype=torch.bool,device=ids.device) if self.d is None else self.d
        if self.n%64==0:
            for i,r in enumerate(ids[:,self.a:]):
                L=[v for v in pr.tokenizer.decode(r,skip_special_tokens=False).split('\n')[:-1] if len(v)>8 and any(c.isdigit() for c in v)]; self.d[i]|=len(L)>0 and max(map(L.count,set(L)))>=3
        return self.d
end={pr.tokenizer.pad_token_id,pr.tokenizer.eos_token_id}
for s in range(0,len(P),N):
    c=P[s:s+N]; t=time.time(); ims=[Image.open(p) for _,_,p in c]; x=S.inputs(kind,pr,ims,1536,q).to('cuda'); a=x['input_ids'].shape[1]
    with torch.inference_mode(): g=m.generate(**x,max_new_tokens=3200 if kind=='paddle' else 4500,do_sample=False,use_cache=True,stopping_criteria=[Loop(a)])
    for (b,i,_),r,im in zip(c,g[:,a:],ims):
        r=[v for v in r.tolist() if v not in end]; D[b+'|'+i]={'raw':pr.tokenizer.decode(r,skip_special_tokens=False),'tokens':len(r),'in':a,'sec':round((time.time()-t)/len(c),1),'size':im.size}
    O.write_text(json.dumps(D,ensure_ascii=False),encoding='utf-8'); print('рисунков',len(D),'ответы',[D[b+'|'+i]['tokens'] for b,i,_ in c],round(time.time()-t0),'с',flush=True)
print('ПРОВЕРКА ГОТОВА',name)
