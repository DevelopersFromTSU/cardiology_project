# обучение «найти и прочитать строки»: python trspot.py paddle|ovis --hours 3 --out <папка> --seeds 21 22 ... [--start папка] [--probe минут]
import argparse,json,math,random,time,sys
from concurrent.futures import ThreadPoolExecutor
import spotlib as S, torch, torch.utils.checkpoint
from PIL import Image
from peft import LoraConfig,PeftModel,get_peft_model
ap=argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('--hours',type=float,default=3); ap.add_argument('--out',required=True); ap.add_argument('--seeds',nargs='+',required=True); ap.add_argument('--start',default=''); ap.add_argument('--lr',type=float,default=2e-4); ap.add_argument('--acc',type=int,default=4); ap.add_argument('--rank',type=int,default=32); ap.add_argument('--maxans',type=int,default=1700); ap.add_argument('--check',type=int,default=60); ap.add_argument('--val',default='val'); a=ap.parse_args()
torch.cuda.set_per_process_memory_fraction(.92); random.seed(0); torch.manual_seed(0); B=S.R/'work/reading/spot_train'; rdj=lambda f:[json.loads(l) for l in open(B/f,encoding='utf-8')]; D=[x for z in a.seeds for x in rdj(f'{z}.jsonl')]; val=rdj(a.val+'.jsonl'); pr,m=S.load(a.kind); tk=pr.tokenizer; vis=('visual','vision','lm_head','mtp'); end=[tk.eos_token_id]
import re
NUM=re.compile(r'^\d+(?:[.,]\d)?(?: \d+(?:[.,]\d)?)+$')
def rows(x):                                       # сетка чисел: каждый ряд отдельно, тогда порядок чтения простой – ряд за рядом слева направо
    x['blocks']=[c for b in x['blocks'] for c in ([[l] for l in b] if len(b)>1 and all(NUM.match(t) for t,_ in b) else [b])]; return x
D=list(map(rows,D)); val=list(map(rows,val))
def enc(x,tokens=1536):
    im=Image.open(B/x['file']).convert('RGB'); y=torch.tensor([tk(S.target(a.kind,x['blocks'],*x['size']),add_special_tokens=False)['input_ids']+end])
    if y.shape[1]>a.maxans: return None
    tokens=max(800,min(tokens,4600-y.shape[1]))      # длинный ответ – картинка мельче, иначе не помещается в 4 ГБ
    q=S.inputs(a.kind,pr,[im],tokens); n=q['input_ids'].shape; o={}
    for k,v in q.items(): o[k]=torch.cat([v,y if k=='input_ids' else torch.full_like(y,1 if k=='attention_mask' else 0).to(v.dtype)],1) if v.dim()==2 and v.shape==n else v
    return o,y[0],n[1]
def loss(e,core):
    o,y,n=e
    with torch.autocast('cuda',dtype=torch.bfloat16): h=core.model(**{k:v.to('cuda') for k,v in o.items()},use_cache=False).last_hidden_state[0,n-1:-1]
    y=y.to('cuda'); f=lambda h,y:torch.nn.functional.cross_entropy(core.lm_head(h).float(),y,reduction='sum')      # по частям: ответ на 1700 знаков иначе занимает лишние сотни МБ
    with torch.autocast('cuda',dtype=torch.bfloat16): return sum(torch.utils.checkpoint.checkpoint(f,h[i:i+256],y[i:i+256],use_reentrant=False) if torch.is_grad_enabled() else f(h[i:i+256],y[i:i+256]) for i in range(0,len(y),256))/len(y)
V=[e for e in map(enc,val) if e]; print('примеров',len(D),'контрольных',len(V),'вход/ответ',[(e[2],len(e[1])) for e in V[:6]],flush=True)
@torch.no_grad()
def check(core): r=[loss(e,core).item() for e in V]; torch.cuda.empty_cache(); return sum(r)/len(r)
print('до обучения, контрольная ошибка',round(check(m),4),flush=True)
if a.start: m=PeftModel.from_pretrained(m,str(S.R/a.start),is_trainable=True); m.eval(); print('начинаем с',a.start,'контрольная ошибка',round(check(m.base_model.model),4),flush=True)
else:
    nm=sorted({n.split('.')[-1] for n,x in m.named_modules() if isinstance(x,torch.nn.Linear) and not any(v in n for v in vis)}); m=get_peft_model(m,LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=.05,target_modules=r'^(?!.*(visual|vision|mtp)).*\.('+'|'.join(nm)+')$'))
m.config.use_cache=False; m.enable_input_require_grads(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); m.train(); P=[p for p in m.parameters() if p.requires_grad]
for p in P: p.data=p.data.float()
print('учится параметров, млн',round(sum(p.numel() for p in P)/1e6,1),flush=True); core=m.base_model.model; opt=torch.optim.AdamW(P,lr=a.lr,weight_decay=.01); ex=ThreadPoolExecutor(3); Q=[]; od=[]; seen=step=oom=skip=0; run=[]; best=9; t0=time.time(); tc=t0; T=a.hours*3600; rt=random.Random(7)
def nxt():
    global od,skip
    while True:
        while len(Q)<8:
            if not od: od=random.sample(D,len(D))
            Q.append(ex.submit(enc,od.pop(),rt.choice([900,1200,1536])))
        e=Q.pop(0).result()
        if e: return e
        skip+=1
while time.time()-t0<T:
    f=(time.time()-t0)/T
    for g in opt.param_groups: g['lr']=a.lr*min(1,(step+1)/30)*(.03+.97*.5*(1+math.cos(math.pi*min(1,f))))
    for _ in range(a.acc):
        try: l=loss(nxt(),core)/a.acc; l.backward(); run.append(l.item()*a.acc); seen+=1
        except torch.OutOfMemoryError: l=None; oom+=1; torch.cuda.empty_cache()
    torch.nn.utils.clip_grad_norm_(P,1.); opt.step(); opt.zero_grad(set_to_none=True); step+=1
    if step%(25 if T>900 else 4)==0: print(f'примеров {seen}, {(time.time()-t0)/60:.0f} мин, ошибка {sum(run)/len(run):.3f}, память {torch.cuda.max_memory_allocated()//2**20} МБ, не поместилось {oom}, длинных пропущено {skip}',flush=True); run=[]
    if step%a.check==0:
        m.eval(); v=check(core); m.train(); m.save_pretrained(S.R/a.out/'last')
        if v<best: best=v; m.save_pretrained(S.R/a.out)
        print(f'   КОНТРОЛЬ {v:.4f} (лучшая {best:.4f}) на {(time.time()-t0)/60:.0f} мин',flush=True)
m.eval(); v=check(core); m.save_pretrained(S.R/a.out/'last')
if v<best: best=v; m.save_pretrained(S.R/a.out)
print(f'ОБУЧЕНИЕ ГОТОВО примеров {seen}, не поместилось {oom}, память {torch.cuda.max_memory_allocated()//2**20} МБ, контроль {v:.4f}, лучшая {best:.4f}',flush=True)
