# единая запись знаков в искусственных примерах, как в проверенной разметке: python normtrain.py [файл.jsonl …]  (повторный запуск ничего не меняет; копия – spot_train/before_norm)
import sys,re,json,shutil,unicodedata,collections
from pathlib import Path
T=Path(__file__).resolve().parents[3]/'work/reading/spot_train'
L2R=dict(zip('AaBCcEeHKMOoPpTXxy','АаВСсЕеНКМОоРрТХху')); R2L={v:k for k,v in L2R.items()}
CH={'▪':'•','●':'•','■':'•','➢':'•','Ι':'I','Β':'B','˂':'<','˃':'>','⃰':'*','‐':'-','‑':'-','−':'–','─':'—'}
to=lambda s,m:''.join(m.get(c,c) for c in s)
def word(m):
    w=m[0]; la=[c for c in w if c.isascii()]; ru=[c for c in w if not c.isascii()]
    if not la or not ru: return w
    if all(c in L2R for c in la): return to(w,L2R)                 # «Cтабильная», «НЖT», «EОК» – русское слово
    return to(w,R2L) if all(c in R2L for c in ru) else w           # «IIaС», «НbА», «VASс» – латинское
def fix(t):
    t=unicodedata.normalize('NFC',t); t=''.join(CH.get(c,c) for c in t); t=t.replace('\xad','-')
    t=re.sub('[A-Za-zА-Яа-яЁё]+',word,t); t=re.sub(r'\bEOK\b','ЕОК',t); t=re.sub(r'(УУР:? ?[–-]? ?)([ABC])\b',lambda m:m[1]+to(m[2],L2R),t)
    t=re.sub(r'\b(I{1,3})([аб]?)( ?)([АВС])\b(?![а-яё])',lambda m:m[1]+{'а':'a','б':'b','':''}[m[2]]+m[3]+to(m[4],R2L),t)
    return re.sub(r'(?<![A-Za-z])AB(?= (?:узл|блокад|провод|соедин|тахи|ри-))','АВ',t)
if __name__=='__main__':
    B=T/'before_norm'; B.mkdir(exist_ok=True)
    for s in sys.argv[1:] or ['82','83','52','62','43','24','val_sup','val_grid','val_types']:
        f=T/f'{s}.jsonl'; D=[json.loads(x) for x in open(f,encoding='utf-8')]; n=0; W=collections.Counter()
        for p in D:
            for b in p['blocks']:
                for l in b:
                    u=fix(l[0])
                    if u!=l[0]:
                        n+=1; W[' | '.join(f'{x}→{y}' for x,y in zip(l[0].split(),u.split()) if x!=y and x not in '▪●')[:60]]+=1; l[0]=u
        if n:
            if not (B/f.name).exists(): shutil.copy2(f,B/f.name)
            f.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in D),encoding='utf-8')
        print(s,'строк изменено',n,[x for x in W.most_common(30) if x[0]])
