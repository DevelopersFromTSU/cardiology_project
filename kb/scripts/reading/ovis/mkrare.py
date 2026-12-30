# редкое в обучении: классы IIa/IIb поровну, шаги «I. II. III.», сокращения и препараты из текста 10 книг, дозы с широким пробелом, «Цит. по …», вертикальные надписи, матрицы, обрезанные сверху
#   python mkrare.py <зерно> <сколько> ; строки проверочных рисунков не используются (отсев по тексту)
import sys,json,re,random,collections,math
import mktypes as T, mkflow as F, mkgrid as Q, mktrain as mk, mklines as ml, normtrain as N, spotlib as S, eval_five_steps as E, text_repair as tr
from PIL import Image,ImageDraw
put,left,ft=T.put,T.left,T.ft; R=S.R/'work/reading'
def st(x): return x if isinstance(x,str) else ' '.join(map(st,x.values() if isinstance(x,dict) else x))
BK=st(json.loads((R/'books_text.json').read_text(encoding='utf-8'))); TR=' '.join(l[0] for z in ('101','102','103','104','82','83','52','62','43','24') for x in open(N.T/f'{z}.jsonl',encoding='utf-8') for b in json.loads(x)['blocks'] for l in b)
ab=lambda t:collections.Counter(re.findall(r'(?<![А-Яа-яA-Za-z])[А-Я]{2,6}(?![А-Яа-яA-Za-z])',t)); wd=lambda t:collections.Counter(re.findall(r'[а-яё]{6,}',t.lower())); A0,A1,W0,W1=ab(BK),ab(TR),wd(BK),wd(TR)
AB={w:n**.5/(1+A1[w]/12) for w,n in A0.items() if n>=12 and w not in ('АВС','РКО','ЕОК','РФ','МЗ','ФЗ','УУР','УДД','МКБ','АТХ','ДА','НЕТ','ИЛИ','НЕ','НА','ПРИ','ДЛЯ','ОРАКУЛ')}; M=sum(AB.values()); AB.update({w:M*.045 for w in ('ББ','ААТ','ААП','ЧЖС','ЧСС','ДАТ','БРА','БАБ')})     # похожие друг на друга и редкие – чаще остальных
BAD=re.compile('кардио|дефибр|камерн|покрыт|эндокард|томограф|полимер|стандартн|совместим|рассасыв|кислот|логическ|сульфит|гидробром|вещест|раствор|препарат|диэтил|мальтоз|декстроз|экран|сохран|избран|мембран|собран|выбран|трансмембр|^ран|адапт|артери|бивентр|клапан|кровотеч|имплантир|натрия|протез|регистратор|сердца|^средств|стент|двустворч|эвелокумаб|хлорид$|хлорида$|сульфат|динитрат|устран|распростр|терап|скрипт|суран|отобран|абатср')
DR={w:1/(1+W1[w]) for w in {w.lower() for w in re.findall(r'([А-Яа-яё]{6,})\*\*',BK)}|{w for w in W0 if re.search(r'(маб|ксабан|гатран|сартан|прил|олол|дипин|статин|флозин|глутид|зосин|пафенон|дарон|тиазид|памид|парин|грелор|грел|глиптин|теплаз|тиазем|памил|лактон|ренон|семид|дигоксин|инклисиран|зетимиб|фарин|флекаинид|этацизин)(а|у|ом|е|ы|ов|ами)?$',w)} if (W0[w]>=3 or 'маб' in w or W0[w]>=2 and w.endswith(('ран','бан','ол','ин','ил'))) and not BAD.search(w)}
TEST={tr.bare(t) for n in ('ovis4','ovis45') for v in json.loads((R/f'spot_{n}.json').read_text(encoding='utf-8')).values() for b in S.parse('ovis',v['raw'],*v['size']) for t,_ in b}|{tr.bare(g['text']) for X in E.GOLD.values() for g in X}|{tr.bare(l[0]) for p in map(json.loads,open(N.T/'val.jsonl',encoding='utf-8')) for b in p['blocks'] for l in b}
pick=lambda r,D:r.choices(list(D),list(D.values()))[0]; cap=lambda t:t[:1].upper()+t[1:]
def cls(r): c=r.choices(['I','IIa','IIb','III'],[2,5,5,1])[0]; l=r.choice('ABC'); return r.choice([f'{c} {l}']*4+[f'{c}{l}',f'{c}, {l}',f'({c}, {l})',f'класс {c}',c])
def rec(r): return r.choice(['ЕОК ','РКО ','ЕОК ','РКО ','ESC ','Класс '])+cls(r).replace('класс ','')
def drug(r): return ('#' if r.random()<.08 else '')+(cap if r.random()<.5 else str)(pick(r,DR))+r.choice(['**']*5+['','','***','*¹','**²','**³'])
def dose(r): a=r.choice([1,2,5,10,25,50,75,100,150,200,300]); return r.choice([f'({a}-{a*2} мг в сутки)',f'({a}–{a*2} мг/сут)',f'{a} мг {r.randint(1,3)} р/сут',f'≤{a} мг/сут',f'{a}-{a*4} мг',f'({r.randint(1,9)},{r.randint(1,9)} мг/кг)',f'в дозе {a} мг'])
def phrase(r,X):
    k=r.random(); a,b=pick(r,AB),pick(r,AB)
    if k<.12: return a
    if k<.34: return r.choice([f'{a} или {b}',f'{a} + {b}',f'{a}/{b}',f'{a} и {b}',f'{a}, {b}',f'Назначить {a}',f'Отменить {a}',f'Добавить {a} или {drug(r)}',f'при непереносимости {a}',f'Прием {a}+{b}',f'{a} не показан',f'Контроль {a}',f'{a}: '+T.words(r,X,2)])
    if k<.62: return r.choice(['','','','Введение ','Обсудить ','или ','Замена на ','При приеме ','Коррекция дозы '])+drug(r)+r.choice(['','',' '+dose(r),' '+dose(r),' + '+a,' или '+drug(r)])
    if k<.72: return f'{T.words(r,X,r.randint(1,4))} ({rec(r)})' if r.random()<.5 else rec(r)
    if k<.80: return r.choice(['ЧСС','ЧЖС','САД','ДАД','МНО','ФВ ЛЖ','СКФ',a])+r.choice(['<','>',' ≥',' ≤ '])+str(r.randint(2,190))+r.choice(['',' уд/мин','%',' мм рт. ст.',' мл/мин',' в покое'])
    return T.words(r,X,r.randint(2,7))
def words(r,X,n=1): return phrase(r,X0) if r.random()<.6 else W(r,X,n)
W=T.words; X0=[]
TOP=['cardiac pacing and cardiac resynchronization therapy','atrial fibrillation','acute coronary syndromes','chronic coronary syndromes','valvular heart disease','cardiomyopathies','heart failure','infective endocarditis','pulmonary hypertension','dyslipidaemias','arterial hypertension','acute pulmonary embolism','peripheral arterial and aortic diseases','congenital heart disease','diabetes and cardiovascular disease','cardiovascular disease prevention','syncope','ventricular arrhythmias']
def cite(r):
    y=r.randint(2015,2025); a=r.choice(['ESC','AHA/ACC','ESC/EACTS','ESC/ERS','EHRA','ESH','ACC/AHA/HRS','РКО']); t=f'Цит. по {y} {a} Guidelines '+r.choice(['on ','for the management of ','for the diagnosis and treatment of ','for the management of patients with '])+r.choice(TOP) if r.random()<.75 else r.choice(['Цит. по','Адаптировано по','Источник:','По данным'])+f' {a} {y}'; return t+r.choice(['','.','.',' (с изменениями)',' (с изменениями).',' (адаптировано).'])
def boxes(r,X,kind):
    blue=kind=='rec'; W_,H=r.randint(900,1500),r.randint(800,1300); im=Image.new('RGB',(W_,H),'white'); d=ImageDraw.Draw(im); G=[]; fn=r.choice(ml.FN); fs=r.randint(16,25); f=ft(fn,fs); lh=fs+r.randint(4,10); ink=r.choice([(56,93,138),(31,73,125),(0,0,0)]) if blue else 'black'; fill,line=(r.choice([(220,230,242),(198,217,241),'white']),ink) if blue else r.choice([((172,255,175),(40,150,80)),((255,242,204),(180,140,40)),((226,239,218),(80,120,60)),('white','black')]); y=r.randint(12,30)
    if r.random()<.6:
        t=phrase(r,X)+(' '+T.words(r,X,3) if r.random()<.6 else ''); g=ft(fn,fs+4)
        if d.textlength(t,font=g)<W_-60: G.append([[t,put(d,W_/2,y+14,t,g,ink)]]); y+=50
    prev=None
    while y<H-150:
        n=r.choice([1,1,2,2,3]) if blue else r.choice([1,2,2]); w=min((W_-40)/n-34,r.randint(280,620)); bot=y; row=[]
        for i in range(n):
            cx=W_*(i+.5)/n; L=[]
            if blue:
                for _ in range(r.randint(1,2)): L+=F.wrap(d,phrase(r,X),f,w-24)
                if r.random()<.75: L.append(rec(r))
            else:
                num=r.choice(['{}.','{}. ','{}.','{})','Шаг {}. ']); k=r.randint(2,4); f1=r.random()<.35
                if r.random()<.5: L.append(r.choice(['Добавить:','Рассмотреть:','При неэффективности:','Назначить:²','Альтернатива:','Шаг '+str(r.randint(1,4))]))
                for j in range(k):
                    rn=['I','II','III','IV'][j] if r.random()<.9 else str(j+1); p=phrase(r,X); q=F.wrap(d,num.format(rn)+p,f,w-24)
                    if f1 and len(q[0].split())>1 and r.random()<.6: q[0]='\t'+q[0]            # растянутая по ширине строка
                    L+=q+([r.choice(['или','ИЛИ','и/или'])] if j<k-1 and r.random()<.6 else [])
            L=[x for x in L if x][:9]; h=lh*len(L)+r.randint(14,28)
            if not L or max(d.textlength(x.strip(),font=f) for x in L)>w or y+h>H-60: continue
            a,b=cx-w/2,cx+w/2; (d.rounded_rectangle if r.random()<.3 else d.rectangle)([a,y,b,y+h],fill=fill,outline=line,width=r.randint(1,3)); o=[]; yy=y+(h-lh*len(L))/2+lh/2; al=blue or r.random()<.6
            for x in L:
                if x[0]=='\t' and d.textlength(x.strip(),font=f)<w-40:
                    z=x.split(); gap=(w-30-sum(d.textlength(s,font=f) for s in z))/(len(z)-1) if r.random()<.5 else None; z=z if gap else [' '.join(z[:-1]),z[-1]] if len(z)==2 or r.random()<.5 else [z[0],' '.join(z[1:])]; gap=gap or w-30-sum(d.textlength(s,font=f) for s in z); gap=min(gap,fs*r.uniform(1.5,7)); px=a+15; B=[]
                    for s in z: B.append(left(d,px,yy-fs*.6,s,f,ink)); px+=d.textlength(s,font=f)+gap
                    o.append([x.strip(),T.u(B)])
                else: x=x.strip(); o.append([x,put(d,cx,yy,x,f,ink) if al else left(d,a+14,yy-fs*.6,x,f,ink)])
                yy+=lh
            G.append(o); bot=max(bot,y+h); row.append((cx,y,y+h))
        if not row: y+=40; prev=prev; 
        else:
            if prev:
                for cx,t0,_ in row: p=min(prev,key=lambda v:abs(v[0]-cx)); d.line([(p[0],p[2]+2),(cx,t0-2)],fill=line if blue else (220,30,30),width=2)
            prev=row; y=bot+r.randint(34,70)
            if r.random()<.5:
                t=r.choice(['Да','Нет','При неэффективности','При непереносимости',phrase(r,X)]); tw=d.textlength(t,font=f); cx=r.choice(row)[0]+tw/2+14
                if cx+tw/2<W_-6 and y-bot>lh+8 and len(row)==1: G.append([[t,put(d,cx,(y+bot)/2,t,f,ink)]])
    for _ in range(r.choice([1,1,1,2])):
        g=ft(fn,max(12,fs-3)); c=cite(r) if r.random()<.75 else r.choice(['¹ ','² ','* ','Примечание: '])+phrase(r,X)+' – '+T.words(r,X,4)+r.choice(['.','']); L=F.wrap(d,c,g,W_*r.uniform(.4,.8)); rt=r.random()<.6; o=[]
        if len(L)>3 or y+len(L)*(fs+3)>H-6: continue
        for x in L: tw=d.textlength(x,font=g); o.append([x,left(d,W_-12-tw if rt else 16,y,x,g,ink)]); y+=fs+3
        G.append(o); y+=8
    return im.crop((0,0,W_,min(H,int(max([q[3] for b in G for _,q in b]+[60]))+r.randint(14,40)))),G
def topcut(r,X):                                    # верх таблицы срезан прямо над рядом чисел
    im,G=Q.grid(r); B=[q for b in G for _,q in b]; Y=sorted({round(q[1]) for b in G for t,q in b if re.fullmatch(r'[\d.,]+( [\d.,]+)+',t)}); Y=Y[1:len(Y)//2]
    r.shuffle(Y)
    for y in Y:
        for e in (r.randint(1,5),2,1):
            a=y-e
            if a>0 and not any(q[1]<a<q[3] for q in B): return im.crop((0,a,im.width,im.height)),[c for c in ([[t,[q[0],q[1]-a,q[2],q[3]-a]] for t,q in b if q[1]>=a] for b in G) if c]
    return None
KIND={'rec':(lambda r,X:boxes(r,X,'rec'),.3),'step':(lambda r,X:boxes(r,X,'step'),.24),'flow2':(F.flow,.2),'up2':(T.upright,.12),'top':(topcut,.14)}
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2]); r=random.Random(seed); print('сокращений',len(AB),'препаратов',len(DR)); 
    if n==0: print(' '.join(sorted(DR))); sys.exit()
    X=[t for t in (json.loads(l)['text'] for l in open(mk.R/'work/reading/train/train.jsonl',encoding='utf-8')) if 1<len(t)<230 and not(len(tr.bare(t))>12 and tr.bare(t) in TEST)]; X0[:]=X; F.DRUG[:]=random.Random(1).choices(list(DR),list(DR.values()),k=400); D=[]; c=collections.Counter()
    while len(D)<n:
        k=r.choices(list(KIND),[v[1] for v in KIND.values()])[0]; T.words=F.words=(words if k in('flow2','up2') else W); Z=[phrase(r,X) if r.random()<.5 else r.choice(X) for _ in range(120)] if k=='up2' else X; s=KIND[k][0](r,Z)
        if not s: continue
        im,G=s; G=[[[N.fix(ml.one(t)),q] for t,q in b if t.strip()] for b in G]; G=[b for b in G if b]; A=[q for b in G for _,q in b]
        if any(ord(ch) not in T.HAVE for b in G for t,_ in b for ch in t): c['нет знака']+=1; continue
        if any(len(tr.bare(t))>9 and tr.bare(t) in TEST for b in G for t,_ in b): c['как в проверочных']+=1; continue
        if len(A)<3 or len(A)>150 or any(q[0]<0 or q[1]<0 or q[2]>im.width or q[3]>im.height for q in A) or (k!='top' and any(mk.it2(a,b)>.12*min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])) for i,a in enumerate(A) for b in A[:i])): c['отброшено '+k]+=1; continue
        im=T.blur(r,im,G); nm=f'{seed}_{k}_{len(D):05}.png'; im.save(T.OUT/nm); D.append({'file':nm,'kind':k,'size':im.size,'blocks':[[[t,[round(float(v),1) for v in q]] for t,q in b] for b in G]}); c[k]+=1; c['строк']+=len(A)
    (T.OUT/f'{seed}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print(seed,dict(c)); print({w:sum(len(re.findall(r'(?<![А-Яа-яA-Za-z])'+w+r'(?![А-Яа-яa-zA-Z])',l[0])) for p in D for b in p['blocks'] for l in b) for w in ('IIa','IIb','ББ','ААТ','ЧЖС','Цит')})
