# схемы с ромбами и повторяющимися «Да»/«Нет»/«?»/«+», белым по синему, подписями «Цит. по», номерами страниц; половина – мелкий размытый текст. python mkflow.py <зерно> <сколько> [лист.png]
#   слова случайные из книг; проверочные рисунки и их тексты не используются (отбор как в mktypes)
import sys,json,math
import mktypes as T, mklines as ml
from PIL import Image,ImageDraw
put,left,ft,words=T.put,T.left,T.ft,T.words
PAL=[((79,129,189),(56,93,138),'white','white')]*3+[((68,114,196),(47,82,143),'white','white')]*2+[('white','black','black','white')]*3+[((198,217,241),(56,93,138),'black','white'),((255,255,0),(56,93,138),'black','white'),((197,224,180),(80,110,60),'black','white'),((37,55,82),(37,55,82),'white','white'),((192,0,0),(192,0,0),'white','white'),((84,130,53),(84,130,53),'white','white'),((217,217,217),'black','black','white')]
DRUG=[]
def drugs(X):                                        # названия препаратов из книг: слова перед «**»
    import re; DRUG.extend(sorted({w.lower() for t in X+[l[0] for p in json.loads((T.mk.O/'labels_eye.json').read_text(encoding='utf-8')) for b in p['blocks'] for l in b if l[2]] for w in re.findall(r'([А-Яа-яё]{6,})\*\*',t)})); return DRUG
def wrap(d,t,f,w):
    L=[]; c=''
    for x in t.split():
        if c and d.textlength(c+' '+x,font=f)>w: L.append(c); c=x
        else: c=(c+' '+x).strip()
    return L+[c]
def flow(r,X):
    W,H=r.randint(900,1500),r.randint(900,1500); im=Image.new('RGB',(W,H),r.choice(['white']*5+[(245,247,250)])); d=ImageDraw.Draw(im); G=[]; F=r.choice(ml.FN); B=r.choice(ml.FN); fs=r.randint(15,25); f,fb=ft(F,fs),ft(B,fs+r.randint(-3,2)); one=r.random()<.6; P=r.choice(PAL); up=r.random(); yes,no=(('Да','Нет') if up<.55 else ('да','нет') if up<.8 else ('ДА','НЕТ')); free=lambda q:q[0]>3 and q[1]>3 and q[2]<W-3 and q[3]<H-3 and not any(T.hit(q,z,3) for z in busy); busy=[]; lh=fs+r.randint(3,9)
    def node(cx,cy,kind,mw):
        fill,line,ink,_=P if one else r.choice(PAL); g=fb if r.random()<.3 else f; t=ml.one(words(r,X,r.randint(1,9))); D=DRUG or drugs(X)
        if D and r.random()<.22: t=r.choice(['','','Заменить ','Отменить ','Добавить ','или '])+', '.join(r.choice(D)+r.choice(['**','**','','***','*¹']) for _ in range(r.randint(1,3)))
        if not t: return None
        if kind=='diamond' or r.random()<.1: t=t[:1].upper()+t[1:]+'?'
        elif r.random()<.12: t+=r.choice([' стр. ',' стр.'])+str(r.randint(8,40))
        elif r.random()<.12: t=t+r.choice(['*','**','***','¹','²'])
        L=wrap(d,t,g,mw)[:4]; w=max(d.textlength(x,font=g) for x in L); h=lh*len(L)
        if w>mw*1.3 or len(L)==4 and kind=='diamond': return None
        a,b=(w/2+r.randint(12,30),h/2+r.randint(8,20)) if kind!='diamond' else (w*.62+h*.9+16,h*.8+w*.13+14); box=[cx-a,cy-b,cx+a,cy+b]
        if not free(box): return None
        if kind=='diamond': d.polygon([(cx,cy-b),(cx+a,cy),(cx,cy+b),(cx-a,cy)],fill=fill,outline=line); d.line([(cx,cy-b),(cx+a,cy),(cx,cy+b),(cx-a,cy),(cx,cy-b)],fill=line,width=2)
        elif kind=='round': d.rounded_rectangle(box,radius=min(16,b/2),fill=fill,outline=line,width=2)
        else: d.rectangle(box,fill=fill,outline=line,width=r.randint(1,3))
        al=r.random()<.8; o=[]
        for i,x in enumerate(L): y=cy-h/2+lh*(i+.5); o.append([x,put(d,cx,y,x,g,ink) if al else left(d,cx-w/2,y-fs*.6,x,g,ink)])
        G.append(o); busy.append(box); return box
    def label(t,x,y):
        for dx,dy in ((0,0),(14,0),(-14,0),(0,-10),(0,10),(26,4)):
            g=fb if r.random()<.5 else f; b=d.textbbox((0,0),t,font=g); q=[x+dx-(b[2]-b[0])/2,y+dy-(b[3]-b[1])/2,x+dx+(b[2]-b[0])/2,y+dy+(b[3]-b[1])/2]
            if free(q): ring=r.random()<.12; ring and d.ellipse([q[0]-9,q[1]-7,q[2]+9,q[3]+7],outline='black',width=2); G.append([[t,put(d,x+dx,y+dy,t,g,'black')]]); busy.append(q); return
    def arrow(a,b): d.line([a,b],fill=lc,width=lw); t=math.atan2(b[1]-a[1],b[0]-a[0]); d.polygon([b]+[(b[0]-10*math.cos(t+s),b[1]-10*math.sin(t+s)) for s in (.45,-.45)],fill=lc)
    lc,lw=r.choice(['black',(74,126,187),(90,90,90)]),r.randint(1,3); rows=r.randint(4,7); y=r.randint(34,60); prev=None; sg=r.random()<.18
    for k in range(rows):
        n=r.choice([1,1,2,2,3]) if k else 1; now=[]; xs=[W*(i+.5+r.uniform(-.08,.08))/n for i in range(n)]
        for x in xs:
            for _ in range(5):
                b=node(x,y+r.randint(26,60),r.choice(['rect','rect','round','diamond','diamond']),min(W/n*.62,r.randint(150,430)))
                if b: now.append((b,G[-1])); break
        if not now: y+=60; continue
        if prev:
            for i,(b,_) in enumerate(now):
                a=min(prev,key=lambda p:abs((p[0][0]+p[0][2])/2-(b[0]+b[2])/2))[0]; s,e=((a[0]+a[2])/2,a[3]+2),((b[0]+b[2])/2,b[1]-2)
                if e[1]>s[1]+8: arrow(s,e); r.random()<.85 and label(r.choice([yes,no]) if not sg else r.choice('+-?'),(s[0]+e[0])/2+r.choice([-30,30]),(s[1]+e[1])/2)
        if len(now)>1 and r.random()<.5: a,b=now[0][0],now[1][0]; m=(a[1]+a[3])/2; b[0]-a[2]>70 and (arrow((a[2]+3,m),(b[0]-3,m)),label(r.choice([yes,no]),(a[2]+b[0])/2,m-lh*.8))
        y=max(b[3] for b,_ in now)+r.randint(46,90); prev=now
        if y>H-150: break
    if r.random()<.5:
        c=r.choice(['Цит. по ','Цит. по: ','Источник: ','Рисунок '+str(r.randint(1,30))+'. ','Адаптировано из ','Примечание: ']); t=c+words(r,X,r.randint(1,6))+r.choice(['',' ['+str(r.randint(1,300))+']','.']); g=ft(F,max(12,fs-2)); x=r.randint(10,60); yy=y+r.randint(4,20)
        if d.textlength(t,font=g)<W-x-10 and yy+30<H: G.append([[t,left(d,x,yy,t,g,'black')]]); y=yy+34
    y=min(H,int(max(q[3] for b in G for _,q in b))+r.randint(24,50)) if G else H; return (im.crop((0,0,W,y)),G) if len(G)>4 else None
if __name__=='__main__':
    T.KIND.clear(); T.KIND['flow']=(flow,1); src=open(T.__file__,encoding='utf-8').read().split("if __name__=='__main__':")[1]; import textwrap; exec(compile(textwrap.dedent(src),'main','exec'),vars(T))
