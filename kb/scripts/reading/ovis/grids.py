# настоящие матрицы риска: сколько чисел нашла каждая модель; python grids.py <файл ovis> <файл paddle>  (rot_*.json)
import sys,json,re,collections
import spotlib as S
from pathlib import Path
J=lambda n:json.loads((S.R/f'work/reading/{n}.json').read_text(encoding='utf-8')); O,P=J(sys.argv[1]),J(sys.argv[2])
def nums(k,v):
    r={}
    for b in S.parse(k,v['raw'],*v['size']):
        for t,q in b:
            if re.fullmatch(r'\d\d?( \d\d?)*',t):
                a=t.split(); w=(q[2]-q[0])/len(a)
                for i,z in enumerate(a): r[(round((q[0]+w*(i+.5))/8),round((q[1]+q[3])/2/8),z)]=(q[0]+w*(i+.5),(q[1]+q[3])/2,z)
    return list(r.values())
if __name__=='__main__':
    for f in O:
        a,b=nums('ovis',O[f]),nums('paddle',P[f])
        if max(len(a),len(b))<30: continue
        near=lambda x,L:min(L,key=lambda z:abs(z[0]-x[0])+abs(z[1]-x[1])); h=[near(x,a) for x in b]; ok=[abs(x[0]-y[0])<14 and abs(x[1]-y[1])<14 for x,y in zip(b,h)]; g=[near(x,b) for x in a]; ok2=[abs(x[0]-y[0])<14 and abs(x[1]-y[1])<14 for x,y in zip(a,g)]
        print(Path(f).name[-34:],O[f]['size'],'| Paddle',len(b),'OvisOCR3',len(a),'| общих мест',sum(ok),'значения разные',sum(o and x[2]!=y[2] for o,x,y in zip(ok,b,h)),'| только Paddle',len(b)-sum(ok),'только OvisOCR3',len(a)-sum(ok2),'| ответ',O[f]['tokens'])
