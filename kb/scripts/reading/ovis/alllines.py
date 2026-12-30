# все строки 27 рисунков: строки, где согласны опорная OvisOCR3 и Paddle, против проверяемых версий; python alllines.py ovis2 paddle2_last ovis3 ovis4 [-v]
import sys,json
import spotlib as S, text_repair as tr
a=[x for x in sys.argv[1:] if x!='-v']; J=lambda n:json.loads((S.R/f'work/reading/spot_{n}.json').read_text(encoding='utf-8')); kind=lambda n:'paddle' if 'paddle' in n else 'ovis'
L={n:{f:[(t,q) for b in S.parse(kind(n),v['raw'],*v['size']) for t,q in b if tr.bare(t)] for f,v in J(n).items()} for n in a}
def iou(p,q):
    w=min(p[2],q[2])-max(p[0],q[0]); h=min(p[3],q[3])-max(p[1],q[1]); return 0 if w<=0 or h<=0 else w*h/min((p[2]-p[0])*(p[3]-p[1]),(q[2]-q[0])*(q[3]-q[1]))
A,B=L[a[0]],L[a[1]]; G=[(f,t,q) for f in A if 'F017' not in f for t,q in A[f] if any(tr.bare(t)==tr.bare(u) and iou(q,p)>.4 for u,p in B[f])]; print('строк, где согласны',a[0],'и',a[1],':',len(G))
for n in a[2:]:
    ok=[];dif=[];mis=[]
    for f,t,q in G:
        near=[(iou(q,p),u) for u,p in L[n][f] if iou(q,p)>.4]
        if any(tr.bare(u)==tr.bare(t) for _,u in near): ok.append(t)
        elif near: dif.append((f[-9:],t,max(near)[1]))
        else: mis.append((f[-9:],t))
    print(f'== {n}: совпали {len(ok)}, другое чтение {len(dif)}, пропущено {len(mis)}')
    if '-v' in sys.argv: [print('   иначе',*x,sep=' | ') for x in dif]; [print('   НЕТ',*x,sep=' | ') for x in mis]
