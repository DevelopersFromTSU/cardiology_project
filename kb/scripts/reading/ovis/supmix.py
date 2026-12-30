# набор для дообучения на сносках: новые рисунки + настоящие с исправленными подписями + матрицы и прежние типы, чтобы не забыть
import json,random,re,collections
from pathlib import Path
B=Path(__file__).resolve().parents[3]/'work/reading/spot_train'; r=random.Random(71); rd=lambda *z:[json.loads(l) for s in z for l in open(B/f'{s}.jsonl',encoding='utf-8')]; has=lambda x:any(re.search('[⁰¹²³⁴-⁹ᵃ-ᶿ]',t) for b in x['blocks'] for t,_ in b); pick=lambda L,n:r.sample(L,min(n,len(L)))
real=rd('31','32','33'); page=rd('24','25','26'); a,b=[x for x in real if has(x)],[x for x in real if not has(x)]; pa=[x for x in page if has(x)]
D={'сноски нарисованные':pick(rd('61','62'),650),'настоящие со сносками':pick(a,300),'настоящие прочие':pick(b,220),'страницы со сносками':pick(pa,60),'матрицы':pick(rd('51','52','53'),230),'прежние типы':pick(rd('41','42','43','44'),230)}
print({k:len(v) for k,v in D.items()},'всего настоящих со сносками',len(a),'страниц',len(pa)); L=[x for v in D.values() for x in v]; r.shuffle(L); w=lambda n,L:(B/n).write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in L),encoding='utf-8'); w('71.jsonl',L); w('val_sup.jsonl',rd('63')[:24]+rd('val')); print('строк со сносками',sum(bool(re.search('[⁰¹²³⁴-⁹]',t)) for x in L for b in x['blocks'] for t,_ in b),'контроль',len(rd('val_sup')))
