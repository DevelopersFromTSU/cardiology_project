# среднее двух добавок OvisOCR3 (вторая доучена из первой): python mixver.py spot_ovis4 spot_ovis5 spot_ovis45 0.5  (доля второй)
import sys,shutil,json
import spotlib as S
from safetensors.torch import load_file,save_file
a,b,o,w=sys.argv[1:5]; w=float(w); R=S.R/'work/reading'; assert not (R/o).exists(),'папка уже есть'; A,B=(load_file(str(R/x/'adapter_model.safetensors')) for x in (a,b)); assert A.keys()==B.keys() and all(A[k].shape==B[k].shape for k in A)
(R/o).mkdir(); save_file({k:((1-w)*A[k].float()+w*B[k].float()).to(B[k].dtype).contiguous() for k in A},str(R/o/'adapter_model.safetensors'),metadata={'format':'pt'}); shutil.copy2(R/b/'adapter_config.json',R/o/'adapter_config.json')
d=sum(float((A[k].float()-B[k].float()).norm()**2) for k in A)**.5; n=sum(float(A[k].float().norm()**2) for k in A)**.5; print('готово',o,'частей',len(A),'сдвиг новой от старой',round(d/n,3))
