import warnings; warnings.filterwarnings('ignore')
import numpy as np
exec(open('eod_estival.py', encoding='utf-8').read().split('# R2')[0].split("print(f'60+ días")[0])
for nm, d in [('normal', normal), ('verano', summer)]:
    wk = d[d.walks]
    dist = wk.groupby(wk.nw.clip(upper=4)).w.sum() / wk.w.sum()
    print(f'{nm}: viajes a pie de ida (3 propósitos) por persona que camina: media {np.average(wk.nw, weights=wk.w):.2f} | distribución', dist.round(2).to_dict())
