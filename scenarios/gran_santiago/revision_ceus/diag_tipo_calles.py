# -*- coding: utf-8 -*-
"""Diagnostic (21-oct-2026): OSM road class of the 400 km chosen by the walking-flow rule vs the whole network (feasibility of planting)."""
import numpy as np, pandas as pd
from lxml import etree
from pathlib import Path
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
ns = '{http://graphml.graphdrawing.org/xmlns}'
keys = {'d13': 'highway', 'd11': 'lanes', 'd20': 'width', 'd18': 'bridge', 'd24': 'tunnel'}
rows = []
for ev, el in etree.iterparse(str(ROOT / 'data/raw/red_peatonal_gran_santiago.graphml'), tag=ns + 'edge'):
    r = {'u': int(el.get('source')), 'v': int(el.get('target'))}
    for d in el.findall(ns + 'data'):
        k = keys.get(d.get('key'))
        if k: r[k] = d.text
    rows.append(r); el.clear()
E = pd.DataFrame(rows).drop_duplicates(['u', 'v'])
T = pd.read_parquet(ROOT / 'scenarios/gran_santiago/mitigacion/rutas/tramos.parquet')
T = T.merge(E, on=['u', 'v'], how='left')
T['highway'] = T.highway.fillna('?').str.replace(r"[\[\]' ]", '', regex=True).str.split(',').str[0]
sel = pd.read_parquet(ROOT / 'scenarios/gran_santiago/revision_ceus/sel/M0__principal.parquet')
print(sel.rule.unique()[:20], sel.km.unique())
s = sel[(sel.rule == 'flujo') & (sel.km == 400)]
st = T[T.calle.isin(set(s.calle))]
tot = st.length.sum() / 2   # both directions
print(f'km seleccionados (aprox, tramos dirigidos/2): {tot/1000:.0f}')
c = (st.groupby('highway').length.sum() / st.length.sum() * 100).sort_values(ascending=False)
net = (T.groupby('highway').length.sum() / T.length.sum() * 100)
print(pd.DataFrame({'% de lo seleccionado': c.round(1), '% de la red': net.reindex(c.index).round(1)}).head(15).to_string())
print('en puentes %:', round(100 * st[st.bridge.notna()].length.sum() / st.length.sum(), 1), '| túneles %:', round(100 * st[st.tunnel.notna()].length.sum() / st.length.sum(), 1))
print('con ancho OSM informado % de la red:', round(100 * T.width.notna().mean(), 1))
