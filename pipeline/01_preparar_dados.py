#!/usr/bin/env python3
"""CONVECT M1. Indexa históricos completos, reduz superfície, preserva observações e geometria.
Sem novas integrações, métricas, preenchimento de lacunas ou cópia integral dos campos 3D.
"""
import argparse
import json
import logging
import re
import shutil
import socket
import struct
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.io import netcdf_file

try:
    from netCDF4 import Dataset as NetCDFDataset
except ImportError:
    NetCDFDataset = None
from matplotlib.path import Path as PolygonPath
from pyproj import CRS, Transformer

LOG = logging.getLogger('convect')


def check(ok, source, message):
    if not ok:
        raise ValueError(f'{source}: {message}')


def utc(value):
    return pd.to_datetime(value, utc=True)


def path(cfg, value):
    return Path(value.format(TORO=cfg['RAIZ_TORO'], SDA=cfg['RAIZ_SDA'], LOCAL=cfg['RAIZ_LOCAL'])).expanduser()


def read_time(ds):
    raw = ds['Times'].values
    if raw.ndim == 2:
        raw = [b''.join(row) if row.dtype.kind == 'S' else ''.join(row) for row in raw]
    return pd.DatetimeIndex(utc([str(x.decode() if isinstance(x, bytes) else x).replace('_', ' ') for x in raw]))


def field(ds, name, i=0):
    a = ds[name]
    return np.asarray(a.isel(Time=i).values if 'Time' in a.dims else a.values)


def records(cfg, exp, domain, start, end):
    found = {}
    alternatives = []
    dirs = [path(cfg, p) for p in exp['wrf']]
    for root in dirs:
        check(root.is_dir(), root, 'diretório WRF ausente')
        for p in sorted(root.glob(cfg['WRF']['padrao'].format(DOMINIO=domain))):
            if not p.is_file():
                continue
            m = re.fullmatch(r'wrfout_d\d{2}_(\d{4}-\d{2}-\d{2})_(\d{2}:\d{2}:\d{2})(?:\.nc)?', p.name)
            check(m is not None, p, 'nome WRF não reconhecido')
            t = utc(' '.join(m.groups()))
            if start <= t <= end:
                if t in found and found[t] != p:
                    alternatives.append({'tempo_utc':t.isoformat(),'anterior':str(found[t]),'selecionado':str(p)})
                found[t] = p
    step = pd.Timedelta(minutes=cfg['WRF']['intervalo_min'][domain])
    expected = pd.date_range(start, end, freq=step)
    check(len(expected)>1 and expected[-1]==end, dirs, f'{domain}: janela incompatível com cadência')
    missing = expected.difference(pd.DatetimeIndex(list(found),tz='UTC') if not found else pd.DatetimeIndex(list(found)))
    check(not len(missing), dirs, f'{domain}: {len(missing)} tempos faltantes; primeiros {list(map(str,missing[:8]))}')
    rec = [(t,found[t]) for t in expected]
    critical = cfg['WRF']['criticas']
    for i in np.unique(np.linspace(0,len(rec)-1,cfg['WRF']['amostras_smoke']).astype(int)):
        t,p = rec[i]
        with xr.open_dataset(p,decode_times=False) as ds:
            check(list(read_time(ds))==[t],p,'Times não corresponde ao nome ou arquivo com múltiplos registros')
            for v in critical:
                check(v in ds,p,f'variável crítica ausente: {v}')
                check(np.isfinite(field(ds,v)).all(),p,f'NaN/Inf crítico: {v}')
    return rec,alternatives


def norm(value):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(value).casefold()) if not unicodedata.combining(c)).strip()


def read_municipalities(shp, cart):
    """Leitor estrito de shapefile Polygon e DBF, sem dependência de geopandas/pyshp."""
    dbf=shp.with_suffix('.dbf'); prj=shp.with_suffix('.prj')
    enc='utf-8'
    if shp.with_suffix('.cpg').exists():
        enc=shp.with_suffix('.cpg').read_text().strip()
        if enc.isdigit(): enc='utf-8' if enc=='65001' else 'cp'+enc
    with dbf.open('rb') as f:
        h=f.read(32); n,hl,rl=struct.unpack_from('<IHH',h,4)
        descriptors=f.read(hl-32); fields=[]; off=1
        for i in range(0,len(descriptors)-31,32):
            d=descriptors[i:i+32]
            if d[0]==13: break
            name=d[:11].split(b'\0')[0].decode('ascii'); size=d[16]
            fields.append((name,off,size)); off+=size
        check({cart['codigo'],cart['nome']}<={x[0] for x in fields},dbf,'colunas municipais ausentes')
        f.seek(hl); rows=[]
        for _ in range(n):
            r=f.read(rl); check(len(r)==rl,dbf,'registro truncado')
            check(r[:1]!=b'*',dbf,'registro excluído não suportado')
            rows.append({k:r[o:o+w].decode(enc).strip() for k,o,w in fields})
    with shp.open('rb') as f:
        h=f.read(100); check(len(h)==100 and struct.unpack_from('>i',h)[0]==9994,shp,'cabeçalho inválido')
        polygons=[]
        while True:
            h=f.read(8)
            if not h: break
            _,words=struct.unpack('>ii',h); b=f.read(words*2)
            check(len(b)==words*2,shp,'registro truncado')
            check(struct.unpack_from('<i',b)[0] in (5,15,25),shp,'geometria não poligonal')
            nparts,npoints=struct.unpack_from('<ii',b,36)
            check(nparts>0 and npoints>=3,shp,'polígono vazio')
            offsets=list(struct.unpack_from('<'+'i'*nparts,b,44))+[npoints]
            xy=np.frombuffer(b,dtype='<f8',count=2*npoints,offset=44+4*nparts).reshape(-1,2)
            rings=[xy[a:z].copy() for a,z in zip(offsets,offsets[1:])]
            polygons.append(rings)
    check(len(rows)==len(polygons),shp,'DBF e SHP com contagens distintas')
    transformer=Transformer.from_crs(CRS.from_epsg(4326),CRS.from_wkt(prj.read_text()),always_xy=True)
    return [(r[cart['codigo']],r[cart['nome']],p) for r,p in zip(rows,polygons)],transformer


def sector_members(definition, municipalities):
    """Resolve apenas associações explícitas no JSON aprovado, inclusive registros código/nome."""
    lookup={norm(k):code for code,name,_ in municipalities for k in (code,name)}
    def key(s): return re.sub(r'[^a-z0-9]+','_',norm(s)).strip('_')
    def label(s):
        k=key(s)
        if k in ('nucleo','nucleo_ibge','setor_nucleo','setor_nucleo_ibge'): return 'nucleo_IBGE'
        if k in ('regional','regional_ibge','setor_regional','setor_regional_ibge'): return 'regional_IBGE'
        return None
    def code(v):
        if isinstance(v,(str,int)): return lookup.get(norm(v))
        if isinstance(v,dict):
            vals={code(x) for k,x in v.items() if key(k) in ('cd_mun','codigo','codigo_ibge','cod_ibge','cod_municipio','codigo_municipio','municipio','nome','nm_mun','nome_municipio','ibge')}
            vals.discard(None)
            if len(vals)==1: return next(iter(vals))
        return None
    def lists(node):
        if isinstance(node,list):
            seq=[code(x) for x in node]
            if seq and all(seq): yield frozenset(seq)
        elif isinstance(node,dict):
            # Não lê listas de candidatos, exclusões ou estatísticas como decisão.
            for k,v in node.items():
                n=key(k)
                if n in ('municipios','municipios_ibge','codigos','codigos_ibge','codigos_municipios','municipios_codigos','cd_mun','nomes_municipios','municipios_incluidos','municipios_selecionados','lista_municipios','membros','municipios_aprovados','codigos_ibge_municipios','municipios_incluidos_ibge','municipios_selecionados_ibge','municipios_nomes','nomes','municipios_rj','ids_municipios','codigos_mun','municipios_integrantes','municipios_lista','lista_codigos_ibge'):
                    yield from lists(v)
    candidates={}
    assigned={}
    def add(k,v):
        for seq in lists(v): candidates.setdefault(k,set()).add(seq)
    def walk(node):
        if isinstance(node,dict):
            if node.get('aprovado') is False: return
            codes=code(node)
            for k,v in node.items():
                if codes and key(k) in ('setores','setor','setor_ibge','pertence_a'):
                    for tag in v if isinstance(v,list) else [v]:
                        if isinstance(tag,str) and label(tag): assigned.setdefault(label(tag),set()).add(codes)
            tags=[label(v) for k,v in node.items() if key(k) in ('setor','id','nome','nome_setor','id_setor','tipo_setor') and isinstance(v,str)]
            for k in set(tags)-{None}: add(k,node)
            for k,v in node.items():
                n=key(k)
                if any(x in n for x in ('candidat','exclu','alternativ','rejeit','propost')): continue
                if label(k): add(label(k),v)
                for base in ('nucleo','regional'):
                    if n in (base+'_municipios','municipios_'+base,base+'_codigos_ibge','codigos_'+base,base+'_ibge_municipios','municipios_'+base+'_ibge',base+'_municipios_ibge',base+'_codigos',base+'_nomes','codigos_ibge_'+base,'nomes_municipios_'+base,base+'_ibge_codigos',base+'_ibge_nomes'):
                        add(label(base),v)
                walk(v)
        elif isinstance(node,list):
            for v in node: walk(v)
    check(not isinstance(definition,dict) or definition.get('aprovado') is not False,'setores','decisão explicitamente não aprovada')
    walk(definition)
    for k,v in assigned.items(): candidates.setdefault(k,set()).add(frozenset(v))
    check(set(candidates)=={'nucleo_IBGE','regional_IBGE'} and all(len(v)==1 for v in candidates.values()),'setores',f'listas municipais não resolvidas sem ambiguidade; candidatos={ {k:len(v) for k,v in candidates.items()} }; chaves raiz={list(definition) if isinstance(definition,dict) else type(definition).__name__}')
    return {k:next(iter(v)) for k,v in candidates.items()}

def masks(lat,lon,municipalities,transformer,members):
    x,y=transformer.transform(lon.ravel(),lat.ravel()); points=np.column_stack([x,y])
    out={k:np.zeros(len(points),dtype=bool) for k in members}
    for code,_,rings in municipalities:
        targets=[k for k,v in members.items() if code in v]
        if not targets: continue
        inside=np.zeros(len(points),dtype=bool)
        for ring in rings:
            low=ring.min(axis=0); high=ring.max(axis=0)
            idx=np.flatnonzero(np.all((points>=low)&(points<=high),axis=1))
            if len(idx): inside[idx]^=PolygonPath(ring,closed=True).contains_points(points[idx])
        for k in targets: out[k]|=inside
    return {k:v.reshape(lat.shape) for k,v in out.items()}


def reduce_wrf(rec,cfg,domain,dest,sector_data):
    spec=cfg['WRF']; critical=spec['criticas']; index=[]
    ref=None
    # No servidor, netCDF4 escreve cada registro diretamente; SciPy é fallback para testes pequenos.
    if NetCDFDataset is None:
        check(len(rec)<=12,dest,'netCDF4 necessário para produção; fallback SciPy limitado a 12 registros')
    writer = NetCDFDataset(str(dest),'w',format='NETCDF4') if NetCDFDataset else netcdf_file(str(dest),'w',version=2)
    with writer as out:
        out.createDimension('time',None)
        for j,(t,p) in enumerate(rec):
            try:
                with xr.open_dataset(p,decode_times=False) as ds:
                    check(list(read_time(ds))==[t],p,'Times divergente')
                    arrays={v:field(ds,v) for v in critical}
                    for v,a in arrays.items(): check(np.isfinite(a).all(),p,f'NaN/Inf crítico: {v}')
                    lat,lon=arrays['XLAT'],arrays['XLONG']
                    if ref is None:
                        check(lat.ndim==2 and lat.shape==lon.shape,p,'grade inválida')
                        ref=(lat.copy(),lon.copy()); ny,nx=lat.shape
                        out.createDimension('south_north',ny); out.createDimension('west_east',nx)
                        tv=out.createVariable('time','d',('time',)); tv.units=b'seconds since 1970-01-01 00:00:00'; tv.calendar=b'proleptic_gregorian'
                        for v in spec['campos_estaticos']:
                            if v not in ds: continue
                            q=out.createVariable(v,'f',('south_north','west_east')); q[:]=field(ds,v).astype('f4')
                            if 'units' in ds[v].attrs: q.units=str(ds[v].attrs['units']).encode()
                        selected=[v for v in spec['campos_superficie'] if v in ds]
                        for v in selected:
                            q=out.createVariable(v,'f',('time','south_north','west_east'),**({'zlib':True,'complevel':1,'chunksizes':(1,ny,nx)} if NetCDFDataset else {}))
                            if 'units' in ds[v].attrs: q.units=str(ds[v].attrs['units']).encode()
                        out.domain=domain.encode(); out.source_grid=b'WRF native mass grid'; out.DX=float(ds.attrs.get('DX',np.nan)); out.DY=float(ds.attrs.get('DY',np.nan))
                        for k,a in (masks(lat,lon,*sector_data).items() if sector_data else []):
                            q=out.createVariable('mascara_'+k,'b',('south_north','west_east')); q[:]=a.astype('i1')
                    else:
                        check(np.array_equal(lat,ref[0]) and np.array_equal(lon,ref[1]),p,'grade mudou durante integração')
                    tv[j]=t.timestamp()
                    for v in selected:
                        check(v in ds,p,f'campo de superfície deixou de existir: {v}')
                        out.variables[v][j]=field(ds,v).astype('f4')
                    st=p.stat(); index.append({'tempo_utc':t.isoformat(),'arquivo':str(p),'registro':0,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
            except Exception as exc:
                raise RuntimeError(f'{p}: {exc}') from exc
            if j%36==0: LOG.info('%s: %s/%s registros',domain,j+1,len(rec))
    pd.DataFrame(index).to_csv(dest.with_name(domain+'_indice.csv'),index=False)


def prepare_gauges(cfg,case,start,end,dest,sector_data):
    spec=case['observacoes']; p=path(cfg,spec['caminho']); mapping=cfg['OBS_HORARIAS']['colunas']
    a=pd.read_csv(p,sep=spec['separador'],dtype={mapping['codigo']:str})
    check(set(mapping.values())<=set(a.columns),p,'colunas observacionais ausentes')
    a=a.rename(columns={v:k for k,v in mapping.items()}); a['inicio_utc']=utc(a.inicio_utc); a['fim_utc']=utc(a.fim_utc)
    a=a[(a.inicio_utc>=start)&(a.fim_utc<=end)].copy()
    check(len(a)>0,p,'sem observações na janela')
    check(((a.fim_utc-a.inicio_utc)==pd.Timedelta(hours=1)).all(),p,'intervalos não horários')
    check(not a.duplicated(['rede','codigo','inicio_utc','fim_utc']).any(),p,'duplicidade de pares observacionais')
    for v in ('latitude','longitude','obs_mm'): a[v]=pd.to_numeric(a[v],errors='coerce')
    check(np.isfinite(a[['latitude','longitude']]).all().all() and a.latitude.abs().le(90).all() and a.longitude.abs().le(180).all(),p,'coordenadas inválidas')
    a['obs_mm']=a.obs_mm.where(np.isfinite(a.obs_mm)&(a.obs_mm>=0))
    if sector_data:
        for k,v in masks(a.latitude.to_numpy(),a.longitude.to_numpy(),*sector_data).items(): a['setor_'+k]=v
    a.to_csv(dest/'observacoes_harmonizadas.csv',index=False)
    counts={str(k):int(v) for k,v in a.groupby('rede').obs_mm.count().items()}
    check(sum(counts.values())>0,p,'nenhuma precipitação válida')
    return {'origem':str(p),'validos_por_rede':counts,'alerta_rio': 'disponível' if any('alerta' in norm(k) for k in counts) else 'não localizado nesta base'}


def prepare_radar(cfg,case,start,end,dest):
    spec=case['radar']; p=path(cfg,spec['inventario']); a=pd.read_csv(p,sep=spec['separador']); a['timestamp_utc']=utc(a.timestamp_utc)
    a=a[a.timestamp_utc.between(start,end)].copy(); col=spec['coluna_arquivo']; check(len(a)>0,p,'sem imagens na janela')
    if 'zip' in spec:
        zpath=path(cfg,spec['zip'])
        with zipfile.ZipFile(zpath) as z:
            names=set(z.namelist()); a['disponivel']=a[col].isin(names)
        a['arquivo_zip']=str(zpath)
    else:
        root=path(cfg,spec['raiz']); a['arquivo_local']=a[col].map(lambda v:str(root/v)); a['disponivel']=a.arquivo_local.map(lambda v:Path(v).is_file())
    a.to_csv(dest/'radar_pico_do_couto.csv',index=False)
    check(a.disponivel.any(),p,'nenhuma imagem disponível')
    return {'origem':str(p),'imagens':int(a.disponivel.sum()),'ausentes':int((~a.disponivel).sum()),'formato':'PNG MAXCAPPI; sem conversão para dBZ ou chuva'}


def repair_sectors(cfg, case, target):
    """Aplica máscaras a produtos existentes sem reabrir históricos ou sobrescrever NetCDF válidos."""
    import hashlib, os
    mf=target/'manifesto.json'; manifest=json.loads(mf.read_text())
    shp=path(cfg,cfg['CARTOGRAFIA']['municipios']); dec=path(cfg,case['setores'])
    digest=hashlib.sha256()
    for p in [dec,shp,shp.with_suffix('.dbf'),shp.with_suffix('.prj')]: digest.update(p.read_bytes())
    signature=digest.hexdigest()
    if manifest.get('setores_sha256')==signature and all((target/'cartografia'/('mascaras_'+d+'.nc')).is_file() for d in case['dominios']): return manifest
    municipalities,transformer=read_municipalities(shp,cfg['CARTOGRAFIA'])
    try: members=sector_members(json.loads(dec.read_text()),municipalities)
    except Exception as exc:
        # O documento aprovado é a evidência necessária, não inventar municípios.
        LOG.warning('Setorização: %s; decisão: %s',exc,dec)
        LOG.warning('JSON da decisão (para diagnóstico de esquema): %s',dec.read_text())
        manifest['avisos']=[x for x in manifest.get('avisos',[]) if not x.startswith('Setorização não aplicada:')]+[f'Setorização não aplicada: {exc}']
        manifest['status']='PARCIAL'; manifest.pop('setores_sha256',None)
        temp=mf.with_suffix('.tmp');temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str));os.replace(temp,mf)
        return manifest
    sector_data=(municipalities,transformer,members)
    with tempfile.TemporaryDirectory(prefix='.setores-',dir=target/'cartografia') as td:
        tmp=Path(td)
        for d in case['dominios']:
            with xr.open_dataset(target/'wrf'/f'{d}.nc') as ds:
                lat,lon=ds.XLAT.values,ds.XLONG.values
                a=masks(lat,lon,*sector_data)
                check(all(v.any() for v in a.values()),d,'setor sem células; não declarar máscara válida')
                xr.Dataset({'mascara_'+k:(ds.XLAT.dims,v.astype('i1')) for k,v in a.items()}).to_netcdf(tmp/f'mascaras_{d}.nc',engine='scipy')
        obs=target/'observacoes'/'observacoes_harmonizadas.csv'
        if obs.is_file():
            a=pd.read_csv(obs,dtype={'codigo':str});
            for k,v in masks(a.latitude.to_numpy(),a.longitude.to_numpy(),*sector_data).items(): a['setor_'+k]=v
            a.to_csv(tmp/'observacoes_setorizadas.csv',index=False)
        shutil.copy2(dec,tmp/'decisao_setores.json')
        for p in tmp.iterdir(): os.replace(p,target/'cartografia'/p.name)
    manifest['setores']={k:sorted(v) for k,v in members.items()}; manifest['setores_sha256']=signature
    manifest['avisos']=[x for x in manifest.get('avisos',[]) if not x.startswith('Setorização não aplicada:')]
    manifest['status']='PARCIAL' if manifest['avisos'] else 'COMPLETO'
    temp=mf.with_suffix('.tmp'); temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str)); os.replace(temp,mf)
    with (target/'execucao.log').open('a',encoding='utf-8') as f: f.write(f'\n{pd.Timestamp.now(tz="UTC").isoformat()} M1 {manifest["status"]}: máscaras setoriais aplicadas em cartografia/mascaras_dNN.nc\n')
    LOG.info('M1 %s: máscaras setoriais aplicadas sem repetir leitura WRF',manifest['status'])
    return manifest


def main(config,caso=None,experimento=None):
    cfg=yaml.safe_load(config.read_text()); c=caso or cfg['CASO']; e=experimento or cfg['EXPERIMENTO']
    check(re.fullmatch(r'C\d{2}',c) and re.fullmatch(r'[A-Za-z0-9_-]+',e),config,'identificador inválido')
    case=cfg['CASOS'].get(c,{}); exp=case.get('experimentos',{}).get(e)
    check(exp is not None,config,f'{c}/{e}: caminhos ainda não cadastrados')
    start=utc(cfg['DATA_INICIO'] or exp.get('inicio',case['inicio'])); end=utc(cfg['DATA_FIM'] or exp.get('fim',case['fim']))
    check(start<end,config,'janela inválida')
    target=Path(cfg['PROCESSADOS'])/c/e; target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
        mf=json.loads((target/'manifesto.json').read_text())
        check(utc(mf['inicio_utc'])==start and utc(mf['fim_utc'])==end,target,'janela diferente; produto existente preservado')
        for d in case['dominios']:
            check((target/'wrf'/f'{d}.nc').is_file(),target,f'produto {d} ausente')
            idx=pd.read_csv(target/'wrf'/f'{d}_indice.csv')
            for r in idx.itertuples():
                st=Path(r.arquivo).stat(); check(st.st_size==r.bytes and st.st_mtime_ns==r.mtime_ns,r.arquivo,'entrada mudou; produto M1 existente preservado')
        try: repair_sectors(cfg,case,target)
        except Exception as exc:
            LOG.warning('Setorização não atualizada: %s',exc)
            mf['avisos']=[w for w in mf.get('avisos',[]) if not w.startswith('Setorização não aplicada:')]+[f'Setorização não aplicada: {exc}']; mf['status']='PARCIAL'; mf.pop('setores_sha256',None)
            import os
            mp=target/'manifesto.json'; tmp=mp.with_suffix('.tmp'); tmp.write_text(json.dumps(mf,ensure_ascii=False,indent=2,default=str)); os.replace(tmp,mp)
        return
    stage=Path(tempfile.mkdtemp(prefix='.m1-',dir=target.parent)); logging.basicConfig(level=logging.INFO,format='%(asctime)sZ %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(stage/'execucao.log',encoding='utf-8')],force=True)
    import time
    logging.Formatter.converter=time.gmtime
    manifest={'caso':c,'experimento':e,'inicio_utc':start.isoformat(),'fim_utc':end.isoformat(),'host':socket.gethostname(),'config':cfg,'avisos':[],'dominios':{}}
    try:
        recs={}
        for d in case['dominios']:
            rec,overlap=records(cfg,exp,d,start,end); recs[d]=rec; manifest['dominios'][d]={'registros':len(rec),'sobreposicoes':overlap}; LOG.info('Smoke %s aprovado: %d arquivos',d,len(rec))
        for sub in ('wrf','cartografia','observacoes'): (stage/sub).mkdir()
        sector_data=None
        try:
            shp=path(cfg,cfg['CARTOGRAFIA']['municipios']); dec=path(cfg,case['setores'])
            for suffix in ('.shp','.dbf','.shx','.prj','.cpg'):
                q=shp.with_suffix(suffix)
                if q.is_file(): shutil.copy2(q,stage/'cartografia'/q.name)
            shutil.copy2(dec,stage/'cartografia'/'definicao_setores.json')
            state=path(cfg,cfg['CARTOGRAFIA']['estados'])
            if state.is_file(): shutil.copy2(state,stage/'cartografia'/state.name)
            municipalities,transformer=read_municipalities(shp,cfg['CARTOGRAFIA'])
            members=sector_members(json.loads(dec.read_text()),municipalities)
            sector_data=(municipalities,transformer,members); manifest['setores']={k:sorted(v) for k,v in members.items()}
        except Exception as exc:
            manifest['avisos'].append(f'Setorização não aplicada: {exc}'); LOG.warning('%s',manifest['avisos'][-1])
        for name,fn in [('pluviometros',lambda:prepare_gauges(cfg,case,start,end,stage/'observacoes',sector_data)),('radar',lambda:prepare_radar(cfg,case,start,end,stage/'observacoes'))]:
            try: manifest[name]=fn()
            except Exception as exc:
                manifest['avisos'].append(f'{name}: {exc}'); LOG.warning('%s',manifest['avisos'][-1])
        for d,rec in recs.items(): reduce_wrf(rec,cfg,d,stage/'wrf'/f'{d}.nc',sector_data)
        if exp.get('ressalva'): manifest['avisos'].append(exp['ressalva'])
        if manifest.get('pluviometros',{}).get('alerta_rio')=='não localizado nesta base':
            manifest['avisos'].append('Alerta Rio não localizado na base harmonizada; nenhuma chuva imputada.')
        manifest['status']='PARCIAL' if manifest['avisos'] else 'COMPLETO'
        manifest['escopo']='Superfície em grade nativa e índices dos wrfout completos; campos 3D permanecem nos originais.'
        (stage/'manifesto.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str))
        LOG.info('M1 %s: %s',manifest['status'],target); stage.rename(target)
        if sector_data:
            repair_sectors(cfg,case,target)
    except Exception:
        LOG.exception('Falha; arquivos parciais preservados em %s',stage); raise


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.yaml')); p.add_argument('--caso'); p.add_argument('--experimento'); a=p.parse_args(); main(a.config,a.caso,a.experimento)
