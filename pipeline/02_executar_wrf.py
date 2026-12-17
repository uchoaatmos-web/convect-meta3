#!/usr/bin/env python3
"""CONVECT M2: reuso de históricos ou execução isolada a partir de receita aprovada.
Uma análise nunca dispara uma integração nova. Receitas não cadastradas são bloqueadas.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('m1',HERE/'01_preparar_dados.py'); m1=importlib.util.module_from_spec(s); s.loader.exec_module(m1)


def atomic_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)); os.replace(tmp,p)


def limits(cfg,c,e):
    case=cfg['CASOS'][c]; exp=case['experimentos'][e]
    return case,exp,m1.utc(cfg['DATA_INICIO'] or exp.get('inicio',case['inicio'])),m1.utc(cfg['DATA_FIM'] or exp.get('fim',case['fim']))


def reusable(cfg,c,e):
    case,exp,a,b=limits(cfg,c,e); counts={}
    for d in case['dominios']:
        rec,_=m1.records(cfg,exp,d,a,b); counts[d]=len(rec)
    return counts


def executables(cfg):
    result={}
    for key,candidates in cfg['EXECUCAO']['executaveis'].items():
        paths=[m1.path(cfg,p) for p in candidates]
        result[key]=next((p for p in paths if p.is_file() and os.access(p,os.X_OK)),None)
        if result[key] is None: raise FileNotFoundError(f'{key}: nenhum executável acessível: {paths}')
    return result


def layer_weight(p):
    return np.clip((p-80000.)/5000.,0.,1.)


def perturb_met(file,kind):
    """T/q em met_em, em todas as colunas e tempos, sem modificar o original.
    RH em %, Q específica convertida a partir de razão de mistura. Não satura/clampa.
    Recusa inconsistências; REAL deve ser auditado antes de uma produção autorizada.
    """
    if kind=='CTRL': return
    from netCDF4 import Dataset
    if kind not in ('QP','QM','TP','TM','RUIDO'): raise ValueError(f'perturbação não implementada por met_em: {kind}')
    with Dataset(file,'r+') as ds:
        names=('PRES','TT','RH')
        if any(k not in ds.variables for k in names): raise ValueError(f'{file}: PRES/TT/RH ausentes')
        p,t,rh=[np.ma.filled(ds[k][:].astype('float64'),np.nan) for k in names]
        if p.shape!=t.shape or t.shape!=rh.shape or not np.isfinite(p+t+rh).all() or np.any(p<=0) or np.any(t<=0) or np.any(rh<0): raise ValueError(f'{file}: campos met_em inválidos')
        pu=str(getattr(ds['PRES'],'units','')).lower().strip(); tu=str(getattr(ds['TT'],'units','')).lower().strip(); ru=str(getattr(ds['RH'],'units','')).lower().strip()
        if pu not in ('pa','pascal','pascals') or tu not in ('k','kelvin') or ru not in ('%','percent','percentage'): raise ValueError(f'{file}: unidades não confirmadas {pu,tu,ru}')
        # WPS met_em deve declarar a representação 2 m explicitamente no mesmo nível superficial.
        # A receita precisa certificar esse contrato; campos 2 m separados não são alterados por inferência.
        def es(x): return 611.2*np.exp(17.67*(x-273.15)/(x-29.65))
        vap=rh*.01*es(t)
        if np.any(vap>=p): raise ValueError(f'{file}: pressão de vapor inválida')
        mix=.622*vap/(p-vap); q=mix/(1+mix); w=layer_weight(p)
        if kind in ('QP','QM'):
            q=q*(1+(0.1 if kind=='QP' else -0.1)*w)
        else: t=t+{'TP':2.,'TM':-2.,'RUIDO':.01}[kind]*w
        mix=q/(1-q); newrh=100*(p*mix/(.622+mix))/es(t)
        if not np.isfinite(newrh).all() or np.any(newrh<0) or np.any(newrh>100.01): raise ValueError(f'{file}: perturbação produz UR fora da faixa; nenhuma saturação automática')
        ds['TT'][:]=t; ds['RH'][:]=newrh
        if 'SPECHUMD' in ds.variables:
            if ds['SPECHUMD'].shape!=q.shape: raise ValueError(f'{file}: SPECHUMD incompatível')
            ds['SPECHUMD'][:]=q


def run_stage(name,exe,work,mpi,log):
    argv=([*mpi,str(exe)] if mpi else [str(exe)])
    print('M2',name,argv,'cwd=',work,flush=True)
    with log.open('ab') as f:
        result=subprocess.run(argv,cwd=work,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'{name}: código {result.returncode}; {log}')
    if name in ('REAL','WRF'):
        rsl=work/'rsl.out.0000'; text=rsl.read_text(errors='replace') if rsl.exists() else log.read_text(errors='replace')
        marker='SUCCESS COMPLETE REAL_EM INIT' if name=='REAL' else 'SUCCESS COMPLETE WRF'
        if marker not in text: raise RuntimeError(f'{name}: confirmação ausente; {rsl}')


def new_run(cfg,c,e):
    case,exp,a,b=limits(cfg,c,e); recipe=exp.get('execucao')
    if not isinstance(recipe,dict) or recipe.get('autorizada') is not True: raise ValueError(f'{c}/{e}: receita de integração não autorizada/cadastrada; não iniciar WRF')
    # Diretório de preparação independente com namelists, Vtable, GRIBFILEs e tabelas já aprovados.
    template=m1.path(cfg,recipe['diretorio_preparado']); output=m1.path(cfg,exp['wrf'][0]);
    if output.exists() and any(output.iterdir()): raise ValueError(f'{output}: não sobrescrever arquivos existentes')
    if not template.is_dir(): raise FileNotFoundError(template)
    for name in ('namelist.wps','namelist.input','Vtable'):
        if not (template/name).is_file(): raise FileNotFoundError(template/name)
    if not list(template.glob('GRIBFILE.*')): raise ValueError(f'{template}: GRIBFILEs não cadastrados')
    if any(template.glob('wrfout*')) or any(template.glob('rsl.*')) or any(template.glob('met_em*')): raise ValueError(f'{template}: preparação contém saídas antigas')
    exes=executables(cfg); root=m1.path(cfg,cfg['EXECUCAO']['trabalho'])/c/e;root.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='integracao-',dir=root));
    # Cópia física dos arquivos de entrada, inclusive alvos de links; nunca modificar fontes.
    shutil.copytree(template,work,dirs_exist_ok=True,symlinks=False)
    meta={'caso':c,'experimento':e,'inicio':a,'fim':b,'diretorio':str(work),'status':'EM_EXECUCAO','etapas':[]}
    state=work/'estado_m2.json'; atomic_json(state,meta)
    def stage(n,mpi=()):
        run_stage(n,exes[n],work,mpi,work/(n+'.log'));meta['etapas'].append(n);atomic_json(state,meta)
    try:
        for n in ('GEOGRID','UNGRIB','METGRID'): stage(n)
        met=sorted(work.glob('met_em.d*.nc')); 
        if not met: raise RuntimeError(f'{work}: met_em ausentes')
        # A janela/dominios do metgrid têm de corresponder à receita; o namelist não é reescrito.
        expected=pd.date_range(a,b,freq=pd.Timedelta(hours=int(recipe['intervalo_forcamento_h']))); 
        if expected[-1]!=b: raise ValueError('janela incompatível com intervalo de forçamento')
        for d in case['dominios']:
            for t in expected:
                if not (work/f'met_em.{d}.{t.strftime("%Y-%m-%d_%H:%M:%S")}.nc').is_file(): raise FileNotFoundError(f'met_em {d} {t}')
        kind=recipe['perturbacao']
        if kind!='CTRL':
            if kind in ('QP','QM','TP','TM','RUIDO'):
                if recipe.get('contrato_met_em_2m_validado') is not True: raise ValueError('contrato dos campos de 2 m não validado')
                for f in met: perturb_met(f,kind)
            elif kind in ('SST_HIRES','LST_HIRES','TOPO_HIRES','LANDUSE_HIRES'):
                # Campos externos homologados devem ser incorporados no WPS/met_em da receita,
                # não criar regradeamento ou categorias de uso do solo por inferência.
                approved=m1.path(cfg,recipe['met_em_perturbados_aprovados']);
                for f in met:
                    source=approved/f.name
                    if not source.is_file(): raise FileNotFoundError(source)
                    shutil.copy2(source,f)
            else: raise ValueError(f'perturbação desconhecida: {kind}')
        meta['etapas'].append('PERTURBACAO');atomic_json(state,meta)
        mpi=recipe['mpi'];
        if not isinstance(mpi,list) or not mpi or not all(isinstance(x,str) for x in mpi): raise ValueError('MPI deve ser lista explícita aprovada')
        stage('REAL',mpi)
        for d in case['dominios']:
            if not (work/f'wrfinput_{d}').is_file(): raise FileNotFoundError(work/f'wrfinput_{d}')
        if not (work/'wrfbdy_d01').is_file(): raise FileNotFoundError(work/'wrfbdy_d01')
        # REAL/WRF usam logs separados; preservar os do REAL antes de WRF.
        for p in work.glob('rsl.*'): p.rename(work/('real_'+p.name))
        stage('WRF',mpi)
        test=dict(exp,wrf=[str(work)]); counts={d:len(m1.records(cfg,test,d,a,b)[0]) for d in case['dominios']}
        output.mkdir(parents=True,exist_ok=True)
        for d in case['dominios']:
            for f in work.glob(f'wrfout_{d}_*'):
                target=output/f.name
                if target.exists(): raise FileExistsError(target)
                shutil.copy2(f,target)
        meta.update(status='CONCLUIDO',registros=counts);atomic_json(state,meta);return counts
    except Exception as exc:
        meta.update(status='FALHA',erro=str(exc));atomic_json(state,meta);raise


def ensure(config,c,e,allow_run=False):
    cfg=yaml.safe_load(Path(config).read_text()); state=Path(cfg['ANALISE']['resultados'])/c/e/'M2'/'manifesto.json'
    try:
        counts=reusable(cfg,c,e); status='REUTILIZADO'; detail='sequência temporal completa e smoke crítico; QC integral de superfície no M1'
    except Exception as exc:
        if not allow_run:
            atomic_json(state,{'status':'BLOQUEADO','caso':c,'experimento':e,'erro':str(exc)});raise
        counts=new_run(cfg,c,e);status='CONCLUIDO';detail='integração nova autorizada'
    result={'status':status,'caso':c,'experimento':e,'registros':counts,'verificacao':detail};atomic_json(state,result);print('M2',status,c,e,counts,flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=HERE/'config.yaml');p.add_argument('--caso',required=True);p.add_argument('--experimento',required=True);p.add_argument('--executar',action='store_true');a=p.parse_args();ensure(a.config,a.caso,a.experimento,a.executar)
