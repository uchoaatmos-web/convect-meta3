#!/usr/bin/env python3
"""CONVECT M3: processamento nativo e verificação com pares horários explícitos."""
import argparse
import ctypes
import resource
import signal
import subprocess
import sys
import time
import csv
import gc
import uuid
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.spatial import cKDTree
from matplotlib.path import Path as Polygon
from pyproj import CRS, Transformer

HERE=Path(__file__).resolve().parent
# Compatibilidade científica/formatos: mantém exatamente a chave dos produtos
# e checkpoints incrementais instalados em 16/12. Alterar esta identidade
# apenas se a metodologia numérica ou o formato incompatível mudar.
M3_NUMERICAL_SIGNATURE='63bf451d92e851b739023092614494be7e8b34792fdf881c23ced62f162e4084'
KEY=['dominio','rede','codigo','latitude','longitude','raio_km','inicio_utc','fim_utc','setor','fase']

def utc(x): return pd.to_datetime(x,utc=True)

def json_write(p,obj):
    p=Path(p); tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False)); os.replace(tmp,p)

def fingerprint(paths, extra):
    h=hashlib.sha256(json.dumps(extra,sort_keys=True,default=str).encode())
    for p in sorted(map(Path,paths)):
        s=p.stat(); h.update(f'{p}:{s.st_size}:{s.st_mtime_ns}'.encode())
    return h.hexdigest()[:20]

def dataset_write(ds,p):
    try:
        import netCDF4
    except ImportError:
        ds.to_netcdf(p,engine='scipy'); return
    enc={k:{'zlib':True,'complevel':1} for k,v in ds.data_vars.items() if v.ndim>=2}
    ds.to_netcdf(p,engine='netcdf4',encoding=enc)

def hourly(ds,tolerance,dest,checkpoint):
    """Rain increments are checked on native cadence within one hour at a time."""
    t=pd.DatetimeIndex(utc(ds.time.values));n=len(t)
    if n<2 or not t.is_monotonic_increasing or t.has_duplicates:raise ValueError('tempos WRF inválidos')
    dt=np.diff(t.to_numpy(dtype='datetime64[ns]').astype('int64'));hour=3600*10**9
    if not np.all(dt==dt[0]) or hour%int(dt[0]) or t[0]!=t[0].floor('h') or t[-1]!=t[-1].floor('h'):raise ValueError('janela/cadência incompatível com horas completas')
    step=int(hour//int(dt[0]));dims=ds.XLAT.dims
    static=ds[[k for k in ['XLAT','XLONG','HGT','LANDMASK','LU_INDEX']+[k for k in ds if k.startswith('mascara_')] if k in ds]].load()
    records=[];bad_count=0
    for i,end in enumerate(range(step,n,step)):
        stamp=t[end];folder=checkpoint/f'{i:06d}';ident={'start':str(t[end-step]),'end':str(stamp),'step':step,'tolerance':tolerance}
        if not record_valid(folder,ident,('campos.nc','resumo.json')):
            def writer(tmp):
                a=ds.RAINC.isel(time=slice(end-step,end+1)).values.astype('float64');b=ds.RAINNC.isel(time=slice(end-step,end+1)).values.astype('float64')
                da=np.diff(a,axis=0);db=np.diff(b,axis=0);bad=(da < -tolerance)|(db < -tolerance)|~np.isfinite(da)|~np.isfinite(db)
                h=np.where(bad,np.nan,np.maximum(da,0)+np.maximum(db,0)).sum(axis=0).astype('float32')
                fields={'precip_horaria_mm':h}
                for k in ('T2','Q2','PSFC','U10','V10','PBLH','HFX','LH','TSK','SST'):
                    if k in ds:fields[k]=ds[k].isel(time=end).values
                if 'U10' in fields and 'V10' in fields:fields['vento10_ms']=np.hypot(fields['U10'],fields['V10'])
                if {'T2','Q2','PSFC'}<=set(fields):
                    q,p,T=fields['Q2'],fields['PSFC'],fields['T2'];e=q*p/(.622+q);es=611.2*np.exp(17.67*(T-273.15)/(T-29.65))
                    fields['UR2_pct']=np.where((q>=0)&(p>0)&(T>0),100*e/es,np.nan)
                write_fields(tmp/'campos.nc',fields,dims,lambda k:'mm' if k=='precip_horaria_mm' else ds[k].attrs.get('units') if k in ds else None)
                durable_json(tmp/'resumo.json',{'bad':int(bad.sum())})
            publish_record(folder,ident,writer)
        bad_count+=json.loads((folder/'resumo.json').read_text())['bad'];records.append((folder,stamp));gc.collect()
    assemble_records(records,dest,static,{'intervalo':'(time-1h,time]; UTC','DX':float(ds.attrs.get('DX',np.nan))},precip=True)
    return xr.open_dataset(dest,cache=False),bad_count


def phases(cfg,c,start,end):
    p={'integracao':(start,end)}
    for name, bounds in cfg['ANALISE'].get('fases',{}).get(c,{}).items():
        a,b=map(utc,bounds)
        if a>=start and b<=end and a<b and a==a.floor('h') and b==b.floor('h'): p[name]=(a,b)
    return p

def score(a,b,thresholds):
    a=np.asarray(a,float); b=np.asarray(b,float); valid=np.isfinite(a)&np.isfinite(b); a=a[valid]; b=b[valid]; n=len(a)
    if not n: return {'n_pares':0}
    delta=b-a; d={'n_pares':n,'MAE_mm':float(np.abs(delta).mean()),'RMSE_mm':float(np.sqrt(np.mean(delta**2))),'bias_mm':float(delta.mean()),'mediana_erro_mm':float(np.median(delta)),'p10_erro_mm':float(np.quantile(delta,.1)),'p90_erro_mm':float(np.quantile(delta,.9))}
    for t in thresholds:
        obs=a>=t; mod=b>=t; h=int((obs&mod).sum()); m=int((obs&~mod).sum()); f=int((~obs&mod).sum()); cn=int((~obs&~mod).sum()); tag=str(t)
        for k,v in {'H':h,'M':m,'F':f,'CN':cn,'POD':h/(h+m) if h+m else None,'FAR':f/(h+f) if h+f else None,'CSI':h/(h+m+f) if h+m+f else None}.items(): d[k+'_'+tag]=v
    return d

def pairing(ds,obs,domain,radii,phase):
    columns=KEY+['n_grade','obs_mm','wrf_mm','motivo']
    if obs.empty:return pd.DataFrame(columns=columns)
    lat=ds.XLAT.values; lon=ds.XLONG.values; center=(float(lon.mean()),float(lat.mean()))
    tr=Transformer.from_crs(4326,CRS.from_proj4(f'+proj=aeqd +lat_0={center[1]} +lon_0={center[0]} +datum=WGS84 +units=m'),always_xy=True)
    x,y=tr.transform(lon,lat); pts=np.c_[x.ravel(),y.ravel()]; tree=cKDTree(pts)
    edge=np.r_[np.c_[x[0,:],y[0,:]],np.c_[x[1:,-1],y[1:,-1]],np.c_[x[-1,-2::-1],y[-1,-2::-1]],np.c_[x[-2:0:-1,0],y[-2:0:-1,0]]]; edge=np.vstack([edge,edge[0]]); poly=Polygon(edge)
    seg=edge[1:]-edge[:-1]; seg2=np.sum(seg**2,axis=1)
    times={t:i for i,t in enumerate(utc(ds.time.values))}; rows=[]; loaded_ix=None; rain=None
    cache={}
    for r in obs.sort_values('fim_utc',kind='stable').itertuples(index=False):
        t=r.fim_utc; ix=times.get(t); loc=(float(r.longitude),float(r.latitude))
        if ix is not None and ix!=loaded_ix:rain=ds.precip_horaria_mm.isel(time=ix).values.ravel();loaded_ix=ix;
        if loc not in cache:
            q=np.array(tr.transform(*loc)); z=q-edge[:-1]; f=np.divide(np.sum(z*seg,axis=1),seg2,out=np.zeros(len(seg)),where=seg2>0).clip(0,1); margin=float(np.min(np.linalg.norm(z-f[:,None]*seg,axis=1)))
            cache[loc]={rad:(tree.query_ball_point(q,rad*1000) if poly.contains_point(q) and margin>=rad*1000 else []) for rad in radii}
        for name,(start,end) in phase.items():
            if r.inicio_utc<start or t>end: continue
            sectors=['dominio_integral']+[k[6:] for k,v in r._asdict().items() if k.startswith('setor_') and str(v).lower() in ('true','1')]
            for rad,ids in cache[loc].items():
                reason=''; v=np.nan
                if not np.isfinite(r.obs_mm): reason='observacao_ausente'
                elif ix is None: reason='hora_sem_modelo'
                elif not len(ids): reason='vizinhanca_truncada_ou_fora'
                elif not np.isfinite(rain[ids]).all(): reason='modelo_invalido_na_vizinhanca'
                else: v=float(rain[ids].mean())
                for setor in sectors: rows.append((domain,str(r.rede),str(r.codigo),r.latitude,r.longitude,rad,r.inicio_utc,t,setor,name,len(ids),r.obs_mm,v,reason))
    return pd.DataFrame(rows,columns=columns)

def summarize_pairs(p,thresholds):
    if p.empty:return pd.DataFrame(),pd.DataFrame()
    eligible=p[np.isfinite(p.obs_mm)&np.isfinite(p.wrf_mm)].copy(); rows=[]; station=[]
    grouping=['dominio','rede','setor','fase','raio_km']
    for k,a in eligible.groupby(grouping): rows.append(dict(zip(grouping,k),**score(a.obs_mm,a.wrf_mm,thresholds),n_estacoes=a.codigo.nunique()))
    counts=p.groupby(grouping+['codigo']).size()
    for k,a in eligible.groupby(grouping+['codigo']):
        a=a.sort_values('fim_utc'); o=a.obs_mm.to_numpy(); m=a.wrf_mm.to_numpy(); t=a.fim_utc.to_numpy(); complete=len(a)==counts.get(k,0)
        station.append(dict(zip(grouping+['codigo'],k),**score(o,m,thresholds),obs_soma_pares_mm=float(o.sum()),wrf_soma_pares_mm=float(m.sum()),obs_pico_mm=float(o.max()),wrf_pico_mm=float(m.max()),obs_pico_utc=str(t[np.argmax(o)]) if o.max()>0 else None,wrf_pico_utc=str(t[np.argmax(m)]) if m.max()>0 else None,obs_horas_chuva=int((o>=thresholds[0]).sum()),wrf_horas_chuva=int((m>=thresholds[0]).sum()),todos_registros_listados_validos=bool(complete)))
    return pd.DataFrame(rows),pd.DataFrame(station)

def vertical(index, times, sector_masks):
    """Perfis de níveis nativos e média de camada p>=850 hPa com ponderação em pressão.
    Não infere CAPE/CIN nem proxy radar por ausência de método aprovado.
    """
    profiles=[]; low=[]; warnings=[]; wanted=set(utc(times)); fields=['P','PB','T','QVAPOR','U','V'];
    for row in index.itertuples():
        stamp=utc(row.tempo_utc)
        if stamp not in wanted: continue
        try:
            with xr.open_dataset(row.arquivo,decode_times=False) as ds:
                if not set(fields)<=set(ds): raise ValueError('campos 3D ausentes: '+str(set(fields)-set(ds)))
                def take(k): return np.asarray(ds[k].isel(Time=int(row.registro)).values,dtype='float64')
                p=take('P')+take('PB'); theta=take('T')+300.; temp=theta*(p/100000.)**(287.05/1004.); mix=take('QVAPOR'); q=np.where(mix>=0,mix/(1+mix),np.nan); u=take('U'); v=take('V'); u=(u[:,:,:-1]+u[:,:,1:])/2; v=(v[:,:-1,:]+v[:,1:,:])/2
                if np.any(mix<0): warnings.append(f'{stamp}: {int((mix<0).sum())} QVAPOR negativos excluídos')
                if not (p.shape==temp.shape==q.shape==u.shape==v.shape): raise ValueError('grades 3D incompatíveis')
                if np.any(~np.isfinite(p)) or np.any(p<=0) or np.any(np.diff(p,axis=0)>=0): raise ValueError('pressão não monotônica/inválida')
                # Integral apenas entre níveis disponíveis (não extrapola à superfície/topo).
                dp=p[:-1]-p[1:]; pw=np.sum((q[:-1]+q[1:])*0.5*dp,axis=0)/9.80665
                # Camada de perturbação: média apenas dos segmentos entre níveis >=850 hPa, incluindo interpolação ao limite.
                frac=np.clip((p[:-1]-85000)/dp,0,1); w=dp*frac; denom=w.sum(axis=0)
                for name,mask in sector_masks.items():
                    if not mask.any(): continue
                    for z in range(p.shape[0]):
                        vals=[p[z],temp[z],q[z],u[z],v[z]]; means=[float(np.nanmean(a[mask])) if np.isfinite(a[mask]).any() else np.nan for a in vals]; profiles.append((stamp,name,z,*means))
                    means=[]
                    for a in (temp,q):
                        top=a[:-1]+frac*(a[1:]-a[:-1]); avg=np.divide(np.sum(np.where(w>0,(a[:-1]+top)*.5*w,0),axis=0),denom,out=np.full_like(denom,np.nan),where=denom>0); means.append(float(np.nanmean(avg[mask])) if np.isfinite(avg[mask]).any() else np.nan)
                    low.append((stamp,name,*means,float(np.nanmean(pw[mask])) if np.isfinite(pw[mask]).any() else np.nan))
        except Exception as exc: warnings.append(f'{row.arquivo}: {exc}'); continue
    return pd.DataFrame(profiles,columns=['tempo_utc','setor','nivel_nativo','p_Pa','T_K','q_kgkg','U_ms','V_ms']),pd.DataFrame(low,columns=['tempo_utc','setor','T_camada_K','q_camada_kgkg','PW_coluna_niveis_mm']),warnings

# Complemento do §10.2. Todos os resultados usam as células nativas.
# Métodos numéricos explícitos; não substituem homologação com radiossondas.

def legacy_analysis_spec(spec):
    import copy
    old=copy.deepcopy(spec)
    for cases in old.get('sensibilidades',{}).values():
        for item in cases.values():item.pop('variavel_perturbada',None)
    return old

def legacy_fingerprint(paths, extra, script):
    """Reconstrói a chave original usando metadados capturados antes do rclone."""
    meta=HERE/'estado'/'metadados_codigo_anterior.json'
    if not meta.is_file(): return None
    saved=json.loads(meta.read_text()).get(script)
    if not saved: return None
    original=HERE/script
    if str(original)!=saved['path']: return None
    h=hashlib.sha256(json.dumps(extra,sort_keys=True,default=str).encode())
    for p in sorted([*map(Path,paths),original]):
        if p==original: size,mtime=saved['size'],saved['mtime_ns']
        else: s=p.stat();size,mtime=s.st_size,s.st_mtime_ns
        h.update(f'{p}:{size}:{mtime}'.encode())
    return h.hexdigest()[:20]


def link_readonly(src,dst):
    """Link físico preserva os bytes sem duplicar os NetCDF; fallback sem escrita na origem."""
    import shutil
    src,dst=Path(src),Path(dst)
    try: os.link(src,dst)
    except OSError: shutil.copy2(src,dst)


def classify_message(msg):
    if 'Alerta Rio não localizado na base harmonizada' in msg: return 'limitacao_observacional'
    if 'QVAPOR negativos excluídos' in msg or 'colunas de pressão inválidas' in msg: return 'qc_modelo'
    if 'Origem complementar SDA/Toro' in msg: return 'rastreabilidade'
    return 'pendencia'


def thermal(p,t,r):
    """p Pa, T K, razão de mistura kg/kg; Bolton (1980), água líquida."""
    valid=(p>0)&(t>100)&(r>=0)&np.isfinite(p)&np.isfinite(t)&np.isfinite(r)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        e=p*r/(.622+r); es=611.2*np.exp(17.67*(t-273.15)/(t-29.65))
        rh=100*e/es; le=np.log(e/611.2); td=273.15+243.5*le/(17.67-le)
        tl=1/(1/(td-56)+np.log(t/td)/800)+56
        te=t*(100000/(p-e))**(.2854*(1-.28*r))*np.exp((3376/tl-2.54)*r*(1+.81*r))
        te=np.where(r==0,t*(100000/p)**.2854,te)
        tl=np.where(r==0,np.nan,tl)
    return np.where(valid,rh,np.nan),np.where(valid,te,np.nan),np.where(valid&(e>0)&(e<p)&(td>100),tl,np.nan)


def satmix(p,t):
    es=611.2*np.exp(np.clip(17.67*(t-273.15)/(t-29.65),-100,40))
    return np.where(p>es,.622*es/(p-es),np.nan)


def parcel_slope(p,t):
    """dT/d ln(p) pseudo-adiabática saturada, aproximação água líquida."""
    r=satmix(p,t); lv=2.5e6; rd=287.05; cp=1004.; rv=461.5
    return (rd*t+lv*r)/(cp+lv*lv*r/(rv*t*t))


def interp_height(z,a,target):
    shape=z.shape[1:]; val=np.full(shape,np.nan); hit=(z[:-1]<=target)&(z[1:]>=target)&(z[1:]>z[:-1]); exists=hit.any(axis=0); k=hit.argmax(axis=0); k=k[None,...]
    z0=np.take_along_axis(z,k,0)[0]; z1=np.take_along_axis(z,k+1,0)[0]; a0=np.take_along_axis(a,k,0)[0]; a1=np.take_along_axis(a,k+1,0)[0]
    with np.errstate(invalid='ignore',divide='ignore'): val=np.where(exists,a0+(a1-a0)*(target-z0)/(z1-z0),np.nan)
    return val


def surface_parcel(p,t,r,z,ps,ts,rs):
    """Parcela T2/Q2/PSFC a 2 m; ascensão seca e pseudo-adiabática.
    Integra B=g(Tv_parcela-Tv_amb)/Tv_amb em z, com cruzamentos lineares.
    CAPE até primeiro EL acima do LFC; CIN negativo abaixo do LFC.
    Colunas sem EL resolvido não recebem CAPE completo.
    """
    shape=ps.shape; nz=p.shape[0]; g=9.80665
    valid=(ps>p[0])&(z[0]>2)&(ts>100)&(rs>0)&np.isfinite(ps)&np.isfinite(ts)&np.isfinite(rs)&np.all(np.isfinite(p)&np.isfinite(t)&np.isfinite(r)&np.isfinite(z)&(p>0)&(t>100)&(r>=0),axis=0)&np.all(np.diff(p,axis=0)<0,axis=0)&np.all(np.diff(z,axis=0)>0,axis=0)
    _,_,tl=thermal(ps,ts,rs); tl=np.minimum(tl,ts); pl=ps*(tl/ts)**(1004./287.05)
    valid &= np.isfinite(pl)&(pl>0)&(pl<=ps)
    # log-p interpolation of LCL height including surface point.
    pp=np.concatenate([ps[None],p],axis=0); zz=np.concatenate([np.full((1,*shape),2.),z],axis=0)
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        lcl=interp_height(-np.log(pp),zz,-np.log(pl)); lcl=np.where(valid,lcl,np.nan)
        oldp=ps.copy(); oldt=ts.copy(); oldz=np.full(shape,2.); oldb=np.zeros(shape); cape=np.zeros(shape); cin=np.zeros(shape); lfc=np.full(shape,np.nan); el=np.full(shape,np.nan); neg=np.zeros(shape)
        for k in range(nz):
            pk=p[k]; zk=z[k]; dry=ts*(pk/ps)**(287.05/1004.); wet=pk<pl
            pstart=np.minimum(oldp,pl); tstart=np.where(oldp>=pl,tl,oldt)
            # 8 substeps in log-p; typical WRF mass-layer spacing is small.
            logstep=np.where(wet&valid,np.log(pk)-np.log(pstart),0.); nstep=max(1,int(np.ceil(np.max(np.abs(logstep))/.04))); h=logstep/nstep; pt=tstart.copy(); lp=np.log(pstart)
            for j in range(nstep):
                x=lp+j*h; a=parcel_slope(np.exp(x),pt); b=parcel_slope(np.exp(x+.5*h),pt+.5*h*a); cc=parcel_slope(np.exp(x+.5*h),pt+.5*h*b); dd=parcel_slope(np.exp(x+h),pt+h*cc);pt=pt+h*(a+2*b+2*cc+dd)/6
            tp=np.where(wet,pt,dry); rp=np.where(wet,satmix(pk,tp),rs); tvp=tp*(1+rp/.622)/(1+rp); tve=t[k]*(1+r[k]/.622)/(1+r[k]); B=g*(tvp-tve)/tve; valid &= np.isfinite(B)
            dz=zk-oldz; cross=np.divide(-oldb,B-oldb,out=np.zeros(shape),where=B!=oldb).clip(0,1); zcross=oldz+cross*dz
            # Split each linear buoyancy segment into positive/negative areas.
            pos=np.where((oldb>=0)&(B>=0),.5*(oldb+B)*dz,np.where((oldb<0)&(B>0),.5*B*(1-cross)*dz,np.where((oldb>0)&(B<0),.5*oldb*cross*dz,0)))
            negative=np.where((oldb<=0)&(B<=0),.5*(oldb+B)*dz,np.where((oldb<0)&(B>0),.5*oldb*cross*dz,np.where((oldb>0)&(B<0),.5*B*(1-cross)*dz,0)))
            # LFC must be at or above the LCL; integrate positive part only there.
            pstartz=np.where(oldb>=0,oldz,zcross); pendz=np.where(B>=0,zk,zcross)
            enter=np.isnan(lfc)&(pos>0)&np.isfinite(lcl)&(pendz>lcl)
            lfc=np.where(enter,np.maximum(pstartz,lcl),lfc)
            cin=np.where(enter,neg+np.where(oldb<0,negative,0),cin)
            neg=np.where(np.isnan(lfc),neg+negative,neg)
            lower=np.maximum(pstartz,lcl); slope=np.divide(B-oldb,dz,out=np.zeros(shape),where=dz>0)
            bl=oldb+slope*(lower-oldz); be=oldb+slope*(pendz-oldz); clipped=np.where(pendz>lower,.5*(np.maximum(bl,0)+np.maximum(be,0))*(pendz-lower),0)
            active=np.isfinite(lfc)&np.isnan(el); cape+=np.where(active&enter,clipped,np.where(active,pos,0)); el=np.where(active&(oldb>0)&(B<=0),zcross,el)
            oldp,oldt,oldz,oldb=pk,tp,zk,B
    cape=np.where(valid&np.isfinite(el),cape,np.where(valid&np.isnan(lfc)&np.isfinite(lcl),0,np.nan)); cin=np.where(valid&np.isfinite(lfc),cin,np.nan)
    return {'LCL_m':np.where(valid,lcl,np.nan),'LFC_m':np.where(valid,lfc,np.nan),'CAPE_Jkg':cape,'CIN_Jkg':cin,'EL_m':np.where(valid,el,np.nan),'parcela_sem_EL':np.where(valid,np.isfinite(lfc)&~np.isfinite(el),np.nan)}


def environment(raw,record):
    def take(k):
        a=raw[k]; return np.asarray(a.isel(Time=record).values if 'Time' in a.dims else a.values,dtype='float64')
    needed={'P','PB','T','QVAPOR','U','V','PH','PHB','HGT','PSFC','T2','Q2','U10','V10'}
    if not needed<=set(raw):raise ValueError('campos ambientais ausentes: '+', '.join(sorted(needed-set(raw))))
    p=take('P')+take('PB'); theta=take('T')+300.; r=take('QVAPOR'); u=take('U'); v=take('V'); u=(u[:,:,:-1]+u[:,:,1:])/2; v=(v[:,:-1,:]+v[:,1:,:])/2
    hgt=take('HGT'); zh=(take('PH')+take('PHB'))/9.80665; z=(zh[:-1]+zh[1:])*.5-hgt;del zh
    badp=(~np.isfinite(p)|(p<=0)).any(axis=0)|(np.diff(p,axis=0)>=0).any(axis=0); badq=(r<0)|~np.isfinite(r); p=np.where(badp[None],np.nan,p); r=np.where(badq|badp[None],np.nan,r); badp_count=int(badp.sum());badq_count=int(badq.sum());del badp,badq
    t=theta*(p/100000.)**(287.05/1004.); q=r/(1+r); rh,te,tl_unused=thermal(p,t,r);del theta,tl_unused
    ps,ts,rs=take('PSFC'),take('T2'),take('Q2'); rs=np.where(rs>=0,rs,np.nan); qs=rs/(1+rs)
    # Add surface values for layer and column integral; do not extrapolate top.
    pp=np.concatenate([ps[None],p],axis=0); qq=np.concatenate([qs[None],q],axis=0); tt=np.concatenate([ts[None],t],axis=0); dp=pp[:-1]-pp[1:]; dp=np.where(dp>0,dp,np.nan)
    # A pressure inversion at surface invalidates that column integral, not the native levels.
    frac=np.clip((pp[:-1]-85000)/dp,0,1); w=dp*frac; den=np.sum(w,axis=0)
    def integrate(a):return np.sum((a[:-1]+a[1:])*.5*dp,axis=0)/9.80665
    def mean_layer(a):
        top=a[:-1]+frac*(a[1:]-a[:-1]); return np.divide(np.sum(np.where(w>0,(a[:-1]+top)*.5*w,0),axis=0),den,out=np.full_like(den,np.nan),where=np.isfinite(den)&(den>0)&(ps>=85000))
    u10,v10=take('U10'),take('V10'); uu=np.concatenate([u10[None],u]); vv=np.concatenate([v10[None],v]); zg=np.concatenate([np.full((1,*ps.shape),10.),z])
    # WRF mass-grid winds are grid relative; rotate transport when rotation fields exist.
    if {'COSALPHA','SINALPHA'}<=set(raw): ca,sa=take('COSALPHA'),take('SINALPHA'); ue=uu*ca-vv*sa; ve=vv*ca+uu*sa; windframe='earth'
    else:ue,ve=uu,vv; windframe='grid'
    fields={'T_camada_K':mean_layer(tt),'q_camada_kgkg':mean_layer(qq),'PWAT_mm':integrate(qq),f'IVT_u_{windframe}_kgms':integrate(qq*ue),f'IVT_v_{windframe}_kgms':integrate(qq*ve)}
    for h in (1000,6000):fields[f'cisalhamento_0_{h}m_ms']=np.hypot(interp_height(zg,uu,h)-u10,interp_height(zg,vv,h)-v10)
    del pp,qq,tt,dp,frac,w,den,uu,vv,zg,ue,ve,qs,integrate,mean_layer
    dx,dy=float(raw.attrs.get('DX',0)),float(raw.attrs.get('DY',0))
    if dx>0 and dy>0 and min(ps.shape)>1:
        mf=take('MAPFAC_M') if 'MAPFAC_M' in raw else np.ones(ps.shape)
        fields['area_celula_km2']=take('AREA2D')/1e6 if 'AREA2D' in raw else dx*dy/(mf**2*1e6)
        fields['w_orografico_proxy_ms']=mf*(u10*np.gradient(hgt,dx,axis=1)+v10*np.gradient(hgt,dy,axis=0))
        if 'LANDMASK' in raw:
            from scipy.ndimage import distance_transform_edt
            land=take('LANDMASK')>=.5
            if land.any() and (~land).any():
                dist=distance_transform_edt(land,sampling=(dy,dx))-distance_transform_edt(~land,sampling=(dy,dx)); gy,gx=np.gradient(dist,dy,dx);norm=np.hypot(gx,gy); fields['vento_normal_costa_ms']=np.divide(u10*gx+v10*gy,norm,out=np.full_like(norm,np.nan),where=norm>0)
                fields['distancia_costa_assinada_km']=dist/1000
        # Conformal grid divergence: m² [∂(u/m)/∂x+∂(v/m)/∂y].
        fields['convergencia10_s1']=-mf**2*(np.gradient(u10/mf,dx,axis=1)+np.gradient(v10/mf,dy,axis=0))
    if 'W' in raw:
        ww=take('W'); ww=(ww[:-1]+ww[1:])*.5; fields['w_max_ms']=np.max(ww,axis=0); fields['w_1000m_ms']=interp_height(z,ww,1000);del ww
    if 'TSLB' in raw:fields['solo_T_superior_K']=take('TSLB')[0]
    for hydro in ('QCLOUD','QRAIN','QICE','QSNOW','QGRAUP','QHAIL'):
        if hydro in raw:
            a=take(hydro); a=np.where(a>=0,a/(1+r),np.nan); fields[hydro+'_coluna_niveis_kgm2']=np.sum((a[:-1]+a[1:])*.5*(p[:-1]-p[1:]),axis=0)/9.80665;del a
    if 'REFL_10CM' in raw:
        refl=take('REFL_10CM'); fields['REFL_10CM_max_dBZ']=np.max(refl,axis=0);del refl
    if 'CLDFRA' in raw: fields['CLDFRA_max']=np.max(take('CLDFRA'),axis=0)
    for name in ('T2','Q2','PBLH','HFX','LH','TSK','SST','U10','V10'):
        if name in raw:fields[name]=take(name)
    fields['UR2_pct'],fields['thetae2_K'],_=thermal(ps,ts,rs)
    # Parcela em blocos de linhas para reduzir temporários.
    parcel={}
    for j in range(0,ps.shape[0],24):
        s=slice(j,j+24); a=surface_parcel(p[:,s],t[:,s],r[:,s],z[:,s],ps[s],ts[s],rs[s])
        for k,vv2 in a.items():
            if k not in parcel:parcel[k]=np.full(ps.shape,np.nan)
            parcel[k][s]=vv2
    fields.update(parcel)
    profiles={'p_Pa':p,'T_K':t,'q_kgkg':q,'U_ms':u,'V_ms':v,'UR_pct':rh,'thetae_K':te,'z_AGL_m':z}
    return fields,profiles,{'colunas_pressao_invalidas':badp_count,'qvapor_invalidos':badq_count,'colunas':int(ps.size),'colunas_psfc_abaixo_p1':int((ps<=p[0]).sum()),'pontos_3d':int(r.size),'vento_referencia':windframe}


def observed_context(cfg,c):
    from pathlib import Path
    ctx=cfg['CASOS'][c].get('verificacao_existente',{}); return {k:Path(v) for k,v in ctx.items()}


def extend_pairs(base,stage,cfg,c,report):
    """Aproveita pares horários já calculados; reagrupa apenas quando metadados são explícitos."""
    ctx=observed_context(cfg,c); a=pd.read_csv(base/'pares.csv',dtype={'codigo':str}); a['inicio_utc']=utc(a.inicio_utc);a['fim_utc']=utc(a.fim_utc)
    start,end=utc(report['inicio_utc']),utc(report['fim_utc']); phase={}; f=ctx.get('fases')
    if f and f.is_file():
        raw=json.loads(f.read_text()).get('fases',[])
        if isinstance(raw,dict): raw=[dict(nome=k,**v) if isinstance(v,dict) else {'nome':k,'inicio_utc':v[0],'fim_utc':v[1]} for k,v in raw.items() if isinstance(v,(dict,list,tuple)) and (isinstance(v,dict) or len(v)==2)]
        for x in raw if isinstance(raw,list) else []:
            if not isinstance(x,dict):continue
            name=next((x[k] for k in ('id','nome','fase','fase_id') if k in x),None); left=next((x[k] for k in ('inicio_utc','inicio','start_utc','start','data_inicio_utc','data_inicio','t0_utc') if k in x),None); right=next((x[k] for k in ('fim_utc','fim','end_utc','end','data_fim_utc','data_fim','t1_utc') if k in x),None)
            if not name or left is None or right is None:continue
            try:l,r=utc(left),utc(right)
            except Exception:continue
            if l<r and start<=l and r<=end and l==l.floor('h') and r==r.floor('h'):phase[str(name)]=(l,r)
        if not phase:
            msg='Nenhuma fase cadastrada integralmente contida na janela (ou esquema de fases não reconhecido).'
            (report['limitacoes'] if any(v.get('natureza')=='piloto_6h' and report['experimento'] in [e for pair in v['pares'].values() for e in pair] for v in cfg['ANALISE'].get('sensibilidades',{}).get(c,{}).values()) else report['pendencias']).append(msg)
    if phase:
        extra=[]
        for name,(l,r) in phase.items():
            if name in set(a.fase):continue
            b=a[(a.fase=='integracao')&(a.inicio_utc>=l)&(a.fim_utc<=r)].copy();b['fase']=name;extra.append(b)
        if extra:a=pd.concat([a,*extra],ignore_index=True)
    report['fases_aplicadas']=list(sorted(a.fase.unique())) if not a.empty else []
    report['fases_origem']=str(f) if f else None
    if f and not f.is_file():report['pendencias'].append('Arquivo de fases aprovado não encontrado.')
    if not f and cfg['ANALISE'].get('diagnostico_vertical'):report['pendencias'].append('Fases aprovadas não cadastradas; não presumidas.')
    ref=ctx.get('C_REF'); a['C_REF']=False
    if ref and ref.is_file():
        refa=pd.read_csv(ref,dtype={'codigo':str}); keys=['dominio','rede','codigo','raio_km','inicio_utc','fim_utc','latitude','longitude']; refa['inicio_utc']=utc(refa.inicio_utc);refa['fim_utc']=utc(refa.fim_utc)
        if set(keys)<=set(refa):
            # Match exact identity, time, spatial support, observed value and neighborhood size.
            keys+=['n_grade','obs_mm']; refa=refa[keys].drop_duplicates(); a=a.drop(columns='C_REF').merge(refa.assign(C_REF=True),on=keys,how='left',validate='many_to_one');a['C_REF']=a['C_REF'].eq(True)
            expected=refa[(refa.inicio_utc>=start)&(refa.fim_utc<=end)]; got=a[a.C_REF][keys].drop_duplicates(); missing=expected.merge(got,on=keys,how='left',indicator=True); report['C_REF']={'esperados':len(expected),'coincidentes':len(got),'ausentes':int((missing._merge=='left_only').sum())}
            if report['C_REF']['ausentes']:report['pendencias'].append('C_REF: parte da população congelada não coincide com suporte/pares preparados; não ampliar nem substituir.')
        else:report['pendencias'].append('C_REF: esquema não reconhecido.')
    elif cfg['ANALISE'].get('diagnostico_vertical'):report['pendencias'].append('População C_REF não cadastrada/localizada.')
    a.to_csv(stage/'pares_fases.csv',index=False); scores,stations=summarize_pairs(a,cfg['ANALISE']['limiares_mm_h']);scores.to_csv(stage/'metricas_fases.csv',index=False);stations.to_csv(stage/'estacoes_fases.csv',index=False)
    refscore,refstations=summarize_pairs(a[a.C_REF],cfg['ANALISE']['limiares_mm_h']);refscore.to_csv(stage/'metricas_C_REF.csv',index=False);refstations.to_csv(stage/'estacoes_C_REF.csv',index=False)
    report['fases_intervalos']={k:[str(v[0]),str(v[1])] for k,v in phase.items()}
    if cfg['ANALISE'].get('diagnostico_vertical'):report['limitacoes'].append('População B: regra específica não está definida no Plano Mestre isolado; não presumida nem usada para bloquear os produtos comuns do §10.2.')


# Checkpoints are written on the same filesystem as the final product. A record
# is published only after its NetCDF and scalar tables are closed and synced.
# No WRF hour is recomputed merely because final NetCDF assembly was interrupted.
ENV_METHOD='Parcela de superfície T2/Q2/PSFC; pseudo-adiabática água líquida; níveis WRF; integração p e z; sem extrapolação ao topo; componente de vento identificada.'
ENV_UNITS={'T2':'K','Q2':'kg kg-1 (razão de mistura)','HFX':'W m-2','LH':'W m-2','PBLH':'m','TSK':'K','SST':'K','U10':'m s-1','V10':'m s-1','UR2_pct':'%','parcela_sem_EL':'1','convergencia10_s1':'s-1','area_celula_km2':'km2','distancia_costa_assinada_km':'km'}
ENV_TABLES={'ambiente_setores':['tempo_utc','setor','variavel','n_total','n_validos','media','p10','p90'],'ambiente_perfis':['tempo_utc','setor','variavel','nivel_nativo','n_validos','media'],'qc_ambiente':['tempo_utc','colunas_pressao_invalidas','qvapor_invalidos','colunas','colunas_psfc_abaixo_p1','pontos_3d','vento_referencia']}
ENV_REQUIRED=('convergencia10_s1','w_max_ms','solo_T_superior_K','CAPE_Jkg','CIN_Jkg','LCL_m','LFC_m')

def fsync_path(path):
    fd=os.open(path,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def signature(path):
    p=Path(path);s=p.stat();return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}

def artifact_signature(path):
    return {'size':path.stat().st_size,'sha256':digest(path)}

def durable_json(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,default=str,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path);fsync_path(path.parent)

def record_valid(folder,identity,required=None):
    marker=folder/'checkpoint.json'
    if not marker.is_file():return False
    try:
        value=json.loads(marker.read_text())
        return value['identity']==identity and (required is None or set(value['files'])==set(required)) and all(
            (folder/n).is_file() and artifact_signature(folder/n)==s
            for n,s in value['files'].items()) and bool(value['files'])
    except (OSError,ValueError,KeyError,TypeError):return False

def publish_record(folder,identity,writer):
    """A failed or torn record is preserved; only it is recomputed."""
    if folder.exists():
        folder.rename(folder.with_name(folder.name+'.invalid-'+uuid.uuid4().hex))
    folder.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.writing-',dir=folder.parent))
    writer(tmp)
    paths=[p for p in tmp.iterdir() if p.is_file()]
    for p in paths:fsync_path(p)
    durable_json(tmp/'checkpoint.json',{'identity':identity,'files':{p.name:artifact_signature(p) for p in paths}})
    tmp.rename(folder);fsync_path(folder.parent)

def env_units(name):
    if name in ENV_UNITS:return ENV_UNITS[name]
    for suffix,unit in (('_K','K'),('_kgkg','kg kg-1'),('_kgms','kg m-1 s-1'),('_kgm2','kg m-2'),('_ms','m s-1'),('_Jkg','J kg-1'),('_mm','mm'),('_m','m AGL')):
        if name.endswith(suffix):return unit

def assemble_records(records,dest,static,attrs,precip=False):
    """Write the consolidated NetCDF directly on disk, one time_idx at a time.
    Immutable per-hour records allow recovery even if HDF5 is killed mid-write.
    Only one 2-D variable slice is read at a time during assembly.
    """
    from netCDF4 import Dataset,set_chunk_cache
    set_chunk_cache(size=4*1024*1024,nelems=127,preemption=0.75)
    records=list(records)
    if not records:raise ValueError('Sem registros para consolidação: '+str(dest))
    tmp=dest.with_name(dest.name+'.tmp')
    # A partial HDF5 assembly is never read as a valid checkpoint.
    if tmp.exists():tmp.rename(tmp.with_name(tmp.name+'.invalid-'+uuid.uuid4().hex))
    dims=static.XLAT.dims;shape=static.XLAT.shape;spec={}
    for folder,stamp in records:
        with Dataset(folder/'campos.nc') as src:
            for k,v in src.variables.items():
                if k=='time':continue
                if v.dimensions!=dims or v.shape!=shape:raise ValueError(f'Grade inválida: {folder}/{k}')
                spec.setdefault(k,{a:v.getncattr(a) for a in v.ncattrs() if a!='_FillValue'})
    with Dataset(tmp,'w',format='NETCDF4') as out:
        out.setncatts(attrs)
        out.createDimension('time',None)
        for d,n in zip(dims,shape):out.createDimension(d,n)
        t=out.createVariable('time','i8',('time',));t.units='seconds since 1970-01-01 00:00:00';t.calendar='proleptic_gregorian'
        for k,a in static.data_vars.items():
            if a.dims!=dims:continue
            arr=a.values;dtype='i1' if arr.dtype.kind=='b' else arr.dtype
            v=out.createVariable(k,dtype,dims,zlib=True,complevel=1)
            v[:]=arr
            v.setncatts({n:x for n,x in a.attrs.items() if n!='_FillValue'})
        for k,at in spec.items():
            if k in out.variables:raise ValueError(f'Campo duplicado: {k}')
            v=out.createVariable(k,'f4',('time',*dims),zlib=True,complevel=1,chunksizes=(1,*shape),fill_value=np.float32(np.nan))
            v.setncatts(at)
        out.sync()
    fsync_path(tmp)
    total=np.zeros(shape,'f4') if precip else None;peak=np.full(shape,-np.inf,'f4') if precip else None
    for time_idx,(folder,stamp) in enumerate(records):
        with Dataset(tmp,'a') as out,Dataset(folder/'campos.nc','r') as src:
            out.variables['time'][time_idx]=int(utc(stamp).timestamp())
            for k in spec:
                if k in src.variables:
                    v=out.variables[k];v.set_var_chunk_cache(size=max(4096,int(np.prod(shape))*4),nelems=1,preemption=1.0)
                    raw=src.variables[k][:];a=np.asarray(np.ma.filled(raw,np.nan),dtype='f4');del raw
                    v[time_idx]=a
                    if precip and k=='precip_horaria_mm':
                        total+=a;np.maximum(peak,a,out=peak)
                    del a,v
            out.sync()
        fsync_path(tmp)
        gc.collect()
    if precip:
        with Dataset(tmp,'a') as out:
            for k,a in [('precip_acumulada_mm',total),('precip_max_horaria_mm',peak)]:
                v=out.createVariable(k,'f4',dims,zlib=True,complevel=1,fill_value=np.float32(np.nan));v.units='mm';v[:]=a
            out.sync()
    fsync_path(tmp);os.replace(tmp,dest);fsync_path(dest.parent)

def write_fields(path,fields,dims,units):
    from netCDF4 import Dataset
    if not fields:raise ValueError('Nenhum campo para gravar')
    shape=next(iter(fields.values())).shape
    with Dataset(path,'w',format='NETCDF4') as out:
        for dim,n in zip(dims,shape):out.createDimension(dim,n)
        for k,value in fields.items():
            if value.shape!=shape:raise ValueError(f'Grade incoerente: {k}')
            var=out.createVariable(k,'f4',dims,zlib=True,complevel=1,fill_value=np.float32(np.nan))
            var.set_var_chunk_cache(size=max(4096,int(np.prod(shape))*4),nelems=1,preemption=1.0)
            unit=units(k)
            if unit:var.units=unit
            var[:]=np.asarray(value,dtype='float32')
            del var
        out.sync()
    fsync_path(path)

def join_csv(records,source,dest,columns):
    """Stream scalar rows; no table spanning all hours is accumulated."""
    tmp=dest.with_name(dest.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for folder,_ in records:
            with (folder/source).open(encoding='utf-8',newline='') as g:
                reader=csv.reader(g)
                if next(reader)!=columns:raise ValueError(f'Cabeçalho alterado: {folder/source}')
                writer.writerows(reader)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,dest);fsync_path(dest.parent)

def expected_env_rows(src,d,report):
    index=pd.read_csv(src/'wrf'/f'{d}_indice.csv')
    start,end=utc(report['inicio_utc']),utc(report['fim_utc'])
    rows=[]
    for row in index.itertuples():
        t=utc(row.tempo_utc)
        if start<=t<=end and t==t.floor('h'):
            rows.append((t,row))
    rows.sort(key=lambda a:a[0])
    if len({t for t,_ in rows})!=len(rows):raise ValueError(f'{d}: horários ambientais duplicados')
    return rows

def env_product_paths(stage,d):
    return [stage/f'{d}_ambiente.nc']+[stage/f'{d}_{n}.csv' for n in ENV_TABLES]

def inspect_env_product(stage,d,expected,static):
    """Validate the complete legacy or checkpointed domain without loading a cube."""
    paths=env_product_paths(stage,d)
    if not all(p.is_file() and p.stat().st_size>0 for p in paths):return None
    stamps=pd.DatetimeIndex([t for t,_ in expected])
    try:
        with xr.open_dataset(paths[0],cache=False) as ds:
            if not pd.DatetimeIndex(utc(ds.time.values)).equals(stamps):return None
            if ds.XLAT.dims!=static.XLAT.dims or not np.array_equal(ds.XLAT.values,static.XLAT.values,equal_nan=True) or not np.array_equal(ds.XLONG.values,static.XLONG.values,equal_nan=True):return None
            fields={k for k,v in ds.data_vars.items() if v.dims==('time',*static.XLAT.dims)}
            if not fields or 'CAPE_Jkg' not in fields:return None
            # Force reads of each time/field, one 2-D slice, to reject truncated files.
            cape=False
            for i in range(len(stamps)):
                for k in fields:
                    a=ds[k].isel(time=i).values
                    if k=='CAPE_Jkg' and np.isfinite(a).any():cape=True
        qc=pd.read_csv(stage/f'{d}_qc_ambiente.csv')
        if not set(ENV_TABLES['qc_ambiente'])<=set(qc) or not pd.DatetimeIndex(utc(qc.tempo_utc)).equals(stamps):return None
        for n in ('ambiente_setores','ambiente_perfis'):
            cols=ENV_TABLES[n];seen=set();counts={};rowcounts={}
            for a in pd.read_csv(stage/f'{d}_{n}.csv',chunksize=50000):
                if list(a.columns)!=cols:return None
                for t,k,v in zip(utc(a.tempo_utc),a.setor,a.variavel):
                    seen.add(t);counts.setdefault(t,set()).add((k,v));rowcounts[t]=rowcounts.get(t,0)+1
            if seen!=set(stamps) or not counts or any(v!=next(iter(counts.values())) for v in counts.values()) or len(set(rowcounts.values()))!=1:return None
            if n=='ambiente_setores' and any({v for _,v in x}!=fields for x in counts.values()):return None
        return {'qc':qc.to_dict('records'),'fields':sorted(fields),'cape':cape,'stamps':len(stamps),'failures':[]}
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):return None

def accept_environment(report,d,info):
    report['qc_modelo'].extend(f'{d} {q["tempo_utc"]}: {q["colunas_pressao_invalidas"]}/{q["colunas"]} colunas de pressão inválidas; {q["qvapor_invalidos"]}/{q["pontos_3d"]} QVAPOR inválidos; {q["colunas_psfc_abaixo_p1"]}/{q["colunas"]} PSFC <= p1' for q in info['qc'] if q['colunas_pressao_invalidas'] or q['qvapor_invalidos'] or q['colunas_psfc_abaixo_p1'])
    report['pendencias'].extend(info['failures'])
    if info['stamps']!=int((utc(report['fim_utc'])-utc(report['inicio_utc'])).total_seconds()/3600)+1:report['pendencias'].append(f'{d}: cobertura ambiental horária incompleta.')
    if info['stamps']:
        for k in ENV_REQUIRED:
            if k not in info['fields']:report['pendencias'].append(f'{d}: {k} indisponível nos históricos.')
        if not info['cape']:report['pendencias'].append(f'{d}: nenhuma coluna com CAPE completo; consultar QC e suporte vertical.')

def recover_environment(src,stage,d,report,expected,static,base):
    """Adopt a complete pre-checkpoint domain only from a matched legacy base.
    The original directory and its hard links remain untouched.
    """
    if base==stage or not (base/'manifesto.json').is_file() or not expected:return None
    sources=[src/'wrf'/f'{d}_indice.csv',base/f'{d}.nc',*[Path(row.arquivo) for _,row in expected]]
    newest=max(p.stat().st_mtime_ns for p in sources)
    candidates=sorted((p for p in stage.parent.glob('.m3-*') if p!=stage and not p.name.startswith('.m3-checkpoint-')),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for candidate in candidates:
        try:
            # The old staging folder must contain the entire exact legacy base.
            basefiles=[p for p in base.iterdir() if p.is_file() and p.name!='manifesto.json']
            if not all((candidate/p.name).is_file() and ((candidate/p.name).stat().st_size,(candidate/p.name).stat().st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns) for p in basefiles):continue
            if not all(p.stat().st_mtime_ns>=newest for p in env_product_paths(candidate,d)):continue
            info=inspect_env_product(candidate,d,expected,static)
            if info is None:continue
            for p in env_product_paths(candidate,d):
                target=stage/p.name
                if target.exists():target.rename(target.with_name(target.name+'.invalid-'+uuid.uuid4().hex))
                link_readonly(p,target)
            print(f'M3 {d} ambiente recuperado de estágio anterior: {candidate}',flush=True)
            return info
        except (OSError,ValueError,KeyError):continue
    return None

class EnvironmentalInputError(ValueError):pass

ENV_RECORD_FILES=('campos.nc','ambiente_setores.csv','ambiente_perfis.csv','qc_ambiente.csv','resumo.json')

def compute_environment_record(tmp,grid,ident):
    """Apenas um registro WRF por processo. Nenhum campo 3D volta ao supervisor."""
    from netCDF4 import set_chunk_cache
    # Limite por variável na abertura dos históricos; não altera valores.
    set_chunk_cache(size=4*1024*1024,nelems=127,preemption=0.75)
    stamp=utc(ident['tempo']);rawfile=ident['path'];registro=int(ident['registro'])
    if signature(rawfile)!={k:ident[k] for k in ('path','size','mtime_ns')}:
        raise RuntimeError(f'Histórico alterado antes da leitura: {rawfile}')
    with xr.set_options(file_cache_maxsize=1):
        with xr.open_dataset(grid,cache=False) as ds:
            dims=ds.XLAT.dims;masks={'dominio_integral':np.ones(ds.XLAT.shape,bool),**{k[8:]:ds[k].values.astype(bool) for k in ds if k.startswith('mascara_')}}
        with xr.open_dataset(rawfile,decode_times=False,cache=False) as raw:
            try:fields,profiles,q=environment(raw,registro)
            except ValueError as exc:raise EnvironmentalInputError(str(exc)) from exc
        write_fields(tmp/'campos.nc',fields,dims,env_units)
        with (tmp/'ambiente_setores.csv').open('w',encoding='utf-8',newline='') as f,(tmp/'ambiente_perfis.csv').open('w',encoding='utf-8',newline='') as g:
            wr,pr=csv.writer(f),csv.writer(g);wr.writerow(ENV_TABLES['ambiente_setores']);pr.writerow(ENV_TABLES['ambiente_perfis'])
            for name,mask in masks.items():
                for k,v in fields.items():
                    a=v[mask];vv=a[np.isfinite(a)]
                    wr.writerow((stamp,name,k,len(a),len(vv),float(vv.mean()) if len(vv) else '',float(np.quantile(vv,.1)) if len(vv) else '',float(np.quantile(vv,.9)) if len(vv) else ''))
                    del a,vv
                for k,v in profiles.items():
                    a=v[:,mask];count=np.isfinite(a).sum(axis=1);means=np.divide(np.nansum(a,axis=1),count,out=np.full(len(a),np.nan),where=count>0)
                    pr.writerows((stamp,name,k,i,int(n),float(m) if np.isfinite(m) else '') for i,(n,m) in enumerate(zip(count,means)))
                    del a,count,means
        q={'tempo_utc':str(stamp),**q}
        pd.DataFrame([q],columns=ENV_TABLES['qc_ambiente']).to_csv(tmp/'qc_ambiente.csv',index=False)
        durable_json(tmp/'resumo.json',{'qc':q,'fields':sorted(fields),'cape':bool('CAPE_Jkg' in fields and np.isfinite(fields['CAPE_Jkg']).any())})
        if signature(rawfile)!={k:ident[k] for k in ('path','size','mtime_ns')}:
            raise RuntimeError(f'Histórico alterado durante leitura: {rawfile}')
        del fields,profiles,masks
        gc.collect()
    # Dados e tabelas fechados antes de retornar; o supervisor confirma e publica.
    for n in ENV_RECORD_FILES:fsync_path(tmp/n)

def worker_environment_main(argv):
    """Entrada interna, não constitui módulo ou etapa científica adicional."""
    p=argparse.ArgumentParser()
    p.add_argument('--grid',type=Path,required=True);p.add_argument('--diretorio',type=Path,required=True)
    p.add_argument('--identidade',required=True);p.add_argument('--pai',type=int,required=True)
    args=p.parse_args(argv)
    # Linux: se o supervisor desaparecer, não deixar um worker órfão gravando.
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGTERM,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_PDEATHSIG')
    if os.getppid()!=args.pai:return 75
    start=time.monotonic()
    try:
        compute_environment_record(args.diretorio,args.grid,json.loads(args.identidade))
    except EnvironmentalInputError as exc:
        durable_json(args.diretorio/'erro_entrada.json',{'erro':str(exc)})
        return 65
    finally:
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        print(f'M3 worker PID={os.getpid()} pico_RSS_MiB={peak:.1f} duracao_s={time.monotonic()-start:.1f}',flush=True)
    return 0

def run_environment_record(tmp,grid,ident):
    """Processo novo, sem reutilizar a arena do Python/NumPy/HDF5 de outro horário."""
    args=[sys.executable,'-u',str(Path(__file__).resolve()),'--_worker-ambiente',
          '--grid',str(grid),'--diretorio',str(tmp),'--identidade',json.dumps(ident),
          '--pai',str(os.getpid())]
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key]='1'
    # O worker também mantém a mesma trava da pipeline enquanto estiver vivo.
    # Em chamadas unitárias/diretas, o descritor pode não existir.
    pass_fds=()
    try:
        if os.path.realpath('/proc/self/fd/9')==str((HERE/'estado'/'execucao.lock').resolve()):pass_fds=(9,)
    except OSError:pass
    start=time.monotonic()
    result=subprocess.run(args,env=env,pass_fds=pass_fds,stdin=subprocess.DEVNULL,check=False)
    rc=result.returncode
    if rc==65 and (tmp/'erro_entrada.json').is_file():
        raise EnvironmentalInputError(json.loads((tmp/'erro_entrada.json').read_text())['erro'])
    if rc:
        why=f'sinal {signal.Signals(-rc).name} ({-rc})' if rc<0 else f'código {rc}'
        print(f'ERRO: Worker ambiental interrompido: {ident["tempo"]}; {why}; {time.monotonic()-start:.1f}s; checkpoint não publicado: {tmp}',flush=True)
        raise SystemExit(128-rc if rc<0 else rc)
    if not all((tmp/n).is_file() for n in ENV_RECORD_FILES):
        raise RuntimeError(f'Worker não produziu todos os artefatos: {tmp}')
    if signature(ident['path'])!={k:ident[k] for k in ('path','size','mtime_ns')}:
        raise RuntimeError(f'Histórico alterado durante leitura: {ident["path"]}')


def write_environment(src,stage,d,report,base=None):
    base=stage if base is None else base
    expected=expected_env_rows(src,d,report)
    with xr.open_dataset(stage/f'{d}.nc',cache=False) as ds:
        static=ds[['XLAT','XLONG']].load()
    checkpoint=stage/'.checkpoint'/d/'ambiente';checkpoint.mkdir(parents=True,exist_ok=True)
    done=checkpoint/'dominio.json'
    identity={'records':[{'tempo':str(t),'registro':int(row.registro),**signature(row.arquivo)} for t,row in expected]}
    if done.is_file():
        try:
            saved=json.loads(done.read_text())
            if saved['identity']==identity and set(saved['files'])=={p.name for p in env_product_paths(stage,d)} and all((stage/n).is_file() and artifact_signature(stage/n)==v for n,v in saved['files'].items()):
                print(f'M3 {d} ambiente: domínio reutilizado',flush=True);accept_environment(report,d,saved['info']);return
        except (OSError,ValueError,KeyError,TypeError):pass
    info=recover_environment(src,stage,d,report,expected,static,base)
    if info is not None:
        durable_json(done,{'identity':identity,'files':{p.name:artifact_signature(p) for p in env_product_paths(stage,d)},'info':info})
        accept_environment(report,d,info);return
    records=[];failures=[];fields_seen=set();cape=False;qc=[]
    for index,(stamp,row) in enumerate(expected):
        folder=checkpoint/f'{index:06d}'
        ident=identity['records'][index]
        try:
            if not record_valid(folder,ident,ENV_RECORD_FILES):
                print(f'M3 {d} ambiente {index+1}/{len(expected)} {stamp} iniciando worker',flush=True)
                publish_record(folder,ident,lambda tmp:run_environment_record(tmp,stage/f'{d}.nc',ident));state='gravado'
            else:state='reutilizado'
            summary=json.loads((folder/'resumo.json').read_text());qc.append(summary['qc']);fields_seen.update(summary['fields']);cape=cape or summary['cape'];records.append((folder,stamp))
            print(f'M3 {d} ambiente {index+1}/{len(expected)} {stamp} {state}',flush=True)
        except EnvironmentalInputError as exc:
            # Scientific input errors remain visible; IO/system errors abort and resume.
            failures.append(f'{d} {stamp}: {exc}');print(f'M3 {d} ambiente {stamp}: {exc}',flush=True)
        finally:gc.collect()
    for n,columns in ENV_TABLES.items():join_csv(records,n+'.csv',stage/f'{d}_{n}.csv',columns)
    if records:assemble_records(records,stage/f'{d}_ambiente.nc',static,{'metodo':ENV_METHOD})
    info={'qc':qc,'fields':sorted(fields_seen),'cape':cape,'stamps':len(records),'failures':failures}
    # Complete domain checkpoint is committed only after every consolidated artifact.
    if records and len(records)==len(expected):
        durable_json(done,{'identity':identity,'files':{p.name:artifact_signature(p) for p in env_product_paths(stage,d)},'info':info})
    accept_environment(report,d,info)


def rain_structure(stage,report,thresholds):
    from scipy.ndimage import label
    rows=[]; phases0={'integracao':[report['inicio_utc'],report['fim_utc']],**report.get('fases_intervalos',{})}
    for d,v in report['dominios'].items():
        if v['status']!='CONCLUIDO':continue
        with xr.open_dataset(stage/f'{d}.nc',cache=False) as ds:
            times=utc(ds.time.values); masks={'dominio_integral':np.ones(ds.XLAT.shape,bool),**{k[8:]:ds[k].values.astype(bool) for k in ds if k.startswith('mascara_')}}; lat=ds.XLAT.values; lon=ds.XLONG.values
            area=np.full(lat.shape,np.nan); method='área física não disponível'
            env=stage/f'{d}_ambiente.nc'
            if env.is_file():
                with xr.open_dataset(env,cache=False) as ed:
                    if 'area_celula_km2' in ed:area=ed.area_celula_km2.isel(time=0).values;method='AREA2D ou DX/DY e fator de mapa WRF'
            tr=Transformer.from_crs(4326,CRS.from_proj4(f'+proj=aeqd +lat_0={lat.mean()} +lon_0={lon.mean()} +datum=WGS84 +units=m'),always_xy=True);x,y=tr.transform(lon,lat)
            for phase,(l,r) in phases0.items():
                sel=(times>utc(l))&(times<=utc(r)); indices=np.flatnonzero(sel)
                if not len(indices):continue
                histories={}
                for ix in indices:
                    ts=times[ix];arr=ds.precip_horaria_mm.isel(time=int(ix)).values
                    for setor,mask in masks.items():
                        for th in thresholds:
                            last=histories.get((setor,th))
                            valid=np.isfinite(arr)&mask;hit=valid&(arr>=th); n=int(hit.sum()); lab,count=label(hit,np.ones((3,3),int)); weights=arr[hit]; orientation=np.nan;vel=np.nan; largest=np.nan; clon=clat=np.nan
                            if n:
                                w=weights*area[hit] if np.isfinite(area[hit]).all() else weights;cx=float(np.average(x[hit],weights=w));cy=float(np.average(y[hit],weights=w));clon,clat=tr.transform(cx,cy,direction='INVERSE')
                                if n>1:
                                    a=x[hit]-cx;b=y[hit]-cy;cov=np.array([[np.average(a*a,weights=w),np.average(a*b,weights=w)],[np.average(a*b,weights=w),np.average(b*b,weights=w)]]);vals,vecs=np.linalg.eigh(cov)
                                    if vals[1]>0 and not np.isclose(vals[0],vals[1]):orientation=float(np.degrees(np.arctan2(vecs[0,1],vecs[1,1]))%180)
                                if last is not None and (ts-last[0]).total_seconds()==3600:vel=float(np.hypot(cx-last[1],cy-last[2])/3600)
                                last=(ts,cx,cy)
                                if np.isfinite(area[hit]).all():largest=float(np.bincount(lab[hit],weights=area[hit])[1:].max())
                            else:last=None
                            histories[(setor,th)]=last
                            rows.append((d,phase,setor,ts,th,int(valid.sum()),n,int(count),float(area[valid].sum()) if np.isfinite(area[valid]).all() and valid.any() else np.nan,float(area[hit].sum()) if np.isfinite(area[valid]).all() and valid.any() else np.nan,largest,clat,clon,orientation,vel,method))
    pd.DataFrame(rows,columns=['dominio','fase','setor','fim_utc','limiar_mm_h','celulas_validas','celulas_chuva','componentes_8_conexos_chuva','area_valida_km2','area_chuva_km2','maior_componente_km2','centro_chuva_lat','centro_chuva_lon','orientacao_eixo_chuva_graus_N_mod180','velocidade_centro_chuva_ms','metodo_area']).to_csv(stage/'estrutura_chuva_simulada.csv',index=False)

def finalize_additions(cfg,c,e,src,base,stage,report):
    report['limitacoes']=[];report['qc_modelo']=[];report['pendencias']=[]
    m1report=json.loads((src/'manifesto.json').read_text()); report['M1_origem']=m1report.get('status'); report['M1_status_aplicavel']='COMPLETO' if m1report.get('setores_sha256') and all(classify_message(w)=='limitacao_observacional' for w in m1report.get('avisos',[])) else m1report.get('status'); report['M1_manifesto_preservado']=str(src/'manifesto.json')
    for msg in report.get('avisos',[]):
        kind=classify_message(msg)
        if kind=='limitacao_observacional':report['limitacoes'].append(msg)
        elif kind=='qc_modelo':
            if not cfg['ANALISE'].get('diagnostico_vertical'):report['qc_modelo'].append(msg)
        elif 'pressão não monotônica/inválida' in msg:report['qc_modelo'].append('Produto anterior: '+msg+'; consultar QC por coluna do complemento ambiental.')
        else:report['pendencias'].append(msg)
    report['nao_calculado']=[];report['limitacoes']+=['FSS/SAL/MODE: sem campo de precipitação observada em grade compatível; não substituído por PNG.', 'Radar PNG: organização e evolução qualitativas, sem conversão de refletividade em chuva.','GOES C13: sem proxy simulado homologado; comparação quantitativa não realizada.']
    pair_state=stage/'.checkpoint'/'pares.json'
    pair_state.parent.mkdir(parents=True,exist_ok=True)
    pair_names=('pares_fases.csv','metricas_fases.csv','estacoes_fases.csv','metricas_C_REF.csv','estacoes_C_REF.csv')
    saved=json.loads(pair_state.read_text()) if pair_state.is_file() else None
    if saved and set(saved['files'])==set(pair_names) and all((stage/n).is_file() and artifact_signature(stage/n)==v for n,v in saved['files'].items()):
        report.clear();report.update(saved['report']);print('M3 pares/fases reutilizados',flush=True)
    else:
        print('M3 pares/fases: iniciando',flush=True);extend_pairs(base,stage,cfg,c,report)
        for n in pair_names:fsync_path(stage/n)
        durable_json(pair_state,{'files':{n:artifact_signature(stage/n) for n in pair_names},'report':report})
        print('M3 pares/fases: concluídos',flush=True)
    if cfg['ANALISE'].get('diagnostico_vertical'):
        for d,v in report['dominios'].items():
            if v['status']=='CONCLUIDO':write_environment(src,stage,d,report,base)
        report['limitacoes'].append('Vento normal à costa mais próxima e w orográfico cinemático são proxies, não identificação causal de brisa ou mecanismo. Componentes conexos de chuva simulada não são objetos convectivos homologados; organização observacional qualitativa.')
    rain_structure(stage,report,cfg['ANALISE']['limiares_mm_h'])
    # Preserve previous avisos for traceability, but only actual blocking implementation/QC issues count.
    report['status']='PARCIAL' if report['pendencias'] or any(v['status']!='CONCLUIDO' or v.get('incrementos_invalidos',0) for v in report['dominios'].values()) else 'CONCLUIDO'
    if any(v['status']!='CONCLUIDO' or v.get('incrementos_invalidos',0) for v in report['dominios'].values()):report['pendencias'].append('Precipitação: domínio/intervalo inválido; consulte QC.')
    report['nao_calculado']=list(report['pendencias'])
    return report


def previous_closure_key(paths,extra):
    meta=HERE/'estado'/'metadados_codigo_fechamento.json'
    if not meta.is_file():return None
    saved=json.loads(meta.read_text())
    script=Path(__file__)
    if saved.get('path')!=str(script) or saved.get('sha256')!='c2dad3069ba394d52fea5bc4ede249194199e0b37ba541b2583d7e7032781e05':return None
    h=hashlib.sha256(json.dumps(extra,sort_keys=True,default=str).encode())
    for p in sorted([*paths,script]):
        if p==script:size,mtime=saved['size'],saved['mtime_ns']
        else:s=p.stat();size,mtime=s.st_size,s.st_mtime_ns
        h.update(f'{p}:{size}:{mtime}'.encode())
    return h.hexdigest()[:20]

def reuse_published(dest):
    if not (dest/'manifesto.json').is_file():return False
    previous=json.loads((dest/'manifesto.json').read_text())
    needed=[dest/n for n in ('pares.csv','metricas.csv','series.csv','maximos.csv','pares_fases.csv','metricas_fases.csv','estacoes_fases.csv','metricas_C_REF.csv','estacoes_C_REF.csv','estrutura_chuva_simulada.csv')]
    needed += [dest/f'{d}.nc' for d,v in previous['dominios'].items() if v['status']=='CONCLUIDO']
    if not all(x.is_file() and x.stat().st_size>0 for x in needed):
        raise RuntimeError(f'Cache M3 incompleto: {dest}; preservar e investigar')
    for d,v in previous['dominios'].items():
        if v['status']!='CONCLUIDO':continue
        with xr.open_dataset(dest/f'{d}.nc',cache=False) as ds:
            if ds.sizes['time']!=v['horas']:raise ValueError(f'Cache M3: cobertura incompatível {dest}/{d}.nc')
        q=dest/f'{d}_ambiente.nc'
        if q.is_file():
            with xr.open_dataset(q,cache=False) as ds:
                if not ds.sizes.get('time'):raise ValueError(f'Cache M3 ambiental vazio {q}')
            if not all(p.is_file() and p.stat().st_size>0 for p in env_product_paths(dest,d)):raise ValueError(f'Cache M3 ambiental incompleto {dest}/{d}')
    print('M3 reutilizado',dest,flush=True);return True

def resume_location(config,c,e):
    cfg=yaml.safe_load(Path(config).read_text());spec=cfg['ANALISE']
    src=Path(cfg['PROCESSADOS'])/c/e
    files=[p for p in src.rglob('*') if p.is_file() and p.name!='execucao.log']
    extra={'analysis':spec,'caso':c,'experimento':e};context=observed_context(cfg,c)
    key=fingerprint(files+[p for p in context.values() if p.is_file()],{**extra,'contexto':context,'codigo_m3_sha256':M3_NUMERICAL_SIGNATURE})
    return src,Path(spec['resultados'])/c/e/'M3'/('.m3-checkpoint-'+key)

def verify_resume(config,c,e,domain,min_hours,completed_domains=()):
    """Read-only preflight: exact cache key, source identity and every file checksum."""
    src,stage=resume_location(config,c,e)
    report=json.loads((src/'manifesto.json').read_text())
    if not stage.is_dir():raise RuntimeError(f'Estágio original não localizado: {stage}')
    for d in completed_domains:
        info=json.loads((stage/'.checkpoint'/d/'ambiente'/'dominio.json').read_text())
        expected=expected_env_rows(src,d,report)
        identity={'records':[{'tempo':str(t),'registro':int(row.registro),**signature(row.arquivo)} for t,row in expected]}
        if info['identity']!=identity or set(info['files'])!={p.name for p in env_product_paths(stage,d)} or not all((stage/n).is_file() and artifact_signature(stage/n)==v for n,v in info['files'].items()):
            raise RuntimeError(f'Checkpoint de domínio inválido: {stage}/{d}')
        print(f'{e} {d}: domínio completo validado',flush=True)
    required=ENV_RECORD_FILES
    expected=expected_env_rows(src,domain,report);valid=[]
    for i,(stamp,row) in enumerate(expected):
        ident={'tempo':str(stamp),'registro':int(row.registro),**signature(row.arquivo)}
        folder=stage/'.checkpoint'/domain/'ambiente'/f'{i:06d}'
        valid.append(record_valid(folder,ident,required))
    if len(valid)<min_hours or not all(valid[:min_hours]):
        raise RuntimeError(f'Checkpoints esperados não íntegros: {stage}/{domain}; {sum(valid)}/{len(valid)} válidos. Nenhum reprocessamento iniciado.')
    next_index=next((i+1 for i,v in enumerate(valid) if not v),None)
    print(f'{e} {domain}: {sum(valid)}/{len(valid)} checkpoints íntegros; próximo horário: {next_index if next_index is not None else "consolidação"}',flush=True)
    return stage

def run(config,c,e):
    cfg=yaml.safe_load(Path(config).read_text()); spec=cfg['ANALISE']; src=Path(cfg['PROCESSADOS'])/c/e; mf=json.loads((src/'manifesto.json').read_text()); start,end=utc(mf['inicio_utc']),utc(mf['fim_utc']); phase=phases(cfg,c,start,end)
    files=[p for p in src.rglob('*') if p.is_file() and p.name!='execucao.log'];extra={'analysis':spec,'caso':c,'experimento':e};context=observed_context(cfg,c);context_files=[p for p in context.values() if p.is_file()]
    provenance={**extra,'contexto':context}
    key=fingerprint(files+context_files,{**provenance,'codigo_m3_sha256':M3_NUMERICAL_SIGNATURE})
    parent=Path(spec['resultados'])/c/e/'M3';dest=parent/key
    if reuse_published(dest):return dest
    prior=previous_closure_key(files+context_files,provenance)
    if prior and reuse_published(parent/prior):return parent/prior
    parent.mkdir(parents=True,exist_ok=True);stage=parent/('.m3-checkpoint-'+key);stage.mkdir(exist_ok=True)
    if (stage/'manifesto.json').is_file() and reuse_published(stage):
        stage.rename(dest);fsync_path(dest.parent);return dest
    oldkey=legacy_fingerprint(files,{**extra,'analysis':legacy_analysis_spec(spec)},'03_processar_verificar.py'); old=parent/oldkey if oldkey else None
    if old and (old/'manifesto.json').is_file():
        previous=json.loads((old/'manifesto.json').read_text()); needed=[old/n for n in ('pares.csv','metricas.csv','estacoes.csv','series.csv','maximos.csv')]+[old/f'{d}.nc' for d in mf['dominios']]
        if all(x.is_file() and x.stat().st_size>0 for x in needed) and all(previous['dominios'].get(d,{}).get('status')=='CONCLUIDO' and previous['dominios'][d].get('incrementos_invalidos')==0 for d in mf['dominios']):
            print('M3 base numérica reutilizada',old,flush=True)
            for x in old.iterdir():
                if x.is_file() and x.name!='manifesto.json' and not (stage/x.name).exists():link_readonly(x,stage/x.name)
            report=dict(previous,base_m3=str(old)); finalize_additions(cfg,c,e,src,old,stage,report); durable_json(stage/'manifesto.json',report); stage.rename(dest);fsync_path(dest.parent); print('M3',report['status'],dest,flush=True); return dest
    if (HERE/'estado'/'metadados_codigo_anterior.json').is_file() and any(parent.glob('*/manifesto.json')):
        raise RuntimeError(f'M3: cache anterior existente mas chave/entradas não confirmadas ({parent}); preservado sem reprocessar chuva automaticamente.')
    report={'caso':c,'experimento':e,'inicio_utc':str(start),'fim_utc':str(end),'avisos':list(mf.get('avisos',[])),'dominios':{},'nao_calculado':['CAPE/CIN, LCL/LFC, theta-e, cisalhamento, convergência, brisa, transporte e diagnósticos de objetos: método/insumos não qualificados','FSS/SAL/MODE: sem precipitação observada em grade compatível','Radar PNG: sem refletividade quantitativa/georreferenciamento homologado','GOES: sem proxy simulado homologado; comparação quantitativa não realizada','Fases/população B ou C_REF não presumidas; métricas por pares elegíveis e janela cadastrada']}
    obsfile=src/'cartografia'/'observacoes_setorizadas.csv'; obsfile=obsfile if obsfile.is_file() and mf.get('setores_sha256') else src/'observacoes'/'observacoes_harmonizadas.csv'
    obs=pd.read_csv(obsfile,dtype={'codigo':str}) if obsfile.is_file() else pd.DataFrame()
    if not obs.empty: obs['inicio_utc']=utc(obs.inicio_utc); obs['fim_utc']=utc(obs.fim_utc)
    allpairs=[];maxima=[];series=[]
    basecheck=stage/'.checkpoint'/'base';basecheck.mkdir(parents=True,exist_ok=True)
    maxcols=['dominio','fase','setor','metrica','mm','latitude','longitude','n_grade'];seriescols=['dominio','fase','setor','fim_utc','media_mm','max_mm','celulas_chuva','celulas_validas']
    for d in mf['dominios']:
        marker=basecheck/d/'dominio.json'
        if marker.is_file():
            saved=json.loads(marker.read_text())
            if all((stage/n).is_file() and artifact_signature(stage/n)==v for n,v in saved['files'].items()):
                report['dominios'][d]=saved['report'];report['avisos'].extend(saved['avisos'])
                allpairs.append(pd.read_csv(basecheck/d/'pares.csv',dtype={'codigo':str},parse_dates=['inicio_utc','fim_utc']))
                maxima.extend(pd.read_csv(basecheck/d/'maximos.csv').itertuples(index=False,name=None))
                series.extend(pd.read_csv(basecheck/d/'series.csv').itertuples(index=False,name=None));print('M3 base domínio reutilizado',d,flush=True);continue
        print('M3',c,e,d,flush=True)
        try:
            index=pd.read_csv(src/'wrf'/f'{d}_indice.csv')
            with xr.open_dataset(index.arquivo.iloc[0],decode_times=False,cache=False) as raw:
                if float(raw.attrs.get('BUCKET_MM',-1))>0 or any(k in raw and np.any(raw[k].isel(Time=0).values!=0 if 'Time' in raw[k].dims else raw[k].values!=0) for k in ('I_RAINC','I_RAINNC')):raise ValueError('bucket de precipitação requer reconstrução dos contadores')
            with xr.open_dataset(src/'wrf'/f'{d}.nc',cache=False) as ds:
                side=src/'cartografia'/f'mascaras_{d}.nc';masks_ds=xr.load_dataset(side) if side.is_file() and mf.get('setores_sha256') else xr.Dataset()
                merged=xr.merge([ds.drop_vars([k for k in ds if k.startswith('mascara_')] if not mf.get('setores') or not masks_ds.data_vars and any(w.startswith('Setorização não aplicada:') for w in mf.get('avisos',[])) else list(masks_ds.data_vars),errors='ignore'),masks_ds])
                out,bad=hourly(merged,spec['tolerancia_negativa_mm'],stage/f'{d}.nc',basecheck/d/'chuva')
            with out:
                masks={'dominio_integral':np.ones(out.XLAT.shape,bool),**{k[8:]:out[k].values.astype(bool) for k in out if k.startswith('mascara_')}}
                pairs_d=pairing(out,obs,d,spec['raios_km'][d],phase)
                times=utc(out.time.values);lat=out.XLAT.values;lon=out.XLONG.values;max_d=[];series_d=[]
                for name,(a,b) in phase.items():
                    sel=np.flatnonzero((times>a)&(times<=b));total=np.zeros(lat.shape,'f4');peak=np.full(lat.shape,-np.inf,'f4')
                    for ix in sel:
                        field=out.precip_horaria_mm.isel(time=int(ix)).values;total+=field;np.maximum(peak,field,out=peak)
                        for sector,mask in masks.items():
                            x=field[mask];valid=np.isfinite(x);series_d.append((d,name,sector,times[ix],float(x[valid].mean()) if valid.any() else np.nan,float(x[valid].max()) if valid.any() else np.nan,int((x[valid]>=spec['limiares_mm_h'][0]).sum()),int(valid.sum())))
                    for sector,mask in masks.items():
                        for k,arr in [('acumulado',total),('max_horaria',peak)]:
                            v=np.where(mask,arr,np.nan)
                            if np.isfinite(v).any():
                                ix=np.unravel_index(np.nanargmax(v),v.shape);max_d.append((d,name,sector,k,float(v[ix]),float(lat[ix]),float(lon[ix]),int(np.isfinite(v).sum())))
            dr={'status':'CONCLUIDO','horas':len(times),'incrementos_invalidos':bad};warnings=[f'{d}: {bad} incrementos negativos/não finitos, mantidos como ausentes'] if bad else []
            directory=basecheck/d;directory.mkdir(parents=True,exist_ok=True)
            pairs_d.to_csv(directory/'pares.csv',index=False);pd.DataFrame(max_d,columns=maxcols).to_csv(directory/'maximos.csv',index=False);pd.DataFrame(series_d,columns=seriescols).to_csv(directory/'series.csv',index=False)
            paths=[stage/f'{d}.nc',*[directory/n for n in ('pares.csv','maximos.csv','series.csv')]]
            for f in paths:fsync_path(f)
            durable_json(marker,{'report':dr,'avisos':warnings,'files':{str(f.relative_to(stage)):artifact_signature(f) for f in paths}})
            allpairs.append(pairs_d);maxima.extend(max_d);series.extend(series_d);report['dominios'][d]=dr;report['avisos'].extend(warnings)
        except ValueError as exc:
            report['dominios'][d]={'status':'FALHA','erro':str(exc)};report['avisos'].append(f'{d}: {exc}');print('M3 falha',d,exc,flush=True)
    if not any(v['status']=='CONCLUIDO' for v in report['dominios'].values()): raise RuntimeError(f'M3 sem domínios válidos; estágio {stage}; {report["avisos"]}')
    p=pd.concat(allpairs,ignore_index=True) if allpairs else pd.DataFrame(columns=KEY+['obs_mm','wrf_mm','motivo','n_grade']); p.to_csv(stage/'pares.csv',index=False); a,b=summarize_pairs(p,spec['limiares_mm_h']); a.to_csv(stage/'metricas.csv',index=False); b.to_csv(stage/'estacoes.csv',index=False)
    pd.DataFrame(maxima,columns=['dominio','fase','setor','metrica','mm','latitude','longitude','n_grade']).to_csv(stage/'maximos.csv',index=False); pd.DataFrame(series,columns=['dominio','fase','setor','fim_utc','media_mm','max_mm','celulas_chuva','celulas_validas']).to_csv(stage/'series.csv',index=False)
    if not p.empty: p.groupby(['dominio','rede','motivo'],dropna=False).size().rename('n').to_csv(stage/'qc_pares.csv')
    finalize_additions(cfg,c,e,src,stage,stage,report); durable_json(stage/'manifesto.json',report); stage.rename(dest);fsync_path(dest.parent); print('M3',report['status'],dest,flush=True); return dest

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--_worker-ambiente':sys.exit(worker_environment_main(sys.argv[2:]))
    a=argparse.ArgumentParser(); a.add_argument('--config',type=Path,default=HERE/'config.yaml'); a.add_argument('--caso',required=True); a.add_argument('--experimento',required=True); x=a.parse_args(); run(x.config,x.caso,x.experimento)
