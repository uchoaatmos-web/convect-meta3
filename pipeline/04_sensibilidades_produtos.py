#!/usr/bin/env python3
"""CONVECT M4 e coordenação das análises. Não inicia integrações WRF."""
import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.collections import LineCollection
from PIL import Image

HERE=Path(__file__).resolve().parent

def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py')); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
m1=load('01_preparar_dados'); m3=load('03_processar_verificar'); m2=load('02_executar_wrf')

def read_csv(p):
    try:return pd.read_csv(p,dtype={'codigo':str})
    except (FileNotFoundError,pd.errors.EmptyDataError):return pd.DataFrame()

def outlines(cfg,src):
    lines=[]; warnings=[]; cart=cfg['CARTOGRAFIA']
    try:
        state=m1.path(cfg,cart['estados']); g=json.loads(state.read_text())
        for feat in g['features']:
            geom=feat['geometry']; kind=geom['type']; rings=geom['coordinates']; polys=[rings] if kind=='Polygon' else rings if kind=='MultiPolygon' else []
            for poly in polys:
                for ring in poly: lines.append((np.asarray(ring),'0.19',.55))
        if not lines:raise ValueError('nenhuma geometria estadual')
    except Exception as exc:warnings.append(f'Limites estaduais e costa indisponíveis: {exc}')
    try:
        shp=m1.path(cfg,cart['municipios']); mun,tr=m1.read_municipalities(shp,cart)
        from pyproj.enums import TransformDirection
        for _,_,rings in mun:
            for ring in rings:
                x,y=tr.transform(ring[:,0],ring[:,1],direction=TransformDirection.INVERSE); lines.append((np.c_[x,y],'0.35',.25))
    except Exception as exc:warnings.append(f'Limites municipais indisponíveis: {exc}')
    return lines,warnings

def cell_vertices(lon,lat):
    """Vértices compartilhados em projeção métrica local, com extrapolação de borda."""
    from pyproj import CRS, Transformer
    from pyproj.enums import TransformDirection
    lon=np.asarray(lon,float);lat=np.asarray(lat,float)
    if lon.shape!=lat.shape or lon.ndim!=2 or min(lon.shape)<2 or not np.isfinite(lon).all() or not np.isfinite(lat).all():raise ValueError('grade inválida para vértices')
    tr=Transformer.from_crs(4326,CRS.from_proj4(f'+proj=aeqd +lat_0={float(lat.mean())} +lon_0={float(lon.mean())} +datum=WGS84 +units=m'),always_xy=True); x,y=tr.transform(lon,lat)
    def edge(a):
        p=np.pad(a,1,mode='edge');p[0,1:-1]=2*a[0]-a[1];p[-1,1:-1]=2*a[-1]-a[-2];p[:,0]=2*p[:,1]-p[:,2];p[:,-1]=2*p[:,-2]-p[:,-3];return (p[:-1,:-1]+p[1:,:-1]+p[:-1,1:]+p[1:,1:])*.25
    xx,yy=edge(x),edge(y); area=(xx[:-1,1:]-xx[:-1,:-1])*(yy[1:,:-1]-yy[:-1,:-1])-(yy[:-1,1:]-yy[:-1,:-1])*(xx[1:,:-1]-xx[:-1,:-1]);
    if not np.isfinite(area).all() or np.any(area==0) or (np.any(area>0) and np.any(area<0)):raise ValueError('malha dobrada ou degenerada')
    return tr.transform(xx,yy,direction=TransformDirection.INVERSE)


def goes_panel(cfg,c,paths,figdir,dpi):
    path=m3.observed_context(cfg,c).get('GOES')
    if not path or not path.is_file():return 'GOES: produto nativo não cadastrado/disponível.'
    try:
        report=json.loads((next(iter(paths.values()))/'manifesto.json').read_text()); start,end=map(m3.utc,[report['inicio_utc'],report['fim_utc']]);
        with xr.open_dataset(path) as ds:
            times=m3.utc(ds.time.values); ids=np.flatnonzero((times>=start)&(times<=end));
            if not len(ids):return 'GOES: sem observações na janela.'
            sample=ids[np.unique(np.linspace(0,len(ids)-1,min(9,len(ids))).astype(int))]; lon=ds.longitude.values;lat=ds.latitude.values
            if lon.ndim==lat.ndim==1:lon,lat=np.meshgrid(lon,lat)
            valid_coord=np.isfinite(lon)&np.isfinite(lat); rr,cc=np.where(valid_coord)
            if not len(rr):return 'GOES: geolocalização ausente.'
            rs=slice(rr.min(),rr.max()+1);cs=slice(cc.min(),cc.max()+1);lon=lon[rs,cs];lat=lat[rs,cs]
            ex,ey=cell_vertices(lon,lat);units=str(ds.CMI.attrs.get('units','')); is_kelvin=units.strip().lower() in ('k','kelvin');is_celsius=units.strip().lower() in ('c','degc','degree_celsius','degrees_celsius','°c','celsius')
            if not (is_kelvin or is_celsius):return 'GOES: unidade de CMI não reconhecida; não presumida.'
            fig,axs=plt.subplots(3,3,figsize=(10,9),layout='constrained');im=None
            for ax in axs.ravel():ax.set_axis_off()
            for ax,i in zip(axs.ravel(),sample):
                tb=ds.CMI.isel(time=int(i)).values[rs,cs]; quality=ds.DQF.isel(time=int(i)).values[rs,cs];tb=np.where(quality==0,tb-(273.15 if is_kelvin else 0),np.nan);im=ax.pcolormesh(ex,ey,tb,shading='flat',cmap='gray_r',vmin=-90,vmax=40,rasterized=True);ax.set_title(str(times[i])[:19]+' UTC',fontsize=8);ax.set_aspect(1/np.cos(np.deg2rad(float(lat.mean()))))
            fig.suptitle('GOES-16 C13 · temperatura de brilho observada · DQF=0');fig.colorbar(im,ax=list(axs.ravel()),orientation='horizontal',label='Tb (°C)',shrink=.65);fig.savefig(figdir/'GOES_C13_observado.png',dpi=dpi);plt.close(fig)
        return f'GOES: {len(sample)} de {len(ids)} cenas na janela exibidas em suporte nativo; sem inferência de chuva.'
    except Exception as exc:return f'GOES: painel indisponível ({exc}).'


def environmental_contrasts(paths,pairs,d,masks,mode,refname,selection,spec,c):
    inputs={e:p/f'{d}_ambiente.nc' for e,p in paths.items()}
    if not all(p.is_file() for p in inputs.values()):return [],[]
    from contextlib import ExitStack
    rows=[]; persistence=[]
    with ExitStack() as stack:
        ds={k:stack.enter_context(xr.open_dataset(p)) for k,p in inputs.items()};ref=ds[refname]
        for a in ds.values():
            for k in ('XLAT','XLONG','time'):
                if not np.array_equal(a[k].values,ref[k].values):raise ValueError('ambiente: grade/janela distinta')
        fields=sorted(set.intersection(*(set(a.data_vars) for a in ds.values()))-{'XLAT','XLONG','parcela_sem_EL'})
        for var in fields:
            if ref[var].ndim!=3:continue
            for i,stamp in enumerate(m3.utc(ref.time.values)):
                a={e:v[var].isel(time=i).values.astype('float64') for e,v in ds.items()}; valid=np.logical_and.reduce([np.isfinite(v) for v in a.values()]); delta={k:np.where(valid,a[e]-a[r],np.nan) for k,(r,e) in pairs.items()}
                vals=dict(delta)
                if mode=='sensibilidade' and 'REF' in delta: vals.update({k+'_menos_REF':v-delta['REF'] for k,v in delta.items() if k!='REF'})
                for k,v in vals.items():
                    for sector,mask in masks.items():
                        vv=v[mask];f=vv[np.isfinite(vv)];rows.append((d,stamp,sector,var,k,len(vv),len(f),float(f.mean()) if len(f) else np.nan,float(np.abs(f).mean()) if len(f) else np.nan))
        if mode=='sensibilidade':
            factor=spec['sensibilidades'][c][selection].get('variavel_perturbada')
            if factor in fields:
                for phy,(r,e) in pairs.items():
                    aa=ds[r][factor].values;bb=ds[e][factor].values; valid=np.all(np.isfinite(aa)&np.isfinite(bb),axis=0)
                    for sector,mask in masks.items():
                        keep=valid&mask
                        if not keep.any():continue
                        v=(bb[:,keep]-aa[:,keep]).mean(axis=1);ini=float(v[0]);
                        for stamp,x in zip(m3.utc(ref.time.values),v):persistence.append((d,phy,sector,factor,stamp,int(keep.sum()),float(x),ini,float(x/ini) if ini!=0 else np.nan))
    return rows,persistence


def draw(ax,ds,arr,lines,bounds,delta=False):
    lon=ds.XLONG.values; lat=ds.XLAT.values; cmap=plt.get_cmap('RdBu_r' if delta else 'turbo',len(bounds)-1); cmap=cmap.copy(); cmap.set_bad('#b4b4b4'); cmap.set_under('#f8fafc' if not delta else '#08306b'); cmap.set_over('#67000d' if not delta else '#67001f'); norm=BoundaryNorm(bounds,cmap.N)
    ex,ey=cell_vertices(lon,lat); im=ax.pcolormesh(ex,ey,np.ma.masked_invalid(arr),shading='flat',cmap=cmap,norm=norm,rasterized=True)
    for color,width in [('0.19',.55),('0.35',.25)]:
        seg=[xy for xy,c,w in lines if c==color]; ax.add_collection(LineCollection(seg,colors=color,linewidths=width,zorder=3))
    ax.set_xlim(float(ex.min()),float(ex.max())); ax.set_ylim(float(ey.min()),float(ey.max())); ax.set_aspect(1/np.cos(np.deg2rad(float(lat.mean())))); ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)'); ax.grid(alpha=.2,linewidth=.3); return im

def save_map(datasets,arrays,labels,title,p,lines,bounds,dpi,delta=False):
    n=len(arrays); fig,axes=plt.subplots(1,n,figsize=(5.1*n,5.4),squeeze=False,layout='constrained'); im=None
    for ax,ds,a,label in zip(axes[0],datasets,arrays,labels): im=draw(ax,ds,a,lines,bounds,delta); ax.set_title(label,fontsize=9)
    fig.suptitle(title,fontsize=11); fig.colorbar(im,ax=list(axes[0]),orientation='horizontal',shrink=.85,pad=.07,extend='both',label='mm'); fig.text(.02,.005,'Cinza: dado inválido/ausente; branco: abaixo da primeira classe (precipitação).',fontsize=7) if not delta else None; fig.savefig(p,dpi=dpi); plt.close(fig)

def series_plot(p,series,dpi):
    if series.empty:return
    for (d,s,f),a in series.groupby(['dominio','setor','fase']):
        fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained'); t=pd.to_datetime(a.fim_utc,utc=True); ax.plot(t,a.media_mm,label='Média espacial'); ax.plot(t,a.max_mm,label='Máximo espacial',alpha=.8); ax.set(ylabel='mm por hora',xlabel='UTC',title=f'{d} · {s} · {f}'); ax.legend(); ax.grid(alpha=.2); ax.tick_params(axis='x',labelrotation=30); fig.savefig(p/f'serie_{d}_{s}_{f}.png',dpi=dpi); plt.close(fig)

def radar_panel(src,p,dpi):
    obs=read_csv(src/'observacoes'/'radar_pico_do_couto.csv')
    if obs.empty:return 'Radar sem inventário válido.'
    obs=obs[obs.disponivel.astype(str).str.lower().isin(['true','1'])].sort_values('timestamp_utc')
    if obs.empty:return 'Radar sem imagens disponíveis.'
    sample=obs.iloc[np.unique(np.linspace(0,len(obs)-1,min(9,len(obs))).astype(int))]; fig,axs=plt.subplots(3,3,figsize=(10,10),layout='constrained'); count=0
    for ax in axs.ravel():ax.axis('off')
    for ax,(_,r) in zip(axs.ravel(),sample.iterrows()):
        try:
            if 'arquivo_local' in r and pd.notna(r.arquivo_local):
                with Image.open(r.arquivo_local) as im: a=np.array(im.convert('RGB'))
            else:
                member=next(str(r[k]) for k in ('file','arquivo') if k in r and pd.notna(r[k]));
                with zipfile.ZipFile(r.arquivo_zip) as z, z.open(member) as f, Image.open(f) as im:a=np.array(im.convert('RGB'))
            ax.imshow(a); ax.set_title(str(r.timestamp_utc)[:19]+' UTC',fontsize=8); count+=1
        except Exception as exc:ax.text(.5,.5,str(exc)[:80],ha='center',wrap=True)
    fig.suptitle('Pico do Couto · MAXCAPPI original · amostra temporal (qualitativa)'); fig.savefig(p/'radar_MAXCAPPI.png',dpi=dpi); plt.close(fig); return f'{count}/{len(sample)} imagens de radar apresentadas; não convertidas em chuva/dBZ.'

def comparable(a,b):
    for k in ('XLAT','XLONG','time'):
        if a[k].shape!=b[k].shape or not np.array_equal(a[k].values,b[k].values):raise ValueError(f'{k}: grades/janelas distintas')
    ma={k for k in a if k.startswith('mascara_')}; mb={k for k in b if k.startswith('mascara_')}
    if ma!=mb or any(not np.array_equal(a[k],b[k]) for k in ma):raise ValueError('máscaras setoriais distintas')

def common_pairs(paths):
    frames=[]
    for label,path in paths.items():
        a=read_csv(path/'pares_fases.csv' if (path/'pares_fases.csv').is_file() else path/'pares.csv')
        if a.empty:return pd.DataFrame()
        a=a[np.isfinite(a.obs_mm)&np.isfinite(a.wrf_mm)].copy(); a=a[m3.KEY+['n_grade','obs_mm','wrf_mm']].rename(columns={'wrf_mm':label,'n_grade':'n_grade_'+label}); frames.append(a)
    out=frames[0]
    for f in frames[1:]:out=out.merge(f,on=m3.KEY+['obs_mm'],how='inner',validate='one_to_one')
    cols=[k for k in out if k.startswith('n_grade_')]; return out[out[cols].nunique(axis=1)==1] if cols else out

def comparison_metrics(p,labels,thresholds):
    rows=[]
    if p.empty:return pd.DataFrame()
    grp=['dominio','rede','setor','fase','raio_km']
    for k,a in p.groupby(grp):
        for label in labels:rows.append(dict(zip(grp,k),experimento=label,**m3.score(a.obs_mm,a[label],thresholds)))
    return pd.DataFrame(rows)

def run_products(config,c,mode,paths,selection=None):
    cfg=yaml.safe_load(Path(config).read_text()); spec=cfg['ANALISE']; root=Path(spec['resultados'])/c; scope=next(iter(paths)) if mode=='analisar' else ('PARAMETRIZACOES' if mode=='parametrizacoes' else 'SENSIBILIDADES/'+str(selection)); parent=root/scope/'M4'; key=m3.fingerprint([p/'manifesto.json' for p in paths.values()]+[Path(__file__)]+[p for p in [m1.path(cfg,cfg['CARTOGRAFIA'][k]) for k in ('municipios','estados')] if p.is_file()],{'mode':mode,'selection':selection,'spec':spec}); dest=parent/key
    if (dest/'manifesto.json').is_file():
        previous=json.loads((dest/'manifesto.json').read_text());
        if not (dest/'relatorio.md').is_file() or not all((dest/x).is_file() for x in previous['produtos']): raise RuntimeError(f'Cache M4 incompleto: {dest}; preservar e investigar')
        print('M4 reutilizado',dest,flush=True); return dest
    parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.m4-',dir=parent)); figdir=stage/'figuras'; figdir.mkdir(); reports={k:json.loads((p/'manifesto.json').read_text()) for k,p in paths.items()}; first=next(iter(paths)); src=Path(cfg['PROCESSADOS'])/c/first; lines,warnings=outlines(cfg,src); notes=[]; deltas=[]; envrows=[]; persistence=[]; limitations=[]; qc=[]; dpi=spec['dpi']; bins=spec['classes_acumulado_mm']; dbins=spec['classes_delta_mm']
    oldm4=None
    if all(r.get('base_m3') for r in reports.values()):
        oldspec=m3.legacy_analysis_spec(spec); oldinputs=[Path(r['base_m3'])/'manifesto.json' for r in reports.values()]; oldcart=[p for p in [m1.path(cfg,cfg['CARTOGRAFIA'][k]) for k in ('municipios','estados')] if p.is_file()]; oldkey=m3.legacy_fingerprint(oldinputs+oldcart,{'mode':mode,'selection':selection,'spec':oldspec},'04_sensibilidades_produtos.py'); candidate=parent/oldkey if oldkey else None
        if candidate and (candidate/'manifesto.json').is_file():oldm4=candidate
    for e,p in paths.items():
        print('M4 figuras',e,flush=True); figs=figdir/e; figs.mkdir(); m=reports[e]; series_plot(figs,read_csv(p/'series.csv'),dpi)
        for d in m['dominios']:
            f=p/f'{d}.nc'
            if not f.is_file():continue
            with xr.open_dataset(f) as ds:
                title=f'{c} | {e} | {d} | {m["inicio_utc"][:16]}–{m["fim_utc"][:16]} UTC'; save_map([ds],[ds.precip_acumulada_mm.values],[e],title,figs/f'acumulado_{d}.png',lines,bins,dpi)
                save_map([ds],[ds.precip_max_horaria_mm.values],[e],title+' | máximo horário',figs/f'max_horaria_{d}.png',lines,bins,dpi)
            pr=read_csv(p/f'{d}_ambiente_perfis.csv')
            if not pr.empty:
                pr=pr.pivot(index=['tempo_utc','setor','nivel_nativo'],columns='variavel',values='media').reset_index()
            else:pr=read_csv(p/f'{d}_perfis.csv')
            if not pr.empty:
                s=pr[pr.setor=='dominio_integral']; s=s[s.tempo_utc==s.tempo_utc.max()]; fig,ax=plt.subplots(figsize=(5,5),layout='constrained'); ax.plot(s.T_K,s.p_Pa/100); ax.invert_yaxis(); ax.set(xlabel='T (K)',ylabel='Pressão (hPa)',title=f'{c} · {e} · {d}\nPerfil médio nativo, último horário'); fig.savefig(figs/f'perfil_T_{d}.png',dpi=dpi); plt.close(fig)
    notes.append(radar_panel(src,figdir,dpi)); notes.append(goes_panel(cfg,c,paths,figdir,dpi))
    if notes[-1].startswith('GOES: painel indisponível') or notes[-1].startswith('GOES: unidade'):warnings.append(notes[-1])
    if mode!='analisar':
        common=common_pairs(paths); common.to_csv(stage/'pares_comuns.csv',index=False); comparison_metrics(common,list(paths),spec['limiares_mm_h']).to_csv(stage/'metricas_comuns.csv',index=False)
        if common.empty:limitations.append('Sem pares estação–hora comuns nas observações disponíveis.')
        if not common.empty:
            population_frames=[]
            for e,p in paths.items():
                aa=read_csv(p/'pares_fases.csv');
                if 'C_REF' not in aa:break
                aa=aa[aa.C_REF.astype(str).str.lower().isin(['true','1'])];population_frames.append(aa[m3.KEY].drop_duplicates())
            if len(population_frames)==len(paths):
                valid=population_frames[0]
                for aa in population_frames[1:]:valid=valid.merge(aa,on=m3.KEY,how='inner',validate='one_to_one')
                cc=common.merge(valid,on=m3.KEY,how='inner',validate='one_to_one'); comparison_metrics(cc,list(paths),spec['limiares_mm_h']).to_csv(stage/'metricas_comuns_C_REF.csv',index=False)
        pairs={e:(first,e) for e in list(paths)[1:]} if mode=='parametrizacoes' else spec['sensibilidades'][c][selection]['pares']
        if mode=='sensibilidade' and not common.empty:
            err=[]; grp=['dominio','rede','setor','fase','raio_km']
            for phys,(ref,exp) in pairs.items():
                for k,a in common.groupby(grp):
                    delta=float((a[exp]-a[ref]).mean()); erro=float((a[ref]-a.obs_mm).mean());err.append(dict(zip(grp,k),fisica=phys,n_pares=len(a),delta_MAE_mm=float(np.abs(a[exp]-a.obs_mm).mean()-np.abs(a[ref]-a.obs_mm).mean()),delta_bias_mm=delta,erro_CTRL_mm=erro,R_media_horaria=abs(delta)/abs(erro) if erro!=0 else np.nan))
            pd.DataFrame(err).to_csv(stage/'mudanca_concordancia.csv',index=False)
        for d in cfg['CASOS'][c]['dominios']:
            try:
                ds={e:xr.load_dataset(p/f'{d}.nc') for e,p in paths.items()}; refds=ds[first]
                for a in ds.values():comparable(refds,a)
                # Mesma máscara válida em todas as rodadas, em cada hora e célula.
                valid=np.logical_and.reduce([np.isfinite(a.precip_horaria_mm.values) for a in ds.values()]); hourly={e:np.where(valid,a.precip_horaria_mm.values,np.nan) for e,a in ds.items()}; totals={e:v.sum(axis=0) for e,v in hourly.items()}
                save_map([refds]*len(totals),list(totals.values()),list(totals),f'{c} · {d} · acumulado no suporte comum',figdir/f'comparacao_{d}.png',lines,bins,dpi)
                deltab={}; oldcontrast=oldm4/f'contrastes_{d}.nc' if oldm4 else None; oldds=xr.load_dataset(oldcontrast) if oldcontrast and oldcontrast.is_file() else None
                if oldds is not None:
                    for k in ('XLAT','XLONG','time'):
                        if not np.array_equal(oldds[k].values,refds[k].values):raise ValueError('contraste anterior não coincide com grade/tempo')
                masks={'dominio_integral':np.ones(refds.XLAT.shape,bool),**{k[8:]:refds[k].values.astype(bool) for k in refds if k.startswith('mascara_')}}
                for phys,(r,e) in pairs.items():
                    delta=oldds[f'delta_{phys}_mm'].values if oldds is not None else hourly[e]-hourly[r]; total=delta.sum(axis=0); deltab[phys]=delta; save_map([refds],[total],[f'{e} − {r}'],f'{c} · {d} · diferença acumulada',figdir/f'delta_{d}_{phys}.png',lines,dbins,dpi,True)
                    for name,mask in masks.items():
                        v=total[mask]; v=v[np.isfinite(v)];
                        if len(v):deltas.append((d,phys,name,'EXP-CTRL' if mode=='sensibilidade' else 'contraste_controles',float(v.mean()),float(np.abs(v).mean()),len(v)))
                if mode=='sensibilidade' and 'REF' in deltab:
                    for phys,v in deltab.items():
                        if phys=='REF':continue
                        dd=v-deltab['REF']; total=dd.sum(axis=0); save_map([refds],[total],[f'Δ {phys} − Δ REF'],f'{c} · {d} · dependência da resposta à física',figdir/f'dependencia_{d}_{phys}.png',lines,dbins,dpi,True)
                        for name,mask in masks.items():
                            vv=total[mask]; vv=vv[np.isfinite(vv)];
                            if len(vv):deltas.append((d,phys,name,'delta_delta_REF',float(vv.mean()),float(np.abs(vv).mean()),len(vv)))
                if oldds is not None:m3.link_readonly(oldcontrast,stage/f'contrastes_{d}.nc');print('M4 contraste numérico reutilizado',oldcontrast,flush=True)
                else:
                    out=xr.Dataset({f'delta_{k}_mm':(refds.precip_horaria_mm.dims,v.astype('float32')) for k,v in deltab.items()},coords={'time':refds.time}); out['XLAT']=refds.XLAT;out['XLONG']=refds.XLONG; m3.dataset_write(out,stage/f'contrastes_{d}.nc')
                a,b=environmental_contrasts(paths,pairs,d,masks,mode,first,selection,spec,c);envrows.extend(a);persistence.extend(b)
            except Exception as exc:warnings.append(f'{d} comparação indisponível: {exc}')
    pd.DataFrame(deltas,columns=['dominio','contraste','setor','tipo','media_delta_mm','media_abs_delta_mm','celulas']).to_csv(stage/'contrastes.csv',index=False)
    if envrows:pd.DataFrame(envrows,columns=['dominio','tempo_utc','setor','variavel','contraste','n_total','n_validos','delta_media','media_abs_delta']).to_csv(stage/'contrastes_ambiente.csv',index=False)
    if persistence:pd.DataFrame(persistence,columns=['dominio','fisica','setor','variavel','tempo_utc','n_celulas','delta','delta_inicial','razao_persistencia']).to_csv(stage/'persistencia.csv',index=False)
    limitations.extend(f'{e}: {w}' for e,r in reports.items() for w in r.get('limitacoes',[]));qc.extend(f'{e}: {w}' for e,r in reports.items() for w in r.get('qc_modelo',[])); omissions=sorted(set(x for r in reports.values() for x in r.get('pendencias',r.get('nao_calculado',[]))))
    if mode=='sensibilidade':
        nature=spec['sensibilidades'][c][selection].get('natureza')
        limitations.append('S requer amplitude de incerteza plausível do fator; amplitude nominal da perturbação não é automaticamente incerteza.')
        limitations.append('G9b: sem ensaio RUIDO_C02 cadastrado e compatível; não extrapolado a outras físicas.')
        if nature=='piloto_6h':limitations.append('Piloto 6 h: G9a às 14 UTC de 26/11 fora da janela; R descritivo, não produção oficial nem evidência de fechamento de G2/G9.')
        if not persistence and spec.get('diagnostico_vertical'):omissions.append('Persistência: série da variável perturbada não gerada.')
    report={'caso':c,'modo':mode,'selecao':selection,'entradas':{e:str(p) for e,p in paths.items()},'status':'PARCIAL' if warnings or omissions or any(r['status']=='PARCIAL' for r in reports.values()) else 'CONCLUIDO','escopo_status':'Conclusão operacional dos produtos aplicáveis; não encerra G2/G4/G5/G9 nem campanha oficial.','avisos':warnings,'nao_calculado':omissions,'limitacoes':limitations,'qc_modelo':qc,'notas':notes,'base_m4':str(oldm4) if oldm4 else None,'produtos':[str(p.relative_to(stage)) for p in sorted(stage.rglob('*')) if p.is_file()]}
    with (stage/'relatorio.md').open('w') as f:
        f.write(f'# CONVECT | {c} | {mode}\n\nStatus: {report["status"]}\n\n## Entradas\n')
        for e,p in paths.items():
            r=reports[e]; f.write(f'- {e}: {r["inicio_utc"]} a {r["fim_utc"]}; M3 {r["status"]}; {p}\n')
            metrics=read_csv(p/'metricas.csv');
            if not metrics.empty:
                for row in metrics.itertuples():
                    if row.setor=='dominio_integral' and row.fase=='integracao' and row.raio_km==spec['raios_principais_km'][row.dominio]:f.write(f'  - {row.dominio}, {row.rede}, raio {row.raio_km} km: n={row.n_pares}; MAE={row.MAE_mm:.3f} mm; bias={row.bias_mm:.3f} mm.\n')
        f.write('\n## Resultados e limites\n'+ '\n'.join('- '+x for x in notes+limitations+qc+warnings+omissions)+'\n\n## Arquivos\n'+'\n'.join('- '+x for x in report['produtos'])+'\n')
    m3.json_write(stage/'manifesto.json',report); stage.rename(dest); print('M4',report['status'],dest,flush=True); return dest

def orchestrate(config,c,mode,e=None):
    cfg=yaml.safe_load(Path(config).read_text()); spec=cfg['ANALISE']; case=cfg['CASOS'].get(c)
    if not case:raise ValueError('caso não cadastrado: '+c)
    if mode=='executar':
        m2.ensure(config,c,e or cfg['EXPERIMENTO'],allow_run=True); return 0
    if mode=='analisar': selected=[e or cfg['EXPERIMENTO']]
    elif mode=='parametrizacoes': selected=spec['controles'].get(c,[])
    elif mode=='sensibilidade': selected=list(dict.fromkeys(x for p in spec['sensibilidades'][c][e]['pares'].values() for x in p))
    elif mode=='completo': selected=list(case['experimentos'])
    else:raise ValueError(mode)
    if not selected:raise ValueError('nenhum experimento cadastrado')
    good={}; failures={}; products=[]
    for exp in selected:
        try:
            m2.ensure(config,c,exp); m1.main(Path(config),c,exp); good[exp]=m3.run(config,c,exp); products.append(str(run_products(config,c,'analisar',{exp:good[exp]})))
        except Exception as exc: failures[exp]=str(exc); print('FALHA',exp,exc,flush=True)
    if mode in ('parametrizacoes','completo'):
        want=spec['controles'].get(c,[]); subset={x:good[x] for x in want if x in good}
        if len(subset)>=2 and want[0] in subset:
            try:products.append(str(run_products(config,c,'parametrizacoes',subset)))
            except Exception as exc:failures['parametrizacoes']=str(exc)
        if len(subset)!=len(want):failures['parametrizacoes_incompletas']='nem todos os controles cadastrados foram processados'
    if mode in ('sensibilidade','completo'):
        choices=[e] if mode=='sensibilidade' else list(spec.get('sensibilidades',{}).get(c,{}))
        for tag in choices:
            need=list(dict.fromkeys(x for p in spec['sensibilidades'][c][tag]['pares'].values() for x in p)); subset={x:good[x] for x in need if x in good}
            if len(subset)!=len(need):failures[tag]='par incompleto'; continue
            try:products.append(str(run_products(config,c,'sensibilidade',subset,tag)))
            except Exception as exc:failures[tag]=str(exc)
    state=Path(spec['resultados'])/c;state.mkdir(parents=True,exist_ok=True); statuses=[json.loads((Path(p)/'manifesto.json').read_text())['status'] for p in products]; summary={'caso':c,'modo':mode,'experimento':e,'status':'FALHA' if not good else 'PARCIAL' if failures or 'PARCIAL' in statuses else 'CONCLUIDO','falhas':failures,'produtos':products,'tempo_utc':str(pd.Timestamp.now(tz='UTC'))};m3.json_write(state/'ultima_execucao.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True);return 0 if good and not failures else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('modo',choices=['executar','analisar','parametrizacoes','sensibilidade','completo']);p.add_argument('caso');p.add_argument('experimento',nargs='?');p.add_argument('--config',type=Path,default=HERE/'config.yaml');a=p.parse_args();sys.exit(orchestrate(a.config,a.caso,a.modo,a.experimento))
