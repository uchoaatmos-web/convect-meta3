#!/usr/bin/env python3
import argparse, html, re, shutil, tempfile, json, hashlib
from pathlib import Path
import pandas as pd
import yaml
from PIL import Image

NAV = [('index','Início'),('projeto','O Projeto'),('metodologia','Metodologia'),('casos','Casos & Resultados'),('sintese','Síntese Comparativa'),('publicacoes','Publicações & Relatórios'),('equipe','Equipe & Repositório')]
CSS = '''*{box-sizing:border-box}body{margin:0;background:#f4f7f8;color:#173347;font:16px/1.65 system-ui,sans-serif}header{background:#103449;color:white;padding:3rem max(5vw,1rem)}header h1{font-size:clamp(2rem,5vw,4rem);line-height:1.1;margin:.5rem 0}nav{display:flex;flex-wrap:wrap;gap:1rem;padding:1rem 5vw;background:#fff;border-bottom:1px solid #d4e0e5}a{color:#087b88}nav a{text-decoration:none;font-weight:600}main{max-width:1200px;margin:auto;padding:2rem 5vw}section,article{background:white;padding:1.5rem;border:1px solid #d4e0e5;border-radius:12px;margin:1rem 0}h2,h3{line-height:1.3}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr));gap:1rem}.badge{display:inline-block;background:#d8efed;color:#124b51;padding:.3rem .7rem;border-radius:20px}.table{overflow:auto}table{border-collapse:collapse;font-size:.9rem}td,th{padding:.5rem;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%;height:auto}figure{margin:0}footer{padding:2rem 5vw;color:#456}'''
def esc(x): return html.escape(str(x), quote=True)
def items(xs): return '<ul>'+''.join('<li>'+esc(x)+'</li>' for x in xs)+'</ul>'
def link(path,label): return f'<a href="{esc(path)}">{esc(label)}</a>'
def write_page(out,c,name,title,body):
    nav=''.join(link(n+'.html',t) for n,t in NAV)
    (out/(name+'.html')).write_text(f'<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)} | CONVECT</title><link rel="stylesheet" href="assets/site.css"><header><span class="badge">{esc(c["fomento"])}</span><h1>{esc(c["titulo"])}</h1>{esc(c["subtitulo"])}</header><nav aria-label="Navegação">{nav}</nav><main><h2>{esc(title)}</h2>{body}</main><footer>{esc(c["agradecimentos"])}</footer></html>',encoding='utf-8')
def safe_file(p,root):
    return p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) and not any(x.lower().startswith(('wrfout','wrfinput','wrfbdy','met_em')) or x.startswith('.') for x in p.relative_to(root).parts)
def group(p):
    s=str(p).upper()
    if 'QP10' in s or re.search(r'(^|[/_-])QP([/_\-.]|$)',s): return 'QP10'
    if 'WDM6' in s or 'CTRL_MP' in s: return 'WDM6'
    if 'MYNN' in s or 'CTRL_PBL' in s: return 'MYNN'
    if 'CONUS' in s or 'CTRL_REF' in s: return 'CONUS'
    return 'Outros produtos'
def generate(c,source,out,code):
    (out/'assets').mkdir(); (out/'assets/site.css').write_text(CSS); (out/'.nojekyll').touch()
    cases=dict(c['casos']); found={k:[] for k in cases}; reports=[]; warnings=[]
    paths=set()
    for pattern in c['produtos_publicos']: paths.update(source.glob(pattern))
    for p in sorted(paths):
        if not safe_file(p,source): continue
        rel=p.relative_to(source); ids=set(re.findall(r'(?<![A-Z0-9])C\d{2}(?!\d)',str(rel).upper()))
        if len(ids)!=1: continue
        cid=ids.pop()
        if cid=='C05': continue
        cases.setdefault(cid,cid); found.setdefault(cid,[])
        ext=p.suffix.lower(); key=hashlib.sha256(str(rel).encode()).hexdigest()[:16]; label=str(rel)
        try:
            if ext in ('.png','.webp'):
                target=out/'assets'/f'{key}.webp'
                with Image.open(p) as im:
                    im=im.convert('RGB'); im.thumbnail((1600,1600))
                    for q in (85,70,55,40):
                        im.save(target,'WEBP',quality=q)
                        if target.stat().st_size<=c['limite_imagem_bytes']: break
                    else: target.unlink(); raise ValueError('imagem acima do limite')
                body=f'<figure><a href="assets/{target.name}"><img loading="lazy" src="assets/{target.name}" alt="{esc(label)}"></a><figcaption>{esc(label)}</figcaption></figure>'
            elif ext=='.csv':
                if p.stat().st_size>c['limite_csv_bytes']: raise ValueError('CSV acima do limite')
                df=pd.read_csv(p,sep=None,engine='python',dtype=str,keep_default_na=False)
                target=out/'assets'/f'{key}.csv'; df.to_csv(target,index=False)
                body=f'<h4>{esc(label)}</h4>'+link('assets/'+target.name,'CSV completo')+'<div class="table">'+df.head(100).to_html(index=False,escape=True)+'</div>'
                if len(df)>100: body+='<p>Exibindo as primeiras 100 linhas.</p>'
            elif ext=='.html':
                # Não publicar HTML ativo de origem desconhecida.
                warnings.append(f'Relatório HTML requer revisão: {label}'); continue
            else: continue
            found[cid].append((group(rel),body))
        except Exception as e: warnings.append(f'{label}: {e}')
    cards=[]
    for cid,title in sorted(cases.items()):
        data=found[cid]; status='Produtos disponíveis' if data else 'Sem produtos publicados'
        cards.append(f'<article><span class="badge">{status}</span><h3>{link(cid+".html",cid)}</h3>{esc(title)}</article>')
        body=f'<p>{esc(title)}</p><p>{status}. Disponibilidade de produtos não comprova validação científica.</p>'
        for g in ('CONUS','MYNN','WDM6','QP10','Outros produtos'):
            entries=[b for k,b in data if k==g]; body+=f'<section><h3>{g}</h3>'+(''.join(entries) if entries else '<p>Sem produtos publicados.</p>')+'</section>'
        write_page(out,c,cid,cid,body)
    grid='<div class="grid">'+''.join(cards)+'</div>'
    write_page(out,c,'index','Visão geral','<section>'+esc(c['resumo'])+'</section>'+grid)
    write_page(out,c,'projeto','O Projeto',items(c['objetivos'])+'<section><h3>Frentes de sensibilidade</h3>'+items(f'{k}: {v}' for k,v in c['frentes'].items())+'</section>'+grid)
    write_page(out,c,'metodologia','Metodologia',items(c['metodologia']))
    write_page(out,c,'casos','Casos & Resultados',grid)
    write_page(out,c,'sintese','Síntese Comparativa',items(c['perguntas'])+(items(c['sintese']) if c['sintese'] else '<p>Conclusões comparativas ainda não disponibilizadas. Consulte os produtos por caso.</p>'))
    write_page(out,c,'publicacoes','Publicações & Relatórios',items(c['publicacoes']) if c['publicacoes'] else '<p>Produção acadêmica e relatórios públicos ainda não cadastrados.</p>')
    if c['publicar_codigo']:
        dest=out/'pipeline'; dest.mkdir()
        for p in sorted(code.iterdir()):
            if safe_file(p,code) and (p.name in ('convect.sh','config.yaml','README.md','portal_config.yaml') or re.fullmatch(r'0[1-5]_[\w.-]+\.py',p.name)):
                if p.stat().st_size>1000000: raise ValueError('Código acima do limite: '+p.name)
                shutil.copyfile(p,dest/p.name)
    write_page(out,c,'equipe','Equipe & Repositório',items(c['equipe'])+'<p>'+link(c['repositorio'],'Repositório oficial')+'</p><p>Pipeline: convect.sh e módulos 01 a 05. '+('Código incluído.' if c['publicar_codigo'] else 'Publicação do código desativada até revisão.')+'</p>')
    return warnings

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=Path(__file__).with_name('portal_config.yaml')); ap.add_argument('--saida',type=Path); a=ap.parse_args()
    c=yaml.safe_load(a.config.read_text()); source=Path(c['resultados']).resolve(); code=a.config.resolve().parent; out=(a.saida or code/'portal_site').resolve()
    if not source.is_dir(): raise SystemExit('Diretório de resultados inexistente: '+str(source))
    if out==source or out.is_relative_to(source) or source.is_relative_to(out) or out==code or code.is_relative_to(out): raise SystemExit('Destino inseguro')
    if out.exists(): raise SystemExit('Destino já existe; preserve ou renomeie antes de gerar novamente: '+str(out))
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'site'; stage.mkdir(); warnings=generate(c,source,stage,code); stage.rename(out)
    print(json.dumps({'portal':str(out),'avisos':warnings},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
