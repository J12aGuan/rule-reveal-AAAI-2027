"""Redraw the RuleReveal figures from archived observations with ReportLab.

Usage: python draw_figures.py --data data --out figures
For other font locations pass --regular and --bold pointing to sans-serif TTFs.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

INK = '#202323'
MUTED = '#505352'
ACCENT = '#15596A'
WHITE = '#FFFFFF'
WIDTH = 504

def face(path, name, options):
    choices = [path] if path else options
    for option in choices:
        if Path(option).is_file():
            pdfmetrics.registerFont(TTFont(name, str(option)))
            return
    raise RuntimeError('Supply a sans-serif font file with --regular and --bold.')

def label(c, x, y, value, size=9, bold=False, align='left', color=INK):
    font = 'ChartBold' if bold else 'Chart'
    text = str(value)
    assert size >= 9
    width = pdfmetrics.stringWidth(text, font, size)
    left = x - {'left':0, 'center':width/2, 'right':width}[align]
    assert left >= -0.1 and left + width <= WIDTH+0.1, text
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(left, y, text)

def line(c, points, color=INK, width=.65, dash=()):
    c.saveState()
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(list(dash))
    p=c.beginPath()
    p.moveTo(*points[0])
    for pt in points[1:]: p.lineTo(*pt)
    c.drawPath(p)
    c.restoreState()

def dot(c, x, y, color, form, size=1.8):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(.9)
    c.setFillColor(HexColor(WHITE if form=='open' else color))
    if form=='square':
        c.rect(x-size,y-size,2*size,2*size,stroke=0,fill=1)
    else:
        c.circle(x,y,size,stroke=1,fill=1)

def add_band(c, upper, lower):
    c.setFillColor(HexColor('#CBCBC8'))
    p=c.beginPath()
    points=upper+list(reversed(lower))
    p.moveTo(*points[0])
    for pt in points[1:]: p.lineTo(*pt)
    p.close()
    c.drawPath(p,stroke=0,fill=1)

def pdf(out,name,height,title):
    c=Canvas(str(out/(name+'.pdf')), pagesize=(WIDTH,height),initialFontName='Chart',invariant=1)
    c.setTitle(title);c.setAuthor('RuleReveal authors')
    return c

def heading(c,x,y,letter,title):
    label(c,x,y,letter,10,True,color=ACCENT)
    label(c,x+14,y,title,10.5,True)

def ticks(c,x0,y0,ytop,xt,yt,show_y=True):
    line(c,[(x0,ytop),(x0,y0),(xt[-1][0],y0)],MUTED,.55)
    for x,t in xt:
        line(c,[(x,y0),(x,y0-3)],MUTED,.55)
        label(c,x,y0-12,t,align='center')
    for y,t in yt:
        line(c,[(x0-3,y),(x0,y)],MUTED,.55)
        if show_y: label(c,x0-5,y-3,t,align='right')

def efficiency(data,out):
    c=pdf(out,'fig_efficiency',158,'Reference-pair ambiguity by menu budget')
    styles=[('random','Random',MUTED,(1.2,2.1),'dot'),
            ('unweighted_disagreement','Unweighted',INK,(4,2.2),'open'),
            ('rulereveal_direct','RuleReveal',ACCENT,(),'square')]
    rows=data['figure1_ambiguity_rows']; y0,ytop=43,121
    def yp(v):return y0+(math.log10(v)+5.65)/(5.65-.6)*(ytop-y0)
    for tag,title,domain,x1,x2,titlex in [('A','Subset selection','subset',42,151,0),('B','Scheduling','scheduling',188,296,167)]:
        heading(c,titlex,146,tag,title)
        xt=lambda v:x1+math.log2(v)/4*(x2-x1)
        ticks(c,x1,y0,ytop,[(xt(v),v) for v in [1,2,4,8,16]],[(yp(v),s) for v,s in [(.1,'0.1'),(.001,'0.001'),(.00001,'0.00001')]],tag=='A')
        for key,description,color,dash,form in styles:
            rr=sorted([r for r in rows if r['domain']==domain and r['method']==key and r['budget']>=1],key=lambda r:r['budget'])
            assert all(r['evaluation_deployment_regime']=='shifted_deployment' for r in rr)
            if key=='random':
                add_band(c,[(xt(r['budget']),yp(r['residual_se_upper'])) for r in rr],[(xt(r['budget']),yp(r['residual_se_lower'])) for r in rr])
            coords=[(xt(r['budget']),yp(r['residual_weighted_ambiguity'])) for r in rr]
            assert all(y0<=y<=ytop for x,y in coords)
            line(c,coords,color,1.65 if key=='rulereveal_direct' else 1.1,dash)
            for r,(x,y) in zip(rr,coords):
                if r['budget'] in (4,8,16): dot(c,x,y,color,form,1.65)
        label(c,(x1+x2)/2,18,'Menus in suite',align='center')
    label(c,0,131,'Residual ambiguity (log scale)',color=MUTED)
    heading(c,319,146,'C','Cost of using matched weights')
    label(c,319,131,'Residual ambiguity ratio',color=MUTED)
    x1,x2=335,442
    xc=lambda v:x1+(math.log2(v)-2)/2*(x2-x1)
    yc=lambda v:y0+(v-.75)/(3.6-.75)*(ytop-y0)
    ticks(c,x1,y0,ytop,[(xc(v),v) for v in [4,8,16]],[(yc(v),v) for v in [1,2,3]])
    line(c,[(x1,yc(1)),(x2,yc(1))],MUTED,.65,(2,2))
    for dom,txt,col,marker,dash in [('subset','Subset',INK,'square',()),('scheduling','Scheduling',MUTED,'open',(3,1.8))]:
        rs=sorted((r for r in data['figure1_penalty_rows'] if r['domain']==dom),key=lambda r:r['budget'])
        pts=[(xc(r['budget']),yc(r['wrong_regime_penalty_ratio'])) for r in rs];line(c,pts,col,1.25,dash)
        for x,y in pts:dot(c,x,y,col,marker)
        label(c,x2+6,pts[-1][1]-3,txt)
    label(c,(x1+x2)/2,18,'Menus in suite',align='center')
    for x,(_,name,col,dash,form) in zip([18,110,212],[styles[2],styles[1],styles[0]]):
        line(c,[(x,5),(x+17,5)],col,1.35,dash);dot(c,x+8,5,col,form,1.5)
        label(c,x+22,2,name)
    c.save()

def novelty(data,out):
    c=pdf(out,'fig_outoflibrary',181,'Matching the reference library and predicting deployment regret')
    obs=data['figure2_novelty_rows'];risk=data['figure2_risk_coverage_rows']
    heading(c,0,168,'A','How many actions differ from the closest reference?')
    heading(c,309,168,'B','Error as more agents are accepted')
    label(c,83,149,'Mismatches on eight menus',color=MUTED)
    label(c,291,149,'Accepted',bold=True,align='right')
    cols=[83+17*i for i in range(9)]
    for i,x in enumerate(cols):label(c,x,134,i,align='center',color=MUTED)
    line(c,[(0,129),(291,129)],MUTED,.6)
    blocks=[('subset','Subset selection',116,[103,90,77,64]),('scheduling','Scheduling',44,[31,18,5])]
    sub={'in_library_family':'Represented','outside_family':'Outside family','deployed_algorithm':'External solver','llm':'LLM'}
    for dom,head,hy,ys in blocks:
        label(c,0,hy,head,9.5,True)
        groups=['in_library_family','outside_family','deployed_algorithm']+(['llm'] if dom=='subset' else [])
        for oy,group in zip(ys,groups):
            rr=[r for r in obs if r['domain']==dom and r['origin']==group]
            bins=Counter(round(8*r['novelty_score']) for r in rr)
            assert all(abs(8*r['novelty_score']-round(8*r['novelty_score']))<1e-8 for r in rr)
            tau={r['threshold'] for r in rr};assert tau=={.375 if dom=='subset' else .25}
            nacc=sum(r['novelty_score']<=r['threshold'] for r in rr)
            label(c,0,oy,sub[group])
            for i,x in enumerate(cols):
                if bins[i]:label(c,x,oy,bins[i],align='center')
            label(c,291,oy,f'{nacc} of {len(rr)}',bold=True,align='right',color=ACCENT)
        line(c,[(cols[3 if dom=='subset' else 2]+8.5,ys[-1]-1),(cols[3 if dom=='subset' else 2]+8.5,ys[0]+8)],MUTED,.65)
    x0,x1,y0,ytop=331,439,34,133
    xx=lambda v:x0+v/100*(x1-x0)
    yy=lambda v:y0+v/.40*(ytop-y0)
    label(c,309,149,'Mean absolute error',color=MUTED)
    ticks(c,x0,y0,ytop,[(xx(v),v) for v in [0,50,100]],[(yy(i/10),str(i/10).rstrip('0').rstrip('.')) for i in range(5)])
    label(c,(x1+x0)/2,8,'Agents accepted (%)',align='center')
    series=[('subset','deployed_algorithm',('Subset','solvers'),MUTED,'open',(3.8,2.2)),
            ('scheduling','deployed_algorithm',('Scheduling','solvers'),INK,'square',(1.1,2)),
            ('subset','llm',('Subset','LLMs'),ACCENT,'dot',())]
    for dom,group,txt,col,sym,dash in series:
        rr=sorted((r for r in risk if r['domain']==dom and r['population']==group and r['accepted_mae'] is not None),key=lambda r:r['threshold'])
        unique={r['accepted_count']:r for r in rr}; rs=list(unique.values())
        pts=[(xx(r['coverage']),yy(r['accepted_mae'])) for r in rs]
        for r,(x,y) in zip(rs,pts):
            if r['accepted_mae_se'] is None:continue
            dy=r['accepted_mae_se']*(ytop-y0)/.4
            line(c,[(x,y-dy),(x,y+dy)],col,.62)
        line(c,pts,col,1.2,dash)
        for x,y in pts:dot(c,x,y,col,sym,1.7)
        for j,word in enumerate(txt):label(c,x1+7,pts[-1][1]+1-j*10,word,color=col)
    c.save()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data');ap.add_argument('--out',type=Path,default=Path('figures'))
    ap.add_argument('--regular',type=Path);ap.add_argument('--bold',type=Path)
    ap.add_argument('--efficiency-data', type=Path, help='Override the Figure 1 JSON path')
    ap.add_argument('--novelty-data', type=Path, help='Override the Figure 2 JSON path')
    args=ap.parse_args()
    face(args.regular,'Chart',['/System/Library/Fonts/Supplemental/Arial.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf','C:/Windows/Fonts/arial.ttf'])
    face(args.bold,'ChartBold',['/System/Library/Fonts/Supplemental/Arial Bold.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf','C:/Windows/Fonts/arialbd.ttf'])
    args.out.mkdir(exist_ok=True,parents=True)
    efficiency(json.loads((args.efficiency_data or args.data/'fig_efficiency_source_data.json').read_text()),args.out)
    novelty(json.loads((args.novelty_data or args.data/'fig_outoflibrary_source_data.json').read_text()),args.out)

if __name__=='__main__':main()
