"""Generate the workflow overview, seven evidence plates and a linked vector atlas."""
import json
from collections import Counter
from xml.etree import ElementTree as ET

from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path as Curve

from figures import OUT, C, arrow, audit, export, label, panel, read, rule, tint

papers = {int(r['id']): r for r in read('agent_evidence')}
counts = Counter(r['step'] for r in papers.values())
steps = dict(zip('DSPREVO', ['Data', 'Signals', 'Portfolio', 'Risk', 'Execution',
                            'Validation', 'Operations']))
svg = 'http://www.w3.org/2000/svg'
xlink = 'http://www.w3.org/1999/xlink'
ET.register_namespace('', svg)
ET.register_namespace('xlink', xlink)

# Each reference names the relevant passage in the linked PDF, not the journal page.
plates = {
    'D': ('Build a research snapshot',
          ('Market evidence', 'Prices, filings and news\navailable at the cutoff.'),
          ('Plan tool calls', 'Choose data tools, order\ndependencies and reuse\nrelevant cases.'),
          ('Research packet', 'Time-indexed features\nand a source trail for\nthe signal researcher.'),
          [(226, 4, 'Tool planning'), (228, 5, 'Deal research'), (261, 33, 'Simulated observations')],
          'Keep synthetic observations separate from the recorded market.'),
    'S': ('Turn a hypothesis into a testable signal',
          ('Search space', 'A market hypothesis,\nallowed operators and\npast factor scores.'),
          ('Propose and revise', 'Write an expression,\ncall the evaluator and\nrevise the proposal.'),
          ('Candidate factor', 'A formula and its score\nfor ranking assets, not\nan order to trade.'),
          [(172, 6, 'Factor construction'), (213, 4, 'Skills and memory'), (255, 4, 'Backtest tool calls')],
          'Keep a final test period outside the search loop. A factor score does not establish a fill.'),
    'P': ('Translate competing views into target holdings',
          ('Decision context', 'Signals, analyst reports,\nprice history and the\ncurrent portfolio.'),
          ('Combine views', 'A manager weighs analyst\nmessages and selects a\nposition or allocation.'),
          ('Target weights', 'Compare desired and\ncurrent holdings to find\nthe intended trades.'),
          [(152, 6, 'Multimodal reflection'), (161, 5, 'Manager decisions'), (158, 6, 'Historical stock task')],
          'A target is not a holding. Partial fills can leave the realized portfolio off target.'),
    'R': ('Review losses before the next decision',
          ('Risk observations', 'Portfolio weights, daily\nprofit or loss and a tail\nrisk measure (CVaR).'),
          ('Trigger reflection', 'FinCon uses changes in\nrisk or losses to prompt\na manager review.'),
          ('Revised beliefs', 'A reflection record can\ninform the next decision.\nLimits stay separate.'),
          [(161, 6, 'Within-episode review'), (161, 9, 'Risk ablations'), (252, 6, 'Bot risk controls')],
          'A written warning cannot enforce a position limit. Keep the independent risk check in the order path.'),
    'E': ('Separate the trading policy from order matching',
          ('Order intent', 'A target change, current\nquotes and constraints\non the order.'),
          ('Configure the bot', 'TiMi separates strategy\ndesign and tuning from\nminute-level bot actions.'),
          ('Execution events', 'A matching engine, not\nthe LLM, determines fills\nand remaining depth.'),
          [(252, 4, 'Bot handoff'), (233, 5, 'Simulated matching'), (261, 41, 'Shared book rules')],
          'These are separate systems. A simulated order book is not evidence of live execution quality.'),
    'V': ('Test what the agent actually produced',
          ('Test specification', 'Strategy rules, historical\ndata, a test window and\na scoring rule.'),
          ('Build the test', 'Parse instructions,\nvalidate a query and\nrun backtest code.'),
          ('Evaluation record', 'Code correctness, factor\nquality and portfolio\nreturns are distinct.'),
          [(217, 4, 'SQL and Python agents'), (249, 8, 'Search cost and quality'), (221, 8, 'Historical comparisons')],
          'A correct program need not be profitable. A profitable replay does not establish market response.'),
    'O': ('Close the operational loop',
          ('Runtime evidence', 'Decision traces, holdings,\nexecution statistics and\nrisk-event logs.'),
          ('Review exceptions', 'Proposed: compare the\nintent with the ledger\nand flag discrepancies.'),
          ('Escalation record', 'Proposed: a discrepancy,\nits source records and a\nretest for an operator.'),
          [(252, 5, 'Bot feedback'), (225, 13, 'Paper holdings'), (221, 27, 'Paper interface')],
          'The cited systems supply adjacent inputs. None establishes the proposed reconciliation and retest loop.')
}


def fill(ax,x,y,w,h,role,alpha=1):
    ax.add_patch(Rectangle((x,y),w,h,fc=tint(role,alpha),lw=0))


def disc(ax,x,y,r,role,alpha=1):
    ax.add_patch(Circle((x,y),r,fc=tint(role,alpha),ec=C[role],lw=.9,zorder=3))


def bars(ax,x,y,role,values):
    for j,value in enumerate(values):
        fill(ax,x-21+j*12,y-value/2,7,value,role,.5+j*.15)


def sheet(ax,x,y,role):
    ax.add_patch(Rectangle((x-12,y-15),24,30,fc=C['canvas'],ec=C[role],lw=1))
    for j,l in enumerate([12,16,16,9]):
        rule(ax,x-8,y-9+6*j,x-8+l,y-9+6*j,role)


def motif(ax,code,x,y,role='accent'):
    if code=='D':
        sheet(ax,x-9,y-3,role)
        sheet(ax,x+3,y+2,role)
        disc(ax,x+12,y+8,6,role,.1)
        rule(ax,x+16,y+12,x+23,y+19,role)
    elif code=='S':
        rule(ax,x-25,y+12,x+25,y+12,'stroke')
        pts=[(x-24+j*8,y+h) for j,h in enumerate([8,1,4,-5,-1,-12,-8])]
        ax.plot(*zip(*pts),color=C[role],lw=1.3)
        for a,b in pts:
            disc(ax,a,b,1.5,role)
    elif code=='P':
        for j,(old,new) in enumerate([(19,34),(28,15),(18,16)]):
            fill(ax,x-17,y-14+11*j,old,3,'neutral',.45)
            fill(ax,x-17,y-10+11*j,new,4,role)
    elif code=='R':
        xx=[-25,-18,-14,-10,-6,0,6,10,14,18,25]
        yy=[10,9,6,0,-8,-13,-8,0,6,9,10]
        ax.fill_between([x+a for a in xx[:4]], [y+b for b in yy[:4]],y+11,color=tint('warning',.48))
        ax.plot([x+a for a in xx],[y+b for b in yy],color=C[role],lw=1.1)
        rule(ax,x-10,y-12,x-10,y+13,'warning','--')
        rule(ax,x-27,y+11,x+27,y+11,'muted')
    elif code=='E':
        for j,n in enumerate([4,6,3,5]):
            for k in range(n):
                fill(ax,x-24+8*k,y-15+j*8,6,6,role if j<2 else 'warning',.8)
    elif code=='V':
        for j in range(3):
            fill(ax,x-26,y-13+10*j,20+8*j,6,role,.32)
            fill(ax,x-5+8*j,y-13+10*j,10,6,role)
    elif code=='O':
        sheet(ax,x-11,y-2,role)
        sheet(ax,x+11,y+2,role)
        disc(ax,x,y,8,'warning',.1)
        label(ax,x,y,'!',color='warning',bold=True)


def draw_input(ax,key):
    if key=='S':
        for i,s in enumerate(['x','+','y']):
            disc(ax,31+28*i,83,10,'accent',.06)
            label(ax,31+28*i,83,s,color='accent',bold=True)
    elif key=='P':
        motif(ax,'S',33,83)
        sheet(ax,87,83,'accent')
    elif key=='E':
        motif(ax,'P',29,83)
        arrow(ax,51,83,65,83)
        motif(ax,'E',91,83)
    elif key=='V':
        sheet(ax,28,83,'accent')
        motif(ax,'V',81,83)
    elif key=='O':
        for j,value in enumerate([11,23,16,30,21,9,14,34,17,14]):
            fill(ax,18+8*j,100-value,5,value,'warning' if j==7 else 'accent',.82)
        rule(ax,13,74,104,74,'muted','--')
    else:
        motif(ax,key,58,83)


def draw_agent(ax,key):
    role='secondary'
    if key in ('S','R','O'):
        first,last={'S':('LLM','Test'),'R':('Risk','LLM'),'O':('Logs','LLM')}[key]
        for x,t in [(155,first),(211,last)]:
            disc(ax,x,83,13,role,.08)
            label(ax,x,83,t,color=role,size=7.5,bold=True)
        for a,b,style in [(155,211,'-'),(211,155,'--')]:
            ax.add_patch(FancyArrowPatch((a,83),(b,83),connectionstyle='arc3,rad=.52',
                         shrinkA=14,shrinkB=14,arrowstyle='-|>',mutation_scale=9,
                         color=C[role],lw=1.1,ls=style))
    elif key in ('D','P'):
        for j in range(3):
            y=65+18*j
            u,v=(215,161) if key=='D' else (150,204)
            disc(ax,u,y,4,role,.25)
            if key=='D':
                arrow(ax,v+12,83,u-6,y,role)
            else:
                arrow(ax,u+6,y,v-12,83,role)
        disc(ax,v,83,13,role,.07)
        label(ax,v,83,'LLM',color=role,size=7.5,bold=True)
    else:
        nodes=['LLM','Bot'] if key=='E' else ['Rule','SQL','Py']
        spacing=62/(len(nodes)-1)
        for j,node in enumerate(nodes):
            x=152+j*spacing
            if j:
                arrow(ax,x-spacing+12,83,x-12,83,role)
            disc(ax,x,83,11,role,.07)
            label(ax,x,83,node,color=role,size=7.5,bold=True)


def draw_output(ax,key):
    if key=='D':
        for j in range(4):
            for k in range(6):
                fill(ax,271+11*k,66+9*j,9,7,'accent',.16 if j else .86)
    elif key=='S':
        for j,(t,w) in enumerate([('A',52),('C',34),('B',19)]):
            label(ax,273,71+j*12,t,size=7.5,bold=True)
            fill(ax,283,68+j*12,w,6,'accent',1-.2*j)
    elif key=='R':
        sheet(ax,285,83,'accent')
        arrow(ax,299,83,315,83)
        for j in range(3):
            fill(ax,319,71+10*j,23,7,'secondary',.3+.27*j)
    elif key=='V':
        for j,t in enumerate(['Code','Factor','Return']):
            label(ax,268,71+12*j,t,'left',size=7.5)
            rule(ax,304,71+12*j,340,71+12*j,'stroke')
            disc(ax,315+9*j,71+12*j,2.5,'accent')
    else:
        motif(ax,key,306,83)


def overview():
    ax=panel(218,True)
    label(ax,2,10,'Quantitative trading   /   From observations to fills','left',size=9.5,bold=True)
    label(ax,501,10,'15 reports by primary step','right','muted',7.5)
    rule(ax,2,22,501,22)
    for j,(key,artifact) in enumerate(zip('DSPRE',['Features','Asset scores','Target weights','Checked orders','Fills / rejects'])):
        x=48+102*j
        role='accent' if j<3 else 'warning'
        label(ax,x,37,f'{key}   {steps[key]}',color=role,bold=True)
        motif(ax,key,x,65,role)
        label(ax,x,95,artifact,size=7.5)
        label(ax,x,110,f'{counts[key]} primary',color='muted',size=7.5)
        if j<4:
            arrow(ax,x+33,65,x+67,65)
    for x,w,key,detail in [(2,303,'V','Test the policy before release and after changes'),
                            (318,183,'O','Reconcile fills, fees and positions')]:
        fill(ax,x,134,w,41,'neutral',.09)
        label(ax,x+10,146,f'{key}   {steps[key]}','left',bold=True)
        label(ax,x+w-10,146,f'{counts[key]} primary','right','muted',7.5)
        label(ax,x+10,163,detail,'left',size=7.5)
    arrow(ax,456,117,456,133)
    arrow(ax,250,133,250,117,'muted','--')
    curve=Curve([(407,176),(407,204),(360,199),(236,199),
                 (112,199),(62,204),(62,176)],[1,4,4,4,4,4,4])
    ax.add_patch(FancyArrowPatch(path=curve,arrowstyle='-|>',mutation_scale=9,
                                color=C['muted'],lw=1.05,ls='--'))
    label(ax,234,188,'Observed costs and exceptions inform the next test',color='muted',size=7.5)
    label(ax,252,211,'Solid: decision path     /     Dashed: review and feedback     /     Icons are schematic, not measured data',size=7.5)
    export(ax,'workflow')


def plate(key,number):
    title,a,b,c,refs,limit=plates[key]
    ax=panel(202,True)
    fill(ax,1,1,24,19,'ink')
    label(ax,13,10,key,color='canvas',size=9.5,bold=True)
    label(ax,31,10,f'{number:02}   {steps[key]}   /   {title}','left',size=9.5,bold=True)
    status=f'{counts[key]} primary reports' if counts[key] else 'Adjacent evidence only'
    label(ax,502,10,status,'right','accent' if counts[key] else 'warning',7.5,True)
    for j,(x,role,h) in enumerate([(1,'accent','A   Input'),(125,'secondary','B   LLM role'),
                                    (249,'accent','C   Output'),(373,'warning','D   Paper evidence')]):
        width=129 if j==3 else 116
        fill(ax,x,29,width,1.5,role)
        fill(ax,x,31,width,131,role,.045)
        label(ax,x+8,43,h,'left',role,8.5,True)
        if j<3:
            head,body=(a,b,c)[j]
            label(ax,x+8,116,head,'left',bold=True)
            label(ax,x+8,141,body,'left',size=7.5)
    for x in (1,125):
        arrow(ax,x+110,83,x+129,83,'muted')
    draw_input(ax,key)
    draw_agent(ax,key)
    draw_output(ax,key)
    for j,(idx,page,topic) in enumerate(refs):
        r=papers[idx]
        y=62+35*j
        label(ax,381,y,r['short'],'left','ink',8.5,True)
        ax.texts[-1].set_url(r['copy'].split('#')[0]+f'#page={page}')
        label(ax,381,y+11,f"{r['venue']} {r['year']}  /  p. {page}",'left','muted',7.5)
        label(ax,381,y+21,topic,'left',size=7.5)
    label(ax,2,176,'Evidence boundary','left','warning',8.5,True)
    label(ax,502,176,'Schematic only   /   Page numbers refer to the linked PDF copies','right','muted',7.5)
    label(ax,2,192,limit,'left',size=8.5)
    export(ax,f'workflow-{key}')


def atlas(filename='workflow-atlas.svg'):
    root=ET.Element(f'{{{svg}}}svg',width='1400',role='img')
    ET.SubElement(root,f'{{{svg}}}title').text='Quantitative trading and language agents: seven workflow steps'
    y=0
    for name in audit:
        sheet_svg=ET.parse(OUT/(name+'.svg')).getroot()
        _,_,width,height=map(float,sheet_svg.get('viewBox').split())
        group=ET.SubElement(root,f'{{{svg}}}g',transform=f'translate(0 {y})',id=name)
        ET.SubElement(group,f'{{{svg}}}title').text=steps.get(name[-1],'Overview')
        for node in sheet_svg.iter():
            if 'id' in node.attrib:
                node.set('id',name+'-'+node.get('id'))
            for k,v in node.attrib.items():
                if 'url(#' in v:
                    node.set(k,v.replace('url(#',f'url(#{name}-'))
                if k.endswith('href') and v.startswith('#'):
                    node.set(k,'#'+name+'-'+v[1:])
        group.extend(n for n in sheet_svg if not n.tag.endswith('metadata'))
        y+=height+12
    root.set('viewBox',f'0 0 {width} {y-12}')
    root.set('height',str(round(1400*(y-12)/width)))
    root.insert(1,ET.Element(f'{{{svg}}}rect',width='100%',height='100%',fill=C['canvas']))
    ET.ElementTree(root).write(OUT/filename,encoding='utf-8',xml_declaration=True)


def harness():
    from pathlib import Path
    template=Path('scripts/harness.html').read_text()
    sheets=[]
    for key in ['',*steps]:
        name='workflow'+('-'+key if key else '')
        drawing=ET.parse(OUT/(name+'.svg')).getroot()
        for node in drawing.iter():
            if 'id' in node.attrib:
                node.set('id',name+'-'+node.get('id'))
            for k,v in node.attrib.items():
                if 'url(#' in v:
                    node.set(k,v.replace('url(#',f'url(#{name}-'))
        for node in list(drawing):
            if node.tag.endswith('metadata'):
                drawing.remove(node)
        for link in drawing.iter(f'{{{svg}}}a'):
            link.set('target','_blank')
            link.set('rel','noopener')
        drawing.set('aria-label',steps.get(key,'Trading workflow'))
        sheets.append(f'<div id="sheet-{key}" class="plate" hidden>'+
                      ET.tostring(drawing,encoding='unicode')+'</div>')
    Path('harness.html').write_text(template.replace('<!--WORKFLOW-->', '\n'.join(sheets)))


if __name__=='__main__':
    assert {i for _,_,_,_,refs,_ in plates.values() for i,_,_ in refs}==set(papers)
    overview()
    for number,key in enumerate(steps,1):
        plate(key,number)
    atlas()
    harness()
    (OUT/'workflow-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
