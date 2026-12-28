"""Local aided screening: inspect matching passages with 1-based PDF pages."""
import sys
import re
from pathlib import Path

cache = Path(sys.argv[1])
start, end = map(int,sys.argv[2:4])
for path in sorted(cache.glob('*.txt'),key=lambda p:int(p.stem)):
    if not start <= int(path.stem) <= end:
        continue
    pages = [' '.join(x.split()) for x in path.read_text().split('\f')]
    if len(sys.argv)>4:
        for j,p in enumerate(pages,1):
            m = re.search(sys.argv[4],p,re.I)
            if m:
                print(path.stem,j,p[max(0,m.start()-65):m.end()+100])
        continue
    head = re.split(r'\babstract\b',pages[0],flags=re.I)[0]
    print(path.stem,head[:410])
    for pattern in [r'Sharpe|annualized return|cumulative (wealth|return)|backtest|transaction cost|PnL|profit and loss|investment simulation|trading simulation|portfolio return|price advantage|execution cost|implementation shortfall|excess return|trading performance',r'accuracy|rankic|correlation coefficient|mse|prediction task|real data|regret|stylized facts|dataset|datasets|real-world']:
        matches=[(j,p,m) for j,p in enumerate(pages,1) if j>=2 for m in re.finditer(pattern,p,re.I)]
        if matches:
            j,p,m=matches[len(matches)//2]
            print(j,p[max(0,m.start()-38):m.end()+68])
            break
