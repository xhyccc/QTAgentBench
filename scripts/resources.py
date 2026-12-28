"""Spot-check named artifact pages, never execute or download third-party code."""
import csv
import datetime
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor

targets = {66:'DulyHao/AlphaForge',135:'TradeMaster-NTU/TradeMaster',
           141:'zhangchuheng123/RL4Execution',150:'ZONG0004/MacroHFT',
           161:'The-FinAI/FinCon',172:'RndmVariableQ/AlphaAgent',
           189:'NingboSong/COGRASP',195:'microsoft/MarS',
           205:'qinmoelei/FineFT_code_space',208:'leejaehoon2016/FinTexTS',
           217:'jensenw1/BacktestBench',221:'DVampire/FinWorld',
           225:'HiThink-Research/BizFinBench.v2'}

def check(pair):
    i, path = pair
    url = 'https://github.com/'+path
    r = requests.get(url,timeout=25)
    s = BeautifulSoup(r.content,'lxml')
    return [i, datetime.date.today().isoformat(),url,r.status_code,r.url,
            s.title.get_text(strip=True) if s.title else '']

with ThreadPoolExecutor(3) as pool, open('data/resource_checks.csv','w') as out:
    csv.writer(out).writerows([['id','checked','url','status','resolved','page_title']]+list(pool.map(check,targets.items())))
