import sys,runpy
from vocabulary import replace
import numpy as np
sys.path.insert(0,'../23')
import tables
generate=tables.crossed

def fresh():
    return replace(generate(26)[:2048],np.vstack([tables.data(20),tables.data(22)]))

if __name__=='__main__':
    tables.crossed=fresh
    runpy.run_path('../23/run.py',run_name='__main__')
