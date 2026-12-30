"""Field-specific calibration steps. Only valid for the SHA-locked example profile."""
import sys
from .bg import config

def run(mode):
    if config()['sha256']!='252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4':
        raise ValueError('Example camera recipe requires the original broadcast')
    if mode=='close':
        from .rink import find_loops,closed
        for key in ('low','main'):find_loops(key)
        closed('low',1)
        closed('main',2)
    elif mode=='register':
        from .cameras import combine
        from .mapref import patch
        combine('registered')
        patch([10,3.5,26,-4.5],'right',stride=7,res=85)
    else:raise ValueError(mode)
if __name__=='__main__':run(sys.argv[1])
