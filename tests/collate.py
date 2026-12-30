"""Align previously solved variants to the frozen release clock. This script
keeps all sampled states, including disagreements. No selection by outcome."""
from pathlib import Path
import numpy as np
import argparse,json
from .repeat import load

KEYS='body blade forward up centre speed roll contact edge support knee rps'.split()
def gather(root,repeat,short,mixed):
    m,_,base=load(root/'results')
    data={'sha256':m['source']['sha256']}
    n=len(base['time'])
    def collect(tag,trial,offset,remove_repeats):
        info,_,other=load(trial/'results')
        ids=other['view_to_source']
        start=base['source_to_view'][offset]
        if remove_repeats:
            assert np.array_equal(ids,np.arange(len(ids)))
            j=start+ids
        else:
            j=base['source_to_view'][ids+offset]
            assert np.array_equal(base['view_to_source'][j],ids+offset)
        ref=base['view_to_capture'][j]
        grid=other['view_to_capture']
        assert np.array_equal(ref-grid,np.full(len(j),ref[0]))
        valid=other['capture_ok']&(other['camera_count']>0)
        u=np.flatnonzero(valid)
        v=u+ref[0]
        assert v.max()<n and base['capture_ok'][v].all()
        if tag=='rerun':
            assert info['source']['sha256']==m['source']['sha256']
            assert np.array_equal(v,np.where(base['capture_ok']&(base['camera_count']>0))[0])
        data[tag+'_sha256']=info['source']['sha256']
        data[tag+'_u']=v.astype('i4')
        for k in KEYS:data[tag+'_'+k]=other[k][u]
        print(tag,'mapped',v.min(),v.max(),len(v))
    collect('rerun',repeat,0,False)
    collect('jump720',short,1080,False)
    collect('spin720',mixed,4620,True)
    np.savez_compressed(root/'results/variants.npz',**data)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'))
    cli.add_argument('--repeat',type=Path,default=Path('work/from_scratch'))
    cli.add_argument('--short',type=Path,default=Path('work/clip_job'))
    cli.add_argument('--mixed',type=Path,default=Path('work/spin_job'))
    gather(**vars(cli.parse_args()))
