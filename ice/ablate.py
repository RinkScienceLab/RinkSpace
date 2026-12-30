"""Local robustness experiment. Same solution and known contacts at initialization.
Repeat a constrained adjustment with the direct steel-endpoint term disabled.
Agreement is not evidence that the true motion is known.
"""
from .fit import Problem
import torch,sys
def run(start='fit9',observations='ev8',target='no_steel'):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(6)
    p=Problem(device,start,True,observations)
    p.view.E['bladeq'].zero_()
    p.train(target,0,(0,160,221),24)
if __name__=='__main__':run(*sys.argv[1:4])
