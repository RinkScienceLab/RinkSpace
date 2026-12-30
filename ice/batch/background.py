"""Extract local motion constraints independently of any camera pose or event."""
import numpy as np
from pathlib import Path
from ice.features import precompute
from ice.board import extract
from ice.bg import groups, read_boxes, temporal, config
from ice.loops import run
from . import load, save, sha


def main():
    state = Path('work/background.json')
    prev = load(state) if state.exists() else {}
    current = dict(boxes=sha('work/boxes.npy'), groups={},kickplate=config().get('kickplate','blue'))
    if not Path('work/edge.npy').is_file() or prev.get('kickplate','blue')!=current['kickplate']:
        extract()
    precompute()
    for key,blocks in groups().items():
        pairs = np.concatenate([np.column_stack((g[:-1],g[1:])) for g in blocks])
        current['groups'][key] = [[int(b[0]),int(b[-1])] for b in blocks]
        cache = Path(f'work/lk_{key}.npz')
        if cache.exists() and (prev.get('boxes') != current['boxes']
                               or not np.array_equal(np.load(cache)['pairs'],pairs)):
            for p in (cache,Path(f'work/near_{key}.npy'),Path(f'work/multi_{key}.npy')):
                p.unlink(missing_ok=True)
        temporal(key,blocks,read_boxes())
        run(key)
    save(state,current)


if __name__ == '__main__':
    main()
