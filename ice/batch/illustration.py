"""Clip-specific titles and illustrative materials for the copied v1 viewer.

Never change calibration, timing, joint locations or the reference viewer.
Overrides are purely presentational. Fail closed if the shared template changes.
"""
from html import escape
import json
import re
from . import load, read, sha


def assets(p):
    return {f.name:sha(f) for f in sorted((p/'replay').iterdir())
            if f.suffix.lower() in ('.js','.html','.css','.svg')}


def colour(value):
    if not re.fullmatch('#[0-9A-Fa-f]{6}',value):
        raise ValueError('Expected a six-digit sRGB colour')
    return '0x'+value[1:].lower()


def replace(source,edits):
    for pattern,target in edits.items():
        if source.count(pattern)!=1:
            raise ValueError('Recheck viewer template before replacing '+pattern)
    # Make the substitutions simultaneously. Different fabrics may share a hue.
    return re.sub('|'.join(map(re.escape,edits)),lambda m:edits[m.group()],source) if edits else source


def materials(source,meta):
    palette = meta.get('illustration',{})
    if not palette:
        return source
    c = {k:colour(v) for k,v in palette.items()}
    changes = {'0xc47550':c['bodice'],'0xdf8456':c['skirt'],'0xe4996b':c.get('frill',c['trim']),
               '0x7b3a23':c['seam'],'0xffcf79':c['accent'],'0xefad66':c['piping'],
               '0xffbf88':c['trim'],'0xb75d3b':c['seam'],
               '0xfdc887,0xffedde,0xffce70,0xf9f7ea,0xf7b372':
               ','.join((c['accent'],'0xfffcf9',c['trim'],'0xf3efff',c['piping']))}
    if 'costume' in meta:
        shape = meta['costume']
        drop = float(shape.get('drop',.158))
        asymmetry = float(shape.get('asymmetry',.025))
        if not .11<=drop<=.32 or not -.07<=asymmetry<=.07:
            raise ValueError('Skirt shape outside the illustrative range')
        style = dict(drop=drop,asymmetry=asymmetry)
        for key in ('hem','flower','leaf'):
            if key in c:
                style[key] = int(c[key],16)
        changes['const costume={};'] = 'const costume='+json.dumps(style,separators=(',',':'))+';'
    if 'gloves' in c:
        changes['hand:0xe2a786'] = 'hand:'+c['gloves']
    if not meta['appearance']['dark_hair']:
        changes.update({'0x221a21':c['hair'],'0x382632':c['highlights'],'0x563331':c['brows']})
    for segment in ('upper','fore'):
        sided = [c.get(segment+'_'+side) for side in 'LR']
        if any(sided):
            left,right = ('material('+v+',.65)' if v else 'm.arm' for v in sided)
            material = left if left==right else '(i?'+right+':'+left+')'
            changes[f"new Segment(coat,m.arm,'{segment}')"] = f"new Segment(coat,{material},'{segment}')"
    if 'boot_cover' in c:
        # Tint the shaft and heel of the baked boot. Leave the white toe,
        # sole, rail, pick and left/right identification marks unchanged.
        key = 'mesh.userData.rest=attr.array.slice();'
        changes[key] = key+"""
        if([m.boot,m.stitch,m.lace].includes(mesh.material)){
          const light=mesh.material.color.clone(),cover=new T.Color("""+c['boot_cover']+""");
          const tint=new Float32Array(attr.count*3);
          for(let i=0;i<attr.count;i++){
            const w=clamp((.022+.70*attr.getZ(i)-attr.getY(i))/.022,0,1);
            light.clone().lerp(cover,w).toArray(tint,i*3);
          }
          mesh.geometry.setAttribute('color',new T.BufferAttribute(tint,3));
        }"""
        key = 'this.dress=new Surface(coat,m.bodice,48,bodyShape.length);'
        changes[key] = """for(const fabric of [m.boot,m.stitch,m.lace]){
        fabric.vertexColors=true;fabric.color.set(0xffffff);
      }
      """+key
    return replace(source,changes)


def personalize(folder):
    meta = load(folder/'meta.json')
    home = folder/'replay'
    if meta['slug']!=folder.name or load(folder/'ice-project.json')['recipe']!='venue':
        raise ValueError('Illustrations are only for venue projects')
    name = escape(meta['skater_name'])
    html = replace(read(home/'index.html'),{
        '<title>花样滑冰 · 三维运动分析</title>':f'<title>{name} · 三维运动分析</title>',
        '<h1>花样滑冰<span>运动分析</span></h1>':
        f'<h1><b title="{name}">{name}</b><span><a href="../results/analysis.html">图文分析 ↗</a></span></h1>'})
    css = read(home/'styles.css')+"""
.brand,.brand h1{min-width:0}
.brand h1 b{font-weight:inherit;text-overflow:ellipsis;overflow:hidden;letter-spacing:.01em}
.brand h1 span{flex:none}
.brand h1 a{color:var(--dim)}
.brand h1 a:hover{color:var(--mint)}
@media(max-width:480px){.brand h1 span{display:none}}
"""
    core = replace(read(home/'core.js'),{'const viewNames={':"const viewNames={left:'左端机位',right:'右端机位',close:'近景',"})
    data = {'index.html':html,'styles.css':css,'core.js':core,
            'athlete.js':materials(read(home/'athlete.js'),meta)}
    if load(folder/'annotations/review.json').get('head_passes'):
        key = 'const flags={'
        data['panel.js'] = replace(read(home/'panel.js'),{
            key:key+"\n    32768:'肩髋横轴近竖直，朝向由复核转动时钟衔接',"})
    for filename,source in data.items():
        (home/filename).write_text(source,encoding='utf8',newline='\n')
