"""Read-only source evaluation; run from repository evaluation directory."""
import argparse, csv, json, re, subprocess, sys, statistics
from pathlib import Path

SCENES = ['003084','003126','003401','004091','004191','007258','007556','008186','008454','008964']
CONFIGS = ['Original','GT_Depth','GT_Depth_GT_K']
HELPER = r'''
import bpy, sys, re
from pathlib import Path
out = Path(sys.argv[sys.argv.index('--')+1])
def meshes(name):
    c = bpy.data.collections.get(name)
    return [o for o in c.all_objects if o.type == 'MESH' and o.name in bpy.context.scene.objects] if c else []
def export(objects, path):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.hide_set(False)
        o.hide_viewport = False
        o.select_set(True)
    if set(bpy.context.selected_objects) != set(objects):
        raise RuntimeError('Selection mismatch: '+str(path))
    bpy.context.view_layer.objects.active = objects[0]
    result = bpy.ops.export_mesh.ply(filepath=str(path), use_selection=True, use_mesh_modifiers=True)
    if 'FINISHED' not in result or not path.is_file():
        raise RuntimeError('Export failed: '+str(path))
room = meshes('Room')
roof = meshes('Roof')
placed = meshes('PlacedObjects')
legacy = [o for o in bpy.context.scene.objects if o.type=='MESH' and re.sub(r'\.\d{3}$','',o.name).endswith('__placed')]
selected = sorted(set(placed + roof + legacy), key=lambda o: o.name)
if not selected:
    raise RuntimeError('No reconstructed mesh objects found')
print('PLACED COLLECTION:', [o.name for o in placed], flush=True)
print('ROOF:', [o.name for o in roof], flush=True)
print('NAME-BASED RECOVERY:', [o.name for o in legacy if o not in placed and o not in roof], flush=True)
print('EXCLUDED ROOM:', [o.name for o in room if o not in selected], flush=True)
seen = set()
for o in selected:
    name = re.sub(r'\.\d{3}$','',o.name)
    m = re.search(r'_s(\d\d)(?:_|$)',name)
    if not m or m.group(1) in seen:
        raise RuntimeError('Missing or duplicate object step: '+o.name)
    if o in room and o not in legacy:
        raise RuntimeError('Ambiguous room mesh in object collection: '+o.name)
    seen.add(m.group(1))
print('FINAL OBJECT SELECTION:', [o.name for o in selected], flush=True)
for o in selected:
    name = re.sub(r'\.\d{3}$','',o.name)
    export([o],out/'objects'/(name+'.ply'))
export(selected,out/'objects_only.ply')
'''

def paths(a,s,c):
    i=CONFIGS.index(c)
    orig=['Original','Test 1__GT_ORACLE','Test 1__GT_DEPTH_GTK_ORACLE'] if s=='003084' else ['original','original__GT_ORACLE','original__GT_DEPTH_GTK_ORACLE']
    final=['Original_leveled','GT_Depth','GT_Depth + K Levelled real one'] if s=='003401' else [x+'_leveled' for x in CONFIGS]
    return a.run_root/s/orig[i], a.blend_root/s/final[i]/'scene_with_room_and_dropped.blend', a.gt_root/'annotation'/f'annotation_{s}.json', a.gt_root/'sceneobjgt'/f'sceneobjgt_{s}.ply'

def run(cmd, log):
    print('Running:',subprocess.list2cmdline(list(map(str,cmd))),flush=True)
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT)
    if p.returncode: raise RuntimeError(f'Failed ({p.returncode}): {log}')

def parse(log):
    t=log.read_text(encoding='utf-8',errors='replace').split('RAW END-TO-END RESULTS',1)[1].split('Creating Z-aligned',1)[0]
    cd=float(re.search(r'Chamfer Distance:\s*([\d.]+)',t)[1])
    fs=re.findall(r'F-score:\s*([\d.]+)%',t)
    if len(fs)!=3: raise ValueError('Unexpected metric output '+str(log))
    return dict(cd_m=cd,f10cm_pct=float(fs[0]),f1cm_pct=float(fs[1]),f1mm_pct=float(fs[2]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=SCENES,action='append')
    p.add_argument('--all',action='store_true')
    p.add_argument('--run-root',type=Path,default=Path('E:/Object Removal Runs/Paper Tests/To Finish'))
    p.add_argument('--blend-root',type=Path,default=Path('I:/Paper Results'))
    p.add_argument('--gt-root',type=Path,default=Path('E:/3D_FRONT/Gen3DSR/FRONT3D'))
    p.add_argument('--out-dir',type=Path,default=Path('I:/Paper Evaluation Objects Only'))
    p.add_argument('--blender-exe',default='C:/Program Files/Blender Foundation/Blender 3.5/blender.exe')
    p.add_argument('--points',type=int,default=1000000)
    a=p.parse_args()
    if not a.all and not a.scene: p.error('Specify --scene 003084 or --all')
    if a.out_dir.resolve() == Path('I:/Paper Evaluation Final').resolve(): p.error('Use a new output directory to preserve previous reports')
    if a.points<=0: p.error('points must be positive')
    scenes=SCENES if a.all else list(dict.fromkeys(a.scene))
    scripts=Path(__file__).resolve().parent
    whole=scripts/'evaluate_gen3dsr_diagnostic.py'; obj=scripts/'evaluate_gen3dsr_objects_v4.py'
    for s in scenes:
        for c in CONFIGS:
            root,blend,ann,gt=paths(a,s,c)
            for path in [root/'manual/s01/selected_mask.png',blend,ann,gt,whole,obj,Path(a.blender_exe)]:
                if not path.is_file(): raise FileNotFoundError(path)
    for s in scenes:
        for c in CONFIGS:
            root,blend,ann,gt=paths(a,s,c)
            out=a.out_dir/s/c
            if out.exists():
                marker=out/'metrics.json'
                if marker.is_file():
                    old=json.loads(marker.read_text())
                    if old.get('evaluation_version')=='objects_only_v2' and old['points']==a.points and old['blend']==str(blend):
                        print('Skipping completed:',out); continue
                raise RuntimeError('Existing incomplete or incompatible output; rename it before retrying: '+str(out))
            (out/'objects').mkdir(parents=True)
            helper=out/'export_helper.py'; helper.write_text(HELPER,encoding='utf-8')
            run([a.blender_exe,'--background',blend,'--python-exit-code','1','--python',helper,'--',out],out/'export.log')
            result={'scene':s,'configuration':c,'points':a.points,'blend':str(blend),'run_root':str(root),'evaluation_version':'objects_only_v2'}
            for mode in ['objects_only']:
                log=out/(mode+'.log')
                run([sys.executable,whole,'--pred',out/(mode+'.ply'),'--gt',gt,'--annotation',ann,'--points',a.points],log)
                result[mode]=parse(log)
            csvpath=out/'object_metrics.csv'
            run([sys.executable,obj,'--run-root',root,'--pred-dir',out/'objects','--annotation',ann,'--csv',csvpath],out/'object_metrics.log')
            with csvpath.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
            result['object_metrics']={'matched':len(rows), 'exported':len(list((out/'objects').glob('*.ply')))}
            for k in ['position_error_m','z_error_m_abs','bbox_diagonal_error_pct']:
                result['object_metrics'][k]=statistics.mean(float(r[k]) for r in rows)
            (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Finished requested evaluations:',a.out_dir)
if __name__=='__main__': main()
