"""Package editable application/materials; retain large weights and runs in place."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
APP=ROOT/'trellis_studio'
OUT=APP/'reports/studio-delivery.zip'


def include(path):
    rel=path.relative_to(APP)
    if '__pycache__' in rel.parts or '.pytest_cache' in rel.parts:
        return False
    if rel.parts[0]=='runs' or path.name in ('server.pid','server.log'):
        return False
    if rel.parts[0]=='training':
        return path.suffix in ('.json','.csv','.png','.log')
    if rel.parts[0]=='reports':
        if path.name.startswith('studio-delivery') or path.name.startswith('browser-export-'):
            return False
        if len(rel.parts)>1 and rel.parts[1]=='specialty-verification':
            return path.suffix in ('.md','.json','.png','.txt','.ply','.glb','.zip')
        return path.suffix in ('.md','.html','.pdf','.json','.csv','.svg','.png','.jpg','.mp4','.txt','.log')
    return True


def main():
    files=[p for p in APP.rglob('*') if p.is_file() and include(p)]
    files.append(ROOT/'README.md')
    files.extend((ROOT/'docs').glob('*.md'))
    official=ROOT/'results/official-example'
    files.extend(p for p in official.rglob('*') if p.is_file() and p.suffix in ('.md','.json','.txt','.sha256','.py','.sh'))
    files=sorted(set(files))
    manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files:archive.write(path,str(path.relative_to(ROOT)))
        archive.writestr('DELIVERY-README.txt',
            'Editable TRELLIS Studio code, authored data, reports and verification evidence.\n'
            'Large pretrained weights, installed CUDA environment, all runs and training checkpoints remain in the original workspace.\n'
            'Read trellis_studio/README.md before moving to another machine.\n')
        archive.writestr('MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    checksum=hashlib.sha256(OUT.read_bytes()).hexdigest()
    OUT.with_suffix('.sha256').write_text(checksum+'  '+OUT.name+'\n')
    print(json.dumps(dict(path=str(OUT),files=len(files),bytes=OUT.stat().st_size,sha256=checksum),ensure_ascii=False))


if __name__=='__main__':main()
