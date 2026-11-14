"""Package only report deliverables; exclude TeX logs, caches, data and weights."""
import hashlib
import json
import re
import zipfile
from pathlib import Path
from export_evidence import HERE

files=[HERE/name for name in ('main.tex','references.bib','README.txt','Makefile',
                              'requirements-report.txt','Think-or-Probe-Report.pdf')]
for folder,pattern in [('sections','*.tex'),('tables','*.tex'),('figures','*.pdf'),
                       ('scripts','*.py'),('evidence','*')]:
    files.extend(p for p in sorted((HERE/folder).glob(pattern)) if p.is_file())
for f in files:
    if f.suffix in ('.tex','.bib','.txt','.py','.json','.csv'):
        content=f.read_text()
        for pattern in (r'/(?:Users|home)/[A-Za-z0-9_.-]+/',r'\bM\d+\s+(?:Max|Pro|Ultra)\b',
                        r'[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'):
            if re.search(pattern,content):raise ValueError('Private content in '+f.name)
manifest={'files':[{'path':str(f.relative_to(HERE)),'bytes':f.stat().st_size,
                   'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in files]}
out=HERE.parent/'Think-or-Probe-Report-source.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in files:z.write(f,arcname='think-or-probe-report/'+str(f.relative_to(HERE)))
    z.writestr('think-or-probe-report/package-manifest.json',json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(out) as z:
    if z.testzip() is not None:raise ValueError('Archive integrity failure')
print(json.dumps({'archive':out.name,'files':len(files)+1,'bytes':out.stat().st_size,
                  'sha256':hashlib.sha256(out.read_bytes()).hexdigest()},indent=2))
