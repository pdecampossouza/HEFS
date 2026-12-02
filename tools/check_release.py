"""Validate built distribution contents, exact version, metadata and checksums."""
import argparse,email,hashlib,json,tarfile,zipfile
from pathlib import Path

NAME='human-guided-evolving-fuzzy-systems';VERSION='0.1.0a3'
NOTICES={'LICENSE','LICENSE_SCOPE.md','THIRD_PARTY_NOTICES.md','DATA_ATTRIBUTION.md'}

def check(dist):
    dist=Path(dist); wheels=list(dist.glob('*.whl'));sources=list(dist.glob('*.tar.gz'))
    assert len(wheels)==len(sources)==1,'Expected one wheel and one source distribution'
    with zipfile.ZipFile(wheels[0]) as z:
        assert z.testzip() is None
        names=z.namelist();meta=email.message_from_bytes(z.read(next(n for n in names if n.endswith('.dist-info/METADATA'))))
        assert meta['Name']==NAME and meta['Version']==VERSION
        assert meta['License-Expression']=='GPL-3.0-only'
        assert NOTICES.issubset(set(meta.get_all('License-File',[])))
        assert NOTICES.issubset({Path(n).name for n in names if '.dist-info/licenses/' in n})
        assert 'hefs/models/efnc_exp.py' in names and 'hefs/panel.py' in names and 'hefs/admission.py' in names
        assert all(not n.startswith(('data/','real_output/','reference/','site/')) for n in names)
        assert not any(n.endswith(('.pdf','.mat','.rar','.zip','.pyc')) for n in names)
        assert len([n for n in names if n.startswith('hefs/') and n.endswith('.py')])>=15
        assert 'https://github.com/pdecampossouza/HEFS' in str(meta.get_all('Project-URL'))
        assert not any('private maintainer review' in str(meta.get(k,'')).lower() for k in ('Summary','Description'))
    with tarfile.open(sources[0],'r:gz') as t:
        names=t.getnames();assert NOTICES.issubset({Path(n).name for n in names})
        assert any(n.endswith('/pyproject.toml') for n in names)
        assert any(n.endswith('/tests/test_admission.py') for n in names)
        assert not any('/publication/' in n or n.endswith(('.whl','.pdf','.mat','.rar','.pyc')) for n in names)
    result={'name':NAME,'version':VERSION,'license_expression':meta['License-Expression'],'files':[{'filename':p.name,'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (wheels[0],sources[0])]}
    print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dist',type=Path);p.add_argument('--report',type=Path);a=p.parse_args();result=check(a.dist)
    if a.report:a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
