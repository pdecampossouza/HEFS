"""Check every local link, fragment, image and archived-resource checksum."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[1]; SITE=ROOT/'site'
class Page(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.refs=[];self.ids=[];self.external=[];self.images=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        for field in ('href','src'):
            if a.get(field):
                u=urlsplit(a[field]);self.refs.append((tag,field,a[field]))
                if u.scheme or u.netloc:self.external.append((tag,field,a[field]))
        if tag=='img':self.images.append(a)

def main():
    errors=[];pages={};count=0;images=0
    for p in sorted(SITE.glob('*.html')):
        obj=Page();obj.feed(p.read_text(encoding='utf-8'));pages[p]=obj
        if len(set(obj.ids))!=len(obj.ids):errors.append(f'{p.name}: duplicate IDs')
    if not pages:raise SystemExit('Build the documentation first.')
    for p,obj in pages.items():
        for tag,field,value in obj.refs:
            u=urlsplit(value)
            if u.scheme or u.netloc:
                if tag in ('script','link','img') or field=='src':errors.append(f'{p.name}: external asset {value}')
                continue
            target=(p.parent/unquote(u.path)).resolve() if u.path else p
            count+=1
            if not target.is_relative_to(SITE) or not target.is_file():errors.append(f'{p.name}: missing/escaping {value}');continue
            if u.fragment and target.suffix=='.html' and (target not in pages or unquote(u.fragment) not in pages[target].ids):errors.append(f'{p.name}: broken fragment {value}')
        for a in obj.images:
            images+=1
            if 'alt' not in a:errors.append(f'{p.name}: image has no alt attribute')
    manifest=json.loads((SITE/'resource-manifest.json').read_text(encoding='utf-8'))
    for rel,item in manifest['resources'].items():
        for f in (ROOT/rel,SITE/item['path']):
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=item['sha256']:errors.append(f'Artifact mismatch: {rel}: {f}')
    if len(pages)!=manifest['pages']+manifest['archive_indexes']:errors.append('Page count mismatch')
    if not (SITE/'.nojekyll').is_file():errors.append('Missing .nojekyll')
    if errors:raise SystemExit('\n'.join(errors))
    print(f'PASS: {len(pages)} HTML pages, {count} local references, {images} image placements, {len(manifest["resources"])} archived resource hashes, no remote assets.')
    return 0
if __name__=='__main__':raise SystemExit(main())
