"""Build the HEFS static documentation; no learner imports or network required."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
from urllib.parse import urlsplit, unquote, quote
from html.parser import HTMLParser
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name, TextLexer
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parents[1]
VERSION = '0.1.0a3'
# Stable flat routes work on both file:// and a repository-scoped Pages URL.
GROUPS = [
    ('Getting started', [('index','Overview'),('getting-started','Installation'),('tutorials','Executable tutorials'),('lab','Interactive laboratories'),('pt-br','Primeiros passos (PT-BR)')]),
    ('Native models', [('models','Models at a glance'),('gen','EFNN-Gen'),('uncertainty','EFNC-U'),('expert','EFNC-Exp')]),
    ('Feedback protocol', [('architecture','Architecture'),('synchronous','Single expert'),('panel','Multiple experts'),('admission','Feedback admission'),('interpretability','IEFS integration')]),
    ('Research evidence', [('synthetic-results','Native experiments'),('panel-results','Panel experiments'),('real-results','Real-observation results'),('validation','Validation and limitations')]),
    ('Developer reference', [('api','API guide'),('signatures','API signatures'),('extend','Extending HEFS / MSc'),('citation','Citation and data'),('release','Release status'),('setup','Build and deployment'),('license','License status'),('changelog','Changelog')]),
]
ROUTES = [item for _,items in GROUPS for item in items]
TITLES = dict(ROUTES)
SOURCE = {
    'index':'site_docs/index.md','getting-started':'site_docs/getting-started.md','tutorials':'site_docs/tutorials.md','lab':'site_docs/lab.md','pt-br':'docs/QUICKSTART_PT_BR.md',
    'models':'site_docs/models.md','gen':'docs/EFNN_GEN_METHOD.md','uncertainty':'docs/EFNC_U_METHOD.md','expert':'docs/EFNC_EXP_METHOD.md',
    'architecture':'docs/ARCHITECTURE.md','synchronous':'site_docs/synchronous.md','panel':'docs/PANEL_PROTOCOL.md','admission':'docs/ADMISSION_PROTOCOL.md','interpretability':'site_docs/interpretability.md',
    'synthetic-results':'README.md','panel-results':'README.md','real-results':'README.md','validation':'docs/VALIDATION.md','api':'docs/API.md','signatures':'site_docs/signatures.md','extend':'docs/EXTENDING_HEFS.md',
    'citation':'site_docs/citation.md','release':'site_docs/release.md','setup':'DOCUMENTATION_SETUP.md','license':'LICENSE_STATUS.md','changelog':'CHANGELOG.md',
}
ALIASES = {p:k+'.html' for k,p in SOURCE.items() if p != 'README.md'}
ALIASES['README.md'] = 'index.html'
PAGE_ROUTES = {k+'.html' for k,_ in ROUTES}
ALLOWED = {'.png','.jpg','.jpeg','.svg','.csv','.json','.jsonl','.txt','.md','.py','.cff','.log','.bat'}
RESOURCE_ROOTS = {'reference','example_output','panel_output','real_output','validation','examples','site_docs'}


def slug(s):
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+','-',s).strip('-') or 'section'


def text_content(markup):
    class Reader(HTMLParser):
        def __init__(self):super().__init__(convert_charrefs=True);self.chunks=[]
        def handle_data(self,d):self.chunks.append(d)
    p=Reader();p.feed(markup);return re.sub(r'\s+',' ',' '.join(p.chunks)).strip()


def read(rel): return (ROOT/rel).read_text(encoding='utf-8-sig')


def model_page(name,source):
    h,rest=source.split('\n',1)
    additions={
        'gen': '''\n## Mechanism in action\n\nEFNN-Gen automatically chooses broad rules from the initial rule base. The frozen generalist copies retain premises, feature impacts and coefficients; ordinary online learning changes the adaptive part. This is automatic knowledge preservation, not human rule approval.\n\n<div class="formula">S<sub>r</sub> = 1 &minus; 2&radic;(&minus;2 ln &alpha;) &middot; mean<sub>j</sub>(&sigma;<sub>rj</sub>/d<sub>j</sub>)<small>Raw normalized width specificity used in the educational reconstruction. Lower values rank broader rules; the expression is not clipped.</small></div>\n\n![Initial specificity ranking in the original educational demonstration.](../reference/EFNN-Gen/example_output/generalist_selection.png)\n\n![Protected generalist coefficients in the archived HEFS experiment.](../example_output/gen_protected.png)\n\nSee [native experiments](synthetic-results.html) for the controls and actual results.\n''',
        'uncertainty': '''\n## Mechanism in action\n\nEFNC-U uses the declared binary uncertainty in cloud allocation and the native recursive consequent innovation. Rejection from a cloud is not equivalent to skipping all learning.\n\n<div class="formula">g = Pz / (&lambda; + z<sup>T</sup>Pz)<br>v<sub>new</sub> = v + g(y &minus; z<sup>T</sup>v)(1 &minus; &psi;)<small>Signed target y; forgetting factor &lambda;; design vector z (bias and rule activations); declared uncertainty &psi; in [0, 0.5]. The covariance update is not scaled by &psi;.</small></div>\n\n![Uncertainty and cloud-allocation outcomes in the integrated EFNC-U experiment.](../example_output/u_allocation.png)\n\n![Performance in the noisy, uncertainty-aware and privileged clean-label conditions.](../example_output/u_comparison.png)\n\nDo not interpret the signed score or declared uncertainty as a calibrated class probability. See [single expert](synchronous.html) and [native experiments](synthetic-results.html).\n''',
        'expert': '''\n## Mechanism in action\n\nEFNC-Exp accepts an explicit rule from an expert. The protected rule remains unchanged during ordinary learning, while data-driven rules evolve. The weighted SODA and min/max endpoint conventions are preserved.\n\n```python\nfrom hefs import EFNCExp, HITLSession, ExpertRule\nsession = HITLSession(EFNCExp(3))\nsession.add_expert_rule(ExpertRule(\n    center=[.8, .18, .5], sigma=[.13, .13, .3],\n    weights=[1, 1, 0], label=1, connector='AND'\n))\n# Fit the model using a separate bootstrap interval before predicting.\n```\n\n![Protected explicit expert coefficient in the archived integrated experiment.](../example_output/exp_protected.png)\n\n![Signed local score contributions immediately before and after the same feedback.](../example_output/exp_local_feedback.png)\n\nZero impact represents a don't-care premise. The protected rule is not guaranteed to improve accuracy, and the post-update score is not a new held-out prediction. The full executable [IEFS tutorial](interpretability.html) includes a complete fit and stream.\n''',
    }[name]
    return h+'\n'+additions+'\n## Original mathematical notes and reconstruction choices\n'+rest


def page_source(key):
    s=read(SOURCE[key]); orig=SOURCE[key]
    if key=='synthetic-results':
        s='# Native model experiments (a1)\n\n'+s[s.index('## 1. Preserve'):s.index('## 5. Generalized')]
        s+='\n## Additional archived performance figures\n\nThe rolling curves show a single seed and use only pre-update predictions. The summary bars use paired-seed means and min/max ranges, not confidence intervals.\n\n![EFNN-Gen balanced accuracy by number of protected generalists.](example_output/gen_comparison.png)\n\n![EFNN-Gen rolling accuracy during the synthetic stream.](example_output/gen_stream.png)\n\n![EFNC-U rolling accuracy during the synthetic stream.](example_output/u_stream.png)\n\n![EFNC-Exp balanced accuracy across the four native feedback conditions.](example_output/exp_comparison.png)\n\n![EFNC-Exp rolling accuracy during the synthetic stream.](example_output/exp_stream.png)\n\n'
    elif key=='panel-results':
        s='# Generalized panel experiments (a2)\n\n'+s[s.index('## 5. Generalized'):s.index('### Start a multi-expert session')]
        s=s.replace('## 5. Generalized multi-expert protocol (a2)','## Protocol and evidence',1)
        s+='\n## Additional scenario comparisons\n\n![Panel strategies with immediate responses.](panel_output/immediate_accuracy.png)\n\n![Panel strategies under changing simulated competence and delay.](panel_output/competence_shift_accuracy.png)\n\nThe ranges show the minimum and maximum of five seeds. The five panel aggregators match the issued evidence; the single-expert and frozen controls have different information access and costs.\n\n'
        s+='\n## Reproduce the benchmark\n\n```powershell\n.venv/Scripts/python.exe -m hefs.panel_benchmark --out new_panel_results --horizon 300 --warmup 100 --seeds 42 0 1 7 19 --iefs\n```\n\nUse a new output directory. See [panel protocol](panel.html) and [validation](validation.html).\n'
    elif key=='real-results':
        s='# Feedback admission on real observations (a3)\n\n'+s[s.index('## 6. NEW: feedback admission'):s.index('### Try the admission layer')]
        s=s.replace('## 6. NEW: feedback admission on real observations (a3)','## Experimental design',1)
        s+='\n## Admission under a competence shift\n\n![Prediction quality versus admitted-proposal rate after a simulated competence shift.](real_output/competence_shift_admission_tradeoff.png)\n\nThe rate measures native learning decisions, not savings in annotation or independent-audit costs.\n\n'
        s+='\n## Reproduce the benchmark\n\n```powershell\n.venv/Scripts/python.exe -m hefs.real_benchmark --out new_real_results --iefs\n```\n\nThis runs the two static datasets. For Lisbon, supply the external teaching-lab CSV as documented in [admission protocol](admission.html). No Lisbon data file is duplicated here.\n'
    elif key in ('gen','uncertainty','expert'):s=model_page(key,s)
    elif key=='architecture':
        s=s.replace('# Architecture\n','# Architecture\n\nThe current a3 lifecycle adds an optional admission decision after aggregation. The original synchronous and panel diagrams below are retained as source diagrams.\n\n![Current feedback lifecycle with admission and independent audit.](../site_docs/assets/loop.svg)\n',1)
        s+='\n## Admission extension (a3)\n\nThe optional `FeedbackAdmission` gate runs after vote aggregation and before native learning. A rejected candidate changes neither model revision nor native state. Reference audits are independent events that inform future decisions only. See [admission protocol](admission.html).\n'
    elif key=='panel':
        s=s.replace('## Event sequence and contracts','![Current lifecycle including the optional a3 admission gate.](../site_docs/assets/loop.svg)\n\n## Event sequence and contracts',1)
        s=s.replace('`u* = 0.5 - (0.5 - u_bar) * m`.','<div class="formula">u* = 0.5 &minus; (0.5 &minus; u&#772;) m<small>Heuristic aggregate uncertainty; m is the normalized vote margin.</small></div>')
        s=s.replace('The weight is frozen at request issuance, preventing later reference releases from silently changing already issued requests.','The weight is frozen at request issuance, preventing later reference releases from silently changing already issued requests.\n\n<div class="formula">r<sub>i</sub> = (a + c<sub>i</sub>) / (a + b + c<sub>i</sub> + w<sub>i</sub>)<small>Beta-prior posterior mean of independently audited nonabstaining responses.</small></div>')
        s+='\n## Worked example\n\n<!-- EXAMPLE:panel_session.py -->\n'
    elif key=='admission':
        s=s.replace('`L = [p + z²/(2n) - z sqrt(p(1-p)/n + z²/(4n²))] / (1 + z²/n)`.','<div class="formula">L = [p + z<sup>2</sup>/(2n) &minus; z&radic;(p(1&minus;p)/n + z<sup>2</sup>/(4n<sup>2</sup>))] / (1 + z<sup>2</sup>/n)<small>Wilson-form heuristic score; not a calibrated probability or a coverage guarantee.</small></div>')
        s+='\n## Worked example\n\n<!-- EXAMPLE:admission_session.py -->\n'
    elif key=='extend':
        s+='\n## A minimal non-fuzzy port\n\n<!-- EXAMPLE:custom_adapter.py -->\n'
    def insert(m):
        rel='examples/'+m.group(1)
        return '```python\n'+read(rel).rstrip()+'\n```'
    return re.sub(r'<!-- EXAMPLE:([a-z_]+\.py) -->',insert,s), orig


class Site:
    def __init__(self,out):
        self.out=out;self.catalogs={};self.artifacts={};self.index=[]
        self.md=MarkdownIt('commonmark',{'html':True}).enable('table')
        self.md.renderer.rules['fence']=self.fence
        self.md.renderer.rules['table_open']=lambda t,i,o,e:'<div class="table-scroll" tabindex="0" aria-label="Scrollable table"><table>\n'
        self.md.renderer.rules['table_close']=lambda t,i,o,e:'</table></div>\n'
    @staticmethod
    def fence(tokens,idx,options,env):
        t=tokens[idx];lang=t.info.split()[0] if t.info.strip() else 'text'
        label=lang if lang!='mermaid' else 'Mermaid source diagram'
        try: lexer=get_lexer_by_name(lang) if lang!='mermaid' else TextLexer()
        except ClassNotFound: lexer=TextLexer()
        code=highlight(t.content,lexer,HtmlFormatter(nowrap=True))
        return '<div class="codeblock"><div class="codebar"><span>'+html.escape(label)+'</span><button type="button" class="copy">Copy</button></div><pre><code>'+code+'</code></pre></div>\n'
    def copy_artifact(self,path):
        rel=path.relative_to(ROOT).as_posix()
        if path.suffix.lower() not in ALLOWED:raise ValueError('Unsupported linked resource: '+rel)
        if path.is_symlink():raise ValueError('Symlink: '+rel)
        dst='assets/source/'+rel
        if rel not in self.artifacts:
            target=self.out/dst;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
            self.artifacts[rel]={'path':dst,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
        return quote(dst,safe='/')
    def directory(self,path):
        rel=path.relative_to(ROOT).as_posix(); name='archive-'+slug(rel)+'.html'
        if name in self.catalogs:return name
        self.catalogs[name]=(rel,path)
        return name
    def rewrite(self,url,orig):
        u=urlsplit(url)
        if u.scheme or u.netloc or not u.path:return url
        raw=unquote(u.path)
        if raw in PAGE_ROUTES:return url
        target=(ROOT/Path(orig).parent/raw).resolve()
        if not target.is_relative_to(ROOT):raise ValueError(f'Escaping link {orig}: {url}')
        rel=target.relative_to(ROOT).as_posix()
        if rel in ALIASES: result=ALIASES[rel]
        elif target.is_dir():result=self.directory(target)
        elif target.is_file():result=self.copy_artifact(target)
        else: raise FileNotFoundError(f'{orig}: {url} -> {target}')
        return result+('?' +u.query if u.query else '')+('#'+u.fragment if u.fragment else '')
    def render(self,s,orig):
        env={};tokens=self.md.parse(s,env);heads=[];seen={}
        for i,t in enumerate(tokens):
            if t.type=='heading_open':
                name=text_content(self.md.renderer.renderInline(tokens[i+1].children or [],self.md.options,env))
                base=slug(name);n=seen.get(base,0)+1;seen[base]=n;anchor=base if n==1 else f'{base}-{n}'
                t.attrSet('id',anchor)
                if t.tag in ('h2','h3'):heads.append((t.tag,anchor,name))
            for child in t.children or []:
                if child.type=='link_open':child.attrSet('href',self.rewrite(child.attrGet('href'),orig))
                if child.type=='image':child.attrSet('src',self.rewrite(child.attrGet('src'),orig));child.attrSet('loading','lazy')
        body=self.md.renderer.render(tokens,self.md.options,env)
        def figure(m):
            tag=m.group(1);src=re.search(r'src="([^"]+)"',tag).group(1);a=re.search(r'alt="([^"]*)"',tag)
            cap=a.group(1) if a else 'Archived figure'
            return f'<figure><a href="{src}" aria-label="Open full-size figure">{tag}</a><figcaption>{cap}</figcaption></figure>'
        body=re.sub(r'<p>(<img\b[^>]*>)</p>',figure,body)
        return body,heads
    def template(self,key,title,body,heads,lang='en',label=None):
        current=key+'.html'; group=next((g for g,items in GROUPS if key in dict(items)),'Evidence archive')
        nav=''.join('<div class="group">'+html.escape(g)+'</div>'+''.join(f'<a href="{k}.html"'+(' aria-current="page"' if k==key else '')+'>'+html.escape(t)+'</a>' for k,t in items) for g,items in GROUPS)
        toc=''.join(f'<a class="{"sub" if h=="h3" else "section"}" href="#{anchor}">{html.escape(n)}</a>' for h,anchor,n in heads)
        pagination=''
        if key in TITLES:
            i=[k for k,_ in ROUTES].index(key)
            prev=f'<a href="{ROUTES[i-1][0]}.html"><span>Previous</span>&larr; {html.escape(ROUTES[i-1][1])}</a>' if i else '<span></span>'
            nxt=f'<a href="{ROUTES[i+1][0]}.html"><span>Next</span>{html.escape(ROUTES[i+1][1])} &rarr;</a>' if i+1<len(ROUTES) else ''
            pagination='<nav class="page-links" aria-label="Adjacent pages">'+prev+nxt+'</nav>'
        return f'''<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="HEFS research-alpha documentation: {html.escape(title)}"><title>{html.escape(title)} | HEFS {VERSION}</title><link rel="icon" href="assets/mark.svg" type="image/svg+xml"><link rel="stylesheet" href="assets/site.css"><link rel="stylesheet" href="assets/syntax.css"></head><body>
<a class="skip-link" href="#content">Skip to content</a>
<header><div class="top"><a class="brand" href="index.html"><img src="assets/mark.svg" alt=""><div><strong>HEFS</strong><small>Human-guided Evolving Fuzzy Systems</small></div></a><span class="version">{VERSION} &middot; alpha</span><button class="menu-toggle" aria-expanded="false" aria-controls="navigation">Menu</button><div class="search-box"><input id="search" type="search" aria-label="Search documentation" placeholder="Search documentation" autocomplete="off"><div id="search-results" class="search-results" role="region" aria-label="Search results" hidden></div></div><div class="links"><a href="tutorials.html">Tutorials</a><a href="validation.html">Validation</a><a href="https://github.com/pdecampossouza/HEFS">GitHub</a><a href="https://github.com/pdecampossouza/IEFS">IEFS</a></div></div></header>
<div class="shell"><nav class="sidebar" id="navigation" aria-label="Documentation navigation">{nav}</nav><main id="content"><div class="crumb">Documentation &nbsp;/&nbsp; {html.escape(group)} &nbsp;/&nbsp; {html.escape(title)}</div><article>{body}</article>{pagination}<footer>HEFS {VERSION} &middot; Research alpha documentation &middot; <a href="citation.html">Citation</a> &middot; <a href="release.html">Release status</a><br>Paulo Vitor de Campos Souza &middot; Research and education</footer></main><aside class="toc" aria-label="On this page"><strong>On this page</strong>{toc or '<span>Overview</span>'}</aside></div>
<script src="assets/search-index.js"></script><script src="assets/site.js"></script></body></html>'''
    def build(self):
        assets=self.out/'assets';assets.mkdir(parents=True)
        for n in ('mark.svg','loop.svg','site.css','site.js'):shutil.copyfile(ROOT/'site_docs/assets'/n,assets/n)
        (assets/'syntax.css').write_text(HtmlFormatter(style='native').get_style_defs('.codeblock'),encoding='utf-8')
        for key,title in ROUTES:
            s,orig=page_source(key);body,heads=self.render(s,orig)
            (self.out/(key+'.html')).write_text(self.template(key,title,body,heads,'pt-BR' if key in ('pt-br','setup') else 'en'),encoding='utf-8')
            self.index.append({'url':key+'.html','title':title,'text':text_content(body)})
        for name,(rel,path) in list(self.catalogs.items()):
            rows=[]; previous=None
            for p in sorted(path.rglob('*')):
                if not p.is_file() or p.suffix.lower() not in ALLOWED or p.is_symlink() or '__pycache__' in p.parts:continue
                if p.parent!=previous:
                    if previous is not None: rows.append('</ul>')
                    rows.append('<h3>'+html.escape(p.parent.relative_to(ROOT).as_posix())+'</h3><ul class="resource-list">');previous=p.parent
                href=self.copy_artifact(p); rows.append(f'<li><a href="{href}">{html.escape(p.name)}</a> <small>({p.stat().st_size:,} bytes)</small></li>')
            if previous is not None:rows.append('</ul>')
            body='<h1>Archived resources</h1><p>Read-only copies of the supplied research archive: <code>'+html.escape(rel)+'</code>. These files are not newly executed results. Review redistribution permissions before public deployment.</p>'+''.join(rows)
            (self.out/name).write_text(self.template(name[:-5],rel,body,[]),encoding='utf-8')
        (assets/'search-index.js').write_text('window.HEFS_SEARCH = '+json.dumps(self.index,ensure_ascii=True)+';\n',encoding='utf-8')
        manifest={'version':VERSION,'pages':len(ROUTES),'archive_indexes':len(self.catalogs),'resources':self.artifacts}
        (self.out/'resource-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        (self.out/'.nojekyll').write_text('',encoding='utf-8')
        (self.out/'.hefs-docs-build').write_text(VERSION+'\n',encoding='utf-8')
        print(f'HEFS {VERSION}: {len(ROUTES)} documentation pages, {len(self.catalogs)} resource indexes, {len(self.artifacts)} copied resources.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'site');a=p.parse_args();out=a.out.resolve()
    if out.parent!=ROOT or out.name!='site':raise SystemExit('Output must be the project-local site directory.')
    if out.exists() and not (out/'.hefs-docs-build').is_file():raise SystemExit('Refusing to overwrite an unrelated site directory.')
    with tempfile.TemporaryDirectory(prefix='.hefs-docs-',dir=ROOT) as temp:
        staging=Path(temp)/'site';staging.mkdir();Site(staging).build()
        if out.exists():shutil.rmtree(out)
        staging.rename(out)
    print('Preview:',out/'index.html')

if __name__=='__main__':main()
