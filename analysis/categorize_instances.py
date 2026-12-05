"""Build instance_categories.csv: structural stats plus a graph-class category per instance.

Even-numbered heur instances carry PACE 2020 metadata (TYPE/ORIGIN/DESCRIPTION) in their
comment lines; those labels are used as-is (label_source=labelled, confidence=exact).
Odd-numbered instances have no metadata; their category is a manual assignment based on
structural similarity to the labelled ones (label_source=inferred, confidence high/medium/low).

Run analysis/instance_stats.py first (or reuse the committed analysis/instance_stats.txt).
Usage: python analysis/categorize_instances.py [--instances DIR] [--stats FILE] [--out FILE]
"""
import argparse, csv, re, glob, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--instances', default=os.path.join(ROOT, 'instances'))
ap.add_argument('--stats', default=os.path.join(ROOT, 'analysis', 'instance_stats.txt'))
ap.add_argument('--out', default=os.path.join(ROOT, 'instance_categories.csv'))
_a = ap.parse_args()
inst, out, stats = _a.instances, _a.out, _a.stats
# labelled metadata
meta={}
for f in glob.glob(os.path.join(inst,'heur_*.gr')):
    d={}
    with open(f,encoding='utf-8',errors='replace') as fh:
        for line in fh:
            if line.startswith('p'): break
            m=re.match(r'c (TYPE|ORIGIN|DESCRIPTION):\s*(.*)',line)
            if m: d[m.group(1)]=m.group(2).strip()
    if d: meta[os.path.basename(f)[:-3]]=d
def sub_from_desc(t,desc,orig):
    D=desc.lower()
    if t=='infrastructure':
        if 'open street' in orig.lower() or 'osmnx' in D: return 'road network (OSM)'
        if 'ob generator' in D: return 'road network (Ob generator)'
        if 'power grid' in D: return 'power grid'
        if 'transit' in D: return 'transit'
        return 'road network'
    if t=='planted': return 'random tree + edges' if 'random tree' in D else 'cycle of cliques'
    if t=='generated':
        for k,v in [('chordal','chordal cycle expander (3-reg)'),('margulis','Margulis-Gabber-Galil expander (8-reg)'),('waxman','Waxman random geometric'),('grid','grid'),('cubic','random cubic')]:
            if k in D: return v
    if t=='biology':
        o=orig.lower()
        if 'genome.jp' in o: return 'pathway (KEGG)'
        if 'string-db' in o: return 'protein interaction (STRING)'
        for k,v in [('hi-c','Hi-C'),('protein-protein association','protein interaction (SNAP)'),('disease-function','disease-function (bipartite)'),('ontology','gene ontology hierarchy'),('side effect','drug side-effect (bipartite)'),('drug-target','drug-target (bipartite)'),('regulatory','gene regulatory'),('gene-interaction','gene interaction'),('protein','protein interaction (BioGRID)')]:
            if k in D: return v
    if t=='computer science': return 'register allocation (DIMACS)'
    if t=='named': return desc.split(',')[0].replace('A ','').rstrip('.')
    if t=='social':
        if 'coauthor' in D or 'co-author' in D: return 'co-authorship'
        if 'scheduling' in D: return 'class scheduling (DIMACS)'
        return 'social/information network'
    return ''
# inferred labels for unlabelled odd instances: (category, subcategory, confidence)
inf={}
def put(ids,c,s,conf):
    for i in ids: inf['heur_%03d'%i]=(c,s,conf)
put([7,11,25,123,125,147,149,153,155,159,163,165,167,169,171,173,175,179,183,189,197,199],'infrastructure','road network','high')
put([21,31,35,45],'infrastructure','road network (Ob-like, planar)','high')
put([51,55,81,103],'infrastructure','power grid / transit','medium')
put([101],'infrastructure','power grid (likely US power grid)','high')
put([41],'infrastructure','airline (likely USAir97)','medium')
put([39,87,95,117,127,135,143,161,187],'planted','random tree + edges (m=4n-1)','high')
put([115,137,145,157],'planted','cycle of cliques (likely)','medium')
put([1,47],'generated','Margulis-Gabber-Galil expander (8-reg)','high')
put([69],'generated','chordal cycle expander (3-reg)','high')
put([63,193],'generated','grid','high')
put([37,181,195],'generated','random cubic','high')
put([141],'generated','Waxman random geometric','medium')
put([9],'named','4-regular bipartite','medium')
put([23],'named','24-regular (likely Johnson graph J(10,4))','medium')
put([33,71],'named','planar structured, n=2^k-1','low')
put([15,53],'computer science','register allocation (likely)','medium')
put([73],'computer science','dense high-clustering (register allocation or Hi-C)','low')
put([85,113,119,121],'biology','bipartite association network','medium')
put([105,107,109],'biology','Hi-C (likely)','medium')
put([65],'biology','dense (Hi-C or class scheduling)','low')
put([29,59],'biology','pathway (KEGG-like)','medium')
put([133,151,185],'social','co-authorship (likely)','medium')
put([177],'social/biology','tree with one giant hub','low')
put([3,5,13,17,19,27,43,49,57,61,67,75,77,79,83,89,91,93,97,99,111,129,131,139,191],'social/biology','scale-free complex network','low')
rows=[]
for line in open(stats, encoding='utf-8'):
    p=line.split()
    if not p or not p[0].startswith('heur'): continue
    name=p[0][:-3]; kv=dict(x.split('=') for x in p[1:])
    if name in meta:
        d=meta[name]; c=d.get('TYPE',''); s=sub_from_desc(c,d.get('DESCRIPTION',''),d.get('ORIGIN',''))
        src,conf,desc,orig='labelled','exact',d.get('DESCRIPTION',''),d.get('ORIGIN','')
    else:
        c,s,conf=inf.get(name,('unknown','','')); src,desc,orig='inferred','',''
    rows.append([name,kv['n'],kv['m'],kv['avg'],kv['min'],kv['max'],kv['sd'],kv['ndeg'],kv['clus'],kv['bip'],kv['planar'],c,s,src,conf,orig,desc])
with open(out,'w',newline='',encoding='utf-8') as fh:
    w=csv.writer(fh)
    w.writerow(['instance','n','m','avg_degree','min_degree','max_degree','degree_sd','distinct_degrees','avg_clustering','bipartite','planar','category','subcategory','label_source','confidence','origin','description'])
    w.writerows(rows)
print('wrote %d rows to %s (%d uncategorized)' % (len(rows), out, sum(r[11]=='unknown' for r in rows)))
