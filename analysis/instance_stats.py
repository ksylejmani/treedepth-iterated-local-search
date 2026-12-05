"""Compute structural statistics for every PACE .gr instance.

Writes one line per instance (name n= m= avg= min= max= sd= ndeg= cc= clus= bip= planar=)
to analysis/instance_stats.txt. Takes about 10-15 minutes for the 200 heur instances.
Clustering is sampled on 3000 nodes for graphs with more than 20000 nodes.

Usage: python analysis/instance_stats.py [--instances DIR] [--out FILE]
"""
import argparse, glob, os, random, statistics as st
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_graph(path):
    G = nx.Graph()
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            if not line.strip() or line[0] == 'c':
                continue
            p = line.split()
            if p[0] == 'p':
                G.add_nodes_from(range(1, int(p[2]) + 1))
                continue
            G.add_edge(int(p[0]), int(p[1]))
    return G


def stats(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    degs = [d for _, d in G.degree()]
    if n <= 20000:
        clus = nx.average_clustering(G)
    else:
        random.seed(0)
        clus = nx.average_clustering(G, random.sample(list(G.nodes()), 3000))
    planar = nx.check_planarity(G)[0] if m <= 3 * n else False
    return (n, m, 2 * m / n, min(degs), max(degs), st.pstdev(degs), len(set(degs)),
            nx.number_connected_components(G), clus, nx.is_bipartite(G), planar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--instances', default=os.path.join(ROOT, 'instances'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'analysis', 'instance_stats.txt'))
    a = ap.parse_args()
    with open(a.out, 'w') as out:
        for f in sorted(glob.glob(os.path.join(a.instances, '*.gr'))):
            line = ("%s n=%d m=%d avg=%.2f min=%d max=%d sd=%.2f ndeg=%d cc=%d clus=%.3f bip=%s planar=%s"
                    % ((os.path.basename(f),) + stats(read_graph(f))))
            print(line, flush=True)
            out.write(line + '\n')
            out.flush()


if __name__ == '__main__':
    main()
