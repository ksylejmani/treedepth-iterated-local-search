"""Iterated local search for treedepth decomposition (PACE 2020, heuristic track).

The solver builds an initial decomposition (greedy insertion and recursive separator
construction, the shallower one is kept) and improves it with an iterated local search:
weighted moves that re-place vertices, a rebuild move that decomposes a subtree on a deepest
path again (exactly for small subtrees), a tabu list and perturbation. The search runs on one
persistent tree with incremental depth evaluation (TreeState, DeltaSearch).

Settings
    Run                   time limit, stop on SIGINT/SIGTERM, instance selection
    Initial construction  separator candidates: cut vertices, BFS layers, minimum vertex cuts
                          (FLOW_*), hub removal (HUB_*), look-ahead among the best candidates
                          (SEP_LOOKAHEAD_*); BALANCE_* limits the largest piece in big components;
                          core-periphery split (CORE_*): pendant trees and degree-2 chains are
                          decomposed apart from the core and hung below their attachment vertices
    Placement             common-ancestor placement (LCA_MAX_DEGREE) and labelled placer size
    Moves                 move weights, selection parameters, share of moves on a deepest path
    Rebuild move          probability, subtree size range, randomisation, exact solver budget;
                          window rebuild of the top levels of subtrees too large to rebuild;
                          separator replacement: a new top separator for the subtree below a
                          separator run on a deepest path, the pieces below rebuilt or kept
    Search                objective, tabu list, perturbation, optional repair after each move
    Delta evaluation      in-place search, its moves, size limit for incremental moves, checks
"""

import heapq
import random
import signal
import sys
import time
from copy import copy, deepcopy
from itertools import chain
from math import log, log2
from operator import itemgetter

time_limit_seconds = 1800
RUN_UNTIL_SIGNAL = False
instance_type = 'exact'
start_instance_index = 23
end_instance_index = start_instance_index + 1
recursion_limit = 100000000

initial_constructions = ('insertion', 'separator')
FLOW_BALANCES = (0.15, 0.3, 0.45)
FLOW_MIN_COMPONENT = 32
FLOW_MAX_CUT = 100
FLOW_AXES = 2
FLOW_TIME_SHARE = 0.25
BALANCE_MIN_COMPONENT = 2000
BALANCE_MAX_PIECE = 0.9
SEP_LOOKAHEAD_K = 5
SEP_LOOKAHEAD_MIN = 16
SEP_LOOKAHEAD_TIME_SHARE = 0.1
HUB_CANDIDATES = True
HUB_MIN_RATIO = 3.0
HUB_MAX_CUT = 2048
CORE_PERIPHERY = True
CORE_CHAINS = True
CORE_MIN_SHARE = 0.05

LCA_MAX_DEGREE = 8
LABELED_MIN_NODES = 64

node_type_selection_probability = {'subtree': 10, 'internal': 15, 'leaf': 2.5, 'leafs': 5, 'root': 2.5, 'top': 15,
                                   'bottom': 0, 'level': 0, 'path': 5, 'partial_path': 0, 'partial_path_bottom': 0}
move_type_order = ('subtree', 'internal', 'leaf', 'root', 'top', 'level', 'path', 'leafs', 'partial_path',
                   'partial_path_bottom', 'bottom')
random_walk_limit = 0.9
sub_tree_size_probability = 0.8
top_max_limit_probability = 0.8
bottom_depth_max_limit_probability = 0.05
CRITICAL_PROB = 0.5

REBUILD_PROB = 0.2
REBUILD_MIN_SIZE = 3
REBUILD_MAX_SIZE = 5000
REBUILD_NOISE = 0.1
REBUILD_BEST_OF_TWO = True
EXACT_MAX_SIZE = 20
EXACT_BUDGET = 3000
WINDOW_PROB = 0.02
WINDOW_MAX_SIZE = 5000
WINDOW_MAX_FILL = 200000
SEPARATOR_PROB = 0.02
SEPARATOR_MIN_SIZE = 64
SEPARATOR_MAX_SIZE = 100000

SECONDARY_OBJECTIVE = True
TABU_FIX = True
TABU_TENURE = 5
PERTURB_AFTER_IMPROVEMENT = False
REPAIR_AFTER_MOVE = False

DELTA_SEARCH = True
DELTA_MOVES = ('subtree', 'internal', 'leaf', 'root', 'top', 'path', 'leafs')
DELTA_BULK_NODES = 500
DELTA_CHECK = False


class Killer:
    """Stops the search on SIGINT/SIGTERM and saves the best solution found so far."""

    exit_now = False

    def __init__(self):
        self.on_exit = None
        signal.signal(signal.SIGINT, self.exit)
        signal.signal(signal.SIGTERM, self.exit)

    def exit(self, signum, frame):
        first_signal = not self.exit_now
        self.exit_now = True
        if first_signal and self.on_exit is not None:
            self.on_exit()


class Solution:
    """A decomposition: root, child lists per vertex and depth."""

    def __init__(self, _root, _representation, _fitness):
        self.root = _root
        self.representation = copy(_representation)
        self.fitness = _fitness


def bfs_levels(representation, root):
    levels = list()
    level = [root]
    while len(level) > 0:
        levels.append(level)
        level = list(chain.from_iterable(map(representation.__getitem__, level)))
    return levels


def solution_levels(s):
    cache = getattr(s, 'levels_cache', None)
    if cache is None or cache[0] is not s.representation:
        cache = (s.representation, bfs_levels(s.representation, s.root))
        s.levels_cache = cache
    return cache[1]


class TreeState:
    """Persistent tree with per-vertex height and deepest-leaf count, and an undo log."""

    def __init__(self, representation, root):
        n = len(representation)
        self.children = [list(child_list) for child_list in representation]
        self.parent = [-1] * n
        for v in range(n):
            for c in self.children[v]:
                self.parent[c] = v
        self.root = root
        self.height = [1] * n
        self.count = [1] * n
        self.log = list()
        for level in reversed(bfs_levels(self.children, root)):
            for v in level:
                self.recompute(v)

    def recompute(self, v):
        height, count = self.height, self.count
        best = 0
        total = 0
        for c in self.children[v]:
            h = height[c]
            if h > best:
                best = h
                total = count[c]
            elif h == best:
                total += count[c]
        if best == 0:
            new_height, new_count = 1, 1
        else:
            new_height, new_count = best + 1, total
        if new_height == height[v] and new_count == count[v]:
            return False
        height[v] = new_height
        count[v] = new_count
        return True

    def update_upwards(self, v):
        parent = self.parent
        while v != -1 and self.recompute(v):
            v = parent[v]

    def depth(self):
        return self.height[self.root]

    def deepest_count(self):
        return self.count[self.root]

    def score(self):
        return self.height[self.root], self.count[self.root]

    def cut(self, v):
        p = self.parent[v]
        siblings = self.children[p]
        index = siblings.index(v)
        del siblings[index]
        self.parent[v] = -1
        self.log.append(('cut', v, p, index))
        self.update_upwards(p)

    def link(self, v, p, index=None):
        siblings = self.children[p]
        if index is None:
            index = len(siblings)
        siblings.insert(index, v)
        self.parent[v] = p
        self.log.append(('link', v, p, index))
        self.update_upwards(p)

    def set_root(self, v):
        self.log.append(('root', self.root))
        self.root = v

    def move_children(self, source, target):
        moved = self.children[source]
        if not moved:
            return
        start = len(self.children[target])
        self.children[target].extend(moved)
        self.children[source] = list()
        parent = self.parent
        for c in moved:
            parent[c] = target
        self.log.append(('move', source, target, start, len(moved)))
        self.update_upwards(source)
        self.update_upwards(target)

    def clear_children(self, v):
        removed = self.children[v]
        if not removed:
            return
        self.children[v] = list()
        parent = self.parent
        for c in removed:
            parent[c] = -1
        self.log.append(('clear', v, removed))
        self.update_upwards(v)

    def checkpoint(self):
        return len(self.log)

    def rollback(self, checkpoint):
        log = self.log
        while len(log) > checkpoint:
            entry = log.pop()
            if entry[0] == 'cut':
                kind, v, p, index = entry
                self.children[p].insert(index, v)
                self.parent[v] = p
                self.update_upwards(p)
            elif entry[0] == 'link':
                kind, v, p, index = entry
                del self.children[p][index]
                self.parent[v] = -1
                self.update_upwards(p)
            elif entry[0] == 'move':
                kind, source, target, start, count = entry
                moved = self.children[target][start:start + count]
                del self.children[target][start:start + count]
                self.children[source] = moved
                for c in moved:
                    self.parent[c] = source
                self.update_upwards(target)
                self.update_upwards(source)
            elif entry[0] == 'clear':
                kind, v, removed = entry
                self.children[v] = removed
                for c in removed:
                    self.parent[c] = v
                self.update_upwards(v)
            else:
                self.root = entry[1]

    def commit(self):
        del self.log[:]

    def splice_out(self, v):
        p = self.parent[v]
        self.move_children(v, p)
        self.cut(v)

    def insert_above_children(self, v, p):
        self.move_children(p, v)
        self.link(v, p)

    def deepest_path(self, rng=random):
        height = self.height
        v = self.root
        path = [v]
        while self.children[v]:
            target = height[v] - 1
            candidates = [c for c in self.children[v] if height[c] == target]
            v = candidates[rng.randrange(len(candidates))]
            path.append(v)
        return path

    def snapshot(self):
        return [list(child_list) for child_list in self.children], self.root

    def check(self):
        problems = list()
        n = len(self.children)
        for v in range(n):
            for c in self.children[v]:
                if self.parent[c] != v:
                    problems.append('parent of %d is %d, expected %d' % (c, self.parent[c], v))
        height = [1] * n
        count = [1] * n
        for level in reversed(bfs_levels(self.children, self.root)):
            for v in level:
                best = 0
                total = 0
                for c in self.children[v]:
                    if height[c] > best:
                        best, total = height[c], count[c]
                    elif height[c] == best:
                        total += count[c]
                if best:
                    height[v], count[v] = best + 1, total
        for level in bfs_levels(self.children, self.root):
            for v in level:
                if (height[v], count[v]) != (self.height[v], self.count[v]):
                    problems.append('vertex %d: stored %s, recomputed %s' % (
                        v, (self.height[v], self.count[v]), (height[v], count[v])))
        return problems


class FastPlacer:
    """Places vertices into a decomposition below the common ancestor of their neighbours."""

    def __init__(self, ils, representation, root):
        self.ils = ils
        self.rep = representation
        self.root = root
        n = len(representation)
        self.mark_a = [0] * n
        self.mark_b = [0] * n
        self.s_count = [0] * n
        self.s_child = [0] * n
        self.stamp = 0
        self.rebuild()

    def rebuild(self):
        rep = self.rep
        owner = self.ils.get_parent_array(rep)
        self.owner = owner
        if owner is None or owner[self.root] != -1:
            self.valid = False
            return
        self.valid = True
        in_tree = [False] * len(rep)
        for level in bfs_levels(rep, self.root):
            for x in level:
                in_tree[x] = True
        self.in_tree = in_tree

    def remove_from_parent(self, node):
        rep = self.rep
        if not self.valid:
            current_parent = self.ils.find_non_root_parent_node(rep, node)
            rep[current_parent].remove(node)
            return
        current_parent = self.owner[node]
        rep[current_parent].remove(node)
        self.owner[node] = -1
        if self.in_tree[node]:
            in_tree = self.in_tree
            stack = [node]
            while stack:
                x = stack.pop()
                in_tree[x] = False
                stack.extend(rep[x])

    def place(self, node):
        rep = self.rep
        root = self.root
        if not self.valid or node == root or self.in_tree[node] or self.owner[node] != -1:
            self.ils.place_node(rep, root, root, node)
            if self.valid:
                self.rebuild()
            return
        owner = self.owner
        in_tree = self.in_tree
        neighbours = self.ils.adjacency_list[node]
        if len(neighbours) > LCA_MAX_DEGREE:
            node_to_link, is_internal_node = self.link_by_paths(neighbours)
        else:
            node_to_link, is_internal_node = self.link_by_lca(neighbours)
        if is_internal_node:
            child_list = rep[node_to_link]
            rep[node_to_link] = list()
            rep[node_to_link].append(node)
            for c in rep[node]:
                owner[c] = -1
            rep[node] = list(child_list)
            for c in child_list:
                owner[c] = node
        else:
            rep[node_to_link].append(node)
            stack = list(rep[node])
            while stack:
                x = stack.pop()
                in_tree[x] = True
                stack.extend(rep[x])
        owner[node] = node_to_link
        in_tree[node] = True

    def link_by_lca(self, neighbours):
        in_tree = self.in_tree
        root = self.root
        node_to_link = -1
        is_internal_node = False
        for u in neighbours:
            if not in_tree[u] or u == root:
                continue
            if node_to_link == -1:
                node_to_link = u
                continue
            lca = self.lowest_common_ancestor(u, node_to_link)
            if is_internal_node:
                if lca != node_to_link and lca != u:
                    node_to_link = lca
            else:
                if lca == node_to_link:
                    node_to_link = u
                elif lca != u:
                    node_to_link = lca
                    is_internal_node = True
        if node_to_link == -1:
            node_to_link = root
        return node_to_link, is_internal_node

    def link_by_paths(self, neighbours):
        owner = self.owner
        in_tree = self.in_tree
        root = self.root
        mark = self.mark_a
        s_count = self.s_count
        s_child = self.s_child
        self.stamp += 1
        stamp = self.stamp
        for u in neighbours:
            if not in_tree[u] or u == root or mark[u] == stamp:
                continue
            mark[u] = stamp
            s_count[u] = 0
            x = u
            while True:
                p = owner[x]
                if p == -1:
                    break
                if mark[p] == stamp:
                    s_count[p] += 1
                    if s_count[p] == 1:
                        s_child[p] = x
                    break
                mark[p] = stamp
                s_count[p] = 1
                s_child[p] = x
                x = p
        if mark[root] != stamp:
            return root, False
        x = root
        while s_count[x] == 1:
            x = s_child[x]
        return x, s_count[x] >= 2

    def lowest_common_ancestor(self, a, b):
        if a == b:
            return a
        owner = self.owner
        mark_a = self.mark_a
        mark_b = self.mark_b
        self.stamp += 1
        stamp = self.stamp
        while True:
            if a != -1:
                if mark_b[a] == stamp:
                    return a
                mark_a[a] = stamp
                a = owner[a]
            if b != -1:
                if mark_a[b] == stamp:
                    return b
                mark_b[b] = stamp
                b = owner[b]


class LabeledPlacer(FastPlacer):
    """FastPlacer with Euler-tour labels for fast ancestor tests on large trees."""

    LABEL_LIMIT = 1 << 62
    DENSITY_BASE = 1.4

    def rebuild(self):
        FastPlacer.rebuild(self)
        if not self.valid:
            return
        rep = self.rep
        root = self.root
        n = len(rep)
        self.head = 2 * n
        self.tail = 2 * n + 1
        m = 2 * n + 2
        lab = [0] * m
        nxt = [-1] * m
        prv = [-1] * m
        level = self.node_levels(n)
        jump = [0] * n
        owner = self.owner
        order = [self.head]
        jump[root] = root
        stack = [~root, root]
        while stack:
            v = stack.pop()
            if v < 0:
                order.append(2 * ~v + 1)
                continue
            order.append(2 * v)
            if v != root:
                w = owner[v]
                lv = level[v]
                while level[w] <= lv:
                    w = jump[w]
                jump[v] = w
            children = rep[v]
            for i in range(len(children) - 1, -1, -1):
                c = children[i]
                stack.append(~c)
                stack.append(c)
        order.append(self.tail)
        step = self.LABEL_LIMIT // len(order)
        for i in range(len(order)):
            t = order[i]
            lab[t] = i * step
            if i > 0:
                prv[t] = order[i - 1]
            if i < len(order) - 1:
                nxt[t] = order[i + 1]
        lab[self.tail] = self.LABEL_LIMIT
        self.lab, self.nxt, self.prv, self.level, self.jump = lab, nxt, prv, level, jump

    def node_levels(self, n):
        base = getattr(self.ils, 'skip_list_levels', None)
        if base is None or len(base) != n:
            rng = random.Random(20201)
            bits = rng.getrandbits
            base = [0] * n
            for v in range(n):
                r = bits(30) | (1 << 30)
                base[v] = (r & -r).bit_length() - 1
            self.ils.skip_list_levels = base
        level = list(base)
        level[self.root] = 1 << 30
        return level

    def insert_after(self, t, new):
        lab, nxt, prv = self.lab, self.nxt, self.prv
        b = nxt[t]
        if lab[b] - lab[t] < 2:
            self.relabel(t)
            b = nxt[t]
        lab[new] = (lab[t] + lab[b]) // 2
        nxt[new] = b
        prv[new] = t
        nxt[t] = new
        prv[b] = new

    def relabel(self, t):
        lab, nxt, prv = self.lab, self.nxt, self.prv
        x = lab[t]
        first = last = t
        count = 1
        j = 0
        limit = 1.0
        while True:
            j += 1
            assert j <= 62, "label space exhausted"
            limit *= self.DENSITY_BASE
            size = 1 << j
            base = (x >> j) << j
            end = base + size
            p = prv[first]
            while p != -1 and lab[p] >= base:
                first = p
                count += 1
                p = prv[p]
            q = nxt[last]
            while q != self.tail and lab[q] < end:
                last = q
                count += 1
                q = nxt[q]
            if (count + 1) * limit <= size and size // (count + 1) >= 4:
                break
        gap = size // (count + 1)
        label = base + gap
        y = first
        while True:
            lab[y] = label
            label += gap
            if y == last:
                break
            y = nxt[y]

    def is_ancestor(self, a, b):
        lab = self.lab
        return lab[2 * a] <= lab[2 * b] and lab[2 * b + 1] <= lab[2 * a + 1]

    def lca(self, a, b):
        lab = self.lab
        jump = self.jump
        owner = self.owner
        level = self.level
        b_open = lab[2 * b]
        b_close = lab[2 * b + 1]
        while not (lab[2 * a] <= b_open and b_close <= lab[2 * a + 1]):
            j = jump[a]
            if not (lab[2 * j] <= b_open and b_close <= lab[2 * j + 1]):
                a = j
                continue
            p = owner[a]
            w = p
            la = level[a]
            while level[w] <= la:
                w = jump[w]
            jump[a] = w
            if w != j and not (lab[2 * w] <= b_open and b_close <= lab[2 * w + 1]):
                a = w
            else:
                a = p
        return a

    def place(self, node):
        rep = self.rep
        root = self.root
        if not self.valid or node == root or self.in_tree[node] or self.owner[node] != -1 \
                or len(rep[node]) != 0:
            self.ils.place_node(rep, root, root, node)
            if self.valid:
                self.rebuild()
            return
        owner = self.owner
        in_tree = self.in_tree
        is_ancestor = self.is_ancestor
        node_to_link = -1
        is_internal_node = False
        for u in self.ils.adjacency_list[node]:
            if not in_tree[u] or u == root:
                continue
            if node_to_link == -1:
                node_to_link = u
                continue
            if is_internal_node:
                if not is_ancestor(node_to_link, u) and not is_ancestor(u, node_to_link):
                    node_to_link = self.lca(node_to_link, u)
            else:
                if is_ancestor(u, node_to_link):
                    pass
                elif is_ancestor(node_to_link, u):
                    node_to_link = u
                else:
                    node_to_link = self.lca(node_to_link, u)
                    is_internal_node = True
        if node_to_link == -1:
            node_to_link = root
        x = node_to_link
        level, jump = self.level, self.jump
        w = x
        lv = level[node]
        while level[w] <= lv:
            w = jump[w]
        jump[node] = w
        if is_internal_node:
            child_list = rep[x]
            rep[x] = list()
            rep[x].append(node)
            rep[node] = list(child_list)
            for c in child_list:
                owner[c] = node
            self.insert_after(2 * x, 2 * node)
            self.insert_after(self.prv[2 * x + 1], 2 * node + 1)
        else:
            rep[x].append(node)
            self.insert_after(2 * x, 2 * node)
            self.insert_after(2 * node, 2 * node + 1)
        owner[node] = x
        in_tree[node] = True

    def remove_from_parent(self, node):
        rep = self.rep
        if not self.valid or not self.in_tree[node] or len(rep[node]) != 0:
            FastPlacer.remove_from_parent(self, node)
            if self.valid:
                self.rebuild()
            return
        current_parent = self.owner[node]
        rep[current_parent].remove(node)
        self.owner[node] = -1
        self.in_tree[node] = False
        nxt, prv = self.nxt, self.prv
        for t in (2 * node, 2 * node + 1):
            a, b = prv[t], nxt[t]
            nxt[a] = b
            prv[b] = a


def forest_depth(parent):
    n = len(parent)
    depth = [0] * n
    best = 0
    for v in range(n):
        stack = list()
        x = v
        while x != -1 and depth[x] == 0:
            stack.append(x)
            x = parent[x]
        d = 0 if x == -1 else depth[x]
        while stack:
            d += 1
            depth[stack.pop()] = d
        if depth[v] > best:
            best = depth[v]
    return best


class ExactBudgetExceeded(Exception):
    """Raised when the exact solver runs out of its step budget."""

    pass


class ExactTreedepth:
    """Exact treedepth decomposition of small graphs by branch and bound."""

    def __init__(self, local_adjacency, budget):
        self.k = len(local_adjacency)
        self.adj = [0] * self.k
        for v in range(self.k):
            for w in local_adjacency[v]:
                if w != v:
                    self.adj[v] |= 1 << w
        self.budget = budget
        self.memo = dict()

    def components(self, mask):
        adj = self.adj
        comps = list()
        while mask:
            comp = mask & -mask
            frontier = comp
            while frontier:
                low = frontier & -frontier
                frontier ^= low
                v = low.bit_length() - 1
                new = adj[v] & mask & ~comp
                comp |= new
                frontier |= new
            comps.append(comp)
            mask &= ~comp
        return comps

    def vertices(self, mask):
        result = list()
        while mask:
            low = mask & -mask
            mask ^= low
            result.append(low.bit_length() - 1)
        return result

    def fits(self, mask, d):
        n = bin(mask).count('1')
        if n <= d:
            return True
        if d <= 0:
            return False
        key = (mask, d)
        known = self.memo.get(key)
        if known is not None:
            return known
        self.budget -= 1
        if self.budget < 0:
            raise ExactBudgetExceeded()
        adj = self.adj
        verts = self.vertices(mask)
        edges = sum(bin(adj[v] & mask).count('1') for v in verts) // 2
        if edges > n * (d - 1):
            result = False
        else:
            comps = self.components(mask)
            if len(comps) > 1:
                result = all(self.fits(c, d) for c in sorted(comps, key=lambda c: -bin(c).count('1')))
            else:
                result = False
                for v in sorted(verts, key=lambda v: -bin(adj[v] & mask).count('1')):
                    if self.fits(mask & ~(1 << v), d - 1):
                        result = True
                        break
        self.memo[key] = result
        return result

    def build(self, mask, d, parent, above):
        for comp in self.components(mask):
            if bin(comp).count('1') <= d:
                p = above
                for v in self.vertices(comp):
                    parent[v] = p
                    p = v
                continue
            for v in sorted(self.vertices(comp), key=lambda v: -bin(self.adj[v] & comp).count('1')):
                if self.fits(comp & ~(1 << v), d - 1):
                    parent[v] = above
                    self.build(comp & ~(1 << v), d - 1, parent, v)
                    break

    def solve(self, upper):
        full = (1 << self.k) - 1
        try:
            d = 1
            while d < upper:
                if self.fits(full, d):
                    parent = [-1] * self.k
                    self.build(full, d, parent, -1)
                    return parent
                d += 1
        except ExactBudgetExceeded:
            return None
        return None


class SeparatorConstruction:
    """Recursive decomposition by small separators of each connected component."""

    def __init__(self, adjacency_list, n_nodes, flow_deadline=None, rng=None, lookahead_deadline=None):
        adj = list()
        for v in range(n_nodes):
            adj.append(list(set(u for u in adjacency_list[v] if u != v)))
        self.adj = adj
        self.mark = [0] * n_nodes
        self.aux = [0] * n_nodes
        self.level = [0] * n_nodes
        self.disc = [0] * n_nodes
        self.low = [0] * n_nodes
        self.size = [0] * n_nodes
        self.clock = 0
        self.flow_deadline = flow_deadline
        self.use_flows = True
        self.rng = rng
        self.stamp = 0
        self.lookahead_deadline = lookahead_deadline

    def noisy(self, cost):
        rng = self.rng
        return cost if rng is None else cost * (1.0 + REBUILD_NOISE * rng.random())

    def new_stamp(self):
        self.stamp += 1
        return self.stamp

    def components(self, vs):
        adj, aux = self.adj, self.aux
        inset = self.new_stamp()
        for v in vs:
            aux[v] = inset
        comps = list()
        for v in vs:
            if aux[v] != inset:
                continue
            c = self.new_stamp()
            aux[v] = c
            stack = [v]
            comp = [v]
            while stack:
                x = stack.pop()
                for y in adj[x]:
                    if aux[y] == inset:
                        aux[y] = c
                        stack.append(y)
                        comp.append(y)
            comps.append(comp)
        return comps

    def bfs_levels(self, inset, src):
        adj, mark, aux, level = self.adj, self.mark, self.aux, self.level
        seen = self.new_stamp()
        aux[src] = seen
        level[src] = 0
        levels = [[src]]
        while True:
            nxt = list()
            d = len(levels)
            for x in levels[-1]:
                for y in adj[x]:
                    if mark[y] == inset and aux[y] != seen:
                        aux[y] = seen
                        level[y] = d
                        nxt.append(y)
            if not nxt:
                return levels
            levels.append(nxt)

    def cut_vertex(self, comp, inset):
        adj, mark, disc, low, size = self.adj, self.mark, self.disc, self.low, self.size
        c = len(comp)
        base = self.clock
        root = comp[0]
        self.clock += 1
        disc[root] = low[root] = self.clock
        size[root] = 1
        stack = [(root, -1, iter(adj[root]))]
        separated = {}
        best_v, best_piece = root, c - 1
        while stack:
            v, pv, it = stack[-1]
            advanced = False
            for w in it:
                if mark[w] != inset:
                    continue
                if disc[w] <= base:
                    self.clock += 1
                    disc[w] = low[w] = self.clock
                    size[w] = 1
                    stack.append((w, v, iter(adj[w])))
                    advanced = True
                    break
                elif w != pv and disc[w] < low[v]:
                    low[v] = disc[w]
            if advanced:
                continue
            stack.pop()
            s, m = separated.get(v, (0, 0))
            piece = max(m, c - 1 - s)
            if piece < best_piece:
                best_v, best_piece = v, piece
            if pv != -1:
                size[pv] += size[v]
                if low[v] < low[pv]:
                    low[pv] = low[v]
                if low[v] >= disc[pv]:
                    s, m = separated.get(pv, (0, 0))
                    separated[pv] = (s + size[v], max(m, size[v]))
        return best_v, best_piece

    def flow_graph(self, comp, inset):
        adj, mark = self.adj, self.mark
        c = len(comp)
        idx = dict()
        for i, v in enumerate(comp):
            idx[v] = i
        big = c + 1
        head = [-1] * (2 * c)
        to = list()
        cap = list()
        link = list()
        internal = [0] * c

        def add(u, w, capacity):
            to.append(w)
            cap.append(capacity)
            link.append(head[u])
            head[u] = len(to) - 1
            to.append(u)
            cap.append(0)
            link.append(head[w])
            head[w] = len(to) - 1

        for i, v in enumerate(comp):
            internal[i] = len(to)
            add(2 * i, 2 * i + 1, 1)
            for w in adj[v]:
                if mark[w] == inset:
                    add(2 * i + 1, 2 * idx[w], big)
        return idx, head, to, cap, link, internal, big

    def min_vertex_cut(self, comp, graph, source, sink, limit):
        idx, head, to, base_cap, link, internal, big = graph
        c = len(comp)
        cap = list(base_cap)
        is_sink_out = set()
        for v in source:
            cap[internal[idx[v]]] = big
        for v in sink:
            i = idx[v]
            cap[internal[i]] = big
            is_sink_out.add(2 * i + 1)
        starts = [2 * idx[v] for v in source]
        flow = 0
        while True:
            pred_edge = [-1] * (2 * c)
            for u in starts:
                pred_edge[u] = -2
            frontier = list(starts)
            reached = -1
            while frontier and reached == -1:
                new_frontier = list()
                for u in frontier:
                    e = head[u]
                    while e != -1:
                        w = to[e]
                        if cap[e] > 0 and pred_edge[w] == -1:
                            pred_edge[w] = e
                            if w in is_sink_out:
                                reached = w
                                break
                            new_frontier.append(w)
                        e = link[e]
                    if reached != -1:
                        break
                frontier = new_frontier
            if reached == -1:
                break
            flow += 1
            if flow > limit or (self.flow_deadline is not None and time.time() > self.flow_deadline):
                return None
            w = reached
            while pred_edge[w] != -2:
                e = pred_edge[w]
                cap[e] -= 1
                cap[e ^ 1] += 1
                w = to[e ^ 1]
        cut = [comp[i] for i in range(c) if pred_edge[2 * i] != -1 and pred_edge[2 * i + 1] == -1]
        source_side = sum(1 for i in range(c) if pred_edge[2 * i + 1] != -1)
        sink_side = c - source_side - len(cut)
        return cut, source_side, sink_side

    def best_separator(self, comp):
        adj, mark, level = self.adj, self.mark, self.level
        c = len(comp)
        inset = self.new_stamp()
        for v in comp:
            mark[v] = inset
        allowed = BALANCE_MAX_PIECE * c if c > BALANCE_MIN_COMPONENT else c - 1
        best = None
        candidates = list()
        v, largest = self.cut_vertex(comp, inset)
        if largest == 0:
            return [v]
        if largest <= allowed:
            best = (self.noisy(1.0 / log2(c / largest)), [v])
            candidates.append(best)
        if HUB_CANDIDATES and self.use_flows and c >= FLOW_MIN_COMPONENT:
            for candidate in self.hub_candidates(comp, inset, allowed):
                candidates.append(candidate)
                if best is None or candidate[0] < best[0]:
                    best = candidate
        graph = None
        use_flows = self.use_flows and c >= FLOW_MIN_COMPONENT
        if self.rng is not None:
            starts = [comp[self.rng.randrange(c)] for i in range(FLOW_AXES if use_flows else 1)]
        else:
            starts = [comp[(i * c) // FLOW_AXES] for i in range(FLOW_AXES)] if use_flows else [comp[0]]
        for axis_start in starts:
            far = self.bfs_levels(inset, axis_start)[-1][0]
            levels = self.bfs_levels(inset, far)
            prefix = 0
            for i in range(len(levels) - 1):
                layer = levels[i]
                sep = [x for x in layer if any(mark[y] == inset and level[y] == i + 1 for y in adj[x])]
                above = prefix + len(layer) - len(sep)
                below = c - prefix - len(layer)
                prefix += len(layer)
                if min(above, below) <= 0 or not sep or max(above, below) > allowed:
                    continue
                cost = self.noisy(len(sep) / log2(c / max(above, below)))
                candidates.append((cost, sep))
                if best is None or cost < best[0]:
                    best = (cost, sep)
            if use_flows and len(levels) >= 3:
                sizes = [len(layer) for layer in levels]
                balances = FLOW_BALANCES if self.rng is None else \
                    [min(0.49, max(0.05, f + self.rng.uniform(-0.05, 0.05))) for f in FLOW_BALANCES]
                for f in balances:
                    a = 0
                    mass = sizes[0]
                    while a + 1 < len(sizes) and mass + sizes[a + 1] <= f * c:
                        a += 1
                        mass += sizes[a]
                    b = len(sizes) - 1
                    mass = sizes[b]
                    while b - 1 > a and mass + sizes[b - 1] <= f * c:
                        b -= 1
                        mass += sizes[b]
                    if b - a < 2:
                        continue
                    if graph is None:
                        graph = self.flow_graph(comp, inset)
                    source = [x for i in range(a + 1) for x in levels[i]]
                    sink = [x for i in range(b, len(levels)) for x in levels[i]]
                    limit = FLOW_MAX_CUT if best is None else min(FLOW_MAX_CUT, len(best[1]))
                    result = self.min_vertex_cut(comp, graph, source, sink, limit)
                    if result is None:
                        continue
                    cut, side_a, side_b = result
                    if not cut or min(side_a, side_b) <= 0 or max(side_a, side_b) > allowed:
                        continue
                    cost = self.noisy(len(cut) / log2(c / max(side_a, side_b)))
                    candidates.append((cost, cut))
                    if best is None or cost < best[0]:
                        best = (cost, cut)
        if best is None:
            return [max(comp, key=lambda x: sum(1 for y in adj[x] if mark[y] == inset))]
        if SEP_LOOKAHEAD_K > 1 and self.lookahead_deadline is not None and c >= SEP_LOOKAHEAD_MIN \
                and len(candidates) > 1 and time.time() < self.lookahead_deadline:
            chosen = self.lookahead(comp, candidates)
            if chosen is not None:
                return chosen
        return best[1]

    def hub_candidates(self, comp, inset, allowed):
        adj, mark, aux = self.adj, self.mark, self.aux
        c = len(comp)
        degree = dict()
        total = 0
        top = 0
        for v in comp:
            d = 0
            for y in adj[v]:
                if mark[y] == inset:
                    d += 1
            degree[v] = d
            total += d
            if d > top:
                top = d
        if top < HUB_MIN_RATIO * total / c:
            return list()
        heap = [(-d, v) for v, d in degree.items()]
        heapq.heapify(heap)
        removed = set()
        order = list()
        result = list()
        checkpoint = 1
        limit = min(HUB_MAX_CUT, c - 2)
        while heap and len(order) < limit:
            d, v = heapq.heappop(heap)
            if v in removed or -d != degree[v]:
                continue
            removed.add(v)
            order.append(v)
            for y in adj[v]:
                if mark[y] == inset and y not in removed:
                    degree[y] -= 1
                    heapq.heappush(heap, (-degree[y], y))
            if len(order) == checkpoint:
                checkpoint *= 2
                seen = self.new_stamp()
                largest = 0
                pieces = 0
                for s in comp:
                    if s in removed or aux[s] == seen:
                        continue
                    pieces += 1
                    aux[s] = seen
                    stack = [s]
                    size = 0
                    while stack:
                        x = stack.pop()
                        size += 1
                        for y in adj[x]:
                            if mark[y] == inset and aux[y] != seen and y not in removed:
                                aux[y] = seen
                                stack.append(y)
                    if size > largest:
                        largest = size
                if pieces >= 2 and 0 < largest <= allowed:
                    result.append((self.noisy(len(order) / log2(c / largest)), list(order)))
        return result

    def lookahead(self, comp, candidates):
        candidates.sort(key=lambda e: e[0])
        seen = set()
        chosen = None
        chosen_depth = None
        evaluated = 0
        for cost, sep in candidates:
            key = frozenset(sep)
            if key in seen:
                continue
            seen.add(key)
            cap = None if chosen_depth is None else chosen_depth - len(sep)
            d = self.quick_depth(comp, sep, cap)
            if d is None:
                if time.time() >= self.lookahead_deadline:
                    return chosen if evaluated >= 2 else None
            elif chosen_depth is None or len(sep) + d < chosen_depth:
                chosen, chosen_depth = sep, len(sep) + d
            evaluated += 1
            if evaluated >= SEP_LOOKAHEAD_K:
                break
        return chosen

    def quick_depth(self, comp, sep, cap=None):
        saved = self.use_flows, self.lookahead_deadline
        deadline = self.lookahead_deadline
        self.use_flows = False
        self.lookahead_deadline = None
        try:
            removed = self.new_stamp()
            for v in sep:
                self.mark[v] = removed
            rest = [x for x in comp if self.mark[x] != removed]
            work = [(0, piece) for piece in self.components(rest)]
            depth = 0
            steps = 0
            while work:
                d, piece = work.pop()
                if len(piece) == 1:
                    depth = max(depth, d + 1)
                else:
                    steps += 1
                    if steps % 64 == 0 and time.time() >= deadline:
                        return None
                    s = self.best_separator(piece)
                    nd = d + len(s)
                    depth = max(depth, nd)
                    if len(s) < len(piece):
                        removed = self.new_stamp()
                        for v in s:
                            self.mark[v] = removed
                        for q in self.components([x for x in piece if self.mark[x] != removed]):
                            work.append((nd, q))
                if cap is not None and depth >= cap:
                    return None
            return depth
        finally:
            self.use_flows, self.lookahead_deadline = saved

    def normalize(self, parent):
        adj = self.adj
        n = len(adj)
        depth = [0] * n
        for v in range(n):
            stack = list()
            x = v
            while x != -1 and depth[x] == 0:
                stack.append(x)
                x = parent[x]
            d = 0 if x == -1 else depth[x]
            while stack:
                d += 1
                depth[stack.pop()] = d
        return self.eliminate(depth)

    def eliminate(self, depth):
        adj = self.adj
        n = len(adj)
        buckets = [list() for i in range(max(depth) + 1)] if n else list()
        for v in range(n):
            buckets[depth[v]].append(v)
        dsu = list(range(n))
        top = list(range(n))
        done = [False] * n
        new_parent = [-1] * n
        for d in range(len(buckets) - 1, 0, -1):
            for v in buckets[d]:
                done[v] = True
                rv = v
                for u in adj[v]:
                    if not done[u]:
                        continue
                    ru = u
                    while dsu[ru] != ru:
                        dsu[ru] = dsu[dsu[ru]]
                        ru = dsu[ru]
                    while dsu[rv] != rv:
                        rv = dsu[rv]
                    if ru != rv:
                        new_parent[top[ru]] = v
                        dsu[ru] = rv
                        top[rv] = v
        return new_parent

    def build(self):
        if CORE_PERIPHERY:
            parent = self.build_core_periphery()
            if parent is not None:
                return parent
        return self.normalize(self.build_raw())

    def periphery(self):
        adj = self.adj
        n = len(adj)
        degree = [len(a) for a in adj]
        in_core = [True] * n
        stack = [v for v in range(n) if degree[v] <= 1]
        while stack:
            v = stack.pop()
            if not in_core[v]:
                continue
            in_core[v] = False
            for u in adj[v]:
                if in_core[u]:
                    degree[u] -= 1
                    if degree[u] <= 1:
                        stack.append(u)
        if CORE_CHAINS:
            chain_vertices = [v for v in range(n) if in_core[v] and degree[v] == 2]
            for v in chain_vertices:
                in_core[v] = False
        return in_core

    def sub_builder(self, vertices):
        index = dict((v, i) for i, v in enumerate(vertices))
        local = [[index[u] for u in self.adj[v] if u in index] for v in vertices]
        return SeparatorConstruction(local, len(vertices), self.flow_deadline, self.rng, self.lookahead_deadline)

    def build_core_periphery(self):
        adj = self.adj
        n = len(adj)
        if n < 8:
            return None
        in_core = self.periphery()
        core = [v for v in range(n) if in_core[v]]
        outer = [v for v in range(n) if not in_core[v]]
        if not core or len(outer) < CORE_MIN_SHARE * n:
            return None
        core_index = dict((v, i) for i, v in enumerate(core))
        outer_builder = self.sub_builder(outer)
        pieces = outer_builder.components(list(range(len(outer))))
        core_adj = [set(core_index[u] for u in adj[v] if in_core[u]) for v in core]
        attachments = list()
        for piece in pieces:
            touched = set()
            for i in piece:
                for u in adj[outer[i]]:
                    if in_core[u]:
                        touched.add(core_index[u])
            touched = list(touched)
            for a in touched:
                core_adj[a].update(touched)
                core_adj[a].discard(a)
            attachments.append(touched)
        core_builder = SeparatorConstruction([list(s) for s in core_adj], len(core), self.flow_deadline,
                                             self.rng, self.lookahead_deadline)
        core_parent = core_builder.build()
        core_depth = [0] * len(core)
        for i in range(len(core)):
            stack = list()
            x = i
            while x != -1 and core_depth[x] == 0:
                stack.append(x)
                x = core_parent[x]
            d = 0 if x == -1 else core_depth[x]
            while stack:
                d += 1
                core_depth[stack.pop()] = d
        outer_parent = outer_builder.build()
        parent = [-1] * n
        for i, v in enumerate(core):
            if core_parent[i] != -1:
                parent[v] = core[core_parent[i]]
        for i, v in enumerate(outer):
            if outer_parent[i] != -1:
                parent[v] = outer[outer_parent[i]]
        for piece, touched in zip(pieces, attachments):
            if not touched:
                continue
            target = core[max(touched, key=lambda a: core_depth[a])]
            for i in piece:
                if outer_parent[i] == -1:
                    parent[outer[i]] = target
        return self.normalize(parent)

    def build_raw(self):
        n = len(self.adj)
        parent = [-1] * n
        work = [(-1, comp) for comp in self.components(list(range(n)))]
        while work:
            above, comp = work.pop()
            if len(comp) == 1:
                parent[comp[0]] = above
                continue
            if self.use_flows and self.flow_deadline is not None and time.time() > self.flow_deadline:
                self.use_flows = False
            sep = self.best_separator(comp)
            p = above
            for v in sep:
                parent[v] = p
                p = v
            if len(sep) == len(comp):
                continue
            removed = self.new_stamp()
            for v in sep:
                self.mark[v] = removed
            rest = [x for x in comp if self.mark[x] != removed]
            for piece in self.components(rest):
                work.append((p, piece))
        return parent


class DeltaSearch:
    """The iterated local search on one persistent TreeState with incremental evaluation."""

    def __init__(self, ils, solution):
        self.ils = ils
        self.adj = ils.adjacency_list
        n = ils.n_nodes
        self.n = n
        self.t = TreeState(solution.representation, solution.root)
        self.floating = [False] * n
        self.mark_a = [0] * n
        self.mark_b = [0] * n
        self.s_count = [0] * n
        self.s_child = [0] * n
        self.stamp = 0
        self.moves = [m for m in DELTA_MOVES if node_type_selection_probability.get(m, 0) > 0]
        self.move_counts = dict()

    def lowest_common_ancestor(self, a, b):
        if a == b:
            return a
        parent = self.t.parent
        mark_a, mark_b = self.mark_a, self.mark_b
        self.stamp += 1
        stamp = self.stamp
        while True:
            if a != -1:
                if mark_b[a] == stamp:
                    return a
                mark_a[a] = stamp
                a = parent[a]
            if b != -1:
                if mark_a[b] == stamp:
                    return b
                mark_b[b] = stamp
                b = parent[b]

    def link_point(self, v):
        root = self.t.root
        floating = self.floating
        neighbours = [u for u in self.adj[v] if not floating[u] and u != root and u != v]
        if len(neighbours) > LCA_MAX_DEGREE:
            parent = self.t.parent
            mark, s_count, s_child = self.mark_a, self.s_count, self.s_child
            self.stamp += 1
            stamp = self.stamp
            for u in neighbours:
                if mark[u] == stamp:
                    continue
                mark[u] = stamp
                s_count[u] = 0
                x = u
                while True:
                    p = parent[x]
                    if p == -1:
                        break
                    if mark[p] == stamp:
                        s_count[p] += 1
                        if s_count[p] == 1:
                            s_child[p] = x
                        break
                    mark[p] = stamp
                    s_count[p] = 1
                    s_child[p] = x
                    x = p
            if mark[root] != stamp:
                return root, False
            x = root
            while s_count[x] == 1:
                x = s_child[x]
            return x, s_count[x] >= 2
        node_to_link = -1
        internal = False
        for u in neighbours:
            if node_to_link == -1:
                node_to_link = u
                continue
            lca = self.lowest_common_ancestor(u, node_to_link)
            if internal:
                if lca != node_to_link and lca != u:
                    node_to_link = lca
            elif lca == node_to_link:
                node_to_link = u
            elif lca != u:
                node_to_link = lca
                internal = True
        if node_to_link == -1:
            return root, False
        return node_to_link, internal

    def place(self, v):
        x, internal = self.link_point(v)
        if internal:
            self.t.insert_above_children(v, x)
        else:
            self.t.link(v, x)
        self.floating[v] = False

    def isolate(self, vertices):
        t = self.t
        for v in vertices:
            t.clear_children(v)
        for v in vertices:
            self.floating[v] = True

    def subtree_vertices(self, top, limit=None):
        children = self.t.children
        result = [top]
        i = 0
        while i < len(result):
            result.extend(children[result[i]])
            i += 1
            if limit is not None and len(result) > limit:
                return None
        return result

    def apply(self, nodes, kind):
        t = self.t
        if kind == 'leaf':
            v = nodes[0]
            t.cut(v)
            self.floating[v] = True
            self.place(v)
        elif kind == 'internal':
            v = nodes[0]
            t.splice_out(v)
            self.floating[v] = True
            self.place(v)
        elif kind == 'root':
            r = t.root
            kids = list(t.children[r])
            new_root = kids[0] if len(kids) == 1 else kids[random.randrange(0, len(kids))]
            for k in kids:
                t.cut(k)
            t.set_root(new_root)
            for k in kids:
                if k != new_root:
                    t.link(k, new_root)
            self.floating[r] = True
            self.place(r)
        elif kind == 'subtree':
            t.cut(nodes[0])
            self.isolate(nodes)
            for v in self.ils.get_ordered_node_list(list(nodes)):
                self.place(v)
        elif kind == 'top':
            top_set = set(nodes)
            pretenders = list()
            for v in reversed(nodes):
                kids = t.children[v]
                if any(c in top_set for c in kids):
                    break
                pretenders.extend(kids)
            for v in nodes:
                t.clear_children(v)
            new_root = pretenders[0] if len(pretenders) == 1 else pretenders[random.randrange(0, len(pretenders))]
            t.set_root(new_root)
            for x in pretenders:
                if x != new_root:
                    t.link(x, new_root)
            for v in nodes:
                self.floating[v] = True
            for v in self.ils.get_ordered_node_list(list(nodes)):
                self.place(v)
        elif kind == 'path':
            new_root = -1
            parent_to_link = -1
            for i in range(len(nodes) - 1):
                current, nxt = nodes[i], nodes[i + 1]
                side = [c for c in t.children[current] if c != nxt]
                t.clear_children(current)
                if side:
                    new_parent = side[random.randrange(0, len(side))]
                    for c in side:
                        if c != new_parent:
                            t.link(c, new_parent)
                    if new_root == -1:
                        new_root = new_parent
                    else:
                        t.link(new_parent, parent_to_link)
                    parent_to_link = new_parent
            t.set_root(new_root)
            for v in nodes:
                self.floating[v] = True
            for v in self.ils.get_ordered_node_list(list(nodes)):
                self.place(v)
        elif kind == 'leafs':
            for v in self.ils.get_ordered_node_list(list(nodes)):
                if v == t.root:
                    continue
                if t.children[v]:
                    t.splice_out(v)
                else:
                    t.cut(v)
                self.floating[v] = True
                self.place(v)
        elif kind == 'window':
            return self.apply_window(nodes[0])
        elif kind == 'separator':
            return self.apply_separator(nodes[0])
        elif kind == 'rebuild':
            top = nodes[0]
            p = t.parent[top]
            vertices = self.subtree_vertices(top)
            forest = self.ils.decompose(vertices)
            t.cut(top)
            for v in vertices:
                t.clear_children(v)
            kids = dict()
            roots = list()
            for v in vertices:
                pv = forest[v]
                if pv == -1:
                    roots.append(v)
                else:
                    kids.setdefault(pv, list()).append(v)
            order = list(roots)
            i = 0
            while i < len(order):
                order.extend(kids.get(order[i], ()))
                i += 1
            for v in reversed(order):
                if forest[v] != -1:
                    t.link(v, forest[v])
            for r in roots:
                t.link(r, p)

    def apply_window(self, v):
        t = self.t
        adj, children, parent = self.adj, t.children, t.parent
        region = list()
        level = [v]
        while level and len(region) + len(level) <= WINDOW_MAX_SIZE:
            region.extend(level)
            level = [c for x in level for c in children[x]]
        if not level or len(region) < 2:
            return False
        self.stamp += 1
        in_region = self.stamp
        mark = self.mark_a
        index = dict()
        for i, x in enumerate(region):
            mark[x] = in_region
            index[x] = i
        groups = dict()
        for c in level:
            touched = set()
            stack = [c]
            while stack:
                x = stack.pop()
                for y in adj[x]:
                    if mark[y] == in_region:
                        touched.add(index[y])
                stack.extend(children[x])
            groups.setdefault(frozenset(touched), list()).append(c)
        k = len(region)
        keys = [key for key in groups if key]
        neighbours = [set(index[y] for y in adj[x] if mark[y] == in_region and y != x) for x in region]
        fill = 0
        for key in keys:
            if len(key) < 2:
                continue
            members = list(key)
            fill += len(members) * (len(members) - 1)
            if fill > WINDOW_MAX_FILL:
                return False
            for i in members:
                neighbours[i].update(members)
                neighbours[i].discard(i)
        region_parent = self.ils.decompose_local([list(s) for s in neighbours])
        depth = [-1] * k
        for i in range(k):
            chain = list()
            x = i
            while x != -1 and depth[x] == -1:
                chain.append(x)
                x = region_parent[x]
            d = 0 if x == -1 else depth[x] + 1
            for y in reversed(chain):
                depth[y] = d
                d += 1
        targets = list()
        for key in keys:
            deepest = max(key, key=lambda i: depth[i])
            above = set()
            x = deepest
            while x != -1:
                above.add(x)
                x = region_parent[x]
            if not key <= above:
                return False
            targets.append(region[deepest])
        top_parent = parent[v]
        if top_parent != -1:
            t.cut(v)
        for x in region:
            t.clear_children(x)
        kids = dict()
        roots = list()
        for i in range(k):
            if region_parent[i] == -1:
                roots.append(i)
            else:
                kids.setdefault(region_parent[i], list()).append(i)
        order = list(roots)
        i = 0
        while i < len(order):
            order.extend(kids.get(order[i], ()))
            i += 1
        for i in reversed(order):
            if region_parent[i] != -1:
                t.link(region[i], region[region_parent[i]])
        if top_parent != -1:
            for i in roots:
                t.link(region[i], top_parent)
            anchor = top_parent
        else:
            t.set_root(region[roots[0]])
            for i in roots[1:]:
                t.link(region[i], region[roots[0]])
            anchor = region[roots[0]]
        for key, target in zip(keys, targets):
            for c in groups[key]:
                t.link(c, target)
        for c in groups.get(frozenset(), ()):
            t.link(c, anchor)
        return True

    def replace_region(self, top, region, region_parent):
        t = self.t
        parent = t.parent
        k = len(region)
        top_parent = parent[top]
        if top_parent != -1:
            t.cut(top)
        for x in region:
            t.clear_children(x)
        kids = dict()
        roots = list()
        for i in range(k):
            if region_parent[i] == -1:
                roots.append(i)
            else:
                kids.setdefault(region_parent[i], list()).append(i)
        order = list(roots)
        i = 0
        while i < len(order):
            order.extend(kids.get(order[i], ()))
            i += 1
        for i in reversed(order):
            if region_parent[i] != -1:
                t.link(region[i], region[region_parent[i]])
        if top_parent != -1:
            for i in roots:
                t.link(region[i], top_parent)
            return top_parent
        t.set_root(region[roots[0]])
        for i in roots[1:]:
            t.link(region[i], region[roots[0]])
        return region[roots[0]]

    def apply_separator(self, top):
        t = self.t
        adj, children = self.adj, t.children
        region = self.subtree_vertices(top, SEPARATOR_MAX_SIZE)
        if region is None or len(region) < SEPARATOR_MIN_SIZE:
            return False
        k = len(region)
        self.stamp += 1
        in_region = self.stamp
        mark = self.mark_a
        index = dict()
        for i, x in enumerate(region):
            mark[x] = in_region
            index[x] = i
        old_depth = [0] * k
        old_depth[0] = 1
        for i in range(k):
            for c in children[region[i]]:
                old_depth[index[c]] = old_depth[i] + 1
        old_run = set()
        x = top
        while True:
            old_run.add(index[x])
            if len(children[x]) != 1:
                break
            x = children[x][0]
        local_adjacency = [[index[y] for y in adj[x] if mark[y] == in_region and y != x] for x in region]
        rng = random.Random(random.getrandbits(32))
        builder = SeparatorConstruction(local_adjacency, k, None, rng)
        sep = builder.best_separator(list(range(k)))
        if set(sep) == old_run or len(sep) >= k:
            return False
        key = [0] * k
        for j, s in enumerate(sep):
            key[s] = j + 1
        base = len(sep)
        removed = builder.new_stamp()
        for s in sep:
            builder.mark[s] = removed
        rest = [i for i in range(k) if builder.mark[i] != removed]
        for piece in builder.components(rest):
            if REBUILD_MIN_SIZE <= len(piece) <= REBUILD_MAX_SIZE:
                piece_index = dict((v, j) for j, v in enumerate(piece))
                piece_adjacency = [[piece_index[u] for u in builder.adj[v] if u in piece_index] for v in piece]
                piece_parent = self.ils.decompose_local(piece_adjacency)
                piece_depth = [0] * len(piece)
                for j in range(len(piece)):
                    stack = list()
                    y = j
                    while y != -1 and piece_depth[y] == 0:
                        stack.append(y)
                        y = piece_parent[y]
                    d = 0 if y == -1 else piece_depth[y]
                    while stack:
                        d += 1
                        piece_depth[stack.pop()] = d
                for j, v in enumerate(piece):
                    key[v] = base + piece_depth[j]
            else:
                for v in piece:
                    key[v] = base + old_depth[v]
        region_parent = builder.eliminate(key)
        self.replace_region(top, region, region_parent)
        return True

    def separator_node(self, path):
        children = self.t.children
        runs = list()
        i = 0
        while i < len(path):
            j = i
            while j < len(path) - 1 and len(children[path[j]]) == 1:
                j += 1
            runs.append((path[i], j - i + 1))
            i = j + 1
        total = sum(length for v, length in runs)
        r = random.random() * total
        for v, length in runs:
            r -= length
            if r < 0:
                return v
        return runs[-1][0]

    def window_node(self, path):
        lo, hi = 0, len(path) - 1
        if self.subtree_vertices(path[0], REBUILD_MAX_SIZE) is not None:
            return None
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.subtree_vertices(path[mid], REBUILD_MAX_SIZE) is None:
                lo = mid
            else:
                hi = mid - 1
        return path[random.randrange(0, lo + 1)]

    def try_move(self, nodes, kind, accept):
        t = self.t
        before = t.score()
        if kind in ('subtree', 'top', 'path', 'leafs') and len(nodes) > DELTA_BULK_NODES:
            s = self.snapshot_solution()
            new = self.ils.move_node(s, list(nodes), kind)
            replacement = TreeState(new.representation, new.root)
            if accept(before, replacement.score()):
                self.t = replacement
                return True
            return False
        cp = t.checkpoint()
        if self.apply(nodes, kind) is False:
            t.rollback(cp)
            return False
        if accept(before, t.score()):
            t.commit()
            return True
        t.rollback(cp)
        return False

    def top_nodes(self):
        upper = int(self.t.depth() * top_max_limit_probability)
        if upper < 2:
            return None
        k = random.randrange(2, upper + 1)
        children = self.t.children
        level = [self.t.root]
        result = list()
        for d in range(k):
            result.extend(level)
            nxt = list()
            for v in level:
                nxt.extend(children[v])
            level = nxt
            if not level:
                return None
        return result

    def random_path(self):
        children = self.t.children
        v = self.t.root
        path = [v]
        while children[v]:
            kids = children[v]
            v = kids[random.randrange(0, len(kids))]
            path.append(v)
        return path

    def longer_path(self):
        result = self.random_path()
        for i in range(random.randrange(1, self.ils.max_number_of_paths)):
            p = self.random_path()
            if len(p) > len(result):
                result = p
        return result

    def unrelated_leaves(self):
        t = self.t
        children, parent, adj = t.children, t.parent, self.adj
        result = list()
        for v in range(self.n):
            if not children[v] and parent[v] != -1 and parent[v] not in adj[v]:
                result.append(v)
        return result

    def select(self, iteration_counter):
        t = self.t
        ils = self.ils
        path = None
        if WINDOW_PROB > 0 and random.random() < WINDOW_PROB:
            path = t.deepest_path()
            v = self.window_node(path)
            if v is not None:
                return [v], 'window'
        if SEPARATOR_PROB > 0 and random.random() < SEPARATOR_PROB:
            path = t.deepest_path() if path is None else path
            return [self.separator_node(path)], 'separator'
        if REBUILD_PROB > 0 and random.random() < REBUILD_PROB:
            path = t.deepest_path() if path is None else path
            candidates = path[1:]
            for k in range(min(10, len(candidates))):
                v = candidates[random.randrange(0, len(candidates))]
                vs = self.subtree_vertices(v, REBUILD_MAX_SIZE)
                if vs is not None and len(vs) >= REBUILD_MIN_SIZE:
                    return [v], 'rebuild'
        if not self.moves:
            return None, None
        for attempt in range(20):
            total = sum(node_type_selection_probability[m] for m in self.moves)
            r = random.random() * total
            kind = self.moves[-1]
            for m in self.moves:
                r -= node_type_selection_probability[m]
                if r < 0:
                    kind = m
                    break
            critical = CRITICAL_PROB > 0 and random.random() < CRITICAL_PROB
            if critical and path is None:
                path = t.deepest_path()
            if kind == 'leaf':
                nodes = [path[-1]] if critical else [ils.get_leaf_node(t.children)]
            elif kind == 'internal':
                if critical and len(path) >= 3:
                    nodes = [path[random.randrange(1, len(path) - 1)]]
                else:
                    nodes = [ils.get_internal_node(t.children, t.root, t.parent)]
            elif kind == 'root':
                if not t.children[t.root]:
                    continue
                nodes = [t.root]
            elif kind == 'top':
                nodes = self.top_nodes()
                if nodes is None:
                    continue
            elif kind == 'path':
                nodes = path if critical else self.longer_path()
                if len(nodes) < 2 or len(nodes) >= self.n:
                    continue
            elif kind == 'leafs':
                nodes = self.unrelated_leaves()
                if not nodes:
                    continue
            else:
                top = ils.get_sub_tree_nodes(t.children, t.depth(), t.root, t.parent,
                                             path[-1] if critical else None)[0]
                if top == t.root:
                    continue
                nodes = self.subtree_vertices(top)
            if nodes[0] is None or (kind not in ('root', 'top', 'path') and nodes[0] == t.root):
                continue
            if kind != 'root' and TABU_FIX:
                blocked = False
                for v in nodes:
                    if ils.is_tabu(str(v) + '-' + str(t.parent[v]), iteration_counter):
                        blocked = True
                        break
                if blocked:
                    continue
            return nodes, kind
        return None, None

    def snapshot_solution(self):
        representation, root = self.t.snapshot()
        s = Solution(root, representation, self.t.depth())
        s.alias_free = s.representation
        return s

    def check(self):
        problems = self.t.check()
        if problems:
            raise AssertionError('TreeState: ' + problems[0])
        t = self.t
        depth = dict()
        for d, level in enumerate(bfs_levels(t.children, t.root)):
            for v in level:
                depth[v] = d
        if len(depth) != self.n:
            raise AssertionError('not every vertex is in the tree')
        for v in range(self.n):
            for w in self.adj[v]:
                if w == v:
                    continue
                a, b = (v, w) if depth[v] < depth[w] else (w, v)
                x = b
                while x != -1 and depth[x] > depth[a]:
                    x = t.parent[x]
                if x != a:
                    raise AssertionError('edge %d-%d joins two branches' % (v, w))

    def perturb(self, iteration_counter, iteration_no_improvement_counter):
        ils = self.ils
        self.t = TreeState(ils.best_so_far.representation, ils.best_so_far.root)
        stagnation = iteration_no_improvement_counter / ils.number_of_iterations_with_no_improvement
        additional = int(log(int(1 + stagnation), 2))
        deprecation = ils.perturbed_solution_deprecation_percentage - additional / 100
        for i in range(ils.minimal_perturb_intensity + additional):
            if ils.killer.exit_now:
                break
            nodes, kind = self.select(iteration_counter)
            if nodes is None:
                continue
            self.try_move(nodes, kind, lambda before, after: after[0] * deprecation < before[0])

    def run(self):
        ils = self.ils
        killer = ils.killer
        best_score = self.t.score()
        iteration_counter = 1
        iteration_no_improvement_counter = 1
        while iteration_counter <= ils.number_of_iterations or RUN_UNTIL_SIGNAL:
            used_nodes = list()
            for tweak in range(ils.number_of_tweaks):
                nodes, kind = self.select(iteration_counter)
                if nodes is not None:
                    self.move_counts[kind] = self.move_counts.get(kind, 0) + 1
                    if self.try_move(nodes, kind, lambda before, after: after <= before):
                        used_nodes = nodes
                        if DELTA_CHECK:
                            self.check()
                if killer.exit_now:
                    break
            t = self.t
            for v in used_nodes:
                ils.tabu_list[str(v) + '-' + str(t.parent[v])] = iteration_counter
            score = t.score()
            if (score if SECONDARY_OBJECTIVE else score[0]) < (best_score if SECONDARY_OBJECTIVE else best_score[0]):
                best_score = score
                ils.best_so_far = self.snapshot_solution()
                iteration_no_improvement_counter = 0
                ils.max_number_of_paths = 50
            else:
                iteration_no_improvement_counter += 1
            if iteration_no_improvement_counter % ils.number_of_iterations_with_no_improvement == 0 and \
                    (PERTURB_AFTER_IMPROVEMENT or iteration_no_improvement_counter > 0):
                self.perturb(iteration_counter, iteration_no_improvement_counter)
            iteration_counter += 1
            if iteration_no_improvement_counter > ils.terminate_without_improvement_iterations and \
                    not RUN_UNTIL_SIGNAL:
                break
            if killer.exit_now:
                best = ils.best_so_far
                ils.save_solution(instance_name, ils.convert_to_pace_format(best), best.fitness)
                break
        return ils.best_so_far


class IteratedLocalSearch:
    """Instance loading, initial solutions, moves and the classic search loop."""

    def __init__(self, file_name):
        self.n_list = list()
        self.e_list = list()
        self.adjacency_list, n_nodes, n_edges = self.get_adjacency_list(file_name)
        self.n_nodes = n_nodes
        self.n_edges = n_edges
        self.number_of_iterations = 50000
        self.number_of_iterations_with_no_improvement = 250
        self.number_of_tweaks = 10
        self.tabu_list_length_probability = 0.0
        self.fully_random_initial_solution = False
        self.perturbed_solution_deprecation_percentage = 0.7
        self.insert_nodes_in_initial_solution_descending_order = True
        self.insert_nodes_in_random_order = False
        self.insert_nodes_in_descending_order = True
        self.max_number_of_paths = 50
        self.max_number_of_paths_list = [30, 40, 50, 60, 70, 80, 90, 100]
        self.max_partial_path_length_percentage = 0.9
        self.minimal_perturb_intensity = int(1.5 * log(self.n_nodes * self.n_edges, 2))
        self.terminate_without_improvement_iterations = 10000
        if self.fully_random_initial_solution:
            self.number_of_edges_list = random.sample(range(0, self.n_nodes), self.n_nodes)
        else:
            self.number_of_edges_list = self.create_number_of_edges_list()
        self.tabu_list = {}

    def ils_algorithm(self):
        killer = Killer()
        self.killer = killer
        current = self.get_initial_solution()
        best = copy(current)
        self.best_so_far = best
        killer.on_exit = self.save_best_so_far
        if DELTA_SEARCH:
            return DeltaSearch(self, current).run()
        iteration_counter = 1
        iteration_no_improvement_counter = 1
        while iteration_counter <= self.number_of_iterations or RUN_UNTIL_SIGNAL:
            tweak_counter = 1
            current_tweak = copy(current)
            new_solution_node_list = list()
            while tweak_counter <= self.number_of_tweaks:
                selected_nodes, node_type = self.select_nodes(current_tweak, iteration_counter)
                new_solution = self.move_node(current_tweak, selected_nodes, node_type)
                if self.score(new_solution) <= self.score(current_tweak):
                    current_tweak = copy(new_solution)
                    new_solution_node_list = selected_nodes
                tweak_counter += 1
                if killer.exit_now:
                    break
            current = copy(current_tweak)
            current_parents = self.solution_parents(current)
            for used_node in new_solution_node_list:
                if current_parents is not None:
                    used_node_parent = current_parents[used_node]
                elif used_node in current.representation[current.root]:
                    used_node_parent = current.root
                else:
                    used_node_parent = self.find_non_root_parent_node(current.representation, used_node)
                tabu_feature = str(used_node) + '-' + str(used_node_parent)
                self.tabu_list[tabu_feature] = iteration_counter
            if self.score(current) < self.score(best):
                best = copy(current)
                self.best_so_far = best
                iteration_no_improvement_counter = 0
                self.max_number_of_paths = 50
            else:
                iteration_no_improvement_counter += 1
            if iteration_no_improvement_counter % self.number_of_iterations_with_no_improvement == 0 and \
                    (PERTURB_AFTER_IMPROVEMENT or iteration_no_improvement_counter > 0):
                current = self.perturb(best, iteration_counter, iteration_no_improvement_counter)
                self.max_number_of_paths = self.max_number_of_paths_list[
                    random.randrange(0, len(self.max_number_of_paths_list))]
            iteration_counter += 1
            if iteration_no_improvement_counter > self.terminate_without_improvement_iterations and \
                    not RUN_UNTIL_SIGNAL:
                break
            if killer.exit_now:
                output_format_solution = self.convert_to_pace_format(best)
                self.save_solution(instance_name, output_format_solution, best.fitness)
                break
        return best

    @staticmethod
    def subtree_sizes(s):
        cache = getattr(s, 'sizes_cache', None)
        if cache is None or cache[0] is not s.representation:
            representation = s.representation
            sizes = [1] * len(representation)
            for level in reversed(solution_levels(s)):
                for v in level:
                    for c in representation[v]:
                        sizes[v] += sizes[c]
            cache = (representation, sizes)
            s.sizes_cache = cache
        return cache[1]

    def get_rebuild_node(self, s):
        if self.solution_parents(s) is None:
            return None
        sizes = self.subtree_sizes(s)
        path = self.critical_path(s)
        eligible = [v for v in path[1:] if REBUILD_MIN_SIZE <= sizes[v] <= REBUILD_MAX_SIZE]
        if not eligible:
            return None
        return eligible[random.randrange(0, len(eligible))]

    def decompose(self, vertices):
        index = dict()
        for i, v in enumerate(vertices):
            index[v] = i
        local_adjacency = [[index[w] for w in self.adjacency_list[v] if w in index] for v in vertices]
        local_parent = self.decompose_local(local_adjacency)
        return dict((vertices[i], -1 if local_parent[i] == -1 else vertices[local_parent[i]])
                    for i in range(len(vertices)))

    def decompose_local(self, local_adjacency):
        k = len(local_adjacency)
        rng = random.Random(random.getrandbits(32)) if REBUILD_NOISE > 0 else None
        builder = SeparatorConstruction(local_adjacency, k, None, rng)
        local_parent = builder.build()
        if REBUILD_BEST_OF_TWO and k >= 2:
            other = builder.normalize(self.insertion_forest(local_adjacency, rng or random))
            if forest_depth(other) < forest_depth(local_parent):
                local_parent = other
        if k <= EXACT_MAX_SIZE:
            exact = ExactTreedepth(local_adjacency, EXACT_BUDGET).solve(forest_depth(local_parent))
            if exact is not None:
                local_parent = exact
        return local_parent

    @staticmethod
    def insertion_forest(local_adjacency, rng):
        k = len(local_adjacency)
        order = list(range(k))
        rng.shuffle(order)
        order.sort(key=lambda v: len(local_adjacency[v]), reverse=True)
        sub = IteratedLocalSearch.__new__(IteratedLocalSearch)
        sub.adjacency_list = dict((v, local_adjacency[v]) for v in range(k))
        sub.n_nodes = k
        sub.number_of_edges_list = order
        s = sub.get_insertion_initial_solution()
        parent = [-1] * k
        for v in range(k):
            for c in s.representation[v]:
                parent[c] = v
        return parent

    def use_critical(self, s):
        return CRITICAL_PROB > 0 and random.random() < CRITICAL_PROB and self.solution_parents(s) is not None

    @staticmethod
    def critical_leaf(s):
        deepest = solution_levels(s)[-1]
        return deepest[random.randrange(0, len(deepest))]

    def critical_path(self, s, leaf=None):
        parents = self.solution_parents(s)
        x = self.critical_leaf(s) if leaf is None else leaf
        path = [x]
        while parents[x] != -1:
            x = parents[x]
            path.append(x)
        path.reverse()
        return path

    def critical_internal_node(self, s):
        path = self.critical_path(s)
        if len(path) < 3:
            return None
        return path[random.randrange(1, len(path) - 1)]

    @staticmethod
    def score(s):
        if SECONDARY_OBJECTIVE:
            return s.fitness, len(solution_levels(s)[-1])
        return s.fitness

    def save_best_so_far(self):
        best = self.best_so_far
        self.save_solution(instance_name, self.convert_to_pace_format(best), best.fitness)

    def perturb(self, s, iteration_counter, iteration_no_improvement_counter):
        current_solution = copy(s)
        additional_perturbations = int(log(
            int(1 + iteration_no_improvement_counter / self.number_of_iterations_with_no_improvement), 2))
        killer = getattr(self, 'killer', None)
        for i in range(self.minimal_perturb_intensity + additional_perturbations):
            if killer is not None and killer.exit_now:
                break
            selected_nodes, node_type = self.select_nodes(current_solution, iteration_counter)
            new_solution = self.move_node(current_solution, selected_nodes, node_type)
            additional_deprecation = additional_perturbations / 100
            if new_solution.fitness * (
                    self.perturbed_solution_deprecation_percentage - additional_deprecation) < current_solution.fitness:
                current_solution = copy(new_solution)
        return current_solution

    def solution_node_sequence(self, representation, parent):
        result = ''
        child_list = representation[parent]
        while len(child_list) > 0:
            child = child_list[-1]
            result += str(child)
            child_list = representation[child]
        return result

    def select_nodes(self, s, iteration_counter):
        if REBUILD_PROB > 0 and random.random() < REBUILD_PROB:
            node = self.get_rebuild_node(s)
            if node is not None:
                return [node], 'rebuild'
        tabu_status = True
        while tabu_status:
            node_type = None
            total = sum(node_type_selection_probability[t] for t in move_type_order)
            r = random.random() * total
            for t in move_type_order:
                w = node_type_selection_probability[t]
                if w <= 0:
                    continue
                node_type = t
                r -= w
                if r < 0:
                    break
            if node_type is None:
                node_type = 'subtree'
            if node_type == 'subtree':
                start_leaf = self.critical_leaf(s) if self.use_critical(s) else None
                selected_nodes = self.get_sub_tree_nodes(s.representation, s.fitness, s.root,
                                                         self.solution_parents(s), start_leaf)
                node_type = 'subtree'
            elif node_type == 'internal':
                critical = self.critical_internal_node(s) if self.use_critical(s) else None
                selected_nodes = [critical] if critical is not None else \
                    [self.get_internal_node(s.representation, s.root, self.solution_parents(s))]
                node_type = 'internal'
            elif node_type == 'leaf':
                selected_nodes = [self.critical_leaf(s)] if self.use_critical(s) else \
                    [self.get_leaf_node(s.representation)]
                node_type = 'leaf'
            elif node_type == 'root':
                selected_nodes = [s.root]
                node_type = 'root'
                tabu_status = False
                break
            elif node_type == 'top':
                selected_nodes = self.get_top_nodes(s)
                node_type = 'top'
            elif node_type == 'level':
                selected_nodes = self.get_longer_level_nodes(s)
                node_type = 'level'
            elif node_type == 'path':
                selected_nodes = self.critical_path(s) if self.use_critical(s) else self.get_longer_path_nodes(s)
                node_type = 'path'
            elif node_type == 'leafs':
                selected_nodes = self.get_leaf_nodes_with_non_related_parent(s.representation, s.root,
                                                                             self.solution_parents(s))
                node_type = 'leafs'
            elif node_type == 'partial_path':
                selected_nodes = self.get_partial_path_nodes(s, self.critical_path(s)) if self.use_critical(s) \
                    else self.get_partial_path_nodes(s)
                node_type = 'partial_path'
            elif node_type == 'partial_path_bottom':
                start_leaf = self.critical_leaf(s) if self.use_critical(s) else None
                selected_nodes = self.get_partial_path_from_bottom_nodes(s.representation, s.fitness, s.root,
                                                                         self.solution_parents(s), start_leaf)
                node_type = 'partial_path_bottom'
            elif node_type == 'bottom':
                selected_nodes = self.get_bottom_nodes(s)
                node_type = 'bottom'
            parents = self.solution_parents(s) if TABU_FIX else None
            for n in selected_nodes:
                if TABU_FIX:
                    p = parents[n] if parents is not None else self.find_non_root_parent_node(s.representation, n)
                    tabu_feature = str(n) + '-' + str(s.root if n in s.representation[s.root] else p)
                else:
                    tabu_feature = str(n) + '-' + str(s.root)
                tabu_status = self.is_tabu(tabu_feature, iteration_counter)
                if tabu_status:
                    break
        return selected_nodes, node_type

    @staticmethod
    def get_top_nodes(s):
        result = list()
        top_depth = random.randrange(2, int(s.fitness * top_max_limit_probability) + 1)
        for level in solution_levels(s)[:top_depth]:
            result.extend(level)
        return result

    def get_longer_level_nodes(self, s):
        result = self.get_level_nodes(s)
        max_level = len(result)
        for i in range(random.randrange(1, self.max_number_of_paths)):
            node_to_move_list = self.get_level_nodes(s)
            if len(node_to_move_list) > max_level:
                result = node_to_move_list
                max_level = len(node_to_move_list)
        return result

    @staticmethod
    def get_level_nodes(s):
        depth_level = random.randrange(2, s.fitness + 1)
        levels = solution_levels(s)
        if depth_level - 1 < len(levels):
            return list(levels[depth_level - 1])
        return list()

    @staticmethod
    def get_path_nodes(s):
        result = list()
        parent = s.root
        leaf_level_reached = False
        while not leaf_level_reached:
            result.append(parent)
            child_list = s.representation[parent]
            if len(child_list) > 0:
                child = child_list[random.randrange(0, len(child_list))]
                parent = child
            else:
                leaf_level_reached = True
        return result

    def get_longer_path_nodes(self, s):
        result = self.get_path_nodes(s)
        max_path = len(result)
        for i in range(random.randrange(1, self.max_number_of_paths)):
            node_to_move_list = self.get_path_nodes(s)
            if len(node_to_move_list) > max_path:
                result = node_to_move_list
                max_path = len(node_to_move_list)
        return result

    def get_partial_path_nodes(self, s, full_path=None):
        if full_path is not None:
            all_path_nodes_list = full_path
        else:
            all_path_nodes_list = self.get_path_nodes(s)
            max_path = len(all_path_nodes_list)
            for i in range(random.randrange(1, self.max_number_of_paths)):
                node_to_move_list = self.get_path_nodes(s)
                if len(node_to_move_list) > max_path:
                    all_path_nodes_list = node_to_move_list
                    max_path = len(node_to_move_list)
        all_path_nodes = len(all_path_nodes_list)
        partial_path_start_position = all_path_nodes - random.randrange(1, max(2, int(
            all_path_nodes * self.max_partial_path_length_percentage)))
        result = list()
        for i in range(partial_path_start_position - 1, all_path_nodes):
            result.append(all_path_nodes_list[i])
        return result

    def get_bottom_nodes(self, s):
        top_nodes = list()
        bottom_depth = random.randrange(1, max(2, int(s.fitness * bottom_depth_max_limit_probability) + 1))
        for level in solution_levels(s)[:max(0, s.fitness - bottom_depth)]:
            top_nodes.extend(level)
        result = list(set(self.number_of_edges_list) - set(top_nodes))
        return result

    @staticmethod
    def get_leaf_node(representation):
        random_start_index = random.randrange(0, len(representation))
        random_walk = random.randrange(0, int(random_walk_limit * len(representation)))
        rw_counter = 0
        node = random_start_index
        while node < len(representation):
            if len(representation[node]) == 0:
                if rw_counter == random_walk:
                    return node
                rw_counter += 1
            if node != len(representation) - 1:
                node += 1
            else:
                node = 0

    def get_leaf_nodes_with_non_related_parent(self, representation, root, parents=None):
        result = list()
        for node in range(len(representation)):
            child_list = representation[node]
            if len(child_list) == 0:
                if parents is not None:
                    parent = parents[node]
                elif node in representation[root]:
                    parent = root
                else:
                    parent = self.find_non_root_parent_node(representation, node)
                if node not in self.adjacency_list[parent]:
                    result.append(node)
        return result

    def get_internal_node(self, representation, root, parents=None):
        random_start_index = random.randrange(0, len(representation))
        random_walk = random.randrange(0, int(random_walk_limit * len(representation)))
        rw_counter = 0
        node = random_start_index
        while node < len(representation):
            if len(representation[node]) != 0 and node != root:
                if parents is not None:
                    parent = parents[node]
                elif node in representation[root]:
                    parent = root
                else:
                    parent = self.find_non_root_parent_node(representation, node)
                if node not in self.adjacency_list[parent]:
                    result = node
                    break
                if rw_counter == random_walk:
                    result = node
                    break
                rw_counter += 1
            if node != len(representation) - 1:
                node += 1
            else:
                node = 0
        return result

    def get_sub_tree_nodes(self, representation, fitness, root, parents=None, start_leaf=None):
        random_start_index = random.randrange(0, len(representation))
        random_walk = random.randrange(1, max(2, int(sub_tree_size_probability * fitness)))
        node = random_start_index
        while start_leaf is None and node < len(representation):
            if len(representation[node]) == 0:
                leaf_node = node
                break
            if node != len(representation) - 1:
                node += 1
            else:
                node = 0
        current_leaf_node = leaf_node if start_leaf is None else start_leaf
        for i in range(random_walk):
            if parents is not None:
                parent = parents[current_leaf_node]
            else:
                parent = self.find_non_root_parent_node(representation, current_leaf_node)
            if parent == root:
                break
            current_leaf_node = parent
        result = [current_leaf_node]
        result.extend(self.get_node_successors(representation, current_leaf_node))
        return result

    def get_partial_path_from_bottom_nodes(self, representation, fitness, root, parents=None, start_leaf=None):
        random_start_index = random.randrange(0, len(representation))
        random_walk = random.randrange(1, max(2, int(self.max_partial_path_length_percentage * fitness)))
        node = random_start_index
        result = list()
        while start_leaf is None and node < len(representation):
            if len(representation[node]) == 0:
                leaf_node = node
                break
            if node != len(representation) - 1:
                node += 1
            else:
                node = 0
        current_leaf_node = leaf_node if start_leaf is None else start_leaf
        result.append(current_leaf_node)
        for i in range(random_walk):
            if parents is not None:
                parent = parents[current_leaf_node]
            else:
                parent = self.find_non_root_parent_node(representation, current_leaf_node)
            if parent == root:
                break
            if current_leaf_node not in self.adjacency_list[parent]:
                break
            current_leaf_node = parent
            result.append(current_leaf_node)
        return result

    def get_node_successors(self, representation, parent):
        result = list()
        stack = list(reversed(representation[parent]))
        while stack:
            child = stack.pop()
            result.append(child)
            stack.extend(reversed(representation[child]))
        return result

    def move_node(self, s, nodes_to_move, node_type):
        alias_free = getattr(s, 'alias_free', None) is s.representation
        representation = self.copy_representation(s.representation, alias_free)
        s_parents = self.solution_parents(s)
        if node_type == 'root':
            node_to_move = nodes_to_move[0]
            current_root_child_list = s.representation[s.root]
            representation[node_to_move] = list()
            if len(current_root_child_list) == 1:
                new_root = current_root_child_list[0]
            else:
                new_root = current_root_child_list[random.randrange(0, len(current_root_child_list))]
                for n in current_root_child_list:
                    if n != new_root:
                        representation[new_root].append(n)
            self.make_placer(representation, new_root, 1).place(node_to_move)
        elif node_type == 'top':
            root_pretenders = list()
            s1 = set(nodes_to_move)
            for i in range(len(nodes_to_move) - 1, -1, -1):
                current_node = nodes_to_move[i]
                current_node_child_list = s.representation[current_node]
                s2 = set(current_node_child_list)
                if len(list(s1.intersection(s2))) == 0:
                    root_pretenders.extend(current_node_child_list)
                else:
                    break
            for n in nodes_to_move:
                representation[n] = list()
            if len(root_pretenders) == 1:
                new_root = root_pretenders[0]
            else:
                new_root = root_pretenders[random.randrange(0, len(root_pretenders))]
                for n in root_pretenders:
                    if n != new_root:
                        representation[new_root].append(n)
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        elif node_type == 'path':
            new_root_assigned = False
            parent_to_link = -1
            if len(nodes_to_move) == len(representation):
                return self.get_initial_solution()
            else:
                for n in range(len(nodes_to_move) - 1):
                    current_parent = nodes_to_move[n]
                    current_child = nodes_to_move[n + 1]
                    child_list = list(representation[current_parent])
                    representation[current_parent] = list()
                    child_list.remove(current_child)
                    if len(child_list) > 0:
                        new_parent = child_list[random.randrange(0, len(child_list))]
                        child_list.remove(new_parent)
                        representation[new_parent].extend(child_list)
                        if not new_root_assigned:
                            new_root = new_parent
                            new_root_assigned = True
                        else:
                            representation[parent_to_link].append(new_parent)
                        parent_to_link = new_parent
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        elif node_type == 'partial_path':
            if len(nodes_to_move) < 2:
                print("new initial solution")
                return self.get_initial_solution()
            new_root = s.root
            parent_to_link = nodes_to_move[0]
            representation[parent_to_link].remove(nodes_to_move[1])
            for n in range(1, len(nodes_to_move) - 1):
                current_parent = nodes_to_move[n]
                current_child = nodes_to_move[n + 1]
                child_list = list(representation[current_parent])
                representation[current_parent] = list()
                child_list.remove(current_child)
                if len(child_list) > 0:
                    new_parent = child_list[random.randrange(0, len(child_list))]
                    child_list.remove(new_parent)
                    representation[new_parent].extend(child_list)
                    representation[parent_to_link].append(new_parent)
                    parent_to_link = new_parent
            nodes_to_move.pop(0)
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        elif node_type == 'partial_path_bottom':
            new_root = s.root
            nodes_to_move.reverse()
            if s_parents is not None:
                parent_to_link = s_parents[nodes_to_move[0]]
            else:
                parent_to_link = self.find_non_root_parent_node(s.representation, nodes_to_move[0])
            if parent_to_link == -1:
                parent_to_link = new_root
            representation[parent_to_link].remove(nodes_to_move[0])
            for n in range(0, len(nodes_to_move) - 1):
                current_parent = nodes_to_move[n]
                current_child = nodes_to_move[n + 1]
                child_list = list(representation[current_parent])
                representation[current_parent] = list()
                child_list.remove(current_child)
                if len(child_list) > 0:
                    new_parent = child_list[random.randrange(0, len(child_list))]
                    child_list.remove(new_parent)
                    representation[new_parent].extend(child_list)
                    representation[parent_to_link].append(new_parent)
                    parent_to_link = new_parent
            if len(nodes_to_move) > 1:
                nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        elif node_type == 'level':
            new_root = s.root
            for node in nodes_to_move:
                if s_parents is not None:
                    current_node_parent = s_parents[node]
                else:
                    current_node_parent = self.find_non_root_parent_node(s.representation, node)
                representation[current_node_parent].remove(node)
                representation[current_node_parent].extend(representation[node])
                representation[node] = list()
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        elif node_type == 'bottom':
            new_root = s.root
            nodes_to_move_set = set(nodes_to_move)
            for node in nodes_to_move:
                if s_parents is not None:
                    current_node_parent = s_parents[node]
                else:
                    current_node_parent = self.find_non_root_parent_node(s.representation, node)
                if (current_node_parent not in nodes_to_move_set) and (node in representation[current_node_parent]):
                    representation[current_node_parent].remove(node)
            for node in nodes_to_move:
                representation[node] = list()
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        elif node_type == 'leaf':
            node_to_move = nodes_to_move[0]
            new_root = s.root
            if s_parents is not None:
                current_parent = s_parents[node_to_move]
            else:
                current_parent = self.find_non_root_parent_node(representation, node_to_move)
            representation[current_parent].remove(node_to_move)
            self.make_placer(representation, new_root, 1).place(node_to_move)
        elif node_type == 'leafs':
            new_root = s.root
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node_to_move in nodes_to_move:
                placer.remove_from_parent(node_to_move)
                placer.place(node_to_move)
        elif node_type == 'internal':
            node_to_move = nodes_to_move[0]
            new_root = s.root
            node_child_list = s.representation[node_to_move]
            root_child_list = s.representation[s.root]
            if node_to_move in root_child_list:
                parent = s.root
            else:
                if s_parents is not None:
                    parent = s_parents[node_to_move]
                else:
                    parent = self.find_non_root_parent_node(representation, node_to_move)
            representation[parent].remove(node_to_move)
            representation[parent].extend(node_child_list)
            representation[node_to_move] = list()
            self.make_placer(representation, new_root, 1).place(node_to_move)
        elif node_type == 'rebuild':
            new_root = s.root
            top = nodes_to_move[0]
            if s_parents is not None:
                parent = s_parents[top]
            else:
                parent = self.find_non_root_parent_node(representation, top)
            vertices = [top] + self.get_node_successors(representation, top)
            forest = self.decompose(vertices)
            representation[parent].remove(top)
            for v in vertices:
                representation[v] = list()
            for v in vertices:
                pv = forest[v]
                representation[parent if pv == -1 else pv].append(v)
        else:
            new_root = s.root
            parent_node = nodes_to_move[0]
            if s_parents is not None:
                parent_of_parent = s_parents[parent_node]
            else:
                parent_of_parent = self.find_non_root_parent_node(representation, parent_node)
            representation[parent_of_parent].remove(parent_node)
            for node in nodes_to_move:
                representation[node] = list()
            nodes_to_move = self.get_ordered_node_list(nodes_to_move)
            placer = self.make_placer(representation, new_root, len(nodes_to_move))
            for node in nodes_to_move:
                placer.place(node)
        levels = bfs_levels(representation, new_root)
        if REPAIR_AFTER_MOVE:
            repaired = self.repair(representation, new_root, levels)
            if repaired is not None:
                representation = repaired
                levels = bfs_levels(representation, new_root)
        fitness = len(levels)
        result = Solution(new_root, representation, fitness)
        result.levels_cache = (result.representation, levels)
        result.alias_free = result.representation
        return result

    def repair(self, representation, root, levels):
        n = len(representation)
        if sum(map(len, levels)) != n:
            return None
        adjacency_list = self.adjacency_list
        dsu = list(range(n))
        top = list(range(n))
        done = [False] * n
        new_parent = [-1] * n
        for level in reversed(levels):
            for v in level:
                done[v] = True
                rv = v
                for u in adjacency_list[v]:
                    if not done[u]:
                        continue
                    ru = u
                    while dsu[ru] != ru:
                        dsu[ru] = dsu[dsu[ru]]
                        ru = dsu[ru]
                    while dsu[rv] != rv:
                        rv = dsu[rv]
                    if ru != rv:
                        new_parent[top[ru]] = v
                        dsu[ru] = rv
                        top[rv] = v
        new_representation = [list() for i in range(n)]
        for v in range(n):
            pv = new_parent[v]
            if pv != -1:
                new_representation[pv].append(v)
            elif v != root:
                new_representation[root].append(v)
        return new_representation

    def make_placer(self, representation, root, number_of_nodes):
        if number_of_nodes >= LABELED_MIN_NODES:
            return LabeledPlacer(self, representation, root)
        return FastPlacer(self, representation, root)

    def place_node(self, representation, parent, current_node_to_link, node):
        is_internal_node = False
        node_to_link, is_internal_node = self.find_node_to_link(representation, parent, current_node_to_link, node,
                                                                is_internal_node)
        if is_internal_node:
            child_list = representation[node_to_link]
            representation[node_to_link] = list()
            representation[node_to_link].append(node)
            representation[node] = list(child_list)
        else:
            representation[node_to_link].append(node)

    def get_initial_solution(self):
        cached = getattr(self, 'initial_solution_cache', None)
        if cached is None:
            candidates = list()
            for name in initial_constructions:
                if name == 'insertion':
                    s = self.get_insertion_initial_solution()
                else:
                    s = self.get_separator_initial_solution()
                candidates.append((s.fitness, name, s))
            fitness, name, s = min(candidates, key=lambda c: c[0])
            self.initial_construction_depths = [(c[1], c[0]) for c in candidates]
            self.initial_construction_used = name
            cached = (s.root, s.representation, s.fitness)
            self.initial_solution_cache = cached
        root, representation, fitness = cached
        result = Solution(root, [list(child_list) for child_list in representation], fitness)
        result.alias_free = result.representation
        return result

    def get_separator_initial_solution(self):
        start = time.time()
        deadline = start + FLOW_TIME_SHARE * time_limit_seconds
        parent = SeparatorConstruction(self.adjacency_list, self.n_nodes, deadline, None,
                                       start + SEP_LOOKAHEAD_TIME_SHARE * time_limit_seconds).build()
        representation = [list() for i in range(self.n_nodes)]
        roots = list()
        for v in range(self.n_nodes):
            if parent[v] == -1:
                roots.append(v)
            else:
                representation[parent[v]].append(v)
        heights = [(self.calculate_fitness(representation, r), r) for r in roots]
        root = max(heights)[1]
        for h, r in heights:
            if r != root:
                representation[root].append(r)
        fitness = self.get_fitness(representation, root)
        result = Solution(root, representation, fitness)
        result.alias_free = result.representation
        return result

    def get_insertion_initial_solution(self):
        representation = list()
        for i in range(self.n_nodes):
            lst = list()
            representation.append(lst)
        root = self.number_of_edges_list[0]
        first_child = self.number_of_edges_list[1]
        representation[root].append(first_child)
        placer = LabeledPlacer(self, representation, root)
        for n in range(2, self.n_nodes, 1):
            placer.place(self.number_of_edges_list[n])
        fitness = self.get_fitness(representation, root)
        result = Solution(root, representation, fitness)
        result.alias_free = result.representation
        return result

    def find_node_to_link(self, representation, parent, current_node_to_link, node, is_internal_node):
        node_to_link = current_node_to_link
        stack = [[parent, 0, 0, None]]
        while stack:
            frame = stack[-1]
            current_parent, child_index, num_paths, previous_node_to_link = frame
            child_list = representation[current_parent]
            if child_index > 0:
                if previous_node_to_link != node_to_link:
                    num_paths += 1
                    frame[2] = num_paths
                    if num_paths == 2:
                        node_to_link = current_parent
                        is_internal_node = True
                        stack.pop()
                        continue
            if child_index < len(child_list):
                child = child_list[child_index]
                frame[1] = child_index + 1
                frame[3] = node_to_link
                if node in self.adjacency_list[child]:
                    node_to_link = child
                stack.append([child, 0, 0, None])
            else:
                stack.pop()
        return node_to_link, is_internal_node

    @staticmethod
    def find_non_root_parent_node(representation, node):
        for c in range(len(representation)):
            child_list = representation[c]
            if node in child_list:
                return c
        return -1

    @staticmethod
    def get_parent_array(representation):
        result = [-1] * len(representation)
        for c in range(len(representation)):
            for x in representation[c]:
                if result[x] != -1:
                    return None
                result[x] = c
        return result

    def solution_parents(self, s):
        cache = getattr(s, 'parent_cache', None)
        if cache is None or cache[0] is not s.representation:
            cache = (s.representation, self.get_parent_array(s.representation))
            s.parent_cache = cache
        return cache[1]

    @staticmethod
    def copy_representation(representation, alias_free=False):
        if alias_free or len(set(map(id, representation))) == len(representation):
            return list(map(list, representation))
        return deepcopy(representation)

    def is_tabu(self, key, iteration):
        if key not in self.tabu_list.keys():
            return False
        tenure = TABU_TENURE if TABU_FIX else self.tabu_list_length_probability * self.n_nodes
        if iteration - self.tabu_list[key] <= tenure:
            return True
        else:
            return False

    def create_number_of_edges_list(self):
        node_list_with_n_edges = list()
        for i in range(len(self.adjacency_list)):
            node_list_with_n_edges.append([i, len(self.adjacency_list[i])])
        node_list_with_n_edges.sort(key=itemgetter(1),
                                    reverse=self.insert_nodes_in_initial_solution_descending_order)
        current_max_n_edges = node_list_with_n_edges[0][1]
        result = list()
        current_list = list()
        for m in range(len(node_list_with_n_edges)):
            if node_list_with_n_edges[m][1] == current_max_n_edges:
                current_list.append(node_list_with_n_edges[m][0])
            else:
                random.shuffle(current_list)
                result.extend(current_list)
                current_list = list()
                current_list.append(node_list_with_n_edges[m][0])
                current_max_n_edges = node_list_with_n_edges[m][1]
        result.extend(current_list)
        return result

    def get_ordered_node_list(self, node_list):
        if self.insert_nodes_in_random_order:
            random.shuffle(node_list)
            return node_list
        node_list_with_n_edges = list()
        for node in node_list:
            node_list_with_n_edges.append([node, len(self.adjacency_list[node])])
        node_list_with_n_edges.sort(key=itemgetter(1), reverse=self.insert_nodes_in_descending_order)
        current_max_n_edges = node_list_with_n_edges[0][1]
        result = list()
        current_list = list()
        for m in range(len(node_list_with_n_edges)):
            if node_list_with_n_edges[m][1] == current_max_n_edges:
                current_list.append(node_list_with_n_edges[m][0])
            else:
                random.shuffle(current_list)
                result.extend(current_list)
                current_list = list()
                current_list.append(node_list_with_n_edges[m][0])
                current_max_n_edges = node_list_with_n_edges[m][1]
        result.extend(current_list)
        return result

    def get_fitness(self, representation, root):
        result = 1 + self.calculate_fitness(representation, root)
        return result

    def calculate_fitness(self, representation, parent):
        return len(bfs_levels(representation, parent)) - 1

    def get_adjacency_list(self, file_name):
        adjacency_list = {}
        file = open('instances/' + file_name, 'r')
        first_line = file.readline()
        while first_line.startswith('c'):
            first_line = file.readline()
        first_line = first_line.split(' ')
        total_points = int(first_line[2])
        self.n_list.append(int(first_line[2]))
        n_nodes = int(first_line[2])
        self.e_list.append(int(first_line[3]))
        n_edges = int(first_line[3])
        self.fill_adjacency_list(total_points, adjacency_list)
        file_rows = filter(None, file.read().split('\n'))
        for row in file_rows:
            if row.startswith('c'):
                continue
            element = row.split(' ')
            node1 = int(element[0]) - 1
            node2 = int(element[1]) - 1
            if node1 in adjacency_list:
                adjacency_list[node1].append(node2)
            if node2 in adjacency_list:
                adjacency_list[node2].append(node1)
        return adjacency_list, n_nodes, n_edges

    def fill_adjacency_list(self, total_points, adjacency_list):
        for i in range(total_points):
            adjacency_list[i] = []

    def convert_to_pace_format(self, s):
        result = [-1] * len(s.representation)
        result[s.root] = 0
        for i in range(len(s.representation)):
            node_list = s.representation[i]
            if len(node_list) > 0:
                for node in node_list:
                    result[node] = i + 1
        return result

    def save_solution(self, _output_file, formatted_solution, fitness):
        file_name = _output_file[0:9]
        try:
            file = open('solutions/' + file_name + '.tree', "w+")
            file.write(str(fitness) + "\n")
            for i in formatted_solution:
                file.write(str(i) + "\n")
            file.close()
        except OSError as e:
            print("Make sure that you have created a folder named 'solutions' "
                  "in the same folder where you have saved the solver ")
            print("Error message: " + e.strerror)
            exit()


if __name__ == '__main__':
    sys.setrecursionlimit(recursion_limit)
    if len(sys.argv) == 1:
        print("The input instance is not specified!")
    elif len(sys.argv) > 2:
        print("Too many arguments")
    else:
        try:
            instance_argument = sys.argv[1]
            instance_argument = instance_argument.lower()
            instance_argument = instance_argument[2:]
            if instance_argument[0:5] == 'exact':
                instance_name = instance_argument
                ils_alg = IteratedLocalSearch(instance_name)
                s = ils_alg.ils_algorithm()
                print("The tree depth for instance '" + instance_name + "' is '{0}' ".format(s.fitness),
                      "and the the corresponding solution is saved in the folder named 'solutions'.")
                formatted_solution = ils_alg.convert_to_pace_format(s)
                ils_alg.save_solution(instance_name, formatted_solution, s.fitness)
            else:
                if instance_argument == 'private':
                    start_instance_index = 2
                    end_instance_index = 200
                elif instance_argument == 'public':
                    start_instance_index = 1
                    end_instance_index = 199
                for i in range(start_instance_index, end_instance_index + 1, 2):
                    instance_name = instance_type + "_" + "{0:03}".format(i)
                    ils_alg = IteratedLocalSearch(instance_name + '.gr')
                    s = ils_alg.ils_algorithm()
                    print("The tree depth for instance '" + instance_name + ".gr' is '{0}' ".format(s.fitness),
                          "and the the corresponding solution is saved in the folder named 'solutions'.")
                    formatted_solution = ils_alg.convert_to_pace_format(s)
                    ils_alg.save_solution(instance_name, formatted_solution, s.fitness)
        except OSError as e:
            print("Instance '" + instance_name + "' not found!")
            print("Make sure that all private/public instances are placed in a folder named 'instances',",
                  "which should be located in the same folder as the solver.")
            print("Error message: " + e.strerror)
