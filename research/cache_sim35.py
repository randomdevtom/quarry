# Expert-cache policy simulator for a routing trace written by QUARRY_ROUTE_TRACE=file
# (one line per layer visit: "layer e0 e1 ..."). Prints the hit rate of several eviction
# policies at a few cache sizes, slots counted in experts (all experts treated as one size).
#   python3 cache_sim35.py route.txt [slots ...]
import sys, collections, heapq

trace = []
for line in open(sys.argv[1]):
    p = line.split()
    if len(p) < 2: continue
    l = int(p[0])
    trace.append([(l << 16) | int(e) for e in p[1:]])
flat = [k for v in trace for k in v]
uniq = len(set(flat))
sizes = [int(x) for x in sys.argv[2:]] or [1500, 2500, 3900, 5000]
warm = len(flat) // 5   # the first 20% only warm the cache

def run(cap, policy):
    hits = miss = 0
    if policy == 'belady':
        nxt = {}; future = [0] * len(flat)
        for i in range(len(flat) - 1, -1, -1):
            future[i] = nxt.get(flat[i], 1 << 40); nxt[flat[i]] = i
        cache = {}; heap = []
        for i, k in enumerate(flat):
            if k in cache:
                if i >= warm: hits += 1
            else:
                if i >= warm: miss += 1
                if len(cache) >= cap:
                    while True:
                        f, kk = heapq.heappop(heap); f = -f
                        if kk in cache and cache[kk] == f: del cache[kk]; break
            cache[k] = future[i]; heapq.heappush(heap, (-future[i], k))
        return hits / (hits + miss)
    if policy == 'lru':
        cache = collections.OrderedDict()
        for i, k in enumerate(flat):
            if k in cache:
                cache.move_to_end(k); hits += i >= warm
            else:
                miss += i >= warm
                if len(cache) >= cap: cache.popitem(last=False)
                cache[k] = 1
        return hits / (hits + miss)
    if policy.startswith('lfu'):   # frequency with exponential decay per token (half-life H tokens)
        H = float(policy[3:] or 1e9)
        decay = 0.5 ** (1 / H)
        score = collections.defaultdict(float); stamp = {}
        cache = set(); heap = []
        t = 0
        for i, k in enumerate(flat):
            if i and (k >> 16) == 0 and (flat[i - 1] >> 16) != 0: t += 1
            # scores stored in "time-0 units": s * decay^-t, so no global rescale is needed
            sc = score[k] * 1 + decay ** (-t)
            score[k] = sc
            if k in cache:
                hits += i >= warm
            else:
                miss += i >= warm
                if len(cache) >= cap:
                    while True:
                        s0, kk = heapq.heappop(heap)
                        if kk in cache and score[kk] == s0: cache.discard(kk); break
                cache.add(k)
            heapq.heappush(heap, (sc, k))
        return hits / (hits + miss)
    if policy == 'arc':
        T1, T2, B1, B2 = (collections.OrderedDict() for _ in range(4)); p = 0
        for i, k in enumerate(flat):
            if k in T1 or k in T2:
                hits += i >= warm
                (T1 if k in T1 else T2).pop(k); T2[k] = 1; continue
            miss += i >= warm
            if k in B1:
                p = min(cap, p + max(1, len(B2) // max(1, len(B1)))); B1.pop(k); rep = True
            elif k in B2:
                p = max(0, p - max(1, len(B1) // max(1, len(B2)))); B2.pop(k); rep = True
            else: rep = False
            if len(T1) + len(T2) >= cap:
                if T1 and (len(T1) > p or (k in B2 and len(T1) == p)):
                    o, _ = T1.popitem(last=False); B1[o] = 1
                else:
                    o, _ = T2.popitem(last=False); B2[o] = 1
            if len(B1) > cap: B1.popitem(last=False)
            if len(B2) > cap: B2.popitem(last=False)
            (T2 if rep else T1)[k] = 1
        return hits / (hits + miss)

print(f"{len(trace)} layer visits, {len(flat)} expert uses, {uniq} distinct experts")
pols = ['lru', 'lfu', 'lfu200', 'lfu50', 'arc', 'belady']
print(f"{'slots':>6} " + ' '.join(f"{p:>8}" for p in pols))
for cap in sizes:
    print(f"{cap:>6} " + ' '.join(f"{run(cap, p):>8.1%}" for p in pols), flush=True)
