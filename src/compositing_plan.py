"""Deterministic quota-balanced scene scheduling and diversity optimisation."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import random


def combos(items):
    items = sorted(items)
    return {k: list(combinations(items, k)) for k in range(2, min(6, len(items)) + 1)}


def delta(counter, removed, added):
    changes = Counter(added)
    changes.subtract(removed)
    return sum(2 * counter[key] * change + change * change
               for key, change in changes.items() if change)


def quotas(items, total, rng):
    if not items:
        raise ValueError('Asset category is empty')
    items = list(items)
    rng.shuffle(items)
    q, remainder = divmod(total, len(items))
    return {item: q + (i < remainder) for i, item in enumerate(items)}


def balanced_sequence(items, total, rng):
    counts = quotas(items, total, rng)
    result = [item for item, n in counts.items() for _ in range(n)]
    rng.shuffle(result)
    return result


def background_sequences(ids, each, rng):
    counts = quotas(ids, 2 * each, rng)
    left = {key: n // 2 for key, n in counts.items()}
    odd = [key for key, n in counts.items() if n % 2]
    rng.shuffle(odd)
    for key in odd[:each - sum(left.values())]:
        left[key] += 1
    result = []
    for class_id in (0, 1):
        seq = [key for key, n in counts.items()
               for _ in range(left[key] if class_id == 0 else n - left[key])]
        rng.shuffle(seq)
        result.append(seq)
    return result


def frequency_summary(assets, scenes):
    target_counts = Counter(scene['target_id'] for scene in scenes)
    background_counts = Counter(scene['background_id'] for scene in scenes)
    by_class = Counter((scene['background_id'], scene['class_id']) for scene in scenes)
    return {
        'target_frequencies': {row['id']: target_counts[row['id']] for row in assets
                               if row['kind'] in ('firearm', 'cold_weapon')},
        'background_frequencies': {row['id']: background_counts[row['id']] for row in assets
                                   if row['kind'] == 'background'},
        'background_class_frequencies': {row['id']: {'firearm': by_class[(row['id'], 0)],
                                                    'cold_weapon': by_class[(row['id'], 1)]}
                                         for row in assets if row['kind'] == 'background'},
    }


class Bag:
    def __init__(self):
        self.items = []
        self.index = {}

    def add(self, value):
        self.index[value] = len(self.items)
        self.items.append(value)

    def remove(self, value):
        index = self.index.pop(value)
        last = self.items.pop()
        if index < len(self.items):
            self.items[index] = last
            self.index[last] = index

    def candidates(self, excluded, rng):
        if len(self.items) <= 64:
            return [x for x in self.items if x not in excluded]
        # A small deterministic sample is enough for candidate comparison.
        return [x for x in rng.sample(self.items, 40) if x not in excluded][:32]


def make_plan(assets, count, seed, swaps=30000):
    if count <= 0 or count % 4:
        raise ValueError('count must be a positive multiple of 4 for exact class and object-count balance')
    rng = random.Random(seed)
    by_kind = defaultdict(list)
    for asset in assets:
        by_kind[asset['kind']].append(asset['id'])
    for ids in by_kind.values():
        ids.sort()
    if len(by_kind['negatives']) < 6:
        raise ValueError('At least six distinct ordinary objects are required')
    half = count // 2
    background = background_sequences(by_kind['background'], half, rng)
    targets = [balanced_sequence(by_kind[k], half, rng) for k in ('firearm', 'cold_weapon')]
    classes = [0] * half + [1] * half
    rng.shuffle(classes)
    class_index = [0, 0]
    sizes = {0: [5] * (half // 2) + [6] * (half // 2),
             1: [5] * (half // 2) + [6] * (half // 2)}
    for size in sizes.values():
        rng.shuffle(size)
    remaining = quotas(by_kind['negatives'], count * 11 // 2, rng)
    buckets = defaultdict(Bag)
    for item, n in remaining.items():
        if n:
            buckets[n].add(item)
    counters = {k: Counter() for k in range(2, 7)}
    scenes = []
    for index, cls in enumerate(classes):
        ci = class_index[cls]
        size = sizes[cls][ci]
        selected = []
        for _ in range(size):
            top = max((n for n, bag in buckets.items()
                       if len(bag.items) > sum(x in bag.index for x in selected)), default=0)
            if not top:
                raise ValueError('Cannot satisfy quotas without repeating an object in a scene')
            # Highest quota first avoids stranding high-frequency objects at the end.
            options = buckets[top].candidates(set(selected), rng)
            def cost(item):
                return tuple(sum(2 * counters[k][tuple(sorted(group + (item,)))] + 1
                                 for group in combinations(selected, k - 1))
                             for k in range(2, 7))
            scores = [(cost(item), rng.random(), item) for item in options]
            item = min(scores)[2]
            buckets[top].remove(item)
            remaining[item] -= 1
            if remaining[item]:
                buckets[top - 1].add(item)
            selected.append(item)
        for k, entries in combos(selected).items():
            counters[k].update(entries)
        scenes.append({'id': f'{index:06d}', 'class_id': cls, 'background_id': background[cls][ci],
                       'target_id': targets[cls][ci], 'negative_ids': selected})
        class_index[cls] += 1
    before = {str(k): sum(v * v for v in counters[k].values()) for k in counters}
    # First remove repeated complete sets whenever a quota-preserving single
    # exchange can do so. The search is exhaustive if any repeats remain.
    full = Counter(tuple(sorted(s['negative_ids'])) for s in scenes)
    full_repairs = 0
    while any(n > 1 for n in full.values()):
        repair = None
        for i, first in enumerate(scenes):
            a = first['negative_ids']
            ka = tuple(sorted(a))
            if full[ka] < 2:
                continue
            for j, second in enumerate(scenes):
                if i == j:
                    continue
                b = second['negative_ids']
                kb = tuple(sorted(b))
                for ia, va in enumerate(a):
                    if va in b:
                        continue
                    for ib, vb in enumerate(b):
                        if vb in a:
                            continue
                        na, nb = a.copy(), b.copy()
                        na[ia], nb[ib] = vb, va
                        nka, nkb = tuple(sorted(na)), tuple(sorted(nb))
                        changes = Counter((nka, nkb))
                        changes.subtract((ka, kb))
                        difference = sum(max(0, full[k] + d - 1) - max(0, full[k] - 1)
                                         for k, d in changes.items())
                        if difference < 0:
                            repair = (i,j,na,nb,ka,kb,nka,nkb)
                            break
                    if repair:
                        break
                if repair:
                    break
            if repair:
                break
        if not repair:
            break
        i,j,na,nb,ka,kb,nka,nkb = repair
        old_a, old_b = combos(scenes[i]['negative_ids']), combos(scenes[j]['negative_ids'])
        new_a, new_b = combos(na), combos(nb)
        for k in range(2, 7):
            counters[k].subtract(old_a.get(k, []) + old_b.get(k, []))
            counters[k].update(new_a.get(k, []) + new_b.get(k, []))
        full.subtract((ka,kb))
        full.update((nka,nkb))
        scenes[i]['negative_ids'], scenes[j]['negative_ids'] = na, nb
        full_repairs += 1
    accepted = 0
    # If every pair is unique, every larger combination is also unique and all
    # sum-of-squares objectives have reached their absolute lower bound.
    attempts = swaps if any(n > 1 for n in counters[2].values()) else 0
    for _ in range(attempts):
        i, j = rng.sample(range(count), 2)
        a, b = scenes[i]['negative_ids'], scenes[j]['negative_ids']
        ia, ib = rng.randrange(len(a)), rng.randrange(len(b))
        if a[ia] in b or b[ib] in a:
            continue
        new_a, new_b = a.copy(), b.copy()
        new_a[ia], new_b[ib] = b[ib], a[ia]
        ka,kb = tuple(sorted(a)),tuple(sorted(b))
        nka,nkb = tuple(sorted(new_a)),tuple(sorted(new_b))
        full_changes = Counter((nka,nkb))
        full_changes.subtract((ka,kb))
        if sum(max(0, full[k]+d-1)-max(0, full[k]-1) for k,d in full_changes.items()) > 0:
            continue
        old_a, old_b = combos(a), combos(b)
        next_a, next_b = combos(new_a), combos(new_b)
        ds = tuple(delta(counters[k], old_a.get(k, []) + old_b.get(k, []),
                         next_a.get(k, []) + next_b.get(k, [])) for k in range(2, 7))
        if ds >= (0, 0, 0, 0, 0):
            continue
        for k in range(2, 7):
            counters[k].subtract(old_a.get(k, []) + old_b.get(k, []))
            counters[k].update(next_a.get(k, []) + next_b.get(k, []))
        scenes[i]['negative_ids'], scenes[j]['negative_ids'] = new_a, new_b
        full.subtract((ka,kb))
        full.update((nka,nkb))
        accepted += 1
    frequency = Counter(item for scene in scenes for item in scene['negative_ids'])
    frequency = {item: frequency[item] for item in by_kind['negatives']}
    repeats = {}
    for k in range(2, 7):
        positive = [n for n in counters[k].values() if n > 0]
        repeats[str(k)] = {'frequency_distribution': dict(sorted(Counter(positive).items())),
                           'repeated_combinations': sum(n > 1 for n in positive),
                           'extra_occurrences': sum(n - 1 for n in positive),
                           'sum_squares': sum(n * n for n in positive)}
    full = Counter(tuple(sorted(s['negative_ids'])) for s in scenes)
    report = {'negative_frequencies': frequency, 'combination_repeats': repeats,
              'initial_sum_squares': before, 'swap_attempts': attempts, 'accepted_swaps': accepted,
              'full_set_repairs': full_repairs,
              'repeated_full_sets': sum(n - 1 for n in full.values() if n > 1),
              'full_set_note': 'Remaining repeats have no single quota-preserving exchange that reduces their number; global impossibility is not claimed.'}
    report.update(frequency_summary(assets, scenes))
    return scenes, report


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows), encoding='utf-8')
