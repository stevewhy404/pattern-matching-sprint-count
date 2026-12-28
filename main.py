import os
import sys
from collections import Counter
from itertools import accumulate, compress
from operator import getitem


class Row(list):
    __slots__ = ()
    __hash__ = object.__hash__
    __eq__ = object.__eq__


TRANS = bytes.maketrans(b"abcdefghijklmnopqrstuvwxyz", bytes(range(26)))


def has_border(p):
    # True if p can overlap itself (a proper prefix is also a suffix).
    for k in range(1, len(p)):
        if p[: len(p) - k] == p[k:]:
            return True
    return False


def count_few(distinct, text):
    """Count each pattern with C-level searches. Returns dict or None
    if a self-overlapping pattern occurs so often that the automaton
    is the better tool."""
    counts = {}
    for p in distinct:
        if len(p) == 1 or not has_border(p):
            counts[p] = text.count(p)
        else:
            # Overlapping occurrences are possible. A large
            # non-overlapping count means the find loop below would
            # iterate very many times; let the automaton handle it.
            if text.count(p) > 20000:
                return None
            total = 0
            start = text.find(p)
            while start >= 0:
                total += 1
                start = text.find(p, start + 1)
            counts[p] = total
    return counts


def count_automaton(distinct, text):
    n = len(text)

    # Short trial sample spread over the whole text: the set of
    # 5-letter stretches seen in small blocks taken throughout.
    # A long pattern whose first five letters never turn up in the
    # sample is rare, so it stands in the machine by those five
    # letters only and is verified against the text wherever they
    # are met. Frequent beginnings stay in the machine whole.
    sample = set()
    if n >= 5:
        if n <= 40000:
            sample = {text[i : i + 5] for i in range(n - 4)}
        else:
            blocks = 256
            for b in range(blocks):
                s = b * n // blocks
                blk = text[s : s + 128]
                sample.update(blk[i : i + 5] for i in range(len(blk) - 4))

    # Trie of the patterns (truncated where decided above).
    children = [{}]
    fail = [0]
    pat_node = {}
    trunc_at = {}
    for p in distinct:
        if len(p) > 5 and p[:5] not in sample:
            q = p[:5]
            truncated = True
        else:
            q = p
            truncated = False
        node = 0
        for ch in q:
            c = ch - 97
            nxt = children[node].get(c)
            if nxt is None:
                nxt = len(children)
                children[node][c] = nxt
                children.append({})
                fail.append(0)
            node = nxt
        pat_node[p] = node
        if truncated:
            trunc_at.setdefault(node, []).append(p)

    # Failure links, breadth first.
    order = []
    queue = []
    for node in children[0].values():
        fail[node] = 0
        queue.append(node)
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        order.append(node)
        for c, child in children[node].items():
            f = fail[node]
            while f and c not in children[f]:
                f = fail[f]
            fail[child] = children[f].get(c, 0)
            queue.append(child)

    # Full transition table: each state is a Row of its 26 next
    # states. A row starts as a copy of its failure state's row,
    # with its own children written over it.
    size = len(children)
    rows = [Row([None] * 26) for _ in range(size)]
    root = rows[0]
    for i in range(26):
        root[i] = root
    for c, node in children[0].items():
        root[c] = rows[node]
    for node in order:
        row = rows[node]
        row[:] = rows[fail[node]]
        for c, child in children[node].items():
            row[c] = rows[child]

    # One pass over the text, letter by letter, keeping every
    # state met; how often each was met is read off afterwards.
    coded = text.translate(TRANS)
    states = list(accumulate(coded, getitem, initial=root))
    del states[0]
    visited = Counter(states)

    counts = [0] * size
    for node in range(size):
        counts[node] = visited.get(rows[node], 0)
    # A pattern's count is the sum over the states that end with
    # it: propagate visit counts along failure links, deepest
    # states first.
    for node in reversed(order):
        counts[fail[node]] += counts[node]

    result = {}
    for p in distinct:
        result[p] = counts[pat_node[p]]

    if trunc_at:
        # A truncated pattern's five letters end at a position
        # exactly when its state is the state met there or one of
        # that state's failure ancestors. Collect, for every state,
        # the truncated patterns waiting on its failure chain.
        waiting = [None] * size
        for node in order:
            own = trunc_at.get(node)
            inherited = waiting[fail[node]]
            if own is None:
                waiting[node] = inherited
            elif inherited is None:
                waiting[node] = own
            else:
                waiting[node] = own + inherited
        flagged = {}
        for node in range(size):
            if waiting[node]:
                flagged[rows[node]] = waiting[node]
        for p_list in trunc_at.values():
            for p in p_list:
                result[p] = 0
        flag_set = flagged.keys()
        positions = compress(range(n), map(flag_set.__contains__, states))
        met = compress(states, map(flag_set.__contains__, states))
        startswith = text.startswith
        for i, state in zip(positions, met):
            start = i - 4
            for p in flagged[state]:
                if startswith(p, start):
                    result[p] += 1
    return result


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    lines = data.split(b"\n")
    p_count = int(lines[0])
    patterns = lines[1 : 1 + p_count]
    text = lines[1 + p_count]

    distinct = list(dict.fromkeys(patterns))
    result = None
    if len(distinct) <= 60:
        result = count_few(distinct, text)
    if result is None:
        result = count_automaton(distinct, text)

    out = b"\n".join(str(result[p]).encode() for p in patterns) + b"\n"
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
