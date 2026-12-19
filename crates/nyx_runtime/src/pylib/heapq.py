"""`heapq`, the binary-heap helpers over a plain list.

A heap here is an ordinary list kept in heap order: the first item is the
smallest, and every parent is no larger than its children. The functions are
free functions over the caller's list, which is what lets a program keep its own
storage and still get heap behaviour.
"""


def _siftdown(heap, startpos, pos):
    """Move `heap[pos]` down to `startpos`, restoring heap order above it."""
    newitem = heap[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        parent = heap[parentpos]
        if newitem < parent:
            heap[pos] = parent
            pos = parentpos
            continue
        break
    heap[pos] = newitem


def _siftup(heap, pos):
    """Move `heap[pos]` up, restoring heap order below it."""
    endpos = len(heap)
    startpos = pos
    newitem = heap[pos]
    childpos = 2 * pos + 1
    while childpos < endpos:
        rightpos = childpos + 1
        if rightpos < endpos and not heap[childpos] < heap[rightpos]:
            childpos = rightpos
        heap[pos] = heap[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    heap[pos] = newitem
    _siftdown(heap, startpos, pos)


def heappush(heap, item):
    """Push `item`, keeping `heap` a heap."""
    heap.append(item)
    _siftdown(heap, 0, len(heap) - 1)


def heappop(heap):
    """Pop and return the smallest item."""
    lastelt = heap.pop()
    if heap:
        returnitem = heap[0]
        heap[0] = lastelt
        _siftup(heap, 0)
        return returnitem
    return lastelt


def heapify(x):
    """Turn the list `x` into a heap in place."""
    n = len(x)
    for i in reversed(range(n // 2)):
        _siftup(x, i)


def heapreplace(heap, item):
    """Pop the smallest item and push `item`, which is one operation."""
    returnitem = heap[0]
    heap[0] = item
    _siftup(heap, 0)
    return returnitem


def heappushpop(heap, item):
    """Push `item`, then pop the smallest, in that order."""
    if heap and heap[0] < item:
        item, heap[0] = heap[0], item
        _siftup(heap, 0)
    return item


def nsmallest(n, iterable, key=None):
    """The `n` smallest items, sorted."""
    items = list(iterable)
    if key is None:
        items.sort()
        return items[:n]
    items.sort(key=key)
    return items[:n]


def nlargest(n, iterable, key=None):
    """The `n` largest items, largest first."""
    items = list(iterable)
    if key is None:
        items.sort(reverse=True)
        return items[:n]
    items.sort(key=key, reverse=True)
    return items[:n]


def merge(*iterables, key=None):
    """Every input merged into one sorted stream."""
    items = []
    for seq in iterables:
        items.extend(list(seq))
    if key is None:
        items.sort()
    else:
        items.sort(key=key)
    return items
