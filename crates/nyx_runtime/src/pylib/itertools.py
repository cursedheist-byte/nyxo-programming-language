
def zip_longest(*iterables, fillvalue=None):
    """Zip the inputs, stopping only when the longest is exhausted."""
    iterators = [iter(it) for it in iterables]
    remaining = len(iterators)
    if remaining == 0:
        return
    while True:
        values = []
        exhausted = 0
        for it in iterators:
            try:
                values.append(next(it))
            except StopIteration:
                values.append(fillvalue)
                exhausted += 1
        if exhausted == remaining:
            return
        yield tuple(values)
