
class Error(Exception):
    pass


class _Empty:
    pass


# These are immutable, so a copy of one is the one.
_ATOMIC = (int, float, bool, str, bytes, type(None))


def _deep(item, memo):
    if isinstance(item, _ATOMIC):
        return item
    key = id(item)
    if key in memo:
        return memo[key]
    if isinstance(item, list):
        out = []
        memo[key] = out
        for x in item:
            out.append(_deep(x, memo))
        return out
    if isinstance(item, dict):
        out = {}
        memo[key] = out
        for k, v in item.items():
            out[_deep(k, memo)] = _deep(v, memo)
        return out
    if isinstance(item, tuple):
        out = tuple(_deep(x, memo) for x in item)
        memo[key] = out
        return out
    if isinstance(item, set):
        out = set()
        memo[key] = out
        for x in item:
            out.add(_deep(x, memo))
        return out
    if hasattr(item, "__deepcopy__"):
        return item.__deepcopy__(memo)
    # The copy is made without calling `__init__`, because a class being
    # copied is often one whose constructor needs arguments that are no
    # longer available.
    out = object.__new__(type(item))
    memo[key] = out
    if hasattr(item, "__dict__"):
        for k, v in item.__dict__.items():
            setattr(out, k, _deep(v, memo))
    return out


def _shallow(item):
    if isinstance(item, _ATOMIC):
        return item
    if isinstance(item, list):
        return item[:]
    if isinstance(item, dict):
        return item.copy()
    if isinstance(item, set):
        return set(item)
    if isinstance(item, tuple):
        return item
    if hasattr(item, "__copy__"):
        return item.__copy__()
    out = object.__new__(type(item))
    if hasattr(item, "__dict__"):
        for k, v in item.__dict__.items():
            setattr(out, k, v)
    return out


def copy(x):
    return _shallow(x)


def deepcopy(x, memo=None):
    if memo is None:
        memo = {}
    return _deep(x, memo)
