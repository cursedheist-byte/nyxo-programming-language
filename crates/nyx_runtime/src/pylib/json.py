
class JSONEncoder:
    """The serialiser, with the hooks a subclass overrides."""

    def __init__(self, default=None, **kwargs):
        self.default = default
        self.kwargs = kwargs

    def default_hook(self, obj):
        if self.default is not None:
            return self.default(obj)
        raise TypeError("Object of type %s is not JSON serializable"
                        % type(obj).__name__)

    def encode(self, obj):
        # The module's own `dumps` is reached through the module object, because
        # a class body does not see the scope it was defined in.
        import json as _json
        return _json.dumps(obj, **self.kwargs)

    def __call__(self, obj):
        return self.encode(obj)


class JSONDecoder:
    """The parser, with the hook a subclass overrides."""

    def __init__(self, object_hook=None, **kwargs):
        self.object_hook = object_hook
        self.kwargs = kwargs

    def decode(self, text):
        import json as _json
        value = _json.loads(text, **self.kwargs)
        if self.object_hook is not None and isinstance(value, dict):
            return self.object_hook(value)
        return value

    def __call__(self, text):
        return self.decode(text)
