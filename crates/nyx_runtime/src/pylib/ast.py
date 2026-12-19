"""The NYXO abstract syntax tree.

`parse` returns a `Module` whose nodes are instances of the classes below. Each
class declares `_fields` in the order CPython uses, so an attribute walk written
against CPython's `ast` finds the same names, and every node carries `lineno`,
`col_offset`, `end_lineno` and `end_col_offset`.

`col_offset` is a 0-based UTF-8 byte offset, as CPython defines it, rather than
the 1-based character column the rest of this interpreter reports.
"""


class AST:
    """Base of every node, carrying only the position attributes."""

    _fields = ()
    _attributes = ("lineno", "col_offset", "end_lineno", "end_col_offset")


class mod(AST):
    _fields = ()


class stmt(AST):
    _fields = ()


class expr(AST):
    _fields = ()


class expr_context(AST):
    _fields = ()


class boolop(AST):
    _fields = ()


class operator(AST):
    _fields = ()


class unaryop(AST):
    _fields = ()


class cmpop(AST):
    _fields = ()


class comprehension(AST):
    _fields = ("target", "iter", "ifs", "is_async")
    _attributes = ()


class excepthandler(AST):
    _fields = ()


class arguments(AST):
    _fields = (
        "posonlyargs",
        "args",
        "vararg",
        "kwonlyargs",
        "kw_defaults",
        "kwarg",
        "defaults",
    )
    _attributes = ()


class arg(AST):
    _fields = ("arg", "annotation", "type_comment")


class keyword(AST):
    _fields = ("arg", "value")


class alias(AST):
    _fields = ("name", "asname")


class withitem(AST):
    _fields = ("context_expr", "optional_vars")
    _attributes = ()


class match_case(AST):
    _fields = ("pattern", "guard", "body")
    _attributes = ()


class pattern(AST):
    _fields = ()


class type_param(AST):
    _fields = ()


class type_ignore(AST):
    _fields = ()


# -- module -----------------------------------------------------------------


class Module(mod):
    _fields = ("body", "type_ignores")


class Interactive(mod):
    _fields = ("body",)


class Expression(mod):
    _fields = ("body",)


class FunctionType(mod):
    _fields = ("argtypes", "returns")


# -- statements -------------------------------------------------------------


class FunctionDef(stmt):
    _fields = (
        "name",
        "args",
        "body",
        "decorator_list",
        "returns",
        "type_comment",
        "type_params",
    )


class AsyncFunctionDef(stmt):
    _fields = (
        "name",
        "args",
        "body",
        "decorator_list",
        "returns",
        "type_comment",
        "type_params",
    )


class ClassDef(stmt):
    _fields = ("name", "bases", "keywords", "body", "decorator_list", "type_params")


class Return(stmt):
    _fields = ("value",)


class Delete(stmt):
    _fields = ("targets",)


class Assign(stmt):
    _fields = ("targets", "value")


class AugAssign(stmt):
    _fields = ("target", "op", "value")


class AnnAssign(stmt):
    _fields = ("target", "annotation", "value", "simple")


class For(stmt):
    _fields = ("target", "iter", "body", "orelse", "type_comment")


class AsyncFor(stmt):
    _fields = ("target", "iter", "body", "orelse", "type_comment")


class While(stmt):
    _fields = ("test", "body", "orelse")


class If(stmt):
    _fields = ("test", "body", "orelse")


class With(stmt):
    _fields = ("items", "body", "type_comment")


class AsyncWith(stmt):
    _fields = ("items", "body", "type_comment")


class Match(stmt):
    _fields = ("subject", "cases")


class Raise(stmt):
    _fields = ("exc", "cause")


class Try(stmt):
    _fields = ("body", "handlers", "orelse", "finalbody")


class TryStar(stmt):
    _fields = ("body", "handlers", "orelse", "finalbody")


class Assert(stmt):
    _fields = ("test", "msg")


class Import(stmt):
    _fields = ("names",)


class ImportFrom(stmt):
    _fields = ("module", "names", "level")


class Global(stmt):
    _fields = ("names",)


class Nonlocal(stmt):
    _fields = ("names",)


class Expr(stmt):
    _fields = ("value",)


class Pass(stmt):
    _fields = ()


class Break(stmt):
    _fields = ()


class Continue(stmt):
    _fields = ()


class TypeAlias(stmt):
    _fields = ("name", "type_params", "value")


class Train(stmt):
    """A NYXO extension: `train model with config` (spec `01` section 5.4)."""

    _fields = ("model", "config")


# -- expressions ------------------------------------------------------------


class BoolOp(expr):
    _fields = ("op", "values")


class NamedExpr(expr):
    _fields = ("target", "value")


class BinOp(expr):
    _fields = ("left", "op", "right")


class UnaryOp(expr):
    _fields = ("op", "operand")


class Lambda(expr):
    _fields = ("args", "body")


class IfExp(expr):
    _fields = ("test", "body", "orelse")


class Dict(expr):
    _fields = ("keys", "values")


class Set(expr):
    _fields = ("elts",)


class ListComp(expr):
    _fields = ("elt", "generators")


class SetComp(expr):
    _fields = ("elt", "generators")


class DictComp(expr):
    _fields = ("key", "value", "generators")


class GeneratorExp(expr):
    _fields = ("elt", "generators")


class Await(expr):
    _fields = ("value",)


class Yield(expr):
    _fields = ("value",)


class YieldFrom(expr):
    _fields = ("value",)


class Compare(expr):
    _fields = ("left", "ops", "comparators")


class Call(expr):
    _fields = ("func", "args", "keywords")


class FormattedValue(expr):
    _fields = ("value", "conversion", "format_spec")


class JoinedStr(expr):
    _fields = ("values",)


class Constant(expr):
    _fields = ("value", "kind")


class Attribute(expr):
    _fields = ("value", "attr", "ctx")


class Subscript(expr):
    _fields = ("value", "slice", "ctx")


class Starred(expr):
    _fields = ("value", "ctx")


class Name(expr):
    _fields = ("id", "ctx")


class List(expr):
    _fields = ("elts", "ctx")


class Tuple(expr):
    _fields = ("elts", "ctx")


class Slice(expr):
    _fields = ("lower", "upper", "step")


# -- expression contexts ----------------------------------------------------


class Load(expr_context):
    _fields = ()


class Store(expr_context):
    _fields = ()


class Del(expr_context):
    _fields = ()


# -- operator nodes ---------------------------------------------------------


class And(boolop):
    _fields = ()


class Or(boolop):
    _fields = ()


class Add(operator):
    _fields = ()


class Sub(operator):
    _fields = ()


class Mult(operator):
    _fields = ()


class MatMult(operator):
    _fields = ()


class Div(operator):
    _fields = ()


class Mod(operator):
    _fields = ()


class Pow(operator):
    _fields = ()


class LShift(operator):
    _fields = ()


class RShift(operator):
    _fields = ()


class BitOr(operator):
    _fields = ()


class BitXor(operator):
    _fields = ()


class BitAnd(operator):
    _fields = ()


class FloorDiv(operator):
    _fields = ()


class Invert(unaryop):
    _fields = ()


class Not(unaryop):
    _fields = ()


class UAdd(unaryop):
    _fields = ()


class USub(unaryop):
    _fields = ()


class Eq(cmpop):
    _fields = ()


class NotEq(cmpop):
    _fields = ()


class Lt(cmpop):
    _fields = ()


class LtE(cmpop):
    _fields = ()


class Gt(cmpop):
    _fields = ()


class GtE(cmpop):
    _fields = ()


class Is(cmpop):
    _fields = ()


class IsNot(cmpop):
    _fields = ()


class In(cmpop):
    _fields = ()


class NotIn(cmpop):
    _fields = ()


# -- statements' helper nodes -----------------------------------------------


class ExceptHandler(excepthandler):
    _fields = ("type", "name", "body")


class ExceptHandlerStar(excepthandler):
    _fields = ("type", "name", "body")


class TypeIgnore(type_ignore):
    _fields = ("lineno", "tag")


# -- patterns ---------------------------------------------------------------


class MatchValue(pattern):
    _fields = ("value",)


class MatchSingleton(pattern):
    _fields = ("value",)


class MatchSequence(pattern):
    _fields = ("patterns",)


class MatchMapping(pattern):
    _fields = ("keys", "patterns", "rest")


class MatchClass(pattern):
    _fields = ("cls", "patterns", "kwd_attrs", "kwd_patterns")


class MatchStar(pattern):
    _fields = ("name",)


class MatchAs(pattern):
    _fields = ("pattern", "name")


class MatchOr(pattern):
    _fields = ("patterns",)


# -- PEP 695 type parameters ------------------------------------------------


class TypeVar(type_param):
    _fields = ("name", "bound", "default_value")


class ParamSpec(type_param):
    _fields = ("name", "default_value")


class TypeVarTuple(type_param):
    _fields = ("name", "default_value")


# The node classes by the name the bridge tags them with, so building a node is
# a lookup and an attribute fill rather than a chain of `if`s.
_CLASSES = {}


def _declare(name, cls):
    _CLASSES[name] = cls


_declare("AST", AST)
_declare("Module", Module)
_declare("Interactive", Interactive)
_declare("Expression", Expression)
_declare("FunctionType", FunctionType)
_declare("FunctionDef", FunctionDef)
_declare("AsyncFunctionDef", AsyncFunctionDef)
_declare("ClassDef", ClassDef)
_declare("Return", Return)
_declare("Delete", Delete)
_declare("Assign", Assign)
_declare("AugAssign", AugAssign)
_declare("AnnAssign", AnnAssign)
_declare("For", For)
_declare("AsyncFor", AsyncFor)
_declare("While", While)
_declare("If", If)
_declare("With", With)
_declare("AsyncWith", AsyncWith)
_declare("Match", Match)
_declare("Raise", Raise)
_declare("Try", Try)
_declare("TryStar", TryStar)
_declare("Assert", Assert)
_declare("Import", Import)
_declare("ImportFrom", ImportFrom)
_declare("Global", Global)
_declare("Nonlocal", Nonlocal)
_declare("Expr", Expr)
_declare("Pass", Pass)
_declare("Break", Break)
_declare("Continue", Continue)
_declare("TypeAlias", TypeAlias)
_declare("Train", Train)
_declare("BoolOp", BoolOp)
_declare("NamedExpr", NamedExpr)
_declare("BinOp", BinOp)
_declare("UnaryOp", UnaryOp)
_declare("Lambda", Lambda)
_declare("IfExp", IfExp)
_declare("Dict", Dict)
_declare("Set", Set)
_declare("ListComp", ListComp)
_declare("SetComp", SetComp)
_declare("DictComp", DictComp)
_declare("GeneratorExp", GeneratorExp)
_declare("Await", Await)
_declare("Yield", Yield)
_declare("YieldFrom", YieldFrom)
_declare("Compare", Compare)
_declare("Call", Call)
_declare("FormattedValue", FormattedValue)
_declare("JoinedStr", JoinedStr)
_declare("Constant", Constant)
_declare("Attribute", Attribute)
_declare("Subscript", Subscript)
_declare("Starred", Starred)
_declare("Name", Name)
_declare("List", List)
_declare("Tuple", Tuple)
_declare("Slice", Slice)
_declare("Load", Load)
_declare("Store", Store)
_declare("Del", Del)
_declare("And", And)
_declare("Or", Or)
_declare("Add", Add)
_declare("Sub", Sub)
_declare("Mult", Mult)
_declare("MatMult", MatMult)
_declare("Div", Div)
_declare("Mod", Mod)
_declare("Pow", Pow)
_declare("LShift", LShift)
_declare("RShift", RShift)
_declare("BitOr", BitOr)
_declare("BitXor", BitXor)
_declare("BitAnd", BitAnd)
_declare("FloorDiv", FloorDiv)
_declare("Invert", Invert)
_declare("Not", Not)
_declare("UAdd", UAdd)
_declare("USub", USub)
_declare("Eq", Eq)
_declare("NotEq", NotEq)
_declare("Lt", Lt)
_declare("LtE", LtE)
_declare("Gt", Gt)
_declare("GtE", GtE)
_declare("Is", Is)
_declare("IsNot", IsNot)
_declare("In", In)
_declare("NotIn", NotIn)
_declare("ExceptHandler", ExceptHandler)
_declare("ExceptHandlerStar", ExceptHandlerStar)
_declare("TypeIgnore", TypeIgnore)
_declare("MatchValue", MatchValue)
_declare("MatchSingleton", MatchSingleton)
_declare("MatchSequence", MatchSequence)
_declare("MatchMapping", MatchMapping)
_declare("MatchClass", MatchClass)
_declare("MatchStar", MatchStar)
_declare("MatchAs", MatchAs)
_declare("MatchOr", MatchOr)
_declare("TypeVar", TypeVar)
_declare("ParamSpec", ParamSpec)
_declare("TypeVarTuple", TypeVarTuple)
_declare("comprehension", comprehension)
_declare("arguments", arguments)
_declare("arg", arg)
_declare("keyword", keyword)
_declare("alias", alias)
_declare("withitem", withitem)
_declare("match_case", match_case)


def _node(tag, values):
    """One node instance: `values` is a list of `(name, value)` pairs."""
    cls = _CLASSES[tag]
    node = cls()
    for pair in values:
        setattr(node, pair[0], pair[1])
    return node


_OPERATOR_TAGS = ("operator", "unaryop", "cmpop", "boolop")


def _build(spec):
    """Turn one bridge dict into a node, recursively."""
    if isinstance(spec, list):
        return [_build(item) for item in spec]
    if isinstance(spec, dict):
        tag = "AST"
        if "_type" in spec:
            tag = spec["_type"]
        values = []
        for key in spec:
            if key != "_type":
                values.append((key, _build(spec[key])))
        if tag in _OPERATOR_TAGS:
            # The bridge names the operator instead of nesting a node, so the
            # real operator class is built here.
            name = "AST"
            kept = []
            for pair in values:
                if pair[0] == "_op":
                    name = pair[1]
                else:
                    kept.append(pair)
            return _node(name, kept)
        return _node(tag, values)
    return spec


def parse(source, filename="<unknown>", mode="exec"):
    """Parse source into an `AST` object.

    Only a whole file has a tree in this front end, so `mode="eval"` wraps the
    single expression a caller asked for, and `mode="single"` wraps the body.
    """
    if not isinstance(source, str):
        raise TypeError("compile() arg 1 must be a string, bytes or AST object")
    spec = __parse_ast__(source, filename)
    if isinstance(spec, dict):
        if "_error" in spec:
            raise SyntaxError(
                spec["_error"], (filename, spec["lineno"], spec["offset"], spec["text"])
            )
    tree = _build(spec)
    if mode == "eval":
        if len(tree.body) != 1:
            raise SyntaxError("invalid syntax", (filename, 1, 1, ""))
        first = tree.body[0]
        if type(first).__name__ != "Expr":
            raise SyntaxError("invalid syntax", (filename, 1, 1, ""))
        wrapped = Expression()
        wrapped.body = first.value
        copy_location(wrapped, first.value)
        return wrapped
    if mode == "single":
        wrapped = Interactive()
        wrapped.body = tree.body
        return wrapped
    return tree


def iter_fields(node):
    """Yield `(name, value)` for each field the node actually carries."""
    for name in node._fields:
        try:
            yield name, getattr(node, name)
        except AttributeError:
            continue


def iter_child_nodes(node):
    """Yield the direct children of `node`, in field order."""
    for name, field in iter_fields(node):
        if isinstance(field, list):
            for item in field:
                if isinstance(item, AST):
                    yield item
        elif isinstance(field, AST):
            yield field


def walk(node):
    """Yield `node` and every descendant, breadth first."""
    todo = [node]
    while todo:
        current = todo.pop(0)
        yield current
        todo.extend(iter_child_nodes(current))


class NodeVisitor:
    """Dispatch to a `visit_<class name>` method, falling back to `generic_visit`."""

    def visit(self, node):
        method = "visit_" + type(node).__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)

    def generic_visit(self, node):
        for child in iter_child_nodes(node):
            self.visit(child)


class NodeTransformer(NodeVisitor):
    """Like `NodeVisitor`, but a `visit` result replaces the node."""

    def generic_visit(self, node):
        for name, field in iter_fields(node):
            if isinstance(field, list):
                new = []
                for item in field:
                    if isinstance(item, AST):
                        item = self.visit(item)
                        if item is None:
                            continue
                        if isinstance(item, list):
                            new.extend(item)
                            continue
                    new.append(item)
                setattr(node, name, new)
            elif isinstance(field, AST):
                new_node = self.visit(field)
                if new_node is None:
                    remover = "no"
                else:
                    setattr(node, name, new_node)
        return node


def dump(node, annotate_fields=True, include_attributes=False, indent=None, show_empty=False):
    """A one-line (or indented) rendering of the tree."""

    def _format(node, level=0):
        if indent is not None:
            level = level + 1
            prefix = chr(10) + indent * level
            sep = "," + chr(10) + indent * level
        else:
            prefix = ""
            sep = ", "
        if isinstance(node, AST):
            args = []
            allsimple = True
            for name in node._fields:
                try:
                    value = getattr(node, name)
                except AttributeError:
                    continue
                if not show_empty and value == []:
                    continue
                # CPython omits a field that holds `None`, with one exception:
                # a `Constant` always prints its value, so `None` and `...`
                # dump as `Constant(value=None)`.
                if value is None:
                    is_constant_value = type(node).__name__ == "Constant" and name == "value"
                    if not is_constant_value:
                        continue
                text, simple = _format(value, level)
                allsimple = allsimple and simple
                if annotate_fields:
                    args.append(name + "=" + text)
                else:
                    args.append(text)
            if include_attributes and node._attributes:
                for name in node._attributes:
                    try:
                        value = getattr(node, name)
                    except AttributeError:
                        continue
                    text, simple = _format(value, level)
                    allsimple = allsimple and simple
                    args.append(name + "=" + text)
            if allsimple and len(args) <= 3:
                return type(node).__name__ + "(" + ", ".join(args) + ")", len(args) == 0
            return type(node).__name__ + "(" + prefix + sep.join(args) + ")", False
        if isinstance(node, list):
            if not node:
                return "[]", True
            parts = []
            for item in node:
                parts.append(_format(item, level)[0])
            return "[" + prefix + sep.join(parts) + "]", False
        return repr(node), True

    if not isinstance(node, AST):
        raise TypeError("expected AST, got " + repr(type(node).__name__))
    if indent is not None and not isinstance(indent, str):
        indent = " " * indent
    return _format(node)[0]


def copy_location(new_node, old_node):
    """Copy the four position attributes across, when both nodes carry them."""
    for name in ("lineno", "col_offset", "end_lineno", "end_col_offset"):
        if name in old_node._attributes and name in new_node._attributes:
            value = getattr(old_node, name, None)
            if value is not None:
                setattr(new_node, name, value)
    return new_node


def fix_missing_locations(node):
    """Give every node without a position the position of its parent."""

    def _fix(node, lineno, col, end_lineno, end_col):
        if "lineno" in node._attributes:
            if getattr(node, "lineno", None) is None:
                node.lineno = lineno
            else:
                lineno = node.lineno
        if "col_offset" in node._attributes:
            if getattr(node, "col_offset", None) is None:
                node.col_offset = col
            else:
                col = node.col_offset
        if "end_lineno" in node._attributes:
            if getattr(node, "end_lineno", None) is None:
                node.end_lineno = end_lineno
            else:
                end_lineno = node.end_lineno
        if "end_col_offset" in node._attributes:
            if getattr(node, "end_col_offset", None) is None:
                node.end_col_offset = end_col
            else:
                end_col = node.end_col_offset
        for child in iter_child_nodes(node):
            _fix(child, lineno, col, end_lineno, end_col)

    _fix(node, 1, 0, 1, 0)
    return node


def increment_lineno(node, n=1):
    """Shift every position in the tree by `n` lines."""
    for child in walk(node):
        if "lineno" in child._attributes:
            child.lineno = getattr(child, "lineno", 0) + n
        if "end_lineno" in child._attributes:
            child.end_lineno = getattr(child, "end_lineno", 0) + n
    return node


def get_docstring(node, clean=True):
    """The docstring of a module, class or function node, or `None`."""
    if not isinstance(node, (Module, ClassDef, FunctionDef, AsyncFunctionDef)):
        raise TypeError("expected a module, class, or function")
    if not node.body:
        return None
    first = node.body[0]
    if type(first).__name__ != "Expr":
        return None
    value = first.value
    if type(value).__name__ != "Constant" or not isinstance(value.value, str):
        return None
    if clean:
        return _clean_docstring(value.value)
    return value.value


def _clean_docstring(text):
    """Strip the block indentation and the surrounding blank lines.

    This is `inspect.cleandoc`: the first line is left-stripped, the remaining
    lines lose the smallest indentation any of them has, and blank lines at
    either end go.
    """
    lines = text.expandtabs().split(chr(10))
    margin = None
    for line in lines[1:]:
        content = len(line.lstrip())
        if content:
            indent = len(line) - content
            if margin is None or indent < margin:
                margin = indent
    if lines:
        lines[0] = lines[0].lstrip()
    if margin is not None:
        for index in range(1, len(lines)):
            lines[index] = lines[index][margin:]
    while lines and not lines[len(lines) - 1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return chr(10).join(lines)


def _literal(node):
    kind = type(node).__name__
    if kind == "Constant":
        return node.value
    if kind == "UnaryOp" and type(node.op).__name__ in ("UAdd", "USub"):
        inner = _literal(node.operand)
        if not isinstance(inner, (int, float, complex)):
            raise ValueError("malformed node or string: " + repr(node))
        if type(node.op).__name__ == "USub":
            return -inner
        return inner
    if kind in ("Tuple", "List", "Set"):
        items = []
        for item in node.elts:
            items.append(_literal(item))
        if kind == "Tuple":
            return tuple(items)
        if kind == "Set":
            return set(items)
        return items
    if kind == "Dict":
        out = {}
        for index in range(len(node.keys)):
            key = node.keys[index]
            if key is None:
                raise ValueError("malformed node or string: " + repr(node))
            out[_literal(key)] = _literal(node.values[index])
        return out
    if kind == "BinOp" and type(node.op).__name__ in ("Add", "Sub"):
        left = _literal(node.left)
        right = _literal(node.right)
        if isinstance(left, (int, float)) and isinstance(right, complex):
            if type(node.op).__name__ == "Add":
                return left + right
            return left - right
    raise ValueError("malformed node or string: " + repr(node))


def literal_eval(node_or_string):
    """Evaluate a string or tree holding only literals.

    Nothing is executed: the walk accepts constants, the unary signs, the three
    display forms, a dict of literals and a complex sum, and rejects everything
    else with `ValueError` the way CPython does.
    """
    if isinstance(node_or_string, str):
        node_or_string = parse(node_or_string, mode="eval")
    if isinstance(node_or_string, Expression):
        node_or_string = node_or_string.body
    return _literal(node_or_string)


def unparse(ast_obj):
    """Render a tree as source.

    Recovering source text from the tree is not implemented: the front end is
    one way only, so this raises rather than printing a plausible-looking
    program that would not round-trip.
    """
    raise NotImplementedError("ast.unparse is not implemented in NYXO")
