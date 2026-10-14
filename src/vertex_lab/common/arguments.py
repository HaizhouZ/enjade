"""Named kernel data shared by build-time declarations and runtime owners.

Records are Python objects. Their members expand to the existing flat device ABI;
importing this module does not import a compiler or allocate device storage.
"""

from types import SimpleNamespace


class Tensor:
    def __init__(self, name, shape, dtype="float32"):
        self.name, self.shape, self.dtype = name, shape, dtype

    def renamed(self, name):
        return type(self)(name, self.shape, self.dtype)

    def declare(self, dimensions, name=None):
        import tilelang.language.common as T

        if callable(self.shape):
            shape = self.shape(dimensions)
        elif isinstance(self.shape, str):
            shape = tuple(
                int(x) if x.isdecimal() else getattr(dimensions, x)
                for x in self.shape.split()
            )
        else:
            shape = self.shape
        return argument(name or self.name, T.Tensor(shape, self.dtype))


class Struct:
    """A component's named buffers, with one definition of its tensor layout."""

    def __init__(self, **values):
        unknown = values.keys() - self.schema().keys()
        if unknown:
            raise TypeError(f"Unknown {type(self).__name__} fields: {sorted(unknown)}")
        vars(self).update(values)

    @classmethod
    def schema(cls):
        return {
            name: value
            for parent in reversed(cls.__mro__)
            for name, value in vars(parent).items()
            if isinstance(value, Tensor)
        }

    @classmethod
    def declare(cls, dimensions, fields=None, *, names=None):
        dimensions = SimpleNamespace(**dimensions)
        schema = cls.schema()
        selected = schema if fields is None else fields
        names = names or {}
        return cls(
            **{
                field: schema[field].declare(dimensions, names.get(field))
                for field in selected
            }
        )

    @classmethod
    def from_owner(cls, owner, fields=None, **overrides):
        selected = cls.schema() if fields is None else fields
        return cls(
            **{
                field: overrides[field] if field in overrides else getattr(owner, field)
                for field in selected
            }
        )

    def replace(self, **values):
        return type(self)(**(vars(self) | values))

    def named_values(self, names=None):
        schema = self.schema()
        return {
            (names or {}).get(field, schema[field].name): value
            for field, value in vars(self).items()
        }


def argument(name, dtype):
    from tvm.tirx.script.builder import ir

    return ir.arg(name, dtype() if callable(dtype) else dtype)


def arguments(**types):
    return SimpleNamespace(
        **{name: argument(name, dtype) for name, dtype in types.items()}
    )


def local_arrays(count, shape=(3,), dtype="float32"):
    """Separate local buffers, created at expansion time without a device loop."""
    import tilelang.language.common as T

    return tuple(T.alloc_local(shape, dtype) for _ in range(count))


def view(buffer, shape, *, offset=None, dtype=None):
    """A compile-time buffer view; preserve the caller's exact address expression."""
    import tilelang.language.common as T

    pointer = (
        buffer.access_ptr("rw")
        if offset is None
        else buffer.access_ptr("rw", offset=offset)
    )
    return T.make_tensor(pointer, shape, dtype or buffer.dtype)


def with_fields(record, **fields):
    return SimpleNamespace(**(vars(record) | fields))


class WorldBuffers(Struct):
    integers = Tensor("I", "worlds ni", "int32")
    scalars = Tensor("F", "worlds nf")
    positions = Tensor("Q", "worlds n 3")
