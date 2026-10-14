"""Host call adaptation used explicitly by stage owners, never by the loader."""


class BoundKernel:
    def __init__(self, kernel, views, scalars):
        self.kernel = kernel
        self.views = tuple(views.items())
        self.scalars = tuple(scalars)

    def __call__(self, *args):
        if not self.views:
            return self.kernel(*args, *self.scalars)
        values = list(args)
        for index, shape in self.views:
            values[index] = values[index].view(shape)
        return self.kernel(*values, *self.scalars)

    @property
    def argument_names(self):
        names = self.kernel.argument_names
        if self.scalars:
            names = names[: -len(self.scalars)]
        return tuple(name.removeprefix("Arg") for name in names)

    def get_kernel_source(self):
        return self.kernel.get_kernel_source()


def bind(kernel, *, views=None, scalars=()):
    """Create storage views only; never allocate/copy or compile a program."""
    return BoundKernel(kernel, views or {}, scalars)


def arguments_for(kernel, *records):
    """Resolve an owner's named tensor record once, outside graph capture.

    Arg/All describe old view names, not separate storage. Missing inputs fail
    at preparation; there is no runtime introspection or device pointer table.
    """
    values = {}
    for record in records:
        values.update(
            record.named_values() if hasattr(record, "named_values") else record
        )
    return tuple(
        values[name]
        if name in values
        else values[name.removeprefix("Arg").removeprefix("All")]
        for name in kernel.argument_names
    )
