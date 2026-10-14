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
