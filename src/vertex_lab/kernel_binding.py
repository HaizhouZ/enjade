"""Host-only views and scalar binding for the precompiled device ABI."""


class BoundKernel:
    def __init__(self, kernel, views, scalars):
        self.kernel = kernel
        self.views = tuple(views.items())
        self.scalars = tuple(scalars)

    def __call__(self, *args):
        values = list(args)
        for index, shape in self.views:
            values[index] = values[index].view(shape)
        return self.kernel(*values, *self.scalars)

    @property
    def argument_names(self):
        names = argument_names(self.kernel)
        if self.scalars:
            names = names[: -len(self.scalars)]
        return tuple(name.removeprefix("Arg") for name in names)

    def get_kernel_source(self):
        return self.kernel.get_kernel_source()


def argument_names(kernel):
    """Native metadata or development IR; no compiler import at runtime."""
    if hasattr(kernel, "argument_names"):
        return kernel.argument_names
    function = kernel.prim_func
    return tuple(
        p.name.removesuffix("_handle") if p in function.buffer_map else p.name
        for p in function.params
    )


def bind(kernel, *, views=None, scalars=()):
    """Create storage views only; never allocate/copy or compile a program."""
    return BoundKernel(kernel, views or {}, scalars)
