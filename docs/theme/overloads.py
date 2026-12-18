"""Expose overload-only stub functions to the documentation collector."""

from griffe import Extension as GriffeExtension, GriffeLoader, Module


class Extension(GriffeExtension):
    """Use the documented general overload without changing the typing stubs."""

    def on_module(self, *, mod: Module, loader: GriffeLoader, **kwargs: object) -> None:
        if mod.path != "furiosa_opt_engine.sampling":
            return
        for name, overloads in list(mod.overloads.items()):
            if name in mod.members or not overloads:
                continue
            function = overloads[-1]
            function.overloads = overloads[:-1]
            mod.set_member(name, function)
            del mod.overloads[name]
