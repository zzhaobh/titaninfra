"""Optional post-training recipes. Importing the package registers no global hooks."""

__all__ = ["ActionRecipe"]


def __getattr__(name):
    if name == "ActionRecipe":
        from .action.recipe import ActionRecipe

        return ActionRecipe
    raise AttributeError(name)
