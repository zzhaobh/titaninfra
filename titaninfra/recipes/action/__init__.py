"""Action post-training. The public entry point is titaninfra.recipes.ActionRecipe."""

__all__ = ["ActionRecipe", "PreparedActionModel"]


def __getattr__(name):
    if name in __all__:
        from . import recipe

        return getattr(recipe, name)
    raise AttributeError(name)
