# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Keep callback layout construction out of Gradio's global startup context."""
from gradio import blocks, context


def install():
    if getattr(context.get_render_context, '_wangp_event_context', False):
        return
    original_get, original_set = context.get_render_context, context.set_render_context

    def get_render_context():
        if context.LocalContext.in_event_listener.get() and context.LocalContext.renderable.get() is None:
            return context.LocalContext.render_block.get()
        return original_get()

    def set_render_context(block):
        if context.LocalContext.in_event_listener.get() and context.LocalContext.renderable.get() is None:
            context.LocalContext.render_block.set(block)
        else:
            original_set(block)

    get_render_context._wangp_event_context = True
    # blocks imports these helpers by value; update both references.
    blocks.get_render_context = context.get_render_context = get_render_context
    blocks.set_render_context = context.set_render_context = set_render_context
    _install_load_events_snapshot()


class _BlocksSnapshot:
    """A BlocksConfig whose blocks are a copy taken at once: everything else, read or written, goes to the config itself."""
    def __init__(self, config):
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "blocks", config.blocks.copy())  # a C-level copy, atomic under the GIL

    def __getattr__(self, name):
        return getattr(self._config, name)

    def __setattr__(self, name, value):
        setattr(self._config, name, value)


def _install_load_events_snapshot():
    # A gr.render (the Self Refiner rules) walks the session's blocks in attach_load_events while layouts built in callbacks on other threads
    # (model switches, the API) add to them: "dictionary changed size during iteration" (Gradio 5.29 to 6.16). It walks a copy instead.
    original = getattr(blocks.BlocksConfig, "attach_load_events", None)
    if original is None or getattr(original, "_wangp_snapshot", False):
        return

    def attach_load_events(self, rendered_in=None):
        return original(_BlocksSnapshot(self), rendered_in)

    attach_load_events._wangp_snapshot = True
    blocks.BlocksConfig.attach_load_events = attach_load_events
