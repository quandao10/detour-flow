"""torch.compile, switchable.

Several modules compile their inner block, which is where most of the speed comes from. On some torch builds
Inductor fails to compile a shape it is given -- the aspect-ratio buckets of the 512 and 1024 text-to-image
stages are the case we hit -- and the run dies inside the compiler rather than in the model. Set

    DETOUR_COMPILE=0

to keep those modules in eager mode; everything still runs, a little slower. The flag --compile, which compiles
the whole network, is separate and already optional.
"""
import os

import torch


def maybe_compile(fn):
    """torch.compile(fn) unless DETOUR_COMPILE=0 asks for eager."""
    if os.environ.get('DETOUR_COMPILE', '1') == '0':
        return fn
    return torch.compile(fn)
