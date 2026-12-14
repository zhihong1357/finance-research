"""Random streams: a simulation draws all of its randomness from one seed.

``stream(seed, *path)`` gives the stream named by ``path`` under ``seed``: a
family's index, a worker's index, a purpose such as ``"bootstrap"``. The same
seed and path give the same numbers bit for bit, whatever other streams were
made before, in whatever order and in whichever process. So splitting a run
across processes, or adding a new consumer of randomness, changes no number an
existing consumer draws.

How (numpy's guide to parallel streams,
https://numpy.org/doc/stable/reference/random/parallel.html): the path is
hashed to a fixed-length key, and ``SeedSequence`` mixes the key's words and
then the seed's into the generator's initial state. The guide recommends
putting the varying IDs before the root seed, and estimates the chance that
any two of ``n`` streams start in the same state at about ``n^2 * 2^-128``.
The key has a fixed length, so two different (path, seed) pairs feed different
words unless their paths' 128-bit keys collide, a chance of the same order.

The bit generator is named, not taken from ``default_rng``. numpy plans to
move ``default_rng`` from PCG64 to PCG64DXSM
(https://numpy.org/doc/stable/reference/random/upgrading-pcg64.html), and a
change of default must not change recorded results. PCG64DXSM is used because
it is the planned default and has no caveat for very many streams.

numpy promises the same stream only for the same build on the same machine
(https://numpy.org/doc/stable/reference/random/compatibility.html). ``uv.lock``
pins the build; the known-answer test in ``tests/stats/test_streams.py`` fails if
an upgrade changes the stream, so results recorded before it would no longer
reproduce.
"""

import hashlib
import json

import numpy as np

_KEY_BYTES = 16  # 128 bits, the size of SeedSequence's entropy pool
_WORD_BYTES = 4  # SeedSequence reads its entropy as 32-bit words


class StreamError(ValueError):
    """The seed or the path cannot name a stream."""


def key(path: tuple[int | str, ...]) -> tuple[int, ...]:
    """The path's fixed-length key: the first 128 bits of the SHA-256 of its JSON, as words."""
    for part in path:
        if isinstance(part, bool):  # an int to the type checker, but JSON would write true
            raise StreamError(f"a path holds integers and strings, not {part!r}")
    text = json.dumps(list(path), ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).digest()[:_KEY_BYTES]
    return tuple(
        int.from_bytes(digest[i : i + _WORD_BYTES], "big")
        for i in range(0, _KEY_BYTES, _WORD_BYTES)
    )


def stream(seed: int, *path: int | str) -> np.random.Generator:
    """The generator named by ``path`` under ``seed``; the same arguments give the same numbers."""
    if isinstance(seed, bool) or seed < 0:
        raise StreamError(f"a seed is a non-negative integer, got {seed!r}")
    entropy = [*key(path), seed]
    return np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(entropy)))
