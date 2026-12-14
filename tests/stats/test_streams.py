import hashlib

import numpy as np
import pytest

from finresearch.stats import streams

SEED = 20261212
PATH = ("family", 3)


def test_the_key_is_the_first_128_bits_of_the_paths_hash_in_big_endian_words() -> None:
    digest = hashlib.sha256(b'["family",3]').hexdigest()  # 7e589fd0 d7b2d00a fcea51ad 5e2b1aaa...
    assert streams.key(PATH) == tuple(int(digest[i : i + 8], 16) for i in range(0, 32, 8))
    assert streams.key(PATH) == (0x7E589FD0, 0xD7B2D00A, 0xFCEA51AD, 0x5E2B1AAA)


def test_a_path_tells_integers_from_strings_and_keeps_its_parts_apart() -> None:
    assert streams.key((1,)) != streams.key(("1",))
    assert streams.key((1, 2)) != streams.key((12,))
    assert streams.key(("a", "b")) != streams.key(("ab",))


def test_the_same_seed_and_path_give_the_same_numbers_bit_for_bit() -> None:
    first = streams.stream(SEED, *PATH).random(1000)
    second = streams.stream(SEED, *PATH).random(1000)
    assert first.tobytes() == second.tobytes()


def test_a_stream_does_not_depend_on_the_streams_drawn_before_it() -> None:
    alone = streams.stream(SEED, "bootstrap").random(10)
    other = streams.stream(SEED, *PATH)
    other.random(500)
    after = streams.stream(SEED, "bootstrap").random(10)
    assert alone.tobytes() == after.tobytes()


def test_streams_differ_by_seed_and_by_path() -> None:
    paths: list[tuple[int | str, ...]] = [(), PATH, ("family", 4), (3, "family")]
    draws = {streams.stream(s, *p).random(4).tobytes() for s in (0, 1, SEED) for p in paths}
    assert len(draws) == 12


def test_the_stream_is_pcg64dxsm_seeded_with_the_key_and_then_the_seed() -> None:
    entropy = np.random.SeedSequence([*streams.key(PATH), SEED])
    expected = np.random.Generator(np.random.PCG64DXSM(entropy))
    assert streams.stream(SEED, *PATH).random(8).tobytes() == expected.random(8).tobytes()


def test_known_answers_pin_numpys_streams() -> None:
    # Recorded with numpy 2.5.5. If an upgrade changes either, results recorded before it no
    # longer reproduce: the raw words belong to the bit generator, the integers to Generator.
    raw = streams.stream(SEED).bit_generator.random_raw(2)
    assert raw.tolist() == [11384637091734938235, 16509328886181816413]
    drawn = streams.stream(SEED, *PATH).integers(0, 2**32, 4, dtype=np.uint64)
    assert drawn.tolist() == [2476314515, 2550887075, 4052604670, 2204906234]


@pytest.mark.parametrize("seed", [-1, True])
def test_a_seed_is_a_non_negative_integer(seed: int) -> None:
    with pytest.raises(streams.StreamError, match="non-negative integer"):
        streams.stream(seed)


@pytest.mark.parametrize("part", [True, False])
def test_a_path_holds_integers_and_strings_not_booleans(part: int) -> None:
    with pytest.raises(streams.StreamError, match="integers and strings"):
        streams.stream(SEED, "family", part)
