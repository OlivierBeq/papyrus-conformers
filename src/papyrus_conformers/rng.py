# -*- coding: utf-8 -*-

"""Subtractive random number generator."""

MASK = 0xFFFFFFFF
VALENCE_SEED = 0x65129B6


class SubtractiveRandom:
    """Lagged Fibonacci generator of 55 words, on wrapping 32-bit integers."""

    def __init__(self, seed: int = VALENCE_SEED) -> None:
        """Seed the generator."""
        state = [0] * 55
        current, previous, index = 1, seed & MASK, 0
        for _ in range(55):
            state[index % 55] = current
            index += 21
            current, previous = (previous - current) & MASK, current
        for _ in range(4):
            for i in range(55):
                state[i] = (state[i] - state[(i + 31) % 55]) & MASK
        self._state, self._first, self._second = state, 0, 31

    def next_int(self) -> int:
        """Draw an unsigned 32-bit integer."""
        self._first = (self._first + 1) % 55
        self._second = (self._second + 1) % 55
        self._state[self._first] = (self._state[self._first] - self._state[self._second]) & MASK
        return self._state[self._first]

    def below(self, n: int) -> int:
        """Draw an integer between 0 and n - 1."""
        return (self.next_int() >> 4) % n if n else 0

    def uniform(self, low: float, high: float) -> float:
        """Draw a number between two bounds."""
        return low if high - low <= 0 else low + (high - low) * (self.below(1000007) / 1000007.0)
