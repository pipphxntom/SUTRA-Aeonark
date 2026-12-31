"""CPU-only check of a single unshifted, right-padded causal training example.

Pass integer lists from your collator. Locate the answer boundary independently
with the tokenizer. Include the assistant end token in end_exclusive.
Run this file directly for synthetic tests. No model or dependencies required.
"""


def check_mask(ids, attention, labels, *, start, end_exclusive, eos, pad, ignore=-100):
    width = len(ids)
    if len(attention) != width or len(labels) != width:
        raise ValueError("Unequal widths")
    if any(type(x) is not int for x in (start, end_exclusive, eos, pad, ignore)):
        raise TypeError("Integer boundaries and token IDs required")
    if not (1 <= start < end_exclusive - 1 < width) or min(eos, pad) < 0 or ignore >= 0:
        raise ValueError("Require a prefix, nonempty answer and end token")
    if ids[end_exclusive - 1] != eos:
        raise ValueError("Missing end token")
    padding = False
    for i, (token, active, label) in enumerate(zip(ids, attention, labels)):
        if type(token) is not int or token < 0 or type(label) is not int:
            raise ValueError("Bad token or label")
        if type(active) is not int or active not in (0, 1) or (padding and active):
            raise ValueError("Expected binary mask and right padding")
        padding = not active
        if padding and (i < end_exclusive or token != pad):
            raise ValueError("Misplaced padding")
        if start <= i < end_exclusive - 1 and token == eos:
            raise ValueError("Unexpected end token in answer")
        expected = token if start <= i < end_exclusive else ignore
        if label != expected:
            raise ValueError(f"Incorrect label at index {i}")
    return end_exclusive - start


if __name__ == "__main__":
    import unittest

    class MaskChecks(unittest.TestCase):
        def check(self, ids=None, mask=None, labels=None):
            return check_mask(ids or [8, 7, 5, 8, 2, 8], mask or [1, 1, 1, 1, 1, 0],
                              labels or [-100, -100, 5, 8, -100, -100],
                              start=2, end_exclusive=4, eos=8, pad=8)

        def test_shared_pad_and_eos_with_template_tail(self):
            self.assertEqual(self.check(), 2)

        def test_eos_and_label_leaks(self):
            for i in range(6):
                labels = [-100, -100, 5, 8, -100, -100]
                labels[i] = -100 if labels[i] >= 0 else 1
                with self.assertRaises(ValueError):
                    self.check(labels=labels)
            with self.assertRaises(ValueError):
                self.check(ids=[8, 7, 5, 2, 2, 8])

        def test_bad_padding(self):
            for mask in ([1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 1], [1, 1]):
                with self.assertRaises(ValueError):
                    self.check(mask=mask)

    unittest.main()

