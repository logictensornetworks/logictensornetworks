"""`p=0` is refused with a message that names `p`, not a ZeroDivisionError."""

import unittest

from ltn import fuzzy_ops


class TestPMeanZeroP(unittest.TestCase):
    def test_zero_p_is_rejected(self) -> None:
        for operator in [fuzzy_ops.Aggreg_pMean, fuzzy_ops.Aggreg_pMeanError]:
            with (
                self.subTest(operator=operator.__name__, given="to the constructor"),
                self.assertRaisesRegex(ValueError, "`p`"),
            ):
                operator(p=0)
            with (
                self.subTest(operator=operator.__name__, given="to the call"),
                self.assertRaisesRegex(ValueError, "`p`"),
            ):
                operator()([0.2, 0.8], p=0.0)


if __name__ == "__main__":
    unittest.main()
