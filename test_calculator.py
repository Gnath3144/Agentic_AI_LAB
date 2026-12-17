
import unittest

from tools.calculator import calculate


class CalculatorTests(unittest.TestCase):
    def test_calculates_parenthesized_arithmetic(self) -> None:
        self.assertEqual(calculate("(45000 * 18) / 100")["result"], 8100)

    def test_supports_unary_and_power_operators(self) -> None:
        self.assertEqual(calculate("-2 ** 3")["result"], -8)

    def test_rejects_non_arithmetic_syntax(self) -> None:
        for expression in ("__import__('os')", "2 % 3", "1 + unknown"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    calculate(expression)

    def test_rejects_division_by_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "divide by zero"):
            calculate("10 / 0")

    def test_limits_expression_and_result_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "256 characters"):
            calculate("1" * 257)
        with self.assertRaisesRegex(ValueError, "too large"):
            calculate("10 ** 100")


if __name__ == "__main__":
    unittest.main()
