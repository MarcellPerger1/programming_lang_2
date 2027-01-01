import unittest

from compiler.common import StrRegion


class TestStrRegion(unittest.TestCase):
    def test_resolve(self):
        self.assertEqual(StrRegion(1, 4).resolve('abcdef'), 'bcd')
        self.assertEqual(StrRegion(2, 2).resolve('abcdef'), '')

    def test_including(self):
        self.assertEqual(
            StrRegion.including(StrRegion(2, 5)),
            StrRegion(2, 5),
        )
        self.assertEqual(
            StrRegion.including(StrRegion(4, 6), StrRegion(1, 3), StrRegion(2, 9)),
            StrRegion(1, 9),
        )
        with self.assertRaises(ValueError):
            StrRegion.including()

    def test_union_and_or(self):
        a = StrRegion(2, 5)
        b = StrRegion(7, 10)
        c = StrRegion(0, 1)
        self.assertEqual(a.union(b), StrRegion(2, 10))
        self.assertEqual(a.union(b, c), StrRegion(0, 10))
        self.assertEqual(a | b, StrRegion(2, 10))

    def test_is_epsilon(self):
        self.assertTrue(StrRegion(3, 3).is_epsilon())
        self.assertTrue(StrRegion(5, 3).is_epsilon())
        self.assertFalse(StrRegion(3, 4).is_epsilon())


class TestRegionDisplay(unittest.TestCase):
    def assertDisplaysTo(self, region: StrRegion, src: str, expected: str):
        self.assertEqual(region.display(src), expected)

    def test_single_line_middle(self):
        self.assertDisplaysTo(
            StrRegion(6, 11),
            'hello world\n',
            '1 |  hello world\n'
            '  |        ^^^^^  ',
        )

    def test_single_line_single_char(self):
        self.assertDisplaysTo(
            StrRegion(1, 2),
            'hello\n',
            '1 |  hello\n'
            '  |   ^     ',
        )

    def test_single_line_without_trailing_newline(self):
        self.assertDisplaysTo(
            StrRegion(1, 4),
            'hello',
            '1 |  hello\n'
            '  |   ^^^  ',
        )

    def test_epsilon_region(self):
        self.assertDisplaysTo(
            StrRegion(2, 2),
            'hello\n',
            '1 |  hello\n'
            '  |    ^    ',
        )

    def test_epsilon_at_eof(self):
        self.assertDisplaysTo(
            StrRegion(6, 6),
            'hello\n',
            '1 |  hello\n'
            '  |       ^ ',
        )

    def test_out_of_bounds_clamped(self):
        self.assertDisplaysTo(
            StrRegion(2, 99),
            'hello\n',
            '1 |  hello\n'
            '  |    ^^^^ ',
        )
        self.assertDisplaysTo(
            StrRegion(99, 120),
            'hello\n',
            '1 |  hello\n'
            '  |       ^ ',
        )

    def test_multi_line_two_lines(self):
        self.assertDisplaysTo(
            StrRegion(1, 6),
            'abc\ndef\n',
            '1 |  abc\n'
            '  |   ^^  \n'
            '2 |  def\n'
            '  |  ^^   ',
        )

    def test_multi_line_with_three_middle_lines(self):
        self.assertDisplaysTo(
            StrRegion(0, 9),
            '1\n2\n3\n4\n5\n',
            '1 |  1\n'
            '  |  ^  \n'
            '2 |  2\n'
            '  |  ^  \n'
            '3 |  3\n'
            '  |  ^  \n'
            '4 |  4\n'
            '  |  ^  \n'
            '5 |  5\n'
            '  |  ^  ',
        )

    def test_multi_line_omits_more_than_three_middle_lines(self):
        self.assertDisplaysTo(
            StrRegion(0, 11),
            '1\n2\n3\n4\n5\n6\n',
            '1 |  1\n'
            '  |  ^  \n'
            '... <4 lines omitted>\n'
            '6 |  6\n'
            '  |  ^  ',
        )

    def test_multi_line_omitted_start_line_partial(self):
        self.assertDisplaysTo(
            StrRegion(1, 16),
            'a1\nb2\nc3\nd4\ne5\nf6\n',
            '1 |  a1\n'
            '  |   ^  \n'
            '... <4 lines omitted>\n'
            '6 |  f6\n'
            '  |  ^   ',
        )

    def test_multi_line_line_number_padding(self):
        src = 'a\n' * 9 + 'hello\n' + 'b\n' * 2
        self.assertDisplaysTo(
            StrRegion(16, 22),
            src,
            ' 9 |  a\n'
            '   |  ^  \n'
            '10 |  hello\n'
            '   |  ^^^^   ',
        )

    def test_multi_line_with_empty_middle_line(self):
        self.assertDisplaysTo(
            StrRegion(0, 6),
            'ab\n\ncd\n',
            '1 |  ab\n'
            '  |  ^^  \n'
            '2 |  \n'
            '  |    \n'
            '3 |  cd\n'
            '  |  ^^  ',
        )

    def test_region_starting_at_newline(self):
        self.assertDisplaysTo(
            StrRegion(2, 5),
            'ab\ncd\n',
            '1 |  ab\n'
            '  |      \n'
            '2 |  cd\n'
            '  |  ^^  ',
        )

    def test_region_ending_at_newline(self):
        self.assertDisplaysTo(
            StrRegion(0, 3),
            'ab\ncd\n',
            '1 |  ab\n'
            '  |  ^^^ ',
        )

    def test_region_spanning_four_lines(self):
        src = (
            'let whatever = (12 + a * 4\n'
            '    + 44 * 9 / 6 % 1\n'
            '    - hh + gg\n'
            '    + 1.2 ** f);\n'
        )
        self.assertDisplaysTo(
            StrRegion(15, len(src) - 2),
            src,
            '1 |  let whatever = (12 + a * 4\n'
            '  |                 ^^^^^^^^^^^  \n'
            '2 |      + 44 * 9 / 6 % 1\n'
            '  |  ^^^^^^^^^^^^^^^^^^^^  \n'
            '3 |      - hh + gg\n'
            '  |  ^^^^^^^^^^^^^  \n'
            '4 |      + 1.2 ** f);\n'
            '  |  ^^^^^^^^^^^^^^^   ',
        )


if __name__ == '__main__':
    unittest.main()
