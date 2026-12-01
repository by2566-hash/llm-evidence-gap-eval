import unittest

from src.spans import segment


class CitationSegmentation(unittest.TestCase):
    def test_director_name_remains_with_the_director_relation(self):
        text = "Phalitamsha was directed by S. R. Puttanna Kanagal. It was released in 1976."
        self.assertEqual(
            segment(text),
            [
                "Phalitamsha was directed by S. R. Puttanna Kanagal.",
                "It was released in 1976.",
            ],
        )

    def test_boundaries_outside_names_stay_separate(self):
        self.assertEqual(segment("  "), [])
        self.assertEqual(
            segment("The correct choice was A. Next question? Yes."),
            [
                "The correct choice was A.",
                "Next question?",
                "Yes.",
            ],
        )
