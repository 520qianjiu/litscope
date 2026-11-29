"""Aggregation used by the multi-topic evaluation: weighted by question count."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.fulltext_eval import summarize


def arm(name, details):
    return {'arm': name, 'questions': len(details), 'details': details}


class TestSummarize(unittest.TestCase):
    def test_aggregates_over_topics(self):
        rows = [
            arm('two-stage', [{'evidence_found': True, 'refused': False, 'citation_support': 1.0},
                              {'evidence_found': False, 'refused': True, 'citation_support': None}]),
            arm('two-stage', [{'evidence_found': True, 'refused': False, 'citation_support': 0.5}]),
        ]
        result = summarize(rows)
        self.assertEqual(result['topics'], 2)
        self.assertEqual(result['questions'], 3)
        self.assertAlmostEqual(result['evidence_recall'], 0.6667, places=4)
        self.assertAlmostEqual(result['refusal_rate'], 0.3333, places=4)
        self.assertAlmostEqual(result['citation_support_rate'], 0.75, places=4)
        self.assertEqual(len(result['details']), 3)

    def test_no_citation_pairs_reports_zero(self):
        rows = [arm('abstract', [{'evidence_found': False, 'refused': True,
                                  'citation_support': None}])]
        result = summarize(rows)
        self.assertEqual(result['citation_support_rate'], 0.0)

    def test_empty_details_does_not_divide_by_zero(self):
        result = summarize([arm('abstract', [])])
        self.assertEqual(result['evidence_recall'], 0.0)


if __name__ == '__main__':
    unittest.main()
