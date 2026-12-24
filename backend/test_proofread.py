import unittest
from unittest.mock import patch

from backend import proofread


class ProofreadTests(unittest.TestCase):
    def test_guard_needs_visual_support(self):
        src = "#ifdef APP_H\n#define APP_H\n#endif"
        target = src.replace("ifdef", "ifndef")
        self.assertEqual(proofread.reconcile(src, src), src)
        self.assertEqual(proofread.reconcile(src, target), target)
        other = "#ifdef DEBUG\n#define TRACE\n#endif"
        self.assertEqual(proofread.reconcile(other, target), other)

    def test_return_needs_statement_and_closing_braces(self):
        src = "    size++;\n  }\n  return size;\n}"
        target = "    size++;\n    return size;\n  }\n}"
        self.assertEqual(proofread.reconcile(src, target), target)
        self.assertEqual(proofread.reconcile(src, "return size;"), src)

    @patch.object(proofread, "vocabulary", return_value={"print", "point"})
    def test_disagreement_or_invented_candidate_keeps_source(self, _):
        src = "pront"
        for alternative in ("point", "other"):
            def infer(payload):
                return {"response": '{"pront": "' + alternative + '"}'}
            self.assertEqual(proofread.spelling(src, [src], "", infer, True), src)
        votes = iter(['{"pront":"print"}', '{"pront":"point"}'])
        self.assertEqual(proofread.spelling(src, [src], "", lambda _: {"response": next(votes)}, True), src)
