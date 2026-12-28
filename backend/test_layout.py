import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import layout
else:
    import layout


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.page = np.full((480, 700, 3), 255, np.uint8)
        self.rows = [(x, i*55, x+100, i*55+30, 6)
                     for i,x in enumerate([20, 62, 100, 62, 20])]

    def test_indentation_without_rewriting(self):
        src = 'void run() {\nif (x = 0) {\nsend("a  b");\n}\n}'
        result = layout.align_indents(self.rows, src)
        self.assertEqual(result,'void run() {\n    if (x = 0) {\n        send("a  b");\n    }\n}')
        self.assertEqual(layout.align_indents(self.rows[:-1],src),src)
        self.assertEqual(layout.align_indents(self.rows,src.replace("send", "/*send")),
                         src.replace("send", "/*send"))

    def test_python_does_not_change_existing_block(self):
        src = "def demo():\n    if x:\n        run()\n    done()\nnext()"
        self.assertEqual(layout.align_indents(self.rows,src,self.page,None),src)
        flat = "\n".join(x.strip() for x in src.splitlines())
        readings = iter([src, flat])
        self.assertEqual(layout.align_indents(self.rows,flat,self.page,
                         lambda *_:(next(readings),)),flat)

    def test_caret_needs_two_matching_views(self):
        text = "if (ok) {\nemit(x);\nyield\n}"
        with patch.object(layout, "find_carets",return_value=[(60,240,26)]):
            votes = iter(["yield emit(x);","yield emit(y);"])
            self.assertEqual(layout.below_note(self.page,text,lambda *_:(next(votes),)),text)
            self.assertEqual(layout.below_note(self.page,text,lambda *_:("yield emit(x);",)),
                             "if (ok) {\nyield emit(x);\n}")

    def test_no_deletion_without_matching_rewrite(self):
        src = "x = 9\ny = 1\ncalculate(x)\ncalculate(y)\nfinish()"
        with patch.object(layout,"diagonals",return_value=(8,82)):
            self.assertEqual(layout.strike_prefix(self.page,src,self.rows,None,[]),src)

    def test_dense_needs_visual_offsets(self):
        src = "void foo() {\na();\nb();\n}\nvoid bar() {\nc();\nd();\n}"
        with patch.object(layout, "row_margins", return_value=[12]*8):
            self.assertEqual(layout.dense_indents(self.page,src),src)
        with patch.object(layout, "row_margins", return_value=[12,65,66,13]*2):
            self.assertEqual(layout.dense_indents(self.page,src).count("    "),4)
