import unittest
from unittest.mock import patch
if __package__:
    from . import handwriting
    from .classify import classify, diagnostics
    from .proofread import compare
    from .handwriting import confirm_initials, confirm_words, confirm_tail, tail_geometry
    from .handwriting import check_insertion, check_repeated_call, recover_gap, check_last_row
else:
    import handwriting
    from classify import classify, diagnostics
    from proofread import compare
    from handwriting import confirm_initials, confirm_words, confirm_tail, tail_geometry
    from handwriting import check_insertion, check_repeated_call, recover_gap, check_last_row
import cv2
import numpy as np


class Tests(unittest.TestCase):
    def test_repeated_initial_needs_independent_confirmation(self):
        page = np.full((400,500,3),255,np.uint8)
        source = ('class DalemKutusu {\n\tDalemKutusu(int fiyat, int adet, int kitap);\n'
                  '    string label() { return "Dalem"; }\n};')
        lexicon = {"kalem","fiyat","adet","kitap"}
        def check(text, answers, weak=("DalemKutusu",)):
            votes = iter(answers)
            with patch.object(handwriting, "margin_centres",
                       return_value=np.array([50,150,250,350])):
                return confirm_initials(page,text,weak,lexicon,
                                        lambda _: {"response":next(votes)})
        self.assertEqual(check(source,["Kalem","Kalem"]),source.replace("Dalem","Kalem"))
        self.assertEqual(check(source,["Kalem","Dalem"]),source)
        self.assertEqual(check(source,["?"]),source)
        self.assertEqual(check(source,[],()),source)
        collision = source.replace("};","}; KalemKutusu copy;")
        self.assertEqual(check(collision,["Kalem","Kalem"]),collision)
        self.assertEqual(check(source,["Kalem();"]),source)
        note = source.replace("class ", "// class ")
        self.assertEqual(check(note,[]),note)

    def test_interior_gap_only(self):
        src = "read(data)\nwrite(data)"
        scan = "read(data)\nvalue++\nwrite(data)"
        self.assertEqual(recover_gap(src, scan, scan), scan)
        self.assertEqual(recover_gap(src, scan, src), src)
        for other in [src+"\n}", "header\n"+src, src.replace("read","load"),
                      src.replace("\n","\n}\n"), scan.replace("value++","[?]")]:
            self.assertEqual(recover_gap(src, other, other), src)

    def test_call_requires_existing_spelling_and_two_views(self):
        image = np.zeros((200,400,3),np.uint8)
        src = "Send(4)\nSend(5)\nif ready:\n    Sand(total+1)"
        read = lambda *_: ("Send(total+1)",)
        self.assertEqual(check_repeated_call(image,src,[],read),src)
        self.assertEqual(check_repeated_call(image,src,["Sand"],read),src.replace("Sand","Send"))
        disagreement = iter(["Send(total+1)","Sand(total+1)"])
        self.assertEqual(check_repeated_call(image,src,["Sand"],lambda *_:(next(disagreement),)),src)
        self.assertEqual(check_repeated_call(image,src,["Sand"],lambda *_:("Send(other)",)),src)

    def test_caret_needs_separate_evidence(self):
        image = np.full((240,600,3),255,np.uint8)
        src = "private int value;"
        revised = "private final int value;"
        for note, expected in [("final",revised),("other",src)]:
            scans = iter([revised,revised,note])
            self.assertEqual(check_insertion(image,src,lambda *_:(next(scans),)),expected)
        text = "void run() {\n    send(data);\n}"
        cv2.putText(image, "}", (60,230), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
        cv2.putText(image, "send(data);", (80,160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
        self.assertEqual(check_last_row(image,text,None),text)

    def test_visual_order_and_brace_count(self):
        image = np.full((320,480,3), 255, np.uint8)
        pair = "queue.push(x);\nlogItem(x);"
        for y, line in zip((163,203), pair.splitlines()):
            cv2.putText(image, line, (112,y), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,0,0), 2)
        for x,y in [(80,216),(44,258)]:
            path = np.array([(0,0),(8,3),(7,14),(14,17),(8,20),(9,31),(0,34)])
            cv2.polylines(image, [path+[x,y]], False, (0,0,0), 2)
        self.assertEqual(tail_geometry(image,40)[1], 2)
        prefix = "function send() {\n    if (ready) {\n        // send\n        queue.push(x);\n"
        src = prefix+"    }\n}\nlogItem(x);\n}"
        correct = prefix+"        logItem(x);\n    }\n}"
        self.assertEqual(confirm_tail(image,src,lambda *_:(pair,)),correct)
        self.assertEqual(confirm_tail(image,correct,None),correct)
        # A brace actually written between statements must survive the check.
        separated = pair.replace("\n","\n}\n")
        self.assertEqual(confirm_tail(image,src,lambda *_:(separated,)),src)
        # Keep all visible closing marks even when the OCR order differs.
        same_count = prefix+"    }\nlogItem(x);\n}"
        self.assertEqual(confirm_tail(image,same_count,lambda *_:(pair,)),correct)
        readings = iter([pair, "queue.push(x);\n}\nlogItem(x);", "logItem(x);\nqueue.push(x);"])
        self.assertEqual(confirm_tail(image,src,lambda *_:(next(readings),)),src)
        self.assertEqual(confirm_tail(np.full_like(image,255),src,None),src)
        # Extra ink beside a brace makes the count ambiguous.
        cv2.putText(image, "x", (148,240), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,0,0), 2)
        self.assertEqual(confirm_tail(image,src,lambda *_:(pair,)),src)

    def test_context_and_two_visual_votes_required(self):
        lexicon = {"kalem", "defter", "kitap", "toplam"}
        src = 'toplamx = 2\ntoplamx += 3\nprint("kalem defter kitap")'
        image = np.zeros((120, 200, 3), np.uint8)
        def check(value, votes):
            votes = iter(votes)
            return confirm_words(image, [(image,0,120)], value, ["toplamx", "toplamz", "toplam", "topiam"],
                                 lexicon, lambda _: {"response": next(votes)})
        self.assertEqual(check(src, []), src)
        src = src.replace("toplamx", "topiam")
        yes = '{"topiam":"toplam"}'
        self.assertEqual(check(src, [yes, "{}"]), src)
        self.assertEqual(check(src, [yes, yes]), src.replace("topiam", "toplam"))
        self.assertEqual(check(src+"\ntoplam = 0", []), src+"\ntoplam = 0")
        self.assertEqual(check(src.split("print")[0], []), src.split("print")[0])
    def test_languages(self):
        samples = {
            "Python": "def inc(x):\n    return x+1",
            "JavaScript": "const x = 1; console.log(x);",
            "TypeScript": "const x: number = 1;",
            "Java": "public class Demo { public static void main(String[] a) {} }",
            "C#": "using System;\nclass Demo { static void Main() {} }",
            "C": "#include <stdio.h>\nint main(void) { printf(\"ok\"); }",
            "C++": "#include <vector>\nstd::vector<int> a;",
            "Go": "package main\nfunc main() {}\n",
            "Rust": "fn main() { println!(\"ok\"); }",
            "PHP": "<?php echo 42; ?>",
            "SQL": "SELECT name FROM people;",
            "Ruby": "puts 'hi'\n",
            "Swift": "import Foundation\nprint(1)\n",
            "Kotlin": "fun main() { println(1) }\n",
            "HTML": "<html><body>Test</body></html>",
        }
        for language, src in samples.items():
            with self.subTest(language=language):
                self.assertEqual(classify(src), ("Kod", language))
                self.assertEqual(diagnostics(src, language), [])

    def test_documents(self):
        for source, kind in [("Fatura\nToplam 15 TL", "Fatura / fiş"),
                             ("Ad: Ali\nSoyad: Can", "Form"), ("A | B\n1 | 2", "Tablo"),
                             ("- Elma\n- Armut", "Liste"), ("Bugün hava güzel.", "Metin"),
                             ("∫ x dx", "Matematik"), ("Metin\n```python\nprint(1)\n```", "Karma")]:
            self.assertEqual(classify(source)[0], kind)

    def test_broken_code(self):
        for src, lang in [("def f(x)\n    return x", "Python"), ("const x = ;", "JavaScript"),
                          ("int main( {", "C"), ("fn main( {", "Rust")]:
            self.assertTrue(diagnostics(src, lang))
            self.assertEqual(compare(src, src.split(), [src,src], True)[0], src)

    def test_no_semantic_repair(self):
        for original, changed in [("x = 3", "x == 3"), ("#ifdef A", "#ifndef A"),
                                  ("mescut", "mevcut"), ('print("O")', 'print("0")'),
                                  ("if (a) {\nreturn;\n}", "if (a) {\n}\nreturn;"),
                                  ("cost = 10", "cost = 1O"), ("  x", "    x")]:
            self.assertEqual(compare(original, original.split(), [changed]*2, True)[0], original)

    def test_visual_agreement(self):
        src = "total = 1\nprint(tOtal)"
        alt = src.replace("tOtal", "total")
        weak = ["print(tOtal)"]
        self.assertEqual(compare(src, weak, [alt, src], True)[0], src)
        self.assertEqual(compare(src, [], [alt, alt], True)[0], src)
        self.assertEqual(compare(src, weak, [alt, alt], True)[0], alt)
