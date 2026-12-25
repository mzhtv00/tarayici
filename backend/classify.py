"""Page and language hints. Parsing is diagnostic only. Never execute scanned input."""
import re

# Each pattern is a distinctive syntactic clue. Shared syntax alone stays unknown.
LANGUAGES = {
    "Python": ("python", [r"^\s*(?:async\s+)?def\s+\w+\s*\(", r"^\s*from\s+\S+\s+import\b", r"^\s*(?:if|elif|for|while|class|with|except)\b.*:\s*$", r"^\s*print\s*\(.*\)\s*$"]),
    "C++": ("cpp", [r"#\s*include\s*<(?:iostream|vector|string|algorithm|iomanip|ostream|iosfwd)>", r"\bstd::|\busing\s+namespace\s+std", r"\b(?:cout|cin)\s*(?:<<|>>)|\btemplate\s*<", r"^\w+\.cpp\s*$"]),
    "C": ("c", [r"#\s*include\s*<(?:stdio|stdlib|string|stdint|math)\.h>", r"\b(?:printf|scanf|malloc|free)\s*\("]),
    "C#": ("csharp", [r"\busing\s+System\b", r"\bConsole\.(?:Write|Read)", r"\b(?:namespace\s+[\w.]+;|static\s+void\s+Main\s*\()"]),
    "Java": ("java", [r"\bSystem\.out\.", r"\bimport\s+java\.", r"\b(?:public\s+)?static\s+void\s+main\s*\(\s*String", r"\bpublic\s+class\s+\w+"]),
    "TypeScript": ("typescript", [r"^\s*(?:export\s+)?(?:interface\s+\w+\s*\{|type\s+\w+\s*=)", r"\b\w+\s*:\s*(?:number|boolean|string|unknown|any|void)\b"]),
    "JavaScript": ("javascript", [r"\b(?:let|const|var)\s+\w+\s*=", r"\bconsole\.log\s*\(", r"\bfunction\s+\w+\s*\(", r"=>\s*[{(]"]),
    "Go": ("go", [r"^\s*package\s+main\b", r"\bfunc\s+\w+\s*\(", r"\bfmt\.Print"]),
    "Rust": ("rust", [r"\bfn\s+\w+\s*\(", r"\b(?:println|vec|format)!", r"\blet\s+mut\s+"]),
    "PHP": ("php", [r"<\?php", r"\$\w+\s*=\s*[^;]+;"]),
    "SQL": ("sql", [r"(?i:\bSELECT\b[\s\S]{1,500}\bFROM\b|\bINSERT\s+INTO\b|\bCREATE\s+TABLE\b|\bUPDATE\s+\w+\s+SET\b)"]),
    "Ruby": ("ruby", [r"^\s*puts\s+", r"^\s*def\s+\w+[^:\n]*\n[\s\S]{1,800}^\s*end\b"]),
    "Kotlin": ("kotlin", [r"\bfun\s+\w+\s*\(", r"\bval\s+\w+\s*="]),
    "Swift": ("swift", [r"\bimport\s+(?:Foundation|SwiftUI|UIKit)", r"\bfunc\s+\w+.*->\s*\w+"]),
    "HTML": ("html", [r"(?i:<!doctype\s+html|<html\b|<(?:div|body|p|span|h[1-6])\b[^>]*>.*</\w+>)"]),
}
GENERIC = re.compile(r"(?m)^\s*(?:#\s*(?:include|define|ifndef|endif)|(?:class|struct|def|function|import|return|public|private)\b)|::|->|[;{}]\s*$|^\s*\w+\s*=\s*.+$")
FENCE = re.compile(r"(?ms)^" + chr(96)*3 + r"([^\n]*)\n(.*?)^" + chr(96)*3)


def classify(text):
    fenced = list(FENCE.finditer(text))
    sample = "\n".join(m[2] for m in fenced) if fenced else text
    scores = {name: sum(bool(re.search(p, sample, re.M)) for p in pats)
              for name, (_, pats) in LANGUAGES.items()}
    for specific, fallback in (("TypeScript","JavaScript"), ("C++","C"), ("C#","Java"), ("Swift","Python"),
                               ("Swift","Go"), ("PHP","JavaScript"), ("Rust","JavaScript")):
        if scores[specific]:
            scores[fallback] = 0
    if re.search(r"(?m)^\s*for\s+\w+\s+in\s+range\s*\(|^\s*else\s*:\s*$", sample):
        scores["Python"] += 1
    best = max(scores.values())
    langs = [name for name, score in scores.items() if score == best and best]
    if langs or fenced or len(GENERIC.findall(sample)) >= 2 or re.search(r"\b(?:int|void)\s+\w+\s*\(", sample):
        mixed = bool(fenced and FENCE.sub("", text).strip())
        return ("Karma" if mixed else "Kod"), (langs[0] if len(langs)==1 else "Belirsiz")
    lower = text.lower().replace("i\u0307", "i")
    if re.search(r"\b(?:fatura|invoice|makbuz|receipt|fiş)\b", lower) and re.search(r"kdv|toplam|total|₺|tax", lower):
        return "Fatura / fiş", None
    if len(re.findall(r"(?m)^.*(?:\t|\|).*$", text)) >= 2:
        return "Tablo", None
    if len(re.findall(r"(?m)^[\w .çğıöşü-]{2,35}:\s*\S", text)) >= 2:
        return "Form", None
    if len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", text)) >= 2:
        return "Liste", None
    if re.search(r"\\(?:frac|sqrt|sum)\b|[∫∑√]|[=≈]\s*[\d\w]+(?:\s*[+\-*/^]\s*\w+)+", text):
        return "Matematik", None
    return "Metin", None


def diagnostics(text, language):
    if language not in LANGUAGES:
        return []
    try:
        from tree_sitter_language_pack import get_parser
        parser = get_parser(LANGUAGES[language][0])
        stack = [parser.parse(text.encode("utf8")).root_node]
        rows = set()
        while stack and len(rows) < 8:
            node = stack.pop()
            if node.is_error or node.is_missing:
                rows.add(node.start_point.row + 1)
            elif node.has_error:
                stack.extend(reversed(node.children))
        return sorted(rows)
    except (ImportError, LookupError, RuntimeError, ValueError):
        return None
