"""Run the added OCR pass against saved API pages, keeping first reads fixed."""
import base64
import json
from pathlib import Path
import subprocess
import sys

WORKER = """
import base64, sys, json, cv2, numpy as np
from main import rectify, jpeg
from reading import local_read
from layout import review_layout, dense_indents, flag_strikes
for line in sys.stdin:
    data, page, intermediate = json.loads(line)
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data),np.uint8),1)
    assert max(image.shape[:2]) <= 8192
    captured = cv2.imdecode(np.frombuffer(jpeg(image,92),np.uint8),1)
    upright = np.ascontiguousarray(np.rot90(rectify(captured),-page['angle']//90))
    warnings = []
    t = page['text']
    if page.get('style')=='El yazısı' and page.get('language'):
        if intermediate:
            flag_strikes(upright,warnings)
            t = dense_indents(upright,t)
        else:
            t = review_layout(upright,t,page['uncertain'],local_read,warnings)
    print(json.dumps(dict(text=t,language=page.get('language'),style=page.get('style'),
                          angle=page['angle'],warnings=warnings)),flush=True)
"""


def replay(root):
    with subprocess.Popen(["docker","compose","exec","-T","backend","python","-c",WORKER],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding="utf8") as worker:
        for file in sorted(root.glob("*.ref")):
            name = file.stem
            initial = "v1" if name.startswith("eval") else "final"
            source = root/(name+"."+initial+".json")
            page = json.loads(source.read_text(encoding="utf-8-sig"))
            image = base64.b64encode((root/name).read_bytes()).decode()
            # The final blind batch was first scanned after the initial layout
            # pass had shipped. Only replay the newly added dense-page checks.
            intermediate = name.startswith("eval") and int(file.stem[4:-4]) >= 24
            worker.stdin.write(json.dumps([image, page, intermediate])+"\n")
            worker.stdin.flush()
            result = json.loads(worker.stdout.readline())
            (root/(name+".v2.json")).write_text(json.dumps(result,ensure_ascii=False,indent=2),
                                                 encoding="utf8")
            print(name,flush=True)
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("OCR replay failed")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
