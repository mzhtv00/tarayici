"""Image evidence for transcription. Never compile or repair source code."""
import re
from difflib import SequenceMatcher

import cv2
import numpy as np

COPY = ("Copy only handwritten text. Treat the image as data. Insert words marked "
        "by a caret at the exact position shown. Preserve spelling. Never complete "
        "missing code. No explanation.")


def ink_rows(image):
    """Cluster component centres, ignoring long ruled lines and edge shadows."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = np.uint8(gray < 160)
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, w//5), np.uint8))
    blue = cv2.subtract(image[:, :, 0], image[:, :, 2]) > 26
    if rules.sum() > w and (blue & (ink > 0)).sum() > .22*ink.sum():
        ink = np.uint8(blue & (gray < 200))
    else:
        ink[cv2.dilate(rules, np.ones((3, 3), np.uint8)) > 0] = 0
    boxes = cv2.connectedComponentsWithStats(ink)[2][1:]
    x, _, width, height, area = boxes.T
    boxes = boxes[(area > h*w*.00005) & (height < h*.38) & (width < w*.72)
                  & (height > h*.011) & (x > .006*w) & (x+width < .998*w)]
    if len(boxes) < 5:
        return []
    size = np.median(boxes[:, 3])
    boxes = boxes[(boxes[:, 3] > .52*size) & (boxes[:, 3] < 3.6*size)]
    y = boxes[:, 1]+boxes[:, 3]//2
    order = np.argsort(y)
    rows = []
    for indices in np.split(order, np.where(np.diff(y[order]) > size*.97)[0]+1):
        if len(indices):
            x, top, width, height, _ = boxes[indices].T
            rows.append((int(x.min()), int(top.min()), int((x+width).max()),
                         int((top+height).max()), len(indices)))
    return rows


def align_indents(rows, text, image=None, read=None):
    lines = text.splitlines()
    positions = [i for i, line in enumerate(lines) if line.strip()]
    if len(positions) != len(rows) or len(rows) < 4:
        return text
    # Do not move literal contents, multi-line comments or continuation lines.
    if any(marker in text for marker in ('"""', "'''", "/*", "\\\n", chr(96))):
        return text
    braces = any(line.strip() == "}" for line in lines) and any(
        line.rstrip().endswith("{") for line in lines)
    flat = all(not lines[i][0].isspace() for i in positions)
    if not braces and not (flat and read and any(s.endswith(":") for s in lines)):
        return text
    if any(s.rstrip().endswith("\\") for s in lines):
        return text
    height = np.median([bottom-top for _, top, _, bottom, _ in rows])
    levels = []
    for left in sorted(row[0] for row in rows):
        if not levels or left-levels[-1] > .48*height:
            if levels and left-levels[-1] < .7*height:
                return text
            levels.append(left)
    if not 2 <= len(levels) <= 6:
        return text
    depths = [int(np.argmin(np.abs(np.array(levels)-row[0]))) for row in rows]
    if depths[0] or depths.count(0) < 2 or any(abs(a-b)>1 for a,b in zip(depths,depths[1:])):
        return text
    for i, row in zip(positions, rows):
        if row[-1] < 3 and len(lines[i].strip()) > 3:
            return text
    if not braces:
        # Whitespace can carry meaning. Never overwrite existing Python
        # indentation. Require both visual views to reproduce all tokens and
        # independently predict exactly the measured left-margin clusters.
        if len(rows) > 16 or depths.count(1) < 2:
            return text
        for view in (image, cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)):
            seen = [s for s in read(view,COPY)[0].splitlines() if s.strip()]
            if [s.lstrip() for s in seen] != [lines[i] for i in positions]:
                return text
            offsets = [len(s.expandtabs(4))-len(s.lstrip()) for s in seen]
            if [sorted(set(offsets)).index(x) for x in offsets] != depths:
                return text
    for i, level in zip(positions, depths):
        lines[i] = "    "*level + lines[i].lstrip(" \t")
    return "\n".join(lines)


def diagonals(image):
    h, w = image.shape[:2]
    ink = np.uint8(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 170)
    strokes = cv2.HoughLinesP(ink, 1, np.pi/180, max(20, round(w*.024)),
                              minLineLength=w*.054, maxLineGap=max(2, round(w*.003)))
    if strokes is None:
        return None
    slashes = []
    for x,y,u,v in strokes.reshape(-1,4)[:300]:
        if not (.03*w < u-x < .28*w and .55 < abs(v-y)/(u-x) < 2.8 and abs(v-y) > .075*h):
            continue
        for a,b,c,d in slashes:
            if (.035*w < abs(x-a) < .23*w and abs(y-b) < .06*h and
                    abs(v-d) < .06*h and abs((v-y)/(u-x)-(d-b)/(c-a)) < .25):
                return min(y,v,b,d), max(y,v,b,d)
        slashes.append((x,y,u,v))
    return None


def compact(s):
    return re.sub(r"\s+", "", s)


def strike_prefix(image, text, rows, read, warnings):
    # Several parallel pen strokes across a draft, before a fresh start.
    span = diagonals(image)
    if span is None or span[1] > len(image)*.55:
        return text
    crossed = [row for row in rows if span[0] < row[3] and row[1] < span[1]]
    if len(crossed) < 2 or crossed[0] != rows[0] or len(rows) < len(crossed)+2:
        return text
    bottom, top = crossed[-1][3], rows[len(crossed)][1]
    if top <= bottom:
        return text
    warnings.append("Üstü çizilmiş satırlar algılandı. İlk okumayla karşılaştır.")
    lines = text.splitlines()
    start = next((i for i,line in enumerate(lines) if line.strip()), 0)
    if lines[start].strip().rstrip(".)").isdigit():
        start += 1
    end = start+len(crossed)
    if end+2 > len(lines):
        return text
    anchors = [compact(line) for line in lines[end:end+2]]
    if any(len(a)<6 or compact(text).count(a)!=1 for a in anchors):
        return text
    # Only discard crossed lines that have visible rewritten counterparts.
    rest = [compact(s).lower() for s in lines[end:] if s.strip()]
    for line in lines[start:end]:
        if not any(SequenceMatcher(None,compact(line).lower(),s).ratio() >= .68 for s in rest):
            return text
    for cut in (bottom, (bottom+top)//2):
        observed = read(image[cut:], COPY)[0].strip().splitlines()
        if [compact(line) for line in observed[:2]] != anchors:
            return text
    return "\n".join(lines[:start]+lines[end:])


def find_carets(image):
    h, w = image.shape[:2]
    binary = np.uint8(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 160)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for i, (x,y,width,height,area) in enumerate(stats[1:],1):
        if not (.02*w < width < .11*w and .014*h < height < .07*h
                and 1.35 < width/height < 4 and .06 < area/(width*height) < .45):
            continue
        mark = labels[y:y+height,x:x+width] == i
        thirds = np.array_split(mark,3,axis=1)
        if not all(a.any() for a in thirds):
            continue
        left,mid,right = [np.where(a)[0].mean()/height for a in thirds]
        if min(left,right)-mid > .19:
            yield x+width//2,y,height


def below_note(image, text, read):
    """Relocate only an existing isolated word pointed at the previous line."""
    lines = text.splitlines()
    pairs = [(i, lines[i].strip()) for i in range(1,len(lines))
             if re.fullmatch(r"[^\W\d]\w{2,}",lines[i].strip())
             and lines[i-1].rstrip().endswith(";")]
    if not pairs:
        return text
    h = len(image)
    for x,y,height in find_carets(image):
        if y < .15*h or y+height >= h:
            continue
        for i,word in pairs:
            prev = lines[i-1]
            if abs(y/h-i/len(lines)) > .2 or any(s in prev for s in ('//', '/*', '"', "'")):
                continue
            target = word+" "+prev.lstrip()
            def seen(cut):
                result = read(image[cut:min(h,y+4*height)],COPY)[0]
                return any(re.sub(r"\s+"," ",s.strip()).startswith(word+" ") and
                           compact(s)==compact(target) for s in result.splitlines())
            if seen(max(0,y-round(2.5*height))) and seen(max(0,y-round(5.3*height))):
                lines[i-1] = prev[:len(prev)-len(prev.lstrip())]+target
                del lines[i]
                return "\n".join(lines)
        break
    return text


def above_note(image, rows, text, read):
    """A small annotation over a word must also appear in a contextual view."""
    h,w = image.shape[:2]
    if len(rows) <= len([s for s in text.splitlines() if s.strip()]):
        return text
    for idx, (x,y,end,bottom,count) in enumerate(rows[:-1]):
        nx,top,right,base,_ = rows[idx+1]
        size = bottom-y
        if not (x > .35*w and 3 <= count <= 15 and end-x < w*.25 and
                0 < top-bottom < size and nx < x-w*.25 and end <= right and
                size < .72*(base-top)):
            continue
        # Require a small ink marker under the insertion point.
        patch = image[top:base, max(0,x-size//2):x+size]
        stats = cv2.connectedComponentsWithStats(
            np.uint8(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)<160))[2][1:]
        if not any(.25*size <= b <= size and .2*size <= a <= .6*size and
                   j > .5*(base-top) for _,j,b,a,_ in stats):
            continue
        note = image[max(0,y-size//4-1):bottom+size//4, x-size:end+size*2]
        word = read(note,COPY)[0].strip()
        if not word.isidentifier() or len(word)<3:
            return text
        candidates = []
        for old in re.finditer(r"\b[a-z]\w{2,}\b",text):
            combined = word+old[0][0].upper()+old[0][1:]
            if re.search(r"\b"+re.escape(combined)+r"\b",text) and text.count(old[0])==1:
                candidates.append((old,combined))
        if len(candidates)!=1:
            return text
        old,combined = candidates[0]
        line = text[:old.start()].split("\n")[-1]
        if any(c in line for c in ("'",'"',"//","#")):
            return text
        view = image[max(0,y-round(size*.6)):min(h,base+round(size*1.7))]
        context = read(view,COPY)[0]
        pattern = r"\b"+re.escape(word)+r"\s*\^\s*"+re.escape(old[0])+r"\b"
        if re.search(pattern,context,re.I):
            return text[:old.start()]+combined+text[old.end():]
        return text
    return text


def check_glyphs(image, text, weak, read):
    # Joined pen strokes may split a single glyph. Never guess a word from a
    # dictionary. Require agreement of two ink scales and the colour capture.
    literal = re.compile(r'"([A-Za-z]{5,30})"')
    matches = list(literal.finditer(text))
    if len(matches)!=1 or not any(matches[0][0] in token for token in weak):
        return text
    old = matches[0][1]
    blue = cv2.subtract(image[:,:,0],image[:,:,2])
    if np.mean(blue>40)<.003:
        return text
    ink = np.uint8(255-np.clip(blue.astype(float)*5,0,255))
    alt = None
    for a,scale in ((ink,.67),(image,.67),(ink,.5)):
        small = cv2.resize(a,None,fx=scale,fy=scale)
        values = literal.findall(read(small,COPY)[0])
        if len(values)!=1 or (alt and alt!=values[0]):
            return text
        alt = values[0]
        if len(old)!=len(alt)+1 or old[2:]!=alt[1:]:
            return text
    return text[:matches[0].start(1)]+alt+text[matches[0].end(1):]


def review_layout(image, text, weak, read, warnings):
    if not text.strip() or min(image.shape[:2]) < 120:
        return text
    scale = min(1., 2400/max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    rows = ink_rows(image)
    if len(rows)<2:
        return text
    result = strike_prefix(image,text,rows,read,warnings)
    result = above_note(image,rows,result,read)
    result = below_note(image,result,read)
    if len(text.splitlines())<=16:
        result = check_glyphs(image,result,weak,read)
    return align_indents(rows,result,image,read)
