"""Paper contrast and page orientation independent of the OCR engines."""
import cv2
import numpy as np


def ordered_quad(points):
    # Cyclic order also works when two corners have identical x+y.
    centre = points.mean(axis=0)
    delta = points-centre
    ring = points[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    return np.roll(ring, -int(np.argmin(ring.sum(axis=1))), axis=0).astype(np.float32)


def edge_support(gray, quad):
    """Check both sides of each edge. Printed boxes have paper on both sides."""
    h, w = gray.shape
    distance = max(3, min(h,w)*.018)
    fractions = np.linspace(.08,.92,36)[:,None]
    scores = []
    for a,b in zip(quad,np.roll(quad,-1,axis=0)):
        dx,dy = b-a
        normal = np.array([-dy,dx])*distance/np.hypot(dx,dy)
        xy = a+fractions*(b-a)
        inside, outside = (np.rint(xy+factor*normal).astype(int) for factor in (1.5,-1))
        valid = np.all((outside>=0)&(outside<[w,h])&(inside>=0)&(inside<[w,h]),axis=1)
        if valid.sum()<8:
            continue
        # Multiple depths prevent a printed border from hiding the paper.
        samples = []
        for factor in (.5,1.,1.5):
            x,y = np.rint(xy[valid]+factor*normal).astype(int).T
            samples.append(gray[y,x])
        outer = gray[outside[valid,1],outside[valid,0]].astype(float)
        contrast = np.median(samples,axis=0)-outer
        scores.append(np.mean(np.clip((contrast-4)/20,0,1)))
    if len(scores)<3 or min(scores)<.23 or np.mean(scores)<.52:
        return 0
    return np.mean(scores)


def paper_outline(image):
    h,w = image.shape[:2]
    scale = min(1.,1400/max(h,w))
    sample = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY),(5,5),0)
    size = gray.size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    otsu = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[0]
    edges = cv2.Canny(gray,45,140)
    masks = [(edges,False),(cv2.morphologyEx(edges,cv2.MORPH_CLOSE,kernel),False)]
    # Lighting gradients can move the global threshold into the sheet itself.
    sh,sw = gray.shape
    rim = np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]))
    body = gray[sh//4:3*sh//4:4,sw//4:3*sw//4:4]
    midpoint = (np.median(rim)+np.median(body))*.5
    for cut in (otsu,otsu*.85,otsu*1.12,midpoint):
        mask = np.uint8(gray>cut)
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        masks.append((cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel),True))
    best = None
    best_score = 0
    for mask, filled in masks:
        contours = cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:10]:
            area = cv2.contourArea(contour)
            if area < .12*size:
                break
            perimeter = cv2.arcLength(contour,True)
            for epsilon in (.015,.025,.04):
                approx = cv2.approxPolyDP(contour,epsilon*perimeter,True)
                if len(approx)!=4 or not cv2.isContourConvex(approx):
                    continue
                ratio = area/cv2.contourArea(approx)
                if not .90 < ratio < 1.08:
                    continue
                quad = ordered_quad(approx[:,0,:])
                support = edge_support(gray,quad)
                if not support:
                    continue
                score = support + area/size - abs(1-ratio) + (.02 if filled else 0)
                if score>best_score:
                    best_score = score
                    best = quad/scale, contour/scale if filled else None
                break
    return best


def rectify(image: np.ndarray) -> np.ndarray:
    outline = paper_outline(image)
    if outline is None:
        return image
    corners, contour = outline
    return warp_page(image, corners, contour)


def warp_page(image, corners, contour=None):
    tl,tr,br,bl = corners
    width = round(max(np.linalg.norm(br-bl),np.linalg.norm(tr-tl)))
    height = round(max(np.linalg.norm(bl-tl),np.linalg.norm(br-tr)))
    if min(width,height)<32:
        return image
    target = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    matrix = cv2.getPerspectiveTransform(corners,target)
    result = cv2.warpPerspective(image,matrix,(width,height),borderMode=cv2.BORDER_REPLICATE)
    if contour is not None:
        # Keep the actual contour at bowed edges instead of cutting a straight
        # strip through the page. Fill holes so dark writing remains intact.
        boundary = cv2.perspectiveTransform(contour.astype(np.float32),matrix)
        paper = np.zeros((height,width),np.uint8)
        cv2.drawContours(paper,[np.rint(boundary).astype(np.int32)],0,255,cv2.FILLED)
        # Account for the transition band introduced by downsampling and
        # interpolation, including one-pixel seams along the warped edge.
        radius = max(2,round(max(image.shape[:2])/550))
        paper = cv2.erode(paper,np.ones((2*radius+1,)*2,np.uint8),
                          borderType=cv2.BORDER_CONSTANT,borderValue=0)
        # Match local lighting at the rim. A single bright fill colour would
        # create black seams against shaded paper during adaptive thresholding.
        outside = paper == 0
        step = max(1,int(np.ceil(max(width,height)/900)))
        weights = (paper[::step,::step]>0).astype(np.float32)
        patch = result[::step,::step]*weights[:,:,None]
        kernel = (35,35)
        mass = cv2.blur(weights,kernel)
        shade = cv2.blur(patch,kernel)/np.maximum(mass[:,:,None],.001)
        shade[mass<.02] = np.median(result[::16,::16],axis=(0,1))
        result[outside] = cv2.resize(shade.astype(np.uint8),(width,height))[outside]
    return result


def monochrome(image: np.ndarray, *, clean_corners=False) -> np.ndarray:
    """Use local paper brightness to retain faint ink in uneven light."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    size = max(15, min(81, (min(gray.shape)//24) | 1))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    # Keep solid dark shapes, including thick strokes and filled graphics.
    normalized[gray < 60] = 0
    # Clear only dark connected edge strips, never crop through the writing.
    mask = cv2.threshold(normalized, 215, 255, cv2.THRESH_BINARY)[1]
    if gray.mean() < 95:
        return mask
    for view in (mask,mask.T):
        height,width = view.shape
        for side in (view,view[::-1]):
            edge = side[:max(2,height//24)]
            _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(edge==0))
            for index,(x,y,bw,bh,area) in enumerate(stats[1:],1):
                corner = (clean_corners and (x == 0 or x+bw == width)
                          and bw > .16*width and bw > 7*bh and area > bw*4)
                if y == 0 and (bw > .27*width or corner) and bh < len(edge) and area > bw * 1.5:
                    edge[labels==index] = 255
    return mask


def upside_down(page):
    """Text lines start at a shared margin and end unevenly. Turn only when both signs are clear."""
    h,w = page.shape
    core = page[h//30:h-h//30,w//30:w-w//30] == 0
    rows = np.count_nonzero(core,axis=1) > .004*w
    edges = np.flatnonzero(np.diff(np.r_[0,rows.astype(np.int8),0]))
    starts, ends = [], []
    for top,bottom in edges.reshape(-1,2):
        ink = np.flatnonzero(core[top:bottom].any(axis=0))
        # Skip specks, ruled lines, and pictures.
        if h/220 < bottom-top < h/18 and ink[-1]-ink[0] > .08*w:
            starts.append(ink[0])
            ends.append(core.shape[1]-1-ink[-1])
    if len(starts) < 8:
        return False
    def ragged(values):
        return np.mean(np.abs(np.array(values)-np.median(values)) > .02*w)
    left, right = np.array_split(core,2,axis=1)
    return bool(ragged(ends) < .25 and ragged(starts) > ragged(ends)+.25 and right.sum() > 1.05*left.sum())


def portrait_turns(page):
    if page.shape[1] > page.shape[0]:
        # Compare the two portrait rotations without running a text model.
        # In left-to-right documents, lines share a left margin.
        page = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
        h,w = page.shape
        core = page[h//30:h-h//30,w//30:w-w//30] == 0
        left, right = np.array_split(core, 2, axis=1)
        if right.sum() > 1.12 * left.sum():
            return 3
        return 1
    return 2 if upside_down(page) else 0


def portrait_scan(image: np.ndarray, turns=None) -> np.ndarray:
    page = monochrome(image, clean_corners=True)
    return np.ascontiguousarray(np.rot90(page,-(portrait_turns(page) if turns is None else turns)))
