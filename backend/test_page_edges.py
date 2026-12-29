"""Geometric regression tests independent of OCR and specific user documents."""
import unittest
import cv2
import numpy as np

if __package__:
    from .scanpage import monochrome, paper_outline, portrait_scan, portrait_turns, rectify
else:
    from scanpage import monochrome, paper_outline, portrait_scan, portrait_turns, rectify


def sample(background,quad,shade=0,table=False):
    h,w = 860,1040
    img = np.full((h,w,3),background,np.uint8)
    paper = np.full((750,550,3),234,np.uint8)
    if shade:
        paper[:]=np.linspace(234-shade,234,550).astype(np.uint8)[None,:,None]
    for y in range(45,730,65):
        cv2.putText(paper,"Page 123",(10,y),cv2.FONT_HERSHEY_SIMPLEX,1,(22,31,40),2)
    if table:
        cv2.rectangle(paper,(23,22),(514,680),(12,15,19),4)
    for x,y in [(13,14),(531,14),(13,727),(531,727)]:
        cv2.circle(paper,(x,y),6,(10,12,240),-1)
    T=cv2.getPerspectiveTransform(np.float32([[0,0],[549,0],[549,749],[0,749]]),np.float32(quad))
    return cv2.warpPerspective(paper,T,(w,h),dst=img,borderMode=cv2.BORDER_TRANSPARENT)


CASES = [
 (42,[(155,35),(760,92),(854,789),(98,762)],80,True),
 (200,[(274,60),(759,55),(760,771),(243,775)],0,False),
 (20,[(475,18),(933,352),(578,807),(84,450)],120,False),
 (95,[(1,54),(673,58),(662,806),(1,819)],0,False),
 (12,[(56,57),(1023,22),(1000,764),(8,808)],65,True),
 (140,[(195,75),(804,34),(857,742),(90,780)],50,False),
 (211,[(140,117),(866,47),(831,741),(153,686)],0,True)]


class PageEdges(unittest.TestCase):
    def test_four_corner_markers_survive(self):
        for args in CASES:
            with self.subTest(background=args[0]):
                image = sample(*args)
                outline = paper_outline(image)
                self.assertIsNotNone(outline)
                self.assertLess(np.linalg.norm(outline[0]-args[1],axis=1).max(),6)
                cropped = rectify(image)
                marks = np.uint8(cropped[:,:,2].astype(int)-cropped[:,:,0]>140)
                self.assertEqual(cv2.connectedComponents(marks)[0]-1,4)

    def test_no_paper_edge_keeps_frame(self):
        for fill in (3,-1):
            image = np.full((720,960,3),245,np.uint8)
            cv2.rectangle(image,(120,200),(850,560),(15,15,15),fill)
            self.assertIs(rectify(image), image)

    def test_bowed_edge_does_not_leave_a_dark_wedge(self):
        image = np.full((900,720,3),25,np.uint8)
        curve = [[x,round(50+29*np.sin(np.pi*(x-60)/600))] for x in range(60,661)]
        border = np.int32(curve+[[660,850],[60,850]])
        cv2.fillPoly(image,[border],(210,210,210))
        cv2.putText(image,"Page",(72,132),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
        out = portrait_scan(rectify(image))
        self.assertLess(np.mean(out[:40]==0),.01)
        self.assertGreater(np.sum(out[40:120]==0),120)

    def test_upside_down_page_is_turned(self):
        def page(align):
            sheet = np.full((1400,1000,3),240,np.uint8)
            for i,y in enumerate(range(110,1300,48)):
                text = "sample line of text"[:7+(i*5)%13]
                width = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,1.3,2)[0][0]
                x = dict(left=80,centre=(1000-width)//2)[align]
                cv2.putText(sheet,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,1.3,(30,30,30),2)
            return monochrome(sheet)
        left = page("left")
        self.assertEqual(portrait_turns(left),0)
        self.assertEqual(portrait_turns(np.ascontiguousarray(np.rot90(left,2))),2)
        # Without a clear margin the photo keeps the direction it was taken in.
        self.assertEqual(portrait_turns(np.ascontiguousarray(np.rot90(page("centre"),2))),0)
