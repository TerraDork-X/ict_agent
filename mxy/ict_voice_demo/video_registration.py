"""Track a user-selected static landmark near a signal."""
import cv2
import numpy as np


class VideoRegistration:
    def __init__(self, reference, anchor, radius=100):
        x1, y1, x2, y2 = anchor
        h, w = reference.shape[:2]
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Anchor rectangle is outside the reference")
        self.origin = x1, y1
        self.search = max(0, x1-radius), max(0, y1-radius), min(w, x2+radius), min(h, y2+radius)
        self.template = self.gray(reference[y1:y2, x1:x2])
        if self.template.std() < 5:
            raise ValueError("Anchor must contain a textured landmark")
        self.size = w, h

    @staticmethod
    def gray(frame):
        return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 9), 0)

    def align(self, frame):
        x1, y1, x2, y2 = self.search
        scores = cv2.matchTemplate(self.gray(frame[y1:y2, x1:x2]), self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < .82:
            return None
        dx, dy = self.origin[0] - x - x1, self.origin[1] - y - y1
        return cv2.warpAffine(frame, np.float32([[1, 0, dx], [0, 1, dy]]), self.size)
