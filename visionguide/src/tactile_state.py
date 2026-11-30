class TactileState:
    """Confirm visible geometric changes on consecutive frames."""

    def __init__(self, confirmation_frames=3):
        self.confirmation_frames = confirmation_frames
        self.candidate = "unknown"
        self.streak = 0
        self.previous = "unknown"

    def update(self, candidate):
        self.streak = self.streak + 1 if candidate == self.candidate else 1
        self.candidate = candidate
        state = candidate if self.streak >= self.confirmation_frames else "unknown"
        changed = state != self.previous
        self.previous = state
        return state, changed


def tactile_state(points, heading, occupied):
    if not points:
        return "unknown"
    if occupied:
        return "possible_occlusion"
    if any(b[1] - a[1] > 3 for a, b in zip(points, points[1:])):
        return "possible_gap"
    if heading in {"left", "right"}:
        return "turn"
    return "visible"
