"""The 13 bones scored by the TW3 RUS method, in marking order."""

BONES = [
    ("radius", "Distal radius", "Growth plate at the wrist end of the radius (forearm bone on the thumb side)"),
    ("ulna", "Distal ulna", "Growth plate at the wrist end of the ulna (forearm bone on the little finger side)"),
    ("mc1", "Metacarpal 1", "Thumb: base of the metacarpal, near the wrist"),
    ("mc3", "Metacarpal 3", "Middle finger: head of the metacarpal, at the knuckle"),
    ("mc5", "Metacarpal 5", "Little finger: head of the metacarpal, at the knuckle"),
    ("pp1", "Proximal phalanx 1", "Thumb: base of the first finger bone, just past the knuckle"),
    ("pp3", "Proximal phalanx 3", "Middle finger: base of the first finger bone, just past the knuckle"),
    ("pp5", "Proximal phalanx 5", "Little finger: base of the first finger bone, just past the knuckle"),
    ("mp3", "Middle phalanx 3", "Middle finger: base of the middle bone"),
    ("mp5", "Middle phalanx 5", "Little finger: base of the middle bone"),
    ("dp1", "Distal phalanx 1", "Thumb: base of the fingertip bone"),
    ("dp3", "Distal phalanx 3", "Middle finger: base of the fingertip bone"),
    ("dp5", "Distal phalanx 5", "Little finger: base of the fingertip bone"),
]
KEYS = [b[0] for b in BONES]

# Example shown in the marking tool: an RSNA training film that is not in the marking list.
GUIDE_ID = "13333"
GUIDE_POINTS = {"radius": [309, 573], "ulna": [250, 579], "mc1": [374, 487], "mc3": [305, 343], "mc5": [224.5, 371], "pp1": [442, 408], "pp3": [309.5, 302.5], "pp5": [211, 343], "mp3": [311.5, 194], "mp5": [171.5, 275], "dp1": [488.5, 354], "dp3": [306.5, 126], "dp5": [151.5, 237]}
