from dataclasses import dataclass

@dataclass
class Bbox:
    left: int     # x-coordinate of the left corner
    top: int      # y-coordinate of the top corner
    right: int    # x-coordinate of the right corner
    bottom: int   # y-coordinate of the bottom corner
