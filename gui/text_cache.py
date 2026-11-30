from collections import OrderedDict
from typing import Tuple
import pygame


class LRUTextCache:
    """Bounded LRU cache for pre-rendered Pygame text surfaces."""

    def __init__(self, max_size: int = 256) -> None:
        self.max_size = max(1, int(max_size))
        self.entries: "OrderedDict[Tuple[int, str, Tuple[int, int, int]], pygame.Surface]" = OrderedDict()

    def render(
        self,
        font: pygame.font.Font,
        text: str,
        color: Tuple[int, int, int],
    ) -> pygame.Surface:
        key = (id(font), text, (int(color[0]), int(color[1]), int(color[2])))
        cached = self.entries.get(key)
        if cached is not None:
            self.entries.move_to_end(key)
            return cached

        surf = font.render(text, True, color)
        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()
        if len(self.entries) >= self.max_size:
            self.entries.popitem(last=False)
        self.entries[key] = surf
        return surf

    def clear(self) -> None:
        self.entries.clear()
