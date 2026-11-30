from collections import OrderedDict
import math
from typing import Dict, List, Optional, Tuple
import pygame

from gui.config import WINDOW_HEIGHT, WINDOW_WIDTH
from gui.text_cache import LRUTextCache


class MenuRenderer:
    """
    Renders the 'Playing with Fire 2' retro pre-game wizard menu:
    - Procedural textured dark stone background with cinema bars.
    - Fire-gradient logo banner and procedural character mascot.
    - Bounded LRU caches for text and bevelled retro option buttons.
    """

    MAX_TEXT_CACHE_SIZE: int = 256
    MAX_BUTTON_CACHE_SIZE: int = 64

    STORY_LINES: Tuple[str, ...] = (
        "YOU HAVE LOST YOUR MATES, YOU'RE ON YOUR OWN.",
        "THE LOCAL NEIGHBORHOOD GANG ARE HUNTING YOU DOWN.",
        "BLAST YOUR WAY TO THEM BEFORE THEY KILL YOU!!",
    )

    def __init__(self) -> None:
        self._lru_text_cache = LRUTextCache(self.MAX_TEXT_CACHE_SIZE)
        self._text_cache = self._lru_text_cache.entries
        self._button_cache: "OrderedDict[Tuple[str, bool, int, int], pygame.Surface]" = OrderedDict()

        retro_fonts = ["PressStart2P", "Courier New", "Consolas", "DejaVu Sans Mono", "monospace"]
        matched_retro = pygame.font.match_font(retro_fonts, bold=True)
        if matched_retro:
            self.font_story = pygame.font.Font(matched_retro, 16)
            self.font_step_title = pygame.font.Font(matched_retro, 18)
            self.font_button = pygame.font.Font(matched_retro, 18)
            self.font_hint = pygame.font.Font(matched_retro, 14)
        else:
            self.font_story = pygame.font.SysFont(retro_fonts, 16, bold=True)
            self.font_step_title = pygame.font.SysFont(retro_fonts, 18, bold=True)
            self.font_button = pygame.font.SysFont(retro_fonts, 18, bold=True)
            self.font_hint = pygame.font.SysFont(retro_fonts, 14, bold=True)

        self._menu_bg_surface = self._build_retro_menu_bg()
        self._logo_surface = self._build_pwf2_logo()

    def _render_text_cached(
        self,
        font: pygame.font.Font,
        text: str,
        color: Tuple[int, int, int],
    ) -> pygame.Surface:
        self._lru_text_cache.max_size = self.MAX_TEXT_CACHE_SIZE
        return self._lru_text_cache.render(font, text, color)

    @staticmethod
    def _build_retro_menu_bg() -> pygame.Surface:
        """Pre-renders the dark textured stone/asphalt background with top/bottom cinema bars."""
        surf = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        base_r, base_g, base_b = 48, 43, 37
        surf.fill((base_r, base_g, base_b))

        tile_size = 64
        grain_tile = pygame.Surface((tile_size, tile_size))
        grain_tile.fill((base_r, base_g, base_b))
        seed = 1337
        for y in range(0, tile_size, 2):
            for x in range(0, tile_size, 2):
                seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                delta = ((seed >> 16) % 13) - 6
                col = (
                    max(24, min(72, base_r + delta)),
                    max(20, min(66, base_g + delta)),
                    max(16, min(58, base_b + delta)),
                )
                grain_tile.fill(col, (x, y, 2, 2))

        if pygame.display.get_surface() is not None:
            grain_tile = grain_tile.convert()
        for y in range(0, WINDOW_HEIGHT, tile_size):
            for x in range(0, WINDOW_WIDTH, tile_size):
                surf.blit(grain_tile, (x, y))

        bar_h = 26
        pygame.draw.rect(surf, (28, 25, 21), (0, 0, WINDOW_WIDTH, bar_h))
        pygame.draw.rect(surf, (28, 25, 21), (0, WINDOW_HEIGHT - bar_h, WINDOW_WIDTH, bar_h))
        pygame.draw.line(surf, (65, 58, 50), (0, bar_h), (WINDOW_WIDTH, bar_h), 1)
        pygame.draw.line(
            surf, (65, 58, 50), (0, WINDOW_HEIGHT - bar_h - 1), (WINDOW_WIDTH, WINDOW_HEIGHT - bar_h - 1), 1
        )

        if pygame.display.get_surface() is not None:
            surf = surf.convert()
        return surf

    @staticmethod
    def _render_fire_text(text: str, font: pygame.font.Font) -> pygame.Surface:
        """Renders bold text with a dark outline and yellow-to-red vertical fire gradient."""
        base_mask = font.render(text, True, (255, 255, 255))
        w, h = base_mask.get_size()
        pad = 6
        out = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)

        outline_surf = font.render(text, True, (22, 14, 8))
        for dy in range(-4, 6):
            for dx in range(-4, 6):
                if dx * dx + dy * dy <= 20:
                    out.blit(outline_surf, (pad + dx, pad + dy))

        grad = pygame.Surface((w, h), pygame.SRCALPHA)
        for y in range(h):
            t = y / max(1, h - 1)
            if t < 0.45:
                u = t / 0.45
                r = 255
                g = int(248 - u * 55)
                b = int(45 - u * 35)
            else:
                u = (t - 0.45) / 0.55
                r = int(255 - u * 35)
                g = int(193 - u * 155)
                b = 10
            pygame.draw.line(grad, (r, g, b, 255), (0, y), (w - 1, y))

        grad.blit(base_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        out.blit(grad, (pad, pad))
        return out

    @classmethod
    def _build_pwf2_logo(cls) -> pygame.Surface:
        """Builds the 'Playing with Fire 2' logo banner with the character mascot."""
        logo_w, logo_h = 460, 210
        surf = pygame.Surface((logo_w, logo_h), pygame.SRCALPHA)

        serif_fonts = ["Georgia", "Times New Roman", "DejaVu Serif", "serif"]
        matched_serif = pygame.font.match_font(serif_fonts, bold=True)
        if matched_serif:
            font_big = pygame.font.Font(matched_serif, 64)
            font_mid = pygame.font.Font(matched_serif, 42)
            font_sup = pygame.font.Font(matched_serif, 46)
        else:
            font_big = pygame.font.SysFont(serif_fonts, 64, bold=True)
            font_mid = pygame.font.SysFont(serif_fonts, 42, bold=True)
            font_sup = pygame.font.SysFont(serif_fonts, 46, bold=True)

        playing_surf = cls._render_fire_text("Playing", font_big)
        with_surf = cls._render_fire_text("with", font_mid)
        fire_surf = cls._render_fire_text("Fire", font_big)

        sup_outline = font_sup.render("2", True, (18, 24, 38))
        sup_fill = font_sup.render("2", True, (75, 165, 245))
        sup_hi = font_sup.render("2", True, (165, 220, 255))

        surf.blit(playing_surf, (logo_w // 2 - playing_surf.get_width() // 2 + 10, 4))
        surf.blit(with_surf, (logo_w // 2 - with_surf.get_width() // 2 - 5, 72))
        fire_x = logo_w // 2 - fire_surf.get_width() // 2 + 28
        fire_y = 112
        surf.blit(fire_surf, (fire_x, fire_y))

        s2_x = fire_x + fire_surf.get_width() - 4
        s2_y = fire_y - 8
        for dy in range(-3, 5):
            for dx in range(-3, 5):
                if dx * dx + dy * dy <= 12:
                    surf.blit(sup_outline, (s2_x + dx, s2_y + dy))
        surf.blit(sup_fill, (s2_x, s2_y))
        surf.blit(
            sup_hi,
            (s2_x - 1, s2_y - 1),
            area=pygame.Rect(0, 0, sup_hi.get_width(), sup_hi.get_height() // 2),
        )

        mx, my = 112, 132
        pygame.draw.ellipse(surf, (18, 16, 14, 210), (mx - 26, my + 42, 52, 18))
        pygame.draw.ellipse(surf, (20, 24, 34), (mx - 18, my + 38, 16, 11))
        pygame.draw.ellipse(surf, (20, 24, 34), (mx + 2, my + 38, 16, 11))
        pygame.draw.rect(surf, (20, 30, 55), (mx - 14, my + 12, 28, 30), border_radius=5)
        pygame.draw.rect(surf, (45, 105, 215), (mx - 12, my + 14, 24, 26), border_radius=4)
        pygame.draw.line(surf, (25, 55, 125), (mx, my + 28), (mx, my + 39), 2)
        pygame.draw.rect(surf, (30, 25, 20), (mx - 13, my + 25, 26, 5))
        pygame.draw.rect(surf, (215, 180, 45), (mx - 3, my + 25, 6, 5))
        pygame.draw.circle(surf, (22, 18, 15), (mx, my - 2), 18)
        pygame.draw.circle(surf, (232, 182, 142), (mx, my - 2), 15)
        pygame.draw.rect(surf, (30, 24, 20), (mx - 11, my - 5, 9, 6), 1)
        pygame.draw.rect(surf, (30, 24, 20), (mx + 2, my - 5, 9, 6), 1)
        pygame.draw.rect(surf, (245, 245, 245), (mx - 9, my - 4, 5, 4))
        pygame.draw.rect(surf, (245, 245, 245), (mx + 4, my - 4, 5, 4))
        pygame.draw.rect(surf, (20, 20, 25), (mx - 7, my - 3, 2, 2))
        pygame.draw.rect(surf, (20, 20, 25), (mx + 6, my - 3, 2, 2))
        pygame.draw.line(surf, (95, 55, 40), (mx - 4, my + 6), (mx + 4, my + 6), 2)
        pygame.draw.ellipse(surf, (20, 30, 55), (mx - 19, my - 24, 38, 22))
        pygame.draw.ellipse(surf, (55, 130, 235), (mx - 17, my - 22, 34, 18))
        pygame.draw.rect(surf, (35, 95, 195), (mx - 17, my - 11, 34, 6), border_radius=2)
        for rx in range(mx - 12, mx + 14, 6):
            pygame.draw.line(surf, (25, 65, 145), (rx, my - 11), (rx, my - 6), 1)

        pygame.draw.circle(surf, (232, 182, 142), (mx - 22, my + 18), 5)
        pygame.draw.line(surf, (165, 115, 65), (mx - 22, my + 18), (mx - 22, my + 4), 3)
        pygame.draw.polygon(surf, (235, 65, 15), [(mx - 27, my + 4), (mx - 22, my - 10), (mx - 17, my + 4)])
        pygame.draw.polygon(surf, (255, 215, 35), [(mx - 25, my + 4), (mx - 22, my - 5), (mx - 19, my + 4)])

        pygame.draw.circle(surf, (232, 182, 142), (mx + 19, my + 19), 5)
        pygame.draw.rect(surf, (25, 15, 15), (mx + 15, my + 13, 10, 20), border_radius=2)
        pygame.draw.rect(surf, (220, 40, 30), (mx + 16, my + 14, 8, 18), border_radius=1)
        pygame.draw.line(surf, (220, 200, 150), (mx + 20, my + 13), (mx + 24, my + 8), 2)

        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()
        return surf

    def _draw_retro_button(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        label: str,
        is_selected: bool,
        loading_phase: Optional[int] = None,
    ) -> None:
        is_loading = loading_phase is not None
        if not is_loading:
            cache_key = (label, is_selected, rect.width, rect.height)
            btn_surf = self._button_cache.get(cache_key)
            if btn_surf is not None:
                self._button_cache.move_to_end(cache_key)
                surface.blit(btn_surf, rect.topleft)
                return

        btn_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        local_rect = pygame.Rect(0, 0, rect.width, rect.height)

        if is_selected or is_loading:
            fill_col = (244, 206, 22)
            hi_col = (255, 240, 120)
            sh_col = (182, 142, 10)
            div_dark = (145, 112, 8)
            div_light = (255, 235, 110)
            txt_hi_col = (255, 242, 155)
        else:
            fill_col = (138, 138, 138)
            hi_col = (182, 182, 182)
            sh_col = (90, 90, 90)
            div_dark = (88, 88, 88)
            div_light = (172, 172, 172)
            txt_hi_col = (176, 176, 176)

        border_col = (22, 18, 14)

        pygame.draw.rect(btn_surf, fill_col, local_rect, border_radius=6)
        pygame.draw.line(btn_surf, hi_col, (4, 2), (local_rect.right - 5, 2), 2)
        pygame.draw.line(btn_surf, hi_col, (2, 4), (2, local_rect.bottom - 5), 2)
        pygame.draw.line(
            btn_surf, sh_col, (4, local_rect.bottom - 3), (local_rect.right - 5, local_rect.bottom - 3), 2
        )
        pygame.draw.line(
            btn_surf, sh_col, (local_rect.right - 3, 4), (local_rect.right - 3, local_rect.bottom - 5), 2
        )
        pygame.draw.rect(btn_surf, border_col, local_rect, 2, border_radius=6)

        arrow_box_w = 46
        div_x = arrow_box_w
        pygame.draw.line(btn_surf, div_dark, (div_x, 3), (div_x, local_rect.bottom - 4), 2)
        pygame.draw.line(btn_surf, div_light, (div_x + 2, 3), (div_x + 2, local_rect.bottom - 4), 1)

        acx = arrow_box_w // 2
        acy = local_rect.centery
        arrow_col = (24, 22, 20)
        if is_loading and loading_phase is not None:
            # Draw animated rotating spinner arc inside the left compartment
            r = 9
            angle_start = (loading_phase * 0.22) % (2.0 * math.pi)
            angle_end = angle_start + math.pi * 1.35
            arc_rect = pygame.Rect(acx - r, acy - r, r * 2, r * 2)
            pygame.draw.arc(btn_surf, arrow_col, arc_rect, angle_start, angle_end, 3)
            dots = "." * ((loading_phase // 12) % 4)
            display_label = f"LOADING AI{dots}"
        else:
            pygame.draw.line(btn_surf, arrow_col, (acx - 7, acy), (acx + 5, acy), 2)
            pygame.draw.polygon(
                btn_surf,
                arrow_col,
                [(acx + 1, acy - 5), (acx + 7, acy), (acx + 1, acy + 5)],
            )
            display_label = label

        text_center_x = div_x + (local_rect.width - arrow_box_w) // 2
        text_center_y = local_rect.centery

        hi_surf = self._render_text_cached(self.font_button, display_label, txt_hi_col)
        txt_surf = self._render_text_cached(self.font_button, display_label, (22, 22, 32))
        tx = text_center_x - txt_surf.get_width() // 2
        ty = text_center_y - txt_surf.get_height() // 2
        btn_surf.blit(hi_surf, (tx + 1, ty + 1))
        btn_surf.blit(txt_surf, (tx, ty))

        if pygame.display.get_surface() is not None:
            btn_surf = btn_surf.convert_alpha()
        if not is_loading:
            if len(self._button_cache) >= self.MAX_BUTTON_CACHE_SIZE:
                self._button_cache.popitem(last=False)
            self._button_cache[cache_key] = btn_surf
        surface.blit(btn_surf, rect.topleft)

    def render(
        self,
        surface: pygame.Surface,
        step_heading: str,
        options: List[str],
        selected_index: int,
        breadcrumb_text: Optional[str],
        footer_text: str,
        subtitle_text: Optional[str] = None,
        loading_index: Optional[int] = None,
        loading_phase: int = 0,
    ) -> Dict[int, pygame.Rect]:
        hitboxes: Dict[int, pygame.Rect] = {}
        surface.blit(self._menu_bg_surface, (0, 0))

        logo_x = WINDOW_WIDTH // 2 - self._logo_surface.get_width() // 2
        logo_y = 66
        surface.blit(self._logo_surface, (logo_x, logo_y))

        story_y = 304
        for line in self.STORY_LINES:
            shadow = self._render_text_cached(self.font_story, line, (18, 15, 12))
            fg = self._render_text_cached(self.font_story, line, (242, 242, 242))
            lx = WINDOW_WIDTH // 2 - fg.get_width() // 2
            surface.blit(shadow, (lx + 2, story_y + 2))
            surface.blit(fg, (lx, story_y))
            story_y += 24

        step_shadow = self._render_text_cached(self.font_step_title, step_heading, (18, 15, 12))
        step_fg = self._render_text_cached(self.font_step_title, step_heading, (255, 218, 55))
        sx = WINDOW_WIDTH // 2 - step_fg.get_width() // 2
        sy = story_y + 18
        surface.blit(step_shadow, (sx + 2, sy + 2))
        surface.blit(step_fg, (sx, sy))

        btn_w, btn_h = 390, 42
        btn_x = WINDOW_WIDTH // 2 - btn_w // 2
        btn_y = sy + 36
        btn_gap = 12

        for idx, opt_label in enumerate(options):
            rect = pygame.Rect(btn_x, btn_y + idx * (btn_h + btn_gap), btn_w, btn_h)
            hitboxes[idx] = rect
            self._draw_retro_button(
                surface,
                rect,
                opt_label,
                is_selected=(idx == selected_index),
                loading_phase=(loading_phase if loading_index == idx else None),
            )

        if subtitle_text:
            sub_y = btn_y + len(options) * (btn_h + btn_gap) + 4
            sub_surf = self._render_text_cached(self.font_hint, subtitle_text, (235, 210, 120))
            surface.blit(sub_surf, (WINDOW_WIDTH // 2 - sub_surf.get_width() // 2, sub_y))

        if breadcrumb_text:
            crumb_surf = self._render_text_cached(self.font_hint, breadcrumb_text, (205, 200, 190))
            surface.blit(
                crumb_surf,
                (WINDOW_WIDTH // 2 - crumb_surf.get_width() // 2, WINDOW_HEIGHT - 82),
            )

        foot_surf = self._render_text_cached(self.font_hint, footer_text, (170, 165, 155))
        surface.blit(
            foot_surf,
            (WINDOW_WIDTH // 2 - foot_surf.get_width() // 2, WINDOW_HEIGHT - 54),
        )

        pygame.display.flip()
        return hitboxes
