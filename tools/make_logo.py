"""Draws the logo: noise becomes clear lines. Needs fonttools and brotli."""

from __future__ import annotations

from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
WEB, OUT = ROOT / "src" / "truthchecker" / "app" / "web", ROOT / "docs" / "pictures"
CLOTH, ROSE, INK, PAPER = "#6e1423", "#d9667a", "#1c2b4a", "#ffffff"


def mark(noise: str, clear: str, stripes: int = 5) -> str:
    """Noise comes in on the left and leaves as straight lines. All stripes have the same height, so both halves fit together."""
    gap = 64 / stripes
    half, up, step, wild, calm = gap * 0.28, gap * 0.36, gap * 0.625, "", ""
    for k in range(stripes):
        y, points, x, side = gap * (k + 0.5), [(32.0, gap * (k + 0.5))], 32 - step / 2, -1
        while x > -step:
            points.append((x, y + side * up))
            x, side = x - step, -side
        edge = [(a, b - half) for a, b in points] + [(a, b + half) for a, b in reversed(points)]
        wild += "M" + "L".join(f"{a:.2f} {b:.2f}" for a, b in edge) + "Z"
        calm += f"M32 {y - half:.2f}H66V{y + half:.2f}H32Z"
    name = f"disc{stripes}"
    return (
        f'<defs><clipPath id="{name}"><circle cx="32" cy="32" r="32"/></clipPath></defs>'
        f'<g clip-path="url(#{name})"><path d="{wild}" fill="{noise}"/><path d="{calm}" fill="{clear}"/></g>'
    )


def letters(text: str, size: float, x: float, y: float, weight: float) -> tuple[str, float]:
    """Text as outlines, so that it looks the same where the typeface is missing."""
    font = TTFont(WEB / "anek.woff2")
    axes = {a.axisTag: (a.minValue, a.maxValue) for a in font["fvar"].axes}
    font = instantiateVariableFont(
        font, {k: min(max({"wght": weight, "wdth": 104}.get(k, lo), lo), hi) for k, (lo, hi) in axes.items()}
    )
    glyphs, names, scale, out = font.getGlyphSet(), font.getBestCmap(), size / font["head"].unitsPerEm, []
    for c in text:
        pen = SVGPathPen(glyphs, lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
        glyphs[names[ord(c)]].draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
        out.append(pen.getCommands())
        x += glyphs[names[ord(c)]].width * scale
    return "".join(out), x


def svg(width: float, height: float, body: str, title: str = "Intraday Truth Checker") -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" role="img"><title>{title}</title>{body}</svg>\n'


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (WEB / "icon.svg").write_text(svg(64, 64, mark(CLOTH, INK, 4)), encoding="utf-8")  # fewer stripes for a small picture
    (OUT / "mark.svg").write_text(svg(64, 64, mark(CLOTH, INK)), encoding="utf-8")
    first, a = letters("Intraday", 30, 80, 25, 520)
    second, b = letters("Truth Checker", 30, 80, 57, 700)
    for name, noise, color in (("logo", CLOTH, INK), ("logo_dark", ROSE, PAPER)):
        words = f'<path d="{first}{second}" fill="{color}"/>'
        (OUT / f"{name}.svg").write_text(svg(max(a, b) + 4, 64, mark(noise, color) + words), encoding="utf-8")
    big, _ = letters("Intraday Truth Checker", 84, 90, 392, 700)
    line, _ = letters("Is the profit real, or just luck?", 46, 90, 466, 450)
    card = (
        f'<rect width="1280" height="640" fill="{PAPER}"/>'
        f'<svg x="90" y="110" width="180" height="180" viewBox="0 0 64 64">{mark(CLOTH, INK)}</svg>'
        f'<path d="{big}" fill="{INK}"/><path d="{line}" fill="#56617b"/>'
    )
    (OUT / "social.svg").write_text(svg(1280, 640, card), encoding="utf-8")


if __name__ == "__main__":
    main()
