"""Hardened programmatic reward for prompt-to-SVG logo generation.

This scorer only rewards properties that can be verified reliably from SVG/XML.
Object identity and visual aesthetics should be supplied by a renderer/VLM reward
instead of being guessed from tag names.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable
from xml.etree import ElementTree as ET


MAX_OUTPUT_CHARS = 1_000_000
MAX_ELEMENTS = 1_000
MAX_ATTRIBUTES = 5_000
MAX_DEPTH = 64
MAX_PATH_CHARS = 200_000

SVG_START_RE = re.compile(r"<svg\b", re.IGNORECASE)
SVG_END_RE = re.compile(r"</svg\s*>", re.IGNORECASE)
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
DANGEROUS_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
EXTERNAL_URL_RE = re.compile(
    r"(?:url\s*\(\s*['\"]?\s*(?!#)|(?:https?|data|file|javascript|ftp):|^\s*//)",
    re.IGNORECASE,
)

ALLOWED_TAGS = {
    "svg", "g", "defs", "path", "circle", "ellipse", "rect", "polygon",
    "polyline", "line", "linearGradient", "radialGradient", "stop", "clipPath",
    "mask", "title", "desc", "text", "tspan",
}
FORBIDDEN_TAGS = {
    "script", "image", "foreignObject", "iframe", "object", "embed", "use",
    "style", "a", "audio", "video", "canvas",
}
PRIMITIVE_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line"}
VISIBLE_TAGS = PRIMITIVE_TAGS | {"text"}

COLOR_FAMILIES = {
    "red": ((220, 45, 55), ("red", "crimson", "scarlet", "burgundy", "maroon", "红", "红色")),
    "coral": ((232, 112, 82), ("coral", "salmon", "terracotta", "peach", "珊瑚色")),
    "orange": ((238, 128, 35), ("orange", "tangerine", "amber", "橙", "橙色")),
    "yellow": ((235, 195, 45), ("yellow", "mustard", "gold", "golden", "黄", "黄色", "金色")),
    "green": ((55, 155, 85), ("green", "emerald", "lime", "olive", "mint", "绿", "绿色")),
    "teal": ((55, 165, 160), ("teal", "turquoise", "aqua", "cyan", "青色", "蓝绿色")),
    "blue": ((55, 105, 210), ("blue", "navy", "cobalt", "azure", "sky blue", "蓝", "蓝色")),
    "purple": ((135, 75, 175), ("purple", "violet", "lavender", "magenta", "plum", "紫", "紫色")),
    "pink": ((225, 100, 155), ("pink", "rose pink", "fuchsia", "粉", "粉色")),
    "brown": ((135, 90, 55), ("brown", "tan", "beige", "棕", "棕色")),
    "cream": ((244, 232, 205), ("cream", "ivory", "off-white", "warm white", "米色", "乳白")),
    "white": ((250, 250, 250), ("white", "白", "白色")),
    "gray": ((135, 135, 135), ("gray", "grey", "silver", "charcoal", "灰", "灰色", "银色")),
    "black": ((20, 20, 20), ("black", "黑", "黑色")),
}

CSS_COLORS = {
    "black": "#000000", "white": "#ffffff", "red": "#ff0000", "green": "#008000",
    "blue": "#0000ff", "yellow": "#ffff00", "orange": "#ffa500", "purple": "#800080",
    "pink": "#ffc0cb", "brown": "#a52a2a", "gray": "#808080", "grey": "#808080",
    "gold": "#ffd700", "cyan": "#00ffff", "teal": "#008080", "navy": "#000080",
    "coral": "#ff7f50", "salmon": "#fa8072", "beige": "#f5f5dc", "ivory": "#fffff0",
}

NEGATION_PREFIXES = (
    "no ", "without ", "avoid ", "do not use ", "don't use ", "not ",
    "不要", "不使用", "避免", "无",
)


@dataclass(frozen=True)
class ParsedColor:
    rgb: tuple[int, int, int]
    alpha: float


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _parse_number(value: str | None, default: float | None = None) -> float | None:
    if value is None:
        return default
    match = NUMBER_RE.search(value)
    if not match:
        return default
    try:
        number = float(match.group(0))
    except ValueError:
        return default
    return number if math.isfinite(number) else default


def _parse_style(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for declaration in value.split(";"):
        if ":" not in declaration:
            continue
        key, item = declaration.split(":", 1)
        result[key.strip().lower()] = item.strip()
    return result


def _property(element: ET.Element, name: str, inherited: dict[str, str]) -> str | None:
    style = _parse_style(element.attrib.get("style", ""))
    return style.get(name) or element.attrib.get(name) or inherited.get(name)


def extract_svg(text: str) -> tuple[str | None, bool, bool]:
    """Return first complete SVG, strict-output flag, and multiple-SVG flag."""
    if not isinstance(text, str) or len(text) > MAX_OUTPUT_CHARS:
        return None, False, False
    stripped = text.strip()
    start = SVG_START_RE.search(stripped)
    if not start:
        return None, False, False
    end = SVG_END_RE.search(stripped, start.end())
    if not end:
        return None, False, False
    svg = stripped[start.start():end.end()]
    strict = start.start() == 0 and end.end() == len(stripped)
    multiple = SVG_START_RE.search(stripped, start.end()) is not None
    return svg, strict, multiple


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float] | None:
    value = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if value:
        tokens = NUMBER_RE.findall(value)
        if len(tokens) == 4:
            nums = [float(token) for token in tokens]
            if nums[2] > 0 and nums[3] > 0 and all(math.isfinite(x) for x in nums):
                return nums[0], nums[1], nums[2], nums[3]
    width = _parse_number(root.attrib.get("width"))
    height = _parse_number(root.attrib.get("height"))
    if width is not None and height is not None and width > 0 and height > 0:
        return 0.0, 0.0, width, height
    return None


def _parse_channel(token: str) -> int:
    token = token.strip()
    if token.endswith("%"):
        return round(_clamp(float(token[:-1]), 0.0, 100.0) * 2.55)
    return round(_clamp(float(token), 0.0, 255.0))


def _parse_alpha(token: str) -> float:
    token = token.strip()
    if token.endswith("%"):
        return _clamp(float(token[:-1]) / 100.0, 0.0, 1.0)
    return _clamp(float(token), 0.0, 1.0)


def _parse_color(value: str) -> ParsedColor | None:
    value = value.strip().lower()
    if value in {"none", "currentcolor", "inherit", "transparent"} or value.startswith("url("):
        return None
    value = CSS_COLORS.get(value, value)
    rgb_match = re.fullmatch(r"rgba?\s*\((.*)\)", value)
    if rgb_match:
        parts = [part.strip() for part in re.split(r"\s*,\s*|\s*/\s*", rgb_match.group(1))]
        if len(parts) not in {3, 4}:
            return None
        try:
            rgb = tuple(_parse_channel(part) for part in parts[:3])
            alpha = _parse_alpha(parts[3]) if len(parts) == 4 else 1.0
        except ValueError:
            return None
        return ParsedColor(rgb, alpha)  # type: ignore[arg-type]
    if not value.startswith("#"):
        return None
    h = value[1:]
    if len(h) in {3, 4}:
        h = "".join(char * 2 for char in h)
    if len(h) not in {6, 8}:
        return None
    try:
        rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        alpha = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
    except ValueError:
        return None
    return ParsedColor(rgb, alpha)


def _color_family(rgb: tuple[int, int, int]) -> str:
    return min(
        COLOR_FAMILIES,
        key=lambda name: sum((rgb[i] - COLOR_FAMILIES[name][0][i]) ** 2 for i in range(3)),
    )


def _contains_term(text: str, term: str) -> bool:
    if re.search(r"[\u4e00-\u9fff]", term):
        return term in text
    return re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text) is not None


def _term_is_negated(text: str, term: str) -> bool:
    positions = [match.start() for match in re.finditer(re.escape(term), text)]
    return any(any(text[max(0, position - len(prefix) - 8):position].endswith(prefix) for prefix in NEGATION_PREFIXES) for position in positions)


def _prompt_color_families(prompt: str) -> tuple[set[str], set[str]]:
    lower = prompt.lower()
    positive: set[str] = set()
    negative: set[str] = set()
    for family, (_, terms) in COLOR_FAMILIES.items():
        for term in terms:
            if not _contains_term(lower, term):
                continue
            if _term_is_negated(lower, term):
                negative.add(family)
            else:
                positive.add(family)
    return positive - negative, negative


def _visible_colors(root: ET.Element) -> list[ParsedColor]:
    """Collect colors that contribute to visible paint, including used gradients."""
    id_map = {
        element.attrib["id"]: element
        for element in root.iter()
        if element.attrib.get("id")
    }
    result: list[ParsedColor] = []

    def append_paint(value: str, alpha_multiplier: float) -> None:
        gradient_match = re.fullmatch(r"url\s*\(\s*['\"]?#([^)'\"\s]+)['\"]?\s*\)", value, re.IGNORECASE)
        if gradient_match:
            gradient = id_map.get(gradient_match.group(1))
            if gradient is None or _local_name(gradient.tag) not in {"linearGradient", "radialGradient"}:
                return
            for stop in gradient.iter():
                if _local_name(stop.tag) != "stop":
                    continue
                stop_style = _parse_style(stop.attrib.get("style", ""))
                stop_value = stop_style.get("stop-color") or stop.attrib.get("stop-color", "black")
                stop_opacity = _parse_number(stop_style.get("stop-opacity") or stop.attrib.get("stop-opacity"), 1.0) or 0.0
                parsed = _parse_color(stop_value)
                if parsed is not None and parsed.alpha * stop_opacity * alpha_multiplier > 0.01:
                    result.append(parsed)
            return
        parsed = _parse_color(value)
        if parsed is not None and parsed.alpha * alpha_multiplier > 0.01:
            result.append(parsed)

    def visit(element: ET.Element, inherited: dict[str, str], opacity: float, parent_hidden: bool) -> None:
        properties, effective_opacity, own_hidden = _effective_visibility(element, inherited, opacity)
        hidden = parent_hidden or own_hidden
        tag = _local_name(element.tag)
        if not hidden and tag in VISIBLE_TAGS and _valid_geometry(element) and _has_paint(tag, properties, effective_opacity):
            if tag != "line":
                fill = properties.get("fill", "black").strip().lower()
                fill_opacity = _parse_number(properties.get("fill-opacity"), 1.0) or 0.0
                if fill != "none":
                    append_paint(fill, effective_opacity * fill_opacity)
            stroke = properties.get("stroke", "none").strip().lower()
            stroke_opacity = _parse_number(properties.get("stroke-opacity"), 1.0) or 0.0
            stroke_width = _parse_number(properties.get("stroke-width"), 1.0) or 0.0
            if stroke != "none" and stroke_width > 0:
                append_paint(stroke, effective_opacity * stroke_opacity)
        for child in element:
            visit(child, properties, effective_opacity, hidden)

    visit(root, {}, 1.0, False)
    return result


def _resource_limits(root: ET.Element) -> tuple[bool, list[str]]:
    elements = list(root.iter())
    issues: list[str] = []
    if len(elements) > MAX_ELEMENTS:
        issues.append(f"Element limit exceeded: {len(elements)} > {MAX_ELEMENTS}.")
    attribute_count = sum(len(element.attrib) for element in elements)
    if attribute_count > MAX_ATTRIBUTES:
        issues.append(f"Attribute limit exceeded: {attribute_count} > {MAX_ATTRIBUTES}.")
    path_chars = sum(len(element.attrib.get("d", "")) for element in elements)
    if path_chars > MAX_PATH_CHARS:
        issues.append(f"Path-data limit exceeded: {path_chars} > {MAX_PATH_CHARS}.")

    max_depth = 0
    stack = [(root, 1)]
    while stack:
        element, depth = stack.pop()
        max_depth = max(max_depth, depth)
        stack.extend((child, depth + 1) for child in element)
    if max_depth > MAX_DEPTH:
        issues.append(f"Nesting limit exceeded: {max_depth} > {MAX_DEPTH}.")
    return not issues, issues


def _safe_structure(root: ET.Element) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for element in root.iter():
        tag = _local_name(element.tag)
        if tag in FORBIDDEN_TAGS:
            issues.append(f"Forbidden tag: <{tag}>.")
        elif tag not in ALLOWED_TAGS:
            issues.append(f"Unexpected tag: <{tag}>.")
        for raw_name, raw_value in element.attrib.items():
            name = _local_name(raw_name).lower()
            value = raw_value.strip()
            if name.startswith("on"):
                issues.append(f"Event attribute is forbidden: {name}.")
            if name in {"href", "src"} and not value.startswith("#"):
                issues.append(f"Non-local reference is forbidden: {name}.")
            if EXTERNAL_URL_RE.search(value):
                issues.append(f"External or executable URL in attribute: {name}.")
            if "expression(" in value.lower() or "@import" in value.lower():
                issues.append(f"Executable CSS in attribute: {name}.")
    return not issues, sorted(set(issues))


def _effective_visibility(
    element: ET.Element,
    inherited: dict[str, str],
    inherited_opacity: float,
) -> tuple[dict[str, str], float, bool]:
    style = _parse_style(element.attrib.get("style", ""))
    current = dict(inherited)
    for name in ("display", "visibility", "fill", "stroke", "fill-opacity", "stroke-opacity", "stroke-width"):
        if name in element.attrib:
            current[name] = element.attrib[name]
        if name in style:
            current[name] = style[name]
    own_opacity = _parse_number(style.get("opacity") or element.attrib.get("opacity"), 1.0) or 0.0
    opacity = inherited_opacity * _clamp(own_opacity, 0.0, 1.0)
    hidden = current.get("display", "").lower() == "none" or current.get("visibility", "").lower() in {"hidden", "collapse"}
    return current, opacity, hidden


def _has_paint(tag: str, properties: dict[str, str], opacity: float) -> bool:
    if opacity <= 0.001:
        return False
    fill = properties.get("fill", "black").strip().lower()
    stroke = properties.get("stroke", "none").strip().lower()
    fill_opacity = _parse_number(properties.get("fill-opacity"), 1.0) or 0.0
    stroke_opacity = _parse_number(properties.get("stroke-opacity"), 1.0) or 0.0
    stroke_width = _parse_number(properties.get("stroke-width"), 1.0) or 0.0

    def paint_alpha(value: str) -> float:
        if value.startswith("url("):
            return 1.0
        parsed = _parse_color(value)
        if parsed is not None:
            return parsed.alpha
        return 0.0 if value in {"none", "transparent"} else 1.0

    fill_visible = tag != "line" and fill_opacity * paint_alpha(fill) > 0.001
    stroke_visible = stroke_opacity * paint_alpha(stroke) > 0.001 and stroke_width > 0
    return fill_visible or stroke_visible


def _valid_geometry(element: ET.Element) -> bool:
    tag = _local_name(element.tag)
    if tag == "circle":
        return (_parse_number(element.attrib.get("r"), 0.0) or 0.0) > 0
    if tag == "ellipse":
        return (_parse_number(element.attrib.get("rx"), 0.0) or 0.0) > 0 and (_parse_number(element.attrib.get("ry"), 0.0) or 0.0) > 0
    if tag == "rect":
        return (_parse_number(element.attrib.get("width"), 0.0) or 0.0) > 0 and (_parse_number(element.attrib.get("height"), 0.0) or 0.0) > 0
    if tag == "line":
        x1 = _parse_number(element.attrib.get("x1"), 0.0) or 0.0
        y1 = _parse_number(element.attrib.get("y1"), 0.0) or 0.0
        x2 = _parse_number(element.attrib.get("x2"), 0.0) or 0.0
        y2 = _parse_number(element.attrib.get("y2"), 0.0) or 0.0
        return not math.isclose(x1, x2) or not math.isclose(y1, y2)
    if tag == "path":
        d = element.attrib.get("d", "").strip()
        return bool(d and re.search(r"[LlHhVvCcSsQqTtAaZz]", d))
    if tag == "polygon":
        return len(NUMBER_RE.findall(element.attrib.get("points", ""))) >= 6
    if tag == "polyline":
        return len(NUMBER_RE.findall(element.attrib.get("points", ""))) >= 4
    if tag == "text":
        return bool("".join(element.itertext()).strip())
    return False


def _visible_elements(root: ET.Element) -> list[ET.Element]:
    visible: list[ET.Element] = []

    def visit(element: ET.Element, inherited: dict[str, str], opacity: float, parent_hidden: bool) -> None:
        properties, effective_opacity, own_hidden = _effective_visibility(element, inherited, opacity)
        hidden = parent_hidden or own_hidden
        tag = _local_name(element.tag)
        if not hidden and tag in VISIBLE_TAGS and _valid_geometry(element) and _has_paint(tag, properties, effective_opacity):
            visible.append(element)
        for child in element:
            visit(child, properties, effective_opacity, hidden)

    visit(root, {}, 1.0, False)
    return visible


def _bbox(element: ET.Element) -> tuple[float, float, float, float] | None:
    tag = _local_name(element.tag)
    if tag == "circle":
        cx = _parse_number(element.attrib.get("cx"), 0.0) or 0.0
        cy = _parse_number(element.attrib.get("cy"), 0.0) or 0.0
        r = _parse_number(element.attrib.get("r"), 0.0) or 0.0
        return cx - r, cy - r, cx + r, cy + r
    if tag == "ellipse":
        cx = _parse_number(element.attrib.get("cx"), 0.0) or 0.0
        cy = _parse_number(element.attrib.get("cy"), 0.0) or 0.0
        rx = _parse_number(element.attrib.get("rx"), 0.0) or 0.0
        ry = _parse_number(element.attrib.get("ry"), 0.0) or 0.0
        return cx - rx, cy - ry, cx + rx, cy + ry
    if tag == "rect":
        x = _parse_number(element.attrib.get("x"), 0.0) or 0.0
        y = _parse_number(element.attrib.get("y"), 0.0) or 0.0
        width = _parse_number(element.attrib.get("width"), 0.0) or 0.0
        height = _parse_number(element.attrib.get("height"), 0.0) or 0.0
        return x, y, x + width, y + height
    if tag == "line":
        x1 = _parse_number(element.attrib.get("x1"), 0.0) or 0.0
        y1 = _parse_number(element.attrib.get("y1"), 0.0) or 0.0
        x2 = _parse_number(element.attrib.get("x2"), 0.0) or 0.0
        y2 = _parse_number(element.attrib.get("y2"), 0.0) or 0.0
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    if tag in {"polygon", "polyline"}:
        values = [float(token) for token in NUMBER_RE.findall(element.attrib.get("points", ""))]
        xs, ys = values[0::2], values[1::2]
        if xs and ys:
            return min(xs), min(ys), max(xs), max(ys)
    return None


def _bounds_score(elements: list[ET.Element], viewbox: tuple[float, float, float, float]) -> float:
    min_x, min_y, width, height = viewbox
    max_x, max_y = min_x + width, min_y + height
    known = [box for element in elements if (box := _bbox(element)) is not None]
    if not known:
        return 0.65  # Paths require a real path-bounds library or rasterizer.
    scores: list[float] = []
    for left, top, right, bottom in known:
        intersection_width = max(0.0, min(right, max_x) - max(left, min_x))
        intersection_height = max(0.0, min(bottom, max_y) - max(top, min_y))
        box_area = max((right - left) * (bottom - top), 1e-9)
        if math.isclose(right, left) or math.isclose(bottom, top):
            inside = min_x <= left <= max_x and min_y <= top <= max_y
            scores.append(float(inside))
        else:
            scores.append(_clamp(intersection_width * intersection_height / box_area, 0.0, 1.0))
    return sum(scores) / len(scores)


def _fingerprint(element: ET.Element) -> tuple[str, tuple[tuple[str, str], ...]]:
    ignored = {"id", "class", "aria-label"}
    attrs = tuple(sorted((key, re.sub(r"\s+", " ", value.strip())) for key, value in element.attrib.items() if _local_name(key) not in ignored))
    return _local_name(element.tag), attrs


def _simplicity_score(elements: list[ET.Element]) -> tuple[float, float]:
    count = len(elements)
    if count == 0:
        return 0.0, 0.0
    count_score = 1.0 if count <= 64 else _clamp(1.0 - (count - 64) / 192.0, 0.1, 1.0)
    counts = Counter(_fingerprint(element) for element in elements)
    duplicates = sum(amount - 1 for amount in counts.values())
    duplicate_ratio = duplicates / count
    duplicate_score = _clamp(1.0 - 1.5 * duplicate_ratio, 0.1, 1.0)
    return count_score * duplicate_score, duplicate_ratio


def _has_phrase(text: str, phrases: Iterable[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def _prompt_constraints(prompt: str, root: ET.Element, tags: Counter[str]) -> tuple[float, dict[str, Any]]:
    lower = prompt.lower()
    checks: list[float] = []
    details: dict[str, Any] = {}

    def add(name: str, passed: bool) -> None:
        checks.append(float(passed))
        details[name] = passed

    asks_no_text = _has_phrase(lower, ("no text", "without text", "no lettering", "no words", "不要文字", "无文字"))
    asks_text = _has_phrase(lower, ("with text", "wordmark", "lettering", "文字", "字标")) and not asks_no_text
    if asks_no_text:
        add("no_text", tags["text"] == 0 and tags["tspan"] == 0)
    elif asks_text:
        add("has_text", tags["text"] > 0)

    asks_no_gradient = _has_phrase(lower, ("no gradient", "without gradient", "flat colors", "不要渐变", "无渐变"))
    asks_gradient = "gradient" in lower or "渐变" in lower
    gradient_count = tags["linearGradient"] + tags["radialGradient"]
    if asks_no_gradient:
        add("no_gradient", gradient_count == 0)
    elif asks_gradient:
        add("has_gradient", gradient_count > 0)

    strokes = [
        element for element in root.iter()
        if (_parse_style(element.attrib.get("style", "")).get("stroke") or element.attrib.get("stroke", "")).lower() not in {"", "none"}
    ]
    asks_no_outline = _has_phrase(lower, ("no outline", "without outline", "no stroke", "不要描边", "无描边"))
    asks_outline = _has_phrase(lower, ("outline", "stroke", "linework", "描边", "线稿"))
    if asks_no_outline:
        add("no_outline", not strokes)
    elif asks_outline:
        add("has_outline", bool(strokes))

    asks_monochrome = _has_phrase(lower, ("monochrome", "single color", "one color", "单色"))
    if asks_monochrome:
        colors = {color.rgb for color in _visible_colors(root)}
        add("monochrome", len(colors) <= 1)

    # Geometry checks are only applied when the requested shape has a reliable SVG
    # representation. Path-based object recognition belongs in a rendered-image reward.
    if _contains_term(lower, "circle") or "圆形" in lower:
        add("explicit_circle", tags["circle"] + tags["ellipse"] > 0)
    if _contains_term(lower, "rectangle") or "矩形" in lower:
        add("explicit_rectangle", tags["rect"] > 0)
    if _contains_term(lower, "rounded square") or "圆角方形" in lower:
        rounded_rect = any(
            _local_name(element.tag) == "rect" and (_parse_number(element.attrib.get("rx"), 0.0) or 0.0) > 0
            for element in root.iter()
        )
        add("rounded_square", rounded_rect)

    return (sum(checks) / len(checks) if checks else 1.0), details


def score_svg(prompt: str, generated_text: str) -> dict[str, Any]:
    """Score SVG output in [0, 1] and return auditable diagnostics."""
    result: dict[str, Any] = {
        "reward": 0.0,
        "strict_only_svg": False,
        "valid_xml": False,
        "valid_root": False,
        "valid_viewbox": False,
        "safe_structure": False,
        "within_resource_limits": False,
        "visible_element_count": 0,
        "bounds_score": 0.0,
        "palette_score": 0.0,
        "color_match_score": 0.0,
        "constraint_score": 0.0,
        "simplicity_score": 0.0,
        "issues": [],
    }

    svg, strict, multiple = extract_svg(generated_text)
    result["strict_only_svg"] = strict
    if svg is None:
        result["issues"].append("No complete SVG found, or output exceeds the size limit.")
        return result
    if not strict:
        result["issues"].append("Output contains material outside the SVG.")
    if multiple:
        result["issues"].append("Multiple SVG roots detected.")
    if DANGEROUS_XML_RE.search(svg):
        result["issues"].append("DOCTYPE/ENTITY declarations are forbidden.")
        return result

    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        result["issues"].append(f"XML parse error: {exc}")
        return result
    result["valid_xml"] = True

    if _local_name(root.tag) != "svg":
        result["issues"].append("Root element is not <svg>.")
        return result
    result["valid_root"] = True

    viewbox = _parse_viewbox(root)
    result["valid_viewbox"] = viewbox is not None
    if viewbox is None:
        result["issues"].append("Missing or invalid viewBox/width/height.")
        viewbox = (0.0, 0.0, 256.0, 256.0)

    limits_ok, limit_issues = _resource_limits(root)
    result["within_resource_limits"] = limits_ok
    result["issues"].extend(limit_issues)

    safe, safety_issues = _safe_structure(root)
    result["safe_structure"] = safe
    result["issues"].extend(safety_issues)

    tags = Counter(_local_name(element.tag) for element in root.iter())
    visible = _visible_elements(root)
    result["visible_element_count"] = len(visible)
    if not visible:
        result["issues"].append("No actually visible, non-degenerate element found.")

    bounds = _bounds_score(visible, viewbox)
    result["bounds_score"] = round(bounds, 6)
    if bounds < 0.65:
        result["issues"].append("A large part of the known geometry is outside the canvas.")

    colors = _visible_colors(root)
    canonical_colors = {color.rgb for color in colors}
    families = {_color_family(color) for color in canonical_colors}
    positive_colors, negative_colors = _prompt_color_families(prompt)
    result["palette_size"] = len(canonical_colors)
    result["requested_color_families"] = sorted(positive_colors)
    result["forbidden_color_families"] = sorted(negative_colors)
    result["svg_color_families"] = sorted(families)

    if not canonical_colors:
        palette_score = 0.5  # SVG default black is valid but not explicit/auditable.
    elif len(canonical_colors) <= 8:
        palette_score = 1.0
    elif len(canonical_colors) <= 12:
        palette_score = 0.7
    else:
        palette_score = 0.35
    result["palette_score"] = round(palette_score, 6)

    positive_match = len(positive_colors & families) / len(positive_colors) if positive_colors else 1.0
    forbidden_match = len(negative_colors & families) / len(negative_colors) if negative_colors else 0.0
    color_match = _clamp(positive_match - forbidden_match, 0.0, 1.0)
    result["color_match_score"] = round(color_match, 6)
    if forbidden_match:
        result["issues"].append("SVG uses a color family explicitly forbidden by the prompt.")

    constraint_score, constraint_details = _prompt_constraints(prompt, root, tags)
    result["constraint_score"] = round(constraint_score, 6)
    result["constraint_details"] = constraint_details

    simplicity, duplicate_ratio = _simplicity_score(visible)
    result["simplicity_score"] = round(simplicity, 6)
    result["duplicate_ratio"] = round(duplicate_ratio, 6)
    if duplicate_ratio > 0.25:
        result["issues"].append("Many visible elements are exact duplicates; possible reward gaming.")

    # Hard gates prevent unsafe/empty output from compensating with superficial cues.
    hard_validity = float(
        strict and not multiple and result["valid_viewbox"] and safe and limits_ok and bool(visible)
    )
    if hard_validity == 0.0:
        cap = 0.15 if not safe or not limits_ok or not visible else 0.45
    else:
        cap = 1.0

    quality = (
        0.20 * bounds
        + 0.15 * palette_score
        + 0.20 * color_match
        + 0.30 * constraint_score
        + 0.15 * simplicity
    )
    # A valid result starts at 0.35; quality cannot conceal invalid structure.
    reward = min(cap, (0.35 * hard_validity) + (0.65 * quality))
    result["reward"] = round(_clamp(reward, 0.0, 1.0), 6)
    return result


if __name__ == "__main__":
    example_prompt = "A simple blue circular badge with one white star and no text."
    example_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="100" fill="#2563eb"/><path d="M128 65 L145 110 L194 112 L155 142 L168 190 L128 162 L88 190 L101 142 L62 112 L111 110 Z" fill="#fff"/></svg>'
    print(score_svg(example_prompt, example_svg))
