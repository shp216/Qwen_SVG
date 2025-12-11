# svg_encoder.py
import re
import os
import math
import yaml
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

_NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

def _parse_float(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return 0.0

def _parse_length(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    # "512", "512px" 정도만 허용
    m = _NUMBER_RE.search(s)
    return float(m.group(0)) if m else None

def _clamp_int(v: float, lo: int, hi: int) -> int:
    return int(min(hi, max(lo, round(v))))

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    c = hex_color.strip().lower()
    if c.startswith("#"):
        c = c[1:]
    if len(c) == 3:
        c = "".join([c[0]*2, c[1]*2, c[2]*2])
    if len(c) != 6:
        return (0, 0, 0)
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    return r, g, b

def _normalize_fill_to_raw_token(fill: Optional[str], color_token_start_raw: int, max_color_tokens: int) -> int:
    """
    Returns raw color token in OmniSVG scheme:
      40010: none
      40011: currentColor
      40012 + (r4<<8 | g4<<4 | b4): #RRGGBB (4bit/channel)
    """
    if fill is None:
        # default: black
        fill = "#000000"

    f = fill.strip()
    if f == "" or f.lower() == "none":
        return color_token_start_raw  # 40010
    if f.lower() == "currentcolor":
        return color_token_start_raw + 1  # 40011

    # support simple hex only
    if not f.startswith("#"):
        # unknown named color -> default black
        f = "#000000"

    r8, g8, b8 = _hex_to_rgb(f)
    r4 = r8 >> 4
    g4 = g8 >> 4
    b4 = b8 >> 4
    color_index = (r4 << 8) | (g4 << 4) | b4  # 0..4095
    raw = (color_token_start_raw + 2) + color_index  # 40012 + index

    # clamp to representable range
    max_index = max_color_tokens - 3  # rough safety; max_color_tokens=4098
    if color_index > max_index:
        raw = (color_token_start_raw + 2) + max_index
    return raw


@dataclass(frozen=True)
class OmniSVGTokenSpec:
    model_size: str
    bbox: int
    base_offset: int
    coord_token_start: int
    cmd_tokens: Dict[str, int]
    arc_param_start: int
    arc_param_range: int
    color_token_start_raw: int
    max_color_tokens: int
    eos_token_id: int

    @staticmethod
    def from_config(config_path: str, model_size: str) -> "OmniSVGTokenSpec":
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        ms = cfg["models"][model_size]
        tokens = ms["tokens"]
        coords = ms["coordinates"]
        colors_ms = ms["colors"]
        colors = cfg["colors"]
        arc = cfg.get("arc", {})
        model = cfg["model"]
        cmds = cfg["svg_commands"]

        base_offset = tokens["base_offset"]
        num_mask_and_eom = tokens["num_mask_and_eom"]
        pix_pad = coords["pix_pad_offset"]
        bbox = cfg["coordinates"]["bbox"]
        num_svg_end = cfg["tokens"]["svg_end"]

        # derived (same as tokenizer.py)
        cmd_token_start = num_mask_and_eom + num_svg_end
        coord_token_start = pix_pad + num_svg_end

        arc_param_start = arc.get("param_offset", 44500) + base_offset
        arc_param_range = arc.get("param_range", 100)

        cmd_tokens = {
            "MOVE": cmd_token_start + (cmds["move"] - cmds["move"]),  # placeholder; we'll set explicitly below
        }
        # 실제 command token id는 (base_offset + 8 + cmd_value)인데,
        # tokenizer.py에서 range로 잡힌 5개가 정확히 cmd에 대응됨:
        # cmd_token_start..cmd_token_start+4
        cmd_tokens = {
            "MOVE": cmd_token_start + 0,  # move
            "LINE": cmd_token_start + 1,  # line
            "CURVE": cmd_token_start + 2, # curve
            "ARC": cmd_token_start + 3,   # arc
            "CLOSE": cmd_token_start + 4, # close
        }

        return OmniSVGTokenSpec(
            model_size=model_size,
            bbox=bbox,
            base_offset=base_offset,
            coord_token_start=coord_token_start,
            cmd_tokens=cmd_tokens,
            arc_param_start=arc_param_start,
            arc_param_range=arc_param_range,
            color_token_start_raw=colors["color_token_start"],
            max_color_tokens=colors["max_color_tokens"],
            eos_token_id=model["eos_token_id"],
        )


class SVGTokenEncoder:
    """
    Minimal SVG -> OmniSVG token ids encoder that matches tokenizer.py decode logic.
    Supports: M/m, L/l, H/h, V/v, C/c, A/a, Z/z.
    Ignores transforms/other elements beyond <path>.
    """
    def __init__(self, config_path: str = "./qwenvl/train/config.yaml", model_size: str = "4B"):
        self.spec = OmniSVGTokenSpec.from_config(config_path, model_size)

    # ---------- token helpers ----------
    def coord_token(self, x: int, y: int) -> int:
        b = self.spec.bbox
        # x,y already 0..b-1
        return self.spec.coord_token_start + (y * b + x)

    def color_model_token(self, fill: Optional[str]) -> int:
        raw = _normalize_fill_to_raw_token(fill, self.spec.color_token_start_raw, self.spec.max_color_tokens)
        # IMPORTANT: matches tokenizer.py reverse:
        # color_token = pixel - base_offset - 1  => pixel = base_offset + color_token + 1
        return self.spec.base_offset + raw + 1

    def arc_param_token(self, value_0_99: int) -> int:
        v = int(max(0, min(99, value_0_99)))
        return self.spec.arc_param_start + 1 + v

    # ---------- SVG parsing ----------
    def _read_svg_text(self, svg_or_path: str) -> str:
        if os.path.exists(svg_or_path) and not svg_or_path.lstrip().startswith("<"):
            with open(svg_or_path, "r", encoding="utf-8") as f:
                return f.read()
        return svg_or_path

    def _extract_viewbox(self, root: ET.Element) -> Tuple[float, float, float, float]:
        vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if vb:
            parts = vb.replace(",", " ").split()
            if len(parts) == 4:
                return (_parse_float(parts[0]), _parse_float(parts[1]), _parse_float(parts[2]), _parse_float(parts[3]))

        w = _parse_length(root.attrib.get("width"))
        h = _parse_length(root.attrib.get("height"))
        if w is not None and h is not None and w > 0 and h > 0:
            return (0.0, 0.0, float(w), float(h))

        # fallback: assume 0..bbox
        b = float(self.spec.bbox)
        return (0.0, 0.0, b, b)

    def _to_bbox_xy(self, x: float, y: float, vb: Tuple[float, float, float, float]) -> Tuple[int, int]:
        minx, miny, w, h = vb
        if w == 0: w = 1.0
        if h == 0: h = 1.0
        b = self.spec.bbox
        xn = (x - minx) / w * (b - 1)
        yn = (y - miny) / h * (b - 1)
        return (_clamp_int(xn, 0, b - 1), _clamp_int(yn, 0, b - 1))

    def _len_to_bbox(self, v: float, axis_len: float) -> int:
        # for radii: normalize length relative to viewbox width/height
        if axis_len == 0:
            axis_len = 1.0
        b = self.spec.bbox
        vn = v / axis_len * (b - 1)
        return _clamp_int(vn, 0, b - 1)

    # ---------- path 'd' parsing ----------
    def _tokenize_path_d(self, d: str) -> List[str]:
        # commands or numbers
        return re.findall(r"[AaCcHhLlMmVvZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)

    def _parse_path_commands(self, d: str) -> List[Tuple[str, Tuple[float, ...]]]:
        toks = self._tokenize_path_d(d)
        out: List[Tuple[str, Tuple[float, ...]]] = []
        i = 0
        cmd = None

        def read_floats(n: int) -> Tuple[float, ...]:
            nonlocal i
            vals = tuple(float(toks[i + k]) for k in range(n))
            i += n
            return vals

        while i < len(toks):
            t = toks[i]
            if re.match(r"[AaCcHhLlMmVvZz]", t):
                cmd = t
                i += 1
            if cmd is None:
                break

            if cmd in "Zz":
                out.append(("Z", ()))
                continue

            # param sizes
            if cmd in "Mm":
                # first pair is move, subsequent pairs are implicit line
                pts = []
                while i + 1 < len(toks) and not re.match(r"[AaCcHhLlMmVvZz]", toks[i]):
                    pts.append(read_floats(2))
                if not pts:
                    continue
                out.append((cmd, pts[0]))
                for p in pts[1:]:
                    out.append(("l" if cmd == "m" else "L", p))
                continue

            if cmd in "Ll":
                while i + 1 < len(toks) and not re.match(r"[AaCcHhLlMmVvZz]", toks[i]):
                    out.append((cmd, read_floats(2)))
                continue

            if cmd in "Hh":
                while i < len(toks) and not re.match(r"[AaCcHhLlMmVvZz]", toks[i]):
                    out.append((cmd, read_floats(1)))
                continue

            if cmd in "Vv":
                while i < len(toks) and not re.match(r"[AaCcHhLlMmVvZz]", toks[i]):
                    out.append((cmd, read_floats(1)))
                continue

            if cmd in "Cc":
                while i + 5 < len(toks) and not re.match(r"[AaCcHhLlMmVvZz]", toks[i]):
                    out.append((cmd, read_floats(6)))
                continue

            if cmd in "Aa":
                while i + 6 < len(toks) and not re.match(r"[AaCcHhLlMmVvZz]", toks[i]):
                    out.append((cmd, read_floats(7)))
                continue

            # unsupported -> stop safely
            break

        return out

    def encode_svg(self, svg_or_path: str, add_eos: bool = True) -> List[int]:
        """
        Returns OmniSVG token ids (NOT including BOS).
        Format matches tokenizer.py + raster_svg expectations.
        """
        svg_text = self._read_svg_text(svg_or_path)
        root = ET.fromstring(svg_text)
        vb = self._extract_viewbox(root)  # (minx,miny,w,h)

        # Find all paths (naive, ignore namespaces)
        paths = []
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if tag.lower() == "path" and el.attrib.get("d"):
                paths.append(el)

        tokens_all: List[int] = []
        for p in paths:
            d = p.attrib.get("d", "")
            fill = p.attrib.get("fill")  # may be None
            color_tok = self.color_model_token(fill)

            cmds = self._parse_path_commands(d)

            # Convert to absolute + expand H/V
            cx, cy = 0.0, 0.0
            sx, sy = None, None  # subpath start
            started = False

            def finish_path_if_started():
                nonlocal started
                if started:
                    tokens_all.append(color_tok)
                    started = False

            for cmd, params in cmds:
                is_rel = cmd.islower()
                C = cmd.upper()

                if C == "M":
                    # new subpath begins; if already started, finalize previous path
                    finish_path_if_started()
                    x, y = params
                    if is_rel:
                        x += cx; y += cy
                    cx, cy = x, y
                    sx, sy = x, y
                    bx, by = self._to_bbox_xy(cx, cy, vb)
                    # raster_svg MOVE consumes 3 tokens, uses the 3rd as endpoint.
                    tokens_all.extend([self.spec.cmd_tokens["MOVE"], self.coord_token(bx, by), self.coord_token(bx, by)])
                    started = True
                    continue

                if not started:
                    # If path doesn't start with M, force a move at current point
                    bx, by = self._to_bbox_xy(cx, cy, vb)
                    tokens_all.extend([self.spec.cmd_tokens["MOVE"], self.coord_token(bx, by), self.coord_token(bx, by)])
                    sx, sy = cx, cy
                    started = True

                if C == "H":
                    (x1,) = params
                    if is_rel:
                        x1 += cx
                    cx = x1
                    bx, by = self._to_bbox_xy(cx, cy, vb)
                    tokens_all.extend([self.spec.cmd_tokens["LINE"], self.coord_token(bx, by)])
                    continue

                if C == "V":
                    (y1,) = params
                    if is_rel:
                        y1 += cy
                    cy = y1
                    bx, by = self._to_bbox_xy(cx, cy, vb)
                    tokens_all.extend([self.spec.cmd_tokens["LINE"], self.coord_token(bx, by)])
                    continue

                if C == "L":
                    x1, y1 = params
                    if is_rel:
                        x1 += cx; y1 += cy
                    cx, cy = x1, y1
                    bx, by = self._to_bbox_xy(cx, cy, vb)
                    tokens_all.extend([self.spec.cmd_tokens["LINE"], self.coord_token(bx, by)])
                    continue

                if C == "C":
                    x1, y1, x2, y2, x, y = params
                    if is_rel:
                        x1 += cx; y1 += cy
                        x2 += cx; y2 += cy
                        x += cx;  y += cy
                    bx1, by1 = self._to_bbox_xy(x1, y1, vb)
                    bx2, by2 = self._to_bbox_xy(x2, y2, vb)
                    bx,  by  = self._to_bbox_xy(x, y, vb)
                    tokens_all.extend([
                        self.spec.cmd_tokens["CURVE"],
                        self.coord_token(bx1, by1),
                        self.coord_token(bx2, by2),
                        self.coord_token(bx, by),
                    ])
                    cx, cy = x, y
                    continue

                if C == "A":
                    rx, ry, rot, laf, sf, x, y = params
                    if is_rel:
                        x += cx; y += cy
                    # radii are lengths -> normalize by viewbox width/height
                    _, _, vw, vh = vb
                    brx = self._len_to_bbox(abs(rx), vw)
                    bry = self._len_to_bbox(abs(ry), vh)
                    brot = int(max(0, min(99, round((rot % 360.0) / 360.0 * 99.0))))
                    blaf = 1 if int(round(laf)) != 0 else 0
                    bsf  = 1 if int(round(sf)) != 0 else 0
                    bx, by = self._to_bbox_xy(x, y, vb)

                    tokens_all.extend([
                        self.spec.cmd_tokens["ARC"],
                        self.coord_token(brx, bry),
                        self.arc_param_token(brot),
                        self.arc_param_token(blaf),
                        self.arc_param_token(bsf),
                        self.coord_token(bx, by),
                    ])
                    cx, cy = x, y
                    continue

                if C == "Z":
                    # raster_svg CLOSE consumes 2 tokens: cmd + coord
                    if sx is not None and sy is not None:
                        bsx, bsy = self._to_bbox_xy(sx, sy, vb)
                        tokens_all.extend([self.spec.cmd_tokens["CLOSE"], self.coord_token(bsx, bsy)])
                    continue

            finish_path_if_started()

        if add_eos:
            tokens_all.append(self.spec.eos_token_id)
        return tokens_all
