from __future__ import annotations

import math
import os
import shutil
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

PointID = int
TriangleID = int
Edge = Tuple[PointID, PointID]

EPS_AREA = 1e-12
EPS_INCIRCLE = 1e-9
AREA_REL_TOLERANCE = 1e-9
CHUNK_SIZE = 1 << 20


@dataclass(frozen=True, slots=True)
class Point:
    id: PointID
    x: float
    y: float


@dataclass(slots=True)
class Triangle:
    id: TriangleID
    p1: PointID
    p2: PointID
    p3: PointID


class ValidationError(Exception):
    def __init__(self, code: str, context: str) -> None:
        super().__init__(f"{code} {context}")
        self.code = code
        self.context = context


def parse_file(path: Path) -> Tuple[Dict[PointID, Point], List[Triangle]]:
    points: Dict[PointID, Point] = {}
    triangles: List[Triangle] = []
    triangle_ids: Set[TriangleID] = set()
    coords: Set[Tuple[float, float]] = set()
    try:
        with open(path, "r", encoding="utf-8-sig") as file:
            for line_no, raw in enumerate(file, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                tokens = line.split()
                where = f"строка {line_no}"
                try:
                    if len(tokens) == 3:
                        pid = int(tokens[0])
                        x = float(tokens[1])
                        y = float(tokens[2])
                        if not (math.isfinite(x) and math.isfinite(y)):
                            raise ValueError("координата не является конечным числом")
                        if pid in points:
                            raise ValidationError("DUPLICATE_POINT_ID", f"точка {pid}, {where}")
                        if (x, y) in coords:
                            raise ValidationError("DUPLICATE_POINT_COORDINATES", f"точка {pid}, {where}")
                        coords.add((x, y))
                        points[pid] = Point(pid, x, y)
                    elif len(tokens) == 4:
                        tid, p1, p2, p3 = (int(t) for t in tokens)
                        if tid in triangle_ids:
                            raise ValidationError("DUPLICATE_TRIANGLE_ID", f"треугольник {tid}, {where}")
                        triangle_ids.add(tid)
                        triangles.append(Triangle(tid, p1, p2, p3))
                    else:
                        raise ValueError("ожидается 3 поля (точка) или 4 поля (треугольник)")
                except ValueError as exc:
                    text = str(exc)
                    known = ("поля" in text) or ("конечным" in text)
                    reason = text if known else "некорректное число или идентификатор"
                    raise ValidationError("PARSE_ERROR", f"{where}: {reason}") from exc
    except UnicodeDecodeError as exc:
        raise ValidationError("PARSE_ERROR", "файл не в кодировке UTF-8") from exc
    if not points and not triangles:
        raise ValidationError("EMPTY_INPUT", "в файле нет точек и треугольников")
    return points, triangles


def check_integrity(points: Dict[PointID, Point], triangles: List[Triangle]) -> None:
    for t in triangles:
        for pid in (t.p1, t.p2, t.p3):
            if pid not in points:
                raise ValidationError("MISSING_POINT_REFERENCE", f"треугольник {t.id}, точка {pid}")
    for t in triangles:
        if t.p1 == t.p2 or t.p2 == t.p3 or t.p1 == t.p3:
            raise ValidationError("DEGENERATE_TRIANGLE_DUPLICATE_VERTICES", f"треугольник {t.id}")
    used: Set[PointID] = set()
    for t in triangles:
        used.update((t.p1, t.p2, t.p3))
    if used != set(points):
        diff = sorted(used ^ set(points))
        raise ValidationError("UNUSED_OR_MISSING_POINTS", f"точки {diff[:10]}")


def check_triangles_geometry(points: Dict[PointID, Point], triangles: List[Triangle]) -> None:
    for t in triangles:
        a, b, c = points[t.p1], points[t.p2], points[t.p3]
        area2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
        if abs(area2) <= EPS_AREA:
            raise ValidationError("DEGENERATE_TRIANGLE_COLLINEAR", f"треугольник {t.id}")
        if area2 < 0:
            t.p2, t.p3 = t.p3, t.p2


def build_edges(
    triangles: List[Triangle],
) -> Tuple[Dict[Edge, int], Dict[Edge, Tuple[TriangleID, PointID]]]:
    edge_counts: Dict[Edge, int] = {}
    owner: Dict[Edge, Tuple[TriangleID, PointID]] = {}
    for t in triangles:
        for u, v, w in ((t.p1, t.p2, t.p3), (t.p2, t.p3, t.p1), (t.p3, t.p1, t.p2)):
            edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1
            owner.setdefault((u, v), (t.id, w))
    return edge_counts, owner


def check_edge_topology(
    edge_counts: Dict[Edge, int],
    owner: Dict[Edge, Tuple[TriangleID, PointID]],
) -> List[Edge]:
    boundary: List[Edge] = []
    seen: Set[Edge] = set()
    for (u, v), forward in edge_counts.items():
        key = (u, v) if u < v else (v, u)
        if key in seen:
            continue
        seen.add(key)
        backward = edge_counts.get((v, u), 0)
        total = forward + backward
        context = f"ребро ({key[0]},{key[1]}), треугольник {owner[(u, v)][0]}"
        if total > 2:
            raise ValidationError("NON_MANIFOLD_EDGE_OVERLAP", context)
        if total == 2:
            if forward != 1 or backward != 1:
                raise ValidationError("INVERTED_ORIENTATION_OVERLAP", context)
        else:
            boundary.append((u, v))
    return boundary


def check_t_junctions(points: Dict[PointID, Point], boundary: List[Edge]) -> None:
    ordered = sorted(points.values(), key=lambda p: p.x)
    xs = [p.x for p in ordered]
    for a, b in boundary:
        u, v = points[a], points[b]
        length = math.hypot(v.x - u.x, v.y - u.y)
        pad = EPS_AREA / length
        x_min, x_max = min(u.x, v.x) - pad, max(u.x, v.x) + pad
        y_min, y_max = min(u.y, v.y) - pad, max(u.y, v.y) + pad
        lo = bisect_left(xs, x_min)
        hi = bisect_right(xs, x_max)
        for p in ordered[lo:hi]:
            if p.id == u.id or p.id == v.id or not (y_min <= p.y <= y_max):
                continue
            cross = (p.x - u.x) * (v.y - u.y) - (p.y - u.y) * (v.x - u.x)
            dot = (p.x - u.x) * (p.x - v.x) + (p.y - u.y) * (p.y - v.y)
            if abs(cross) <= EPS_AREA and dot < 0:
                raise ValidationError("T_JUNCTION_ON_BOUNDARY", f"ребро ({a},{b}), точка {p.id}")


def convex_hull(points: Dict[PointID, Point]) -> List[Point]:
    pts = sorted(points.values(), key=lambda p: (p.x, p.y))
    if len(pts) < 3:
        return pts

    def turn(o: Point, a: Point, b: Point) -> float:
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

    lower: List[Point] = []
    for p in pts:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def check_boundary_is_hull(points: Dict[PointID, Point], boundary: List[Edge]) -> None:
    hull = convex_hull(points)
    for a, b in boundary:
        u, v = points[a], points[b]
        length = math.hypot(v.x - u.x, v.y - u.y)
        for h in hull:
            side = ((v.x - u.x) * (h.y - u.y) - (v.y - u.y) * (h.x - u.x)) / length
            if side < -EPS_AREA:
                raise ValidationError("BOUNDARY_NOT_CONVEX_HULL", f"ребро ({a},{b}), точка {h.id}")


def check_area_matches_hull(points: Dict[PointID, Point], triangles: List[Triangle]) -> None:
    hull = convex_hull(points)
    hull_area2 = math.fsum(
        hull[i].x * hull[(i + 1) % len(hull)].y - hull[(i + 1) % len(hull)].x * hull[i].y
        for i in range(len(hull))
    )
    total_area2 = math.fsum(
        (points[t.p2].x - points[t.p1].x) * (points[t.p3].y - points[t.p1].y)
        - (points[t.p2].y - points[t.p1].y) * (points[t.p3].x - points[t.p1].x)
        for t in triangles
    )
    if abs(total_area2 - hull_area2) > max(EPS_AREA, AREA_REL_TOLERANCE * abs(hull_area2)):
        raise ValidationError(
            "TRIANGULATION_AREA_MISMATCH",
            f"площадь треугольников {total_area2 / 2:.12g}, площадь оболочки {hull_area2 / 2:.12g}",
        )


def in_circle_det(u: Point, v: Point, w1: Point, w2: Point) -> Tuple[float, float]:
    ax, ay = u.x - w2.x, u.y - w2.y
    bx, by = v.x - w2.x, v.y - w2.y
    cx, cy = w1.x - w2.x, w1.y - w2.y
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    det = ax * (by * c2 - cy * b2) - ay * (bx * c2 - cx * b2) + a2 * (bx * cy - cx * by)
    return det, max(a2, b2, c2)


def check_delaunay(
    points: Dict[PointID, Point],
    edge_counts: Dict[Edge, int],
    owner: Dict[Edge, Tuple[TriangleID, PointID]],
) -> None:
    for (u, v), forward in edge_counts.items():
        if u > v or forward != 1 or edge_counts.get((v, u), 0) != 1:
            continue
        t1, w1 = owner[(u, v)]
        t2, w2 = owner[(v, u)]
        det, scale = in_circle_det(points[u], points[v], points[w1], points[w2])
        if det > EPS_INCIRCLE * scale * scale:
            raise ValidationError(
                "DELAUNAY_CONDITION_VIOLATED_POINT_INSIDE_CIRCUMCIRCLE",
                f"ребро ({u},{v}), треугольники {t1} и {t2}",
            )


def validate(path: Path) -> None:
    points, triangles = parse_file(path)
    check_integrity(points, triangles)
    check_triangles_geometry(points, triangles)
    edge_counts, owner = build_edges(triangles)
    boundary = check_edge_topology(edge_counts, owner)
    check_t_junctions(points, boundary)
    check_boundary_is_hull(points, boundary)
    check_area_matches_hull(points, triangles)
    check_delaunay(points, edge_counts, owner)


def unique_path(directory: Path, name: str) -> Path:
    target = directory / name
    counter = 1
    while target.exists():
        target = directory / f"{Path(name).stem}_{counter}{Path(name).suffix}"
        counter += 1
    return target


def move_to_done(path: Path, done_dir: Path) -> Path:
    done_dir.mkdir(parents=True, exist_ok=True)
    target = unique_path(done_dir, path.name)
    try:
        os.replace(path, target)
    except OSError:
        shutil.copy2(path, target)
        path.unlink()
    return target


def move_to_failed(path: Path, failed_dir: Path, error: ValidationError) -> Path:
    failed_dir.mkdir(parents=True, exist_ok=True)
    target = unique_path(failed_dir, path.name)
    temp = target.with_name(target.name + ".tmp")
    message = f"[VALIDATION_FAILED: {error.code} {error.context}]"
    with open(path, "rb") as src, open(temp, "wb") as dst:
        dst.write(message.encode("utf-8") + b"\n")
        shutil.copyfileobj(src, dst, CHUNK_SIZE)
    os.replace(temp, target)
    path.unlink()
    return target


def process_file(
    path: Path,
    done_dir: Optional[Path] = None,
    failed_dir: Optional[Path] = None,
) -> Optional[ValidationError]:
    done_dir = done_dir or path.parent / "Done"
    failed_dir = failed_dir or path.parent / "Failed"
    done_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)
    try:
        validate(path)
    except ValidationError as error:
        move_to_failed(path, failed_dir, error)
        return error
    move_to_done(path, done_dir)
    return None


def main(argv: List[str]) -> int:
    if not argv:
        print("Использование: validate_delaunay.py ФАЙЛ [ФАЙЛ ...]", file=sys.stderr)
        return 2
    exit_code = 0
    for name in argv:
        path = Path(name)
        error = process_file(path)
        if error is None:
            print(f"ОК      {path}")
        else:
            print(f"ОШИБКА  {path}: {error.code} {error.context}")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
