"""The pictures of the README and the docs, drawn from the raw results; nothing is typed in by hand.

    python docs/images/make_images.py            writes *-light.svg, *-dark.svg next to this file

training-*.svg   from results/smolvla/training_l4.txt and, for stored keys, keys_l4.txt    an animation at true speed: both counters run as fast as the measured steps
sizes-*.svg      from results/shared and results/rival_sizes
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
# the palette of the pictures on github.com/sofffik
THEMES = {
    "light": dict(
        back="#ffffff",
        panel="#f6f8fa",
        line="#d1d9e0",
        ink="#1f2328",
        soft="#59636e",
        blue="#0969da",
        blue_back="#ddf4ff",
        orange="#bc4c00",
        green="#1a7f37",
        green_back="#dafbe1",
        grey="#818b98",
    ),
    "dark": dict(
        back="#0d1117",
        panel="#151b23",
        line="#3d444d",
        ink="#f0f6fc",
        soft="#9198a1",
        blue="#4493f8",
        blue_back="#0c2d52",
        orange="#db6d28",
        green="#3fb950",
        green_back="#12361f",
        grey="#9198a1",
    ),
}


def text(x, y, s, size=13, fill="ink", weight=400, anchor="start"):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{{{fill}}}">{s}</text>'


def page(w, h, label, style, body):
    for name, theme in THEMES.items():
        s = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}" role="img" aria-label="{label}">'
            f'<style>{style}</style><rect x=".5" y=".5" width="{w - 1}" height="{h - 1}" rx="10" fill="{{back}}" stroke="{{line}}"/>{body}</svg>\n'
        )
        for k, v in theme.items():
            s = s.replace(f"{{{k}}}", v)
        yield name, s


def save(stem, pages, themes=("light", "dark")):
    for name, s in pages:
        if name not in themes:
            continue
        (HERE / f"{stem}-{name}.svg").write_text(s, encoding="utf8", newline="\n")
        print(f"{stem}-{name}.svg", len(s))


def training():
    """seconds a step and GB of LeRobot's own script, the last two reports of each way"""
    ways, now, keys_only = {}, None, False
    read = lambda name: (RESULTS / "smolvla" / name).read_text(encoding="utf8").splitlines()
    for row in [*read("training_l4.txt"), "file keys_l4.txt", *read("keys_l4.txt")]:
        if row.startswith("file"):  # its keys replace those of the first file, which were stored in 8 bits
            keys_only = ways.pop("keys") and True
        elif m := re.match(r"== (\w+)", row):
            now = [] if keys_only and m[1] != "keys" else ways.setdefault(m[1], [])
        elif m := re.match(r"step:(\d+) loss:([\d.]+) data_s:([\d.]+) updt_s:([\d.]+) mem_gb:([\d.]+)", row):
            now.append([float(q) for q in m.groups()])
    out = {}
    for k, v in ways.items():
        late = v[1:]  # the first report holds the start of the program
        out[k] = dict(step=sum(r[3] for r in late) / len(late), gb=max(r[4] for r in v), loss=v[-1][1])
    return out


def draw_training():
    t = training()
    a, b, c = t["plain"], t["features"], t["keys"]
    loop = 4 * a["step"]
    body = [text(24, 34, "SmolVLA training in LeRobot: do the frozen part once, not in every step", 16, weight=600)]
    rows = [
        (
            58,
            "LeRobot",
            a,
            [("decode video", "grey"), ("vision model", "grey"), ("language model", "grey"), ("action expert", "blue")],
        ),
        (
            190,
            "with stored features",
            b,
            [("read features", "green"), None, ("language model", "grey"), ("action expert", "blue")],
        ),
        (322, "with stored keys, 2 bits", c, [("read keys", "green"), None, None, ("action expert", "blue")]),
    ]
    style = [
        ".s{opacity:1}@media (prefers-reduced-motion:no-preference){",
        f".s{{animation-duration:{loop:.3f}s;animation-iteration-count:infinite;animation-timing-function:linear}}",
    ]
    for r, (y, name, v, boxes) in enumerate(rows):
        body.append(text(24, y + 16, name, 13, weight=600))
        body.append(text(856, y + 16, f"{v['step']:.2f} s a step, {v['gb']:.1f} GB on the card", 13, anchor="end"))
        for i, box in enumerate(boxes):
            x = 24 + i * 211
            if i:
                body.append(
                    f'<path d="M{x - 17} {y + 46}h11" stroke="{{soft}}" stroke-width="1.6"/><path d="M{x - 2} {y + 46}l-7 -4v8z" fill="{{soft}}"/>'
                )
            if box is None:
                body.append(
                    f'<rect x="{x}" y="{y + 26}" width="191" height="40" rx="6" fill="none" stroke="{{line}}" stroke-dasharray="4 4"/>'
                )
                body.append(text(x + 95.5, y + 51, "done once, before", 13, "soft", anchor="middle"))
                continue
            label, colour = box
            fill = {"blue": "blue_back", "green": "green_back", "grey": "panel"}[colour]
            line = {"blue": "blue", "green": "green", "grey": "line"}[colour]
            body.append(
                f'<rect x="{x}" y="{y + 26}" width="191" height="40" rx="6" fill="{{{fill}}}" stroke="{{{line}}}"/>'
            )
            body.append(text(x + 95.5, y + 51, label, 13, anchor="middle"))
        n = int(loop / v["step"] + 1e-6)
        body.append(text(24, y + 96, "steps done", 12, "soft"))
        for i in range(n):
            at = 100 * (i + 1) * v["step"] / loop
            k = f"s{r}{i}"
            colour = "grey" if r == 0 else "blue"
            body.append(
                f'<rect class="s {k}" x="{100 + i * 20}" y="{y + 83}" width="15" height="16" rx="3" fill="{{{colour}}}"/>'
            )
            style.append(
                f"@keyframes {k}{{0%,{max(at - 0.6, 0):.2f}%{{opacity:.12}}{min(at, 99.5):.2f}%,100%{{opacity:1}}}}.{k}{{animation-name:{k}}}"
            )
        body.append(text(100 + n * 20 + 6, y + 96, f"{n} in {loop:.1f} s", 12, "soft"))
    style.append("}")
    body.append(
        text(
            24,
            448,
            "Blue is trained. Grey is frozen: it gives the same result in every epoch. The counters run at the measured speed.",
            12,
            "soft",
        )
    )
    label = (
        f"Animation. LeRobot trains SmolVLA in {a['step']:.2f} seconds a step: decode video, vision model, language model, action expert. "
        f"With stored features the vision model runs once before training and a step takes {b['step']:.2f} seconds, with {b['gb']:.1f} instead of {a['gb']:.1f} GB of GPU memory. "
        f"With the keys and values of the language model stored in 2 bits a step takes {c['step']:.2f} seconds."
    )
    save("training", page(880, 464, label, "".join(style), "".join(body)))
    print(
        {k: {q: round(z, 3) for q, z in v.items()} for k, v in t.items()},
        f"{a['step'] / b['step']:.2f}x {a['step'] / c['step']:.2f}x",
    )


def sizes():
    """(name, percent of raw: shipped, best rival, this package), as benchmarks/tables.py counts them"""
    out = []
    for f in sorted((RESULTS / "shared").glob("*.json")):
        s = json.loads(f.read_text())
        z, t = (json.loads((RESULTS / f"rival_sizes/{k}_{f.stem}.json").read_text()) for k in ("size", "tools"))
        rivals = [
            s["pcodec_shared"],
            s["zstd_dict"],
            t.get("alp", {}).get("episode", {}).get("bytes")
            if isinstance(t.get("alp", {}).get("episode"), dict)
            else None,
        ]
        rivals += [b for a, b in z["size"]["episode"].items() if a != "raw" and not a.startswith("mlcodec")]
        rivals += [b for a, b in t["openzl"]["episode"].items() if a in ("default", "level 9", "trained")]
        out.append(
            (
                f.stem,
                *(100 * q / s["raw"] for q in (z["info"]["shipped_bytes"], min(b for b in rivals if b), s["ours"])),
            )
        )
    return sorted(out, key=lambda r: r[3])


def draw_sizes():
    rows = sizes()
    left, right, top, step = 170, 850, 92, 26
    x = lambda p: left + (right - left) * p / 120
    bottom = top + step * len(rows)
    body = [
        text(
            24,
            34,
            "Numbers of 12 robot datasets: percent of the raw size, every episode readable alone",
            16,
            weight=600,
        )
    ]
    for i, (colour, label) in enumerate(
        (("blue", "this package"), ("orange", "best rival, episodes alone"), ("grey", "Parquet as shipped"))
    ):
        body.append(
            f'<circle cx="{left + 5 + i * 190}" cy="58" r="5" fill="{{{colour}}}"/>'
            + text(left + 16 + i * 190, 62, label, 12, "soft")
        )
    for p in range(0, 121, 20):
        body.append(
            f'<path d="M{x(p):.1f} {top - 8}V{bottom - 8}" stroke="{{line}}" stroke-width="1"/>'
            + text(x(p), bottom + 10, f"{p} %", 11, "soft", anchor="middle")
        )
    for i, (name, shipped, rival, ours) in enumerate(rows):
        y = top + 5 + i * step
        body.append(text(left - 14, y + 4, name, 12, anchor="end"))
        body.append(f'<path d="M{x(min(ours, rival)):.1f} {y}H{x(shipped):.1f}" stroke="{{line}}" stroke-width="2"/>')
        for v, colour, label in (
            (shipped, "grey", "Parquet as shipped"),
            (rival, "orange", "best rival"),
            (ours, "blue", "this package"),
        ):
            body.append(
                f'<circle cx="{x(v):.1f}" cy="{y}" r="5" fill="{{{colour}}}" stroke="{{back}}" stroke-width="2"><title>{name}, {label}: {v:.1f} %</title></circle>'
            )
    label = (
        "Dot chart. "
        + "; ".join(
            f"{n}: this package {o:.0f} percent of raw, best rival {r:.0f}, Parquet {s:.0f}" for n, s, r, o in rows
        )
        + "."
    )
    save("sizes", page(880, bottom + 28, label, "", "".join(body)))


def draw_training_narrow():
    """the same for a phone: readable at 360 pixels"""
    t = training()
    loop = 2 * t["plain"]["step"]
    body = [text(16, 32, "SmolVLA training in LeRobot", 17, weight=600)]
    style = [
        ".s{opacity:1}@media (prefers-reduced-motion:no-preference){",
        f".s{{animation-duration:{loop:.3f}s;animation-iteration-count:infinite;animation-timing-function:linear}}",
    ]
    parts = (
        ("LeRobot", t["plain"], "grey", "video, vision model and language model", "run again in every step"),
        (
            "with stored features",
            t["features"],
            "blue",
            "video and vision model run once, before",
            "training reads their output",
        ),
        (
            "with stored keys",
            t["keys"],
            "blue",
            "the language model runs once, too;",
            "its keys and values in 2 bits",
        ),
    )
    for r, (name, v, colour, first, second) in enumerate(parts):
        y = 66 + r * 140
        body.append(text(16, y, name, 16, weight=600))
        body.append(text(344, y, f"{v['step']:.2f} s, {v['gb']:.1f} GB", 16, anchor="end"))
        body.append(text(16, y + 24, first, 14, "soft") + text(16, y + 44, second, 14, "soft"))
        n = int(loop / v["step"] + 1e-6)
        for i in range(n):
            at = 100 * (i + 1) * v["step"] / loop
            k = f"n{r}{i}"
            body.append(
                f'<rect class="s {k}" x="{16 + i * 22}" y="{y + 58}" width="17" height="17" rx="4" fill="{{{colour}}}"/>'
            )
            style.append(
                f"@keyframes {k}{{0%,{max(at - 0.6, 0):.2f}%{{opacity:.12}}{min(at, 99.5):.2f}%,100%{{opacity:1}}}}.{k}{{animation-name:{k}}}"
            )
        body.append(text(16, y + 98, f"{n} steps in {loop:.1f} s", 14, "soft"))
    style.append("}")
    label = f"One training step: LeRobot {t['plain']['step']:.2f} s, with stored features {t['features']['step']:.2f} s, with stored keys {t['keys']['step']:.2f} s"
    save("training-narrow", page(360, 464, label, "".join(style), "".join(body)))


def draw_social():
    """1280 x 640 for the social preview of the repository: export social-light.svg to PNG by hand"""
    t = training()
    a, b, c = t["plain"], t["features"], t["keys"]
    body = [
        text(80, 130, "mlcodec-robotics", 64, weight=700),
        text(80, 190, "Faster SmolVLA training and lossless compression of LeRobot datasets", 32, "soft"),
        text(80, 290, "one training step, NVIDIA L4, batch 64", 26, "soft"),
    ]
    for y, name, v, colour in (
        (320, "LeRobot", a, "grey"),
        (396, "with stored features", b, "blue"),
        (472, "with stored keys", c, "blue"),
    ):
        w = 700 * v["step"] / a["step"]
        body.append(f'<rect x="360" y="{y}" width="{w:.0f}" height="56" rx="6" fill="{{{colour}}}"/>')
        body.append(text(80, y + 38, name, 28))
        body.append(text(360 + w + 18, y + 38, f"{v['step']:.2f} s", 32, weight=600))
    body.append(text(80, 590, "Datasets come back bit for bit.", 28))
    save("social", page(1280, 640, "mlcodec-robotics", "", "".join(body)), themes=("light",))


if __name__ == "__main__":
    draw_training()
    draw_training_narrow()
    draw_sizes()
    draw_social()
