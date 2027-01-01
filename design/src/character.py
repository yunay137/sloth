"""Original Vani sloth: bubble mascot and pixel builder share one palette."""

from __future__ import annotations

from pixel import Pix


def _bubble_base(blink=False, mouth=0, ears=0, bob=0, smile=False, droop=False, visor=False):
    p = Pix(32, 32)
    cy = 17 + bob
    ear_y = 9.5 + bob - ears + (1 if droop else 0)
    p.fill_circle(8.5, ear_y, 3.4, "D")
    p.fill_circle(23.5, ear_y, 3.4, "D")
    p.fill_circle(8.5, ear_y, 2.0, "C")
    p.fill_circle(23.5, ear_y, 2.0, "C")
    p.fill_circle(16, cy, 11.4, "F")
    p.fill_circle(16, cy + 1.2, 8.0, "L")
    for y in range(13 + bob, 18 + bob):
        for x in range(7, 25):
            if p.get(x, y) in ("F", "L", "C"):
                if (x + 0.5 - 16) ** 2 + (y + 0.5 - cy) ** 2 <= 10.6 ** 2:
                    p.set(x, y, "M")
    p.fill_circle(11.5, 15.2 + bob, 3.3, "M")
    p.fill_circle(20.5, 15.2 + bob, 3.3, "M")
    if visor:
        p.rect(8, 13 + bob, 23, 17 + bob, "K")
        p.hline(9, 22, 15 + bob, "T")
    elif blink or droop:
        p.hline(10, 13, 15 + bob, "K")
        p.hline(19, 22, 15 + bob, "K")
    elif smile:
        p.hline(10, 13, 16 + bob, "K")
        p.hline(19, 22, 16 + bob, "K")
        p.set(10, 15 + bob, "K")
        p.set(13, 15 + bob, "K")
        p.set(19, 15 + bob, "K")
        p.set(22, 15 + bob, "K")
    else:
        p.rect(11, 14 + bob, 13, 16 + bob, "K")
        p.rect(19, 14 + bob, 21, 16 + bob, "K")
        p.set(12, 14 + bob, "W")
        p.set(20, 14 + bob, "W")
    p.fill_circle(16, 21.2 + bob, 3.6, "C")
    p.set(16, 20 + bob, "D")
    if smile:
        p.set(15, 22 + bob, "D")
        p.set(16, 23 + bob, "D")
        p.set(17, 22 + bob, "D")
    elif mouth == 0:
        p.set(15, 22 + bob, "D")
        p.set(17, 22 + bob, "D")
    elif mouth == 1:
        p.hline(15, 17, 22 + bob, "K")
    else:
        p.rect(15, 22 + bob, 17, 23 + bob, "K")
    p.set(12, 26 + bob, "H")
    p.set(20, 26 + bob, "H")
    p.outline_from(".", "K")
    return p


def bubble_idle(frame: int) -> Pix:
    bob = 1 if frame in (2, 3) else 0
    blink = frame == 4
    return _bubble_base(blink=blink, bob=bob)


def bubble_listen(level: int, frame: int) -> Pix:
    ears = 1
    mouth = 1 if level == 0 else (2 if level == 1 else 2)
    p = _bubble_base(mouth=mouth, ears=ears, bob=frame % 2)
    cy = 17 + (frame % 2)
    radius = 13.2 + level * 0.35 + (frame % 3) * 0.25
    p.ring(16, cy, radius, "T", 1.0 if level < 2 else 1.4)
    if level >= 1:
        p.ring(16, cy, radius + 1.6, "H", 1.0)
    return p


def bubble_process(frame: int) -> Pix:
    look = frame % 4
    p = _bubble_base(mouth=0, bob=0)
    # shift highlights to suggest thinking
    if look in (1, 2):
        p.set(12, 14, "K")
        p.set(20, 14, "K")
        p.set(13, 14, "W")
        p.set(21, 14, "W")
    dots = [(24, 6), (26, 8), (25, 11)]
    for i, (x, y) in enumerate(dots):
        p.set(x, y, "H" if (frame + i) % 3 != 0 else "S")
    return p


def bubble_success(frame: int) -> Pix:
    p = _bubble_base(smile=True, bob=0 if frame % 2 == 0 else 1)
    stars = [(25, 7), (27, 9), (6, 8), (5, 11)]
    x, y = stars[frame % 4]
    p.set(x, y, "S")
    p.set(x + 1, y, "S")
    p.set(x, y + 1, "W")
    return p


def bubble_error(frame: int) -> Pix:
    p = _bubble_base(droop=True, mouth=0, bob=0)
    # muted mic slash
    p.rect(14, 4, 17, 8, "N")
    p.set(15, 3, "N")
    p.set(16, 3, "N")
    p.hline(13, 18, 9, "N")
    p.vline(15, 9, 11, "N")
    p.vline(16, 9, 11, "N")
    # slash
    for i in range(8):
        p.set(12 + i, 3 + i, "A")
        p.set(13 + i, 3 + i, "A")
    if frame % 2:
        p.set(26, 8, "A")
    return p


def _builder_body(size: int) -> Pix:
    p = Pix(size, size)
    if size == 16:
        p.stamp([
            "..KK........KK..",
            ".KFFK......KFFK.",
            ".KCFK.KKKK.KFCK.",
            "..KKKFFFFFFKKK..",
            "...KFMMMMMMFK...",
            "...KMEEKKEEMK...",
            "...KFCCCCCCFK...",
            "....KFFFFFFK....",
            "...KKFFFFFFKK...",
            "...KF.KFFK.FK...",
            "...KH.KFFK.HK...",
            "......KFFK......",
            "......KHHK......",
            ".......KK.......",
            "................",
            "................",
        ])
        p.set(6, 5, "W")
        p.set(9, 5, "W")
        return p
    if size == 32:
        p.stamp(["..KK.", ".KFFK", ".KCFK", "..KK."], 6, 1)
        p.stamp([".KK..", "KFFK.", "KFCK.", ".KK.."], 21, 1)
        p.stamp([
            ".........KKKKKKKKKKK............",
            "........KFFFFFFFFFFFK...........",
            ".......KFFFFFFFFFFFFFK..........",
            "......KFFFMMMMMMMMMFFFK.........",
            "......KFMMEEKKFFFKKEMMFK........",
            "......KFMMKKKFFFKKKMMMFK........",
            "......KFFCCCCCCCCCCCFFK.........",
            ".......KFFFCCCCCCCFFFK..........",
            "........KFFFFFFFFFFFK...........",
            ".......KKFFFFFFFFFFFKK..........",
            "......KFFKFFFFFFFFFKFFK.........",
            "......KFK.KFFFFFFFK.KFK.........",
            "......KH..KFFFFFFFK..HK.........",
            "..........KFFFFFFFK.............",
            "..........KKFFFFFKK.............",
            "..........KHFFFFFHK.............",
            "...........KKKKKKK..............",
        ], 2, 3)
        p.set(11, 7, "W")
        p.set(19, 7, "W")
        p.set(15, 9, "D")
        return p
    # 24
    p.stamp([".KK.", "KFFK", "KCFK"], 4, 0)
    p.stamp([".KK.", "KFFK", "KFCK"], 15, 0)
    p.stamp([
        ".....KKKKKKKKKK.....",
        "....KFFFFFFFFFFK....",
        "...KFFFFFFFFFFFFK...",
        "...KFMMMMMMMMMMFK...",
        "...KFMEEKKFFKKEMFK..",
        "...KFMMKKFFKKMMFK...",
        "...KFCCCCCCCCCCFK...",
        "....KFFFCCCCFFFK....",
        ".....KFFFFFFFFK.....",
        "....KKFFFFFFFFKK....",
        "...KFFKFFFFFFKFFK...",
        "...KFK.KFFFFK.KFK...",
        "...KH..KFFFFK..HK...",
        ".......KFFFFK.......",
        ".......KHFFHK.......",
        "........KKKK........",
    ], 2, 2)
    p.set(8, 6, "W")
    p.set(14, 6, "W")
    p.set(11, 8, "D")
    return p


def builder_idle(size: int, frame: int) -> Pix:
    p = _builder_body(size)
    if frame % 2:
        # tiny breath: honey claws blink
        if size == 24:
            p.set(5, 14, "L")
            p.set(17, 14, "L")
        elif size == 16:
            p.set(3, 10, "L")
            p.set(11, 10, "L")
    return p


def builder_hammer(size: int, frame: int) -> Pix:
    p = _builder_body(size)
    f = frame % 4
    if size == 16:
        poses = [
            (12, 3, ["HHH", "KHK", ".D.", ".D."]),
            (12, 5, ["HHH", "KHK", ".D."]),
            (12, 7, ["HHH", "KHK"]),
            (12, 6, ["HHH", "KHK", ".D."]),
        ]
        x, y, rows = poses[f]
        p.stamp(rows, x, y)
        if f == 2:
            p.set(15, 9, "S")
            p.set(14, 10, "R")
        return p
    if size == 32:
        poses = [
            (24, 4, [".FFFF.", "KHHHHK", "KHHHHK", ".KDDK.", "..DD..", "..DD..", "..DD.."]),
            (24, 9, ["FFFF.", "KHHHK", "KHHHK", ".KDD.", "..DD.", "..D.."]),
            (23, 14, ["FFFF..", "KHHHK.", "KHHHK.", ".KDD..", "..D..."]),
            (24, 10, ["FFFF.", "KHHHK", "KHHHK", ".KDD.", "..D.."]),
        ]
        x, y, rows = poses[f]
        p.stamp(rows, x, y)
        if f == 2:
            p.set(30, 19, "S")
            p.set(31, 18, "R")
            p.set(29, 20, "S")
            p.set(28, 19, "W")
        return p
    poses = [
        (17, 3, [".FFFF.", "KHHHHK", "KHHHHK", ".KDDK.", "..DD..", "..DD.."]),
        (17, 8, ["FFFF.", "KHHHK", "KHHHK", ".KDD.", "..DD."]),
        (16, 12, ["FFFF..", "KHHHK.", "KHHHK.", ".KDD..", "..D..."]),
        (17, 9, ["FFFF.", "KHHHK", "KHHHK", ".KDD.", "..D.."]),
    ]
    x, y, rows = poses[f]
    p.stamp(rows, x, y)
    if f == 2:
        p.set(22, 16, "S")
        p.set(23, 15, "R")
        p.set(21, 17, "S")
        p.set(20, 16, "W")
    return p


def builder_drill(size: int, frame: int) -> Pix:
    p = _builder_body(size)
    spin = frame % 2
    if size == 16:
        p.stamp(["HHHH", "KTTK", "HHHH"], 11, 7)
        p.set(14, 8, "W" if spin else "N")
        p.set(15, 8, "H")
        if spin:
            p.set(15, 6, "S")
        return p
    if size == 32:
        p.stamp([
            "FFFFFF...",
            "KHHHHHK..",
            "KTTTTTK..",
            "KHHHHHK..",
            ".KDDDK...",
            "..DD.....",
        ], 21, 13)
        if spin:
            p.stamp(["NWN.", "WNW.", ".N.."], 28, 14)
        else:
            p.stamp(["WNW.", "NWN.", ".W.."], 28, 14)
        p.set(31, 15, "H")
        if spin:
            p.set(31, 13, "S")
        return p
    p.stamp([
        "FFFFFF..",
        "KHHHHHK.",
        "KTTTTTK.",
        "KHHHHHK.",
        ".KDDDK..",
        "..DD....",
    ], 15, 10)
    if spin:
        p.stamp(["NWN", "WNW", ".N."], 21, 11)
    else:
        p.stamp(["WNW", "NWN", ".W."], 21, 11)
    p.set(23, 12, "H")
    if spin:
        p.set(23, 10, "S")
    return p


def builder_weld(size: int, frame: int) -> Pix:
    p = _builder_body(size)
    if size == 16:
        p.hline(4, 11, 5, "T")
        p.stamp(["HHH", "RRR", ".H."], 11, 7)
        sparks = [(14, 10), (15, 9), (13, 11), (15, 11)]
        for i, (x, y) in enumerate(sparks):
            if (i + frame) % 2 == 0:
                p.set(x, y, "S" if i % 2 == 0 else "R")
        return p
    if size == 32:
        p.rect(8, 6, 22, 9, "K")
        p.hline(9, 21, 7, "T")
        p.hline(9, 21, 8, "T")
        p.stamp(["FFFF.", "KHHHK", ".KRRK", "..HH.", "..D.."], 22, 14)
        sparks = [(28, 18), (29, 17), (27, 19), (30, 18), (29, 20), (26, 19), (30, 16), (28, 16)]
        for i, (x, y) in enumerate(sparks):
            if (i + frame) % 3 != 2:
                p.set(x, y, "W" if i == 0 else ("S" if i % 2 == 0 else "R"))
        return p
    p.rect(6, 5, 16, 7, "K")
    p.hline(7, 15, 6, "T")
    p.stamp(["FFFF.", "KHHHK", ".KRRK", "..HH.", "..D.."], 16, 11)
    sparks = [(21, 15), (22, 14), (20, 16), (23, 15), (22, 17), (19, 16), (23, 13), (21, 13)]
    for i, (x, y) in enumerate(sparks):
        if (i + frame) % 3 != 2:
            p.set(x, y, "W" if i == 0 else ("S" if i % 2 == 0 else "R"))
    return p


def star_frame(frame: int) -> Pix:
    p = Pix(8, 8)
    shapes = [
        ["...S....", "..SSS...", ".SSWSS..", "SSSKSSS.", ".SSWSS..", "..SSS...", "...S....", "........"],
        ["........", "...S....", "..SWS...", ".SSKSS..", "..SWS...", "...S....", "........", "........"],
        ["........", "........", "...S....", "..SKS...", "...S....", "........", "........", "........"],
        ["........", "........", "...H....", "..HKH...", "...H....", "........", "........", "........"],
        ["........", "........", "........", "...H....", "........", "........", "........", "........"],
        ["........", "........", "........", "...N....", "........", "........", "........", "........"],
    ]
    p.stamp(shapes[min(frame, 5)])
    return p


def star_image(frame: int, scale: int = 1):
    img = star_frame(frame).to_image(scale)
    # fade later frames
    fade = [255, 220, 180, 130, 80, 40][min(frame, 5)]
    if fade < 255:
        px = img.load()
        w, h = img.size
        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                if a:
                    px[x, y] = (r, g, b, fade)
    return img
