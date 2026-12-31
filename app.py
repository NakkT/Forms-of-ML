"""Runs the six trained networks in the browser and draws them.
The weights come from build.py, inside the page's "data" block."""

import asyncio
import json
import math

import js
from jsffi import create_proxy, to_js

from run import SHADES, convolutional, decode, detect, encode, feedforward, generate, recurrent, top, transformer

document = js.document


def by_id(element_id):
    return document.getElementById(element_id)


D = json.loads(by_id("data").textContent)


# ---- Small helpers

def n(value):
    """A number as the browser writes it: 2, not 2.0."""
    return str(value) if isinstance(value, int) else js.String(value)


def fixed(value, places):
    """Text with that many decimals, rounded the way the browser rounds."""
    return js.Number.prototype.toFixed.call(value, places)


def round_half_up(value):
    return int(math.floor(value + 0.5))


def clamp(v, a, b):
    return min(b, max(a, v))


def esc(value):
    text = value if isinstance(value, str) else n(value)
    return "".join(["&#%d;" % ord(c) if c in "&<>\"'" else c for c in text])


def pct(p):
    return "<1%" if 0 < p < 0.005 else "%d%%" % round_half_up(p * 100)


def f2(v):
    return fixed(0 if abs(v) < 0.005 else v, 2).replace("-", "−")


def thousands(value):
    return "{:,}".format(value)


def items(collection):
    """A browser list of elements as a Python list."""
    return [collection.item(i) for i in range(collection.length)]


def find_all(selector, inside=None):
    return items((inside or document).querySelectorAll(selector))


def js_object(**values):
    result = js.Object.new()
    for name, value in values.items():
        setattr(result, name, value)
    return result


def on(element, event, handler):
    element.addEventListener(event, create_proxy(handler))


def child_number(box, element):
    """Which child of box this element is, or -1."""
    for i, child in enumerate(items(box.children)):
        if child.isSameNode(element):
            return i
    return -1


# ---- Drawing helpers
def heat(v, biggest=1):
    return "color-mix(in srgb,var(--%s) %d%%,var(--bg))" % (
        "neg" if v < 0 else "pos", round_half_up(clamp(abs(v) / biggest, 0, 1) * 100))


def gray(v):
    return "color-mix(in srgb,var(--ink) %d%%,var(--bg))" % round_half_up(clamp(v, 0, 1) * 100)


def cells(values, cols, x, y, size, color, more=""):
    return "".join([
        f'<rect x="{n(x + i % cols * size)}" y="{n(y + i // cols * size)}" width="{size}" height="{size}" '
        f'style="fill:{color(v)};stroke:var(--line);stroke-width:.7" data-i="{i}" {more}/>'
        for i, v in enumerate(values)])


def text(x, y, content, classes=""):
    return f'<text x="{n(x)}" y="{n(y)}" class="{classes}">{esc(content)}</text>'


def arrow(d, classes="", marker="ah"):
    return f'<path class="wire {classes}" d="{d}" marker-end="url(#{marker})"/>'


def svg(w, h, label, body):
    return (f'<svg viewBox="0 0 {n(w)} {n(h)}" role="group" aria-label="{esc(label)}"><defs><marker id="ah" viewBox="0 0 8 8" '
            'refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 8 4 0 8Z" class="full"/>'
            f'</marker></defs>{body}</svg>')


def bars(rows):
    biggest = max([p for _, p in rows])
    return "".join([
        f'<div class="bar {"top" if p == biggest else ""}"><div>{esc(name)}</div>'
        f'<span style="width:{fixed(p * 100, 1)}%"></span><em>{pct(p)}</em></div>'
        for name, p in rows])


def shades(element):
    """The theme's colors as numbers, for the canvas."""
    context = document.createElement("canvas").getContext("2d", js_object(willReadFrequently=True))
    sample = document.createElement("i")
    element.append(sample)

    def get(name):
        sample.style.color = f"var(--{name})"
        context.fillStyle = js.window.getComputedStyle(sample).color
        context.fillRect(0, 0, 1, 1)
        data = context.getImageData(0, 0, 1, 1).data
        return [data[i] for i in range(4)]

    out = {name: get(name) for name in ("bg", "ink", "pos", "neg")}
    sample.remove()
    return out


def paint(canvas, shaded, color):
    """Paints a map from build.py. color(chance) gives (name, amount)."""
    themes = shades(canvas.parentNode)
    bg = themes["bg"]
    table = []  # the pixel for each of the 256 chances
    for byte in range(256):
        name, amount = color(byte / 255)
        table.append([bg[c] + (themes[name][c] - bg[c]) * amount for c in range(3)] + [255])
    pixels = [value for char in js.atob(shaded) for value in table[ord(char)]]
    context = canvas.getContext("2d")
    canvas.width = SHADES
    canvas.height = SHADES
    context.putImageData(js.ImageData.new(js.Uint8ClampedArray.new(to_js(pixels)), SHADES, SHADES), 0, 0)


def plot(element_id, label):
    """A square with a canvas behind an SVG of 400 by 400."""
    box = by_id(element_id)
    box.innerHTML = (f'<canvas aria-hidden="true"></canvas><svg viewBox="0 0 400 400" role="img" aria-label="{esc(label)}">'
                     '<g></g></svg><div class="ring grab"></div>')
    return {"box": box, "canvas": box.firstChild, "back": box.querySelector("svg").firstChild, "ring": box.lastChild}


def drag(element, report):
    """Reports positions from 0 to 1. A touch must start on the ring; a tap jumps."""
    state = {"held": False}

    def at(event):
        box = element.getBoundingClientRect()
        report(clamp((event.clientX - box.left) / box.width, 0, 1), clamp((event.clientY - box.top) / box.height, 0, 1))

    def down(event):
        if event.pointerType == "mouse" or event.target.closest(".grab"):
            state["held"] = True
            element.setPointerCapture(event.pointerId)
            at(event)
            event.preventDefault()

    def move(event):
        if state["held"]:
            at(event)

    def up(event):
        state["held"] = False

    on(element, "pointerdown", down)
    on(element, "pointermove", move)
    on(element, "pointerup", up)
    on(element, "pointercancel", up)
    on(element, "click", at)


def ring(picture_map, x, y):  # x and y from 0 to 400
    picture_map["ring"].style.left = n(x / 4) + "%"
    picture_map["ring"].style.top = n(y / 4) + "%"


def set_range(element_id, value):
    by_id(element_id).value = value
    by_id(element_id + "-o").textContent = f2(value)


def press(box, pressed):
    for i, button in enumerate(items(by_id(box).children)):
        button.setAttribute("aria-pressed", "true" if i == pressed else "false")


redraw = []  # called again when the theme changes


def curve(element_id, series, xs, unit):
    """Loss chart: series is a list of (name, values, color). Returns a function that marks a step."""
    element = by_id(element_id)
    height, base = 170, 140
    count = len(series[0][1])
    biggest = max([v for s in series for v in s[1]]) * 1.05
    state = {"mark": None, "hover": None}
    margin = 92 if len(series) > 1 else 14

    def width():
        return max(260, element.clientWidth)

    def draw(*ignored):
        w = width()

        def X(i):
            return 36 + (w - 36 - margin) * i / (count - 1)

        def Y(v):
            return base - (base - 8) * v / biggest

        i = state["hover"] if state["hover"] is not None else state["mark"]
        biggest_text = js.Number.prototype.toPrecision.call(biggest, 1 if biggest < 0.1 else 2)
        s = (f'<path d="M36 {base}H{n(w - margin)}M36 8H{n(w - margin)}" style="stroke:var(--line)"/>'
             + text(30, base + 4, "0", "e s") + text(30, 13, biggest_text, "e s")
             + text(36, base + 20, xs(0), "s") + text(w - margin, base + 20, "%s %s" % (xs(count - 1), unit), "e s"))
        ends = [Y(d[1][-1]) for d in series]
        if len(ends) > 1 and abs(ends[0] - ends[1]) < 16:
            middle = (ends[0] + ends[1]) / 2
            k = -8 if ends[0] < ends[1] else 8
            ends[0] = middle + k
            ends[1] = middle - k
        for k, (name, values, color) in enumerate(series):
            line = "L".join([fixed(X(j), 1) + " " + fixed(Y(y), 1) for j, y in enumerate(values)])
            s += f'<path d="M{line}" style="fill:none;stroke:var(--{color});stroke-width:2;stroke-linejoin:round"/>'
            if name:
                s += text(w - margin + 8, ends[k] + 4, name)
            if i is not None:
                s += (f'<circle cx="{n(X(i))}" cy="{n(Y(values[i]))}" r="5" '
                      f'style="fill:var(--{color});stroke:var(--bg);stroke-width:2"/>')
        if i is not None:
            readings = ", ".join([(d[0].lower() + " " if d[0] else "") + fixed(d[1][i], 3) for d in series])
            label = "%s %s: %s" % (unit[:-1] if unit.endswith("s") else unit, xs(i), readings)
            x = X(i)
            right_half = x > w / 2
            s += (f'<path d="M{n(x)} 8V{base}" style="stroke:var(--ink);stroke-dasharray:2 3"/>'
                  '<g style="paint-order:stroke;stroke:var(--bg);stroke-width:5">'
                  + text(clamp(x - 8 if right_half else x + 8, 250 if right_half else 0, w), 2 + 0, label,
                         "e b" if right_half else "b") + "</g>")
        element.innerHTML = (f'<svg viewBox="0 0 {n(w)} {height}" role="img" aria-label="Loss falls from '
                             f'{n(series[0][1][0])} to {n(series[0][1][-1])}">{s}</svg>')

    def move(event):
        w = width()
        box = element.getBoundingClientRect()
        state["hover"] = clamp(round_half_up((event.clientX - box.left - 36) / (w - 36 - margin) * (count - 1)), 0, count - 1)
        draw()

    def leave(event):
        state["hover"] = None
        draw()

    def mark(i):
        state["mark"] = i
        draw()

    on(element, "pointermove", move)
    on(element, "pointerdown", move)
    on(element, "pointerleave", leave)
    js.ResizeObserver.new(create_proxy(draw)).observe(element)
    return mark


def player(button_id, slider_id, show):
    """Plays a training slider from the start."""
    state = {"timer": 0}
    button, slider = by_id(button_id), by_id(slider_id)

    def stop():
        js.clearInterval(state["timer"])
        state["timer"] = 0
        button.textContent = "Play training"

    def tick():
        slider.value = int(slider.value) + 1
        show()
        if int(slider.value) == int(slider.max):
            stop()

    ticker = create_proxy(tick)

    def clicked(event):
        if state["timer"]:
            stop()
            return
        if int(slider.value) == int(slider.max):
            slider.value = 0
        show()
        button.textContent = "Pause"
        state["timer"] = js.setInterval(ticker, 350)

    def moved(event):
        stop()
        show()

    on(button, "click", clicked)
    on(slider, "input", moved)


def picture(letters):
    return [(ord(c) - 97) / 16 for c in letters]


# ---- 1. Feedforward
def setup_feedforward():
    F = D["feedforward"]
    picture_map = plot("ff-map", "Map of the answers, with 400 practice dots")
    mark = curve("ff-curve", [("", F["losses"], "pos")], lambda i: i, "steps")
    by_id("ff-step").max = len(F["steps"]) - 1
    by_id("ff-step").value = len(F["steps"]) - 1
    xs = [30, 155, 280, 385]

    def Y(count, i):
        return 150 + (i - (count - 1) / 2) * (56 if count > 4 else 62)

    picture_map["back"].innerHTML = "".join([
        f'<circle cx="{n(200 + x * 200)}" cy="{n(200 - y * 200)}" r="4" '
        f'style="fill:var(--{"pos" if F["labels"][i] else "neg"});stroke:var(--bg);stroke-width:1.2"/>'
        for i, (x, y) in enumerate(F["points"])])
    state = {"shaded": ""}

    def show(force=False):
        k = int(by_id("ff-step").value)
        P = F["snapshots"][k]
        x, y = float(by_id("ff-x").value), float(by_id("ff-y").value)
        layers = feedforward(P, [x, y])
        p = layers[3][0]
        by_id("ff-step-o").textContent = F["steps"][k]
        set_range("ff-x", x)
        set_range("ff-y", y)
        s = '<g data-g="weights">'
        for level, W in enumerate((P[0], P[2], P[4])):
            for j, row in enumerate(W):
                for i, w in enumerate(row):
                    s += (f'<path d="M{xs[level]} {n(Y(len(row), i))}L{xs[level + 1]} {n(Y(len(W), j))}" '
                          f'style="stroke:var(--{"neg" if w < 0 else "pos"});stroke-width:{fixed(clamp(abs(w) * 1.1, 0.4, 7), 1)}">'
                          f'<title>Weight {n(w)}</title></path>')
        s += "</g>"
        for level, values in enumerate(layers):
            s += f'<g data-g="{("input", "hidden", "hidden", "output")[level]}">'
            for i, a in enumerate(values):
                fill = heat(a * 2 - 1, 1.6) if level == 3 else heat(a, 1.6)
                s += (f'<circle cx="{xs[level]}" cy="{n(Y(len(values), i))}" r="21" style="fill:{fill};stroke:var(--ink);stroke-width:2"/>'
                      + text(xs[level], Y(len(values), i) + 4.5, f2(a), "m b"))
            s += "</g>"
        s += (text(xs[0], 150 - 31 - 28, "x", "m") + text(xs[0], 150 + 31 + 36, "y", "m") + text(xs[0], 318, "Input", "m s")
              + text((xs[1] + xs[2]) / 2, 318, "Two hidden layers", "m s") + text(xs[3], 318, "Output", "m s"))
        by_id("ff-net").innerHTML = svg(420, 326, "Network with 2 inputs, 5 and 4 hidden neurons and 1 output", s)
        if state["shaded"] != k or force is True:
            state["shaded"] = k

            paint(picture_map["canvas"], F["shading"][k], lambda q: ("pos" if q > 0.5 else "neg", abs(q - 0.5) * 0.75))
        ring(picture_map, 200 + x * 200, 200 - y * 200)
        truth = x * x + y * y < 0.45
        right = (p > 0.5) == truth
        by_id("ff-say").textContent = (
            f"The network gives a {pct(p)} chance that this dot is inside the circle. It is {'inside' if truth else 'outside'}, "
            f"so that is {'right' if right else 'wrong'}.{'' if k else ' At step 0 the weights are still random.'}")
        mark(F["steps"][k])

    def dragged(u, v):
        by_id("ff-x").value = u * 2 - 1
        by_id("ff-y").value = 1 - v * 2
        show()

    drag(picture_map["box"], dragged)
    for element_id in ("ff-x", "ff-y"):
        on(by_id(element_id), "input", lambda event: show())
    player("ff-play", "ff-step", show)
    show()
    redraw.append(lambda: show(True))


# ---- 2. Convolutional
def setup_convolutional():
    C = D["convolutional"]
    P = C["weights"]
    first = [C["digits"].index(d) for d in range(10)]
    curve("cnn-curve", [("", C["losses"], "pos")], lambda i: i + 1, "rounds")
    state = {"img": picture(C["pictures"][first[3]]), "filter": 0, "spot": 14, "loaded": 3, "pen": False}
    by_id("cnn-digits").innerHTML = "".join([f'<button type="button">{d}</button>' for d in range(10)])
    net, pad = by_id("cnn-net"), by_id("cnn-pad")

    def show():
        img, chosen, spot, loaded = state["img"], state["filter"], state["spot"], state["loaded"]
        maps, pools, chances = convolutional(P, img)
        K = [v for line in P[0][chosen][0] for v in line]
        m = maps[chosen]
        big = max(max([abs(v) for one in maps for v in one]), 0.01)
        kmax = max([abs(v) for v in K])
        r, c = spot // 6, spot % 6
        px, py, v, mx, my = 2 + c * 20, 24 + r * 20, m[spot], 296 + c * 20, 24 + r * 20
        s = f'<g data-g="input">{text(2, 14, "Picture (draw here)", "s")}{cells(img, 8, 2, 24, 20, gray)}</g>'
        s += (f'<g data-g="conv">{text(228, 58, "Filter %d" % (chosen + 1), "m s")}'
              + cells(K, 3, 201, 66, 18, lambda value: heat(value, kmax), 'pointer-events="none"')
              + f'<path class="wire" d="M{px + 60} {py}L201 66M{px + 60} {py + 60}L201 120M255 93L{mx} {my + 10}" style="stroke-width:1;pointer-events:none"/>'
              f'<rect x="{px}" y="{py}" width="60" height="60" style="fill:none;stroke:var(--sign);stroke-width:3.5;pointer-events:none"/></g>')
        s += (f'<g data-g="map">{text(296, 14, "Feature map", "s")}<g id="cnn-map" style="cursor:pointer">'
              + cells([max(0, value) for value in m], 6, 296, 24, 20, lambda value: heat(value, big))
              + f'</g><rect x="{mx}" y="{my}" width="20" height="20" style="fill:none;stroke:var(--sign);stroke-width:3.5;pointer-events:none"/>'
              + text(296, 164, "Result here: " + f2(v), "b") + text(296, 181, "ReLU makes it 0" if v < 0 else "ReLU keeps it", "s") + "</g>")
        s += f'<g data-g="pool">{text(2, 216, "All 8 filters after pooling. Click one to use it above.", "s")}'
        for f, pool in enumerate(pools):
            s += (f'<g role="button" tabindex="0" data-f="{f}" aria-pressed="{"true" if f == chosen else "false"}" '
                  f'aria-label="Filter {f + 1}" style="cursor:pointer">'
                  + cells(pool, 3, 2 + f * 53, 226, 14, lambda value: heat(value, big))
                  + f'<rect x="{2 + f * 53}" y="226" width="42" height="42" style="fill:none;stroke:var(--{"sign" if f == chosen else "ink"});'
                  f'stroke-width:{n(4 if f == chosen else 1.5)}"/>' + text(23 + f * 53, 285, f + 1, "m") + "</g>")
        s += "</g>"
        s += f'<g data-g="output">{arrow("M210 294V316")}{text(222, 312, "72 clues become 10 scores")}</g>'
        net.innerHTML = svg(420, 322, "A picture, a 3 by 3 filter and its feature map", s)
        by_id("cnn-bars").innerHTML = bars([(d, p) for d, p in enumerate(chances)])
        press("cnn-digits", loaded)
        g = top(chances)

        def an(d):
            return ("an " if d == 8 else "a ") + str(d)

        if not any(img):
            say = 'The picture is empty, yet the network still names a digit. It has no way to say "nothing here".'
        else:
            meant = ""
            if loaded >= 0:
                meant = " That is right." if g == loaded else f" The person who wrote it meant {an(loaded)}."
            say = f"It says this is {an(g)}, with {pct(chances[g])} certainty.{meant}"
        by_id("cnn-say").textContent = say

    def draw(event):
        box = pad.getBoundingClientRect()
        x = (event.clientX - box.left) / box.width * 8
        y = (event.clientY - box.top) / box.height * 8
        erasing = by_id("cnn-erase").checked
        if x < -1 or y < -1 or x > 9 or y > 9:
            return
        new = []
        for i, v in enumerate(state["img"]):
            dx, dy = i % 8 + 0.5 - x, i // 8 + 0.5 - y
            d = math.sqrt(dx * dx + dy * dy)
            a = clamp(1.35 - d, 0, 1)
            if erasing:
                new.append(0 if d < 0.8 else v)
            else:
                new.append(max(v, round_half_up(a * 16) / 16))
        state["img"] = new
        state["loaded"] = -1
        show()

    def down(event):
        state["pen"] = True
        pad.setPointerCapture(event.pointerId)
        draw(event)
        event.preventDefault()

    def move(event):
        if state["pen"]:
            draw(event)

    def up(event):
        state["pen"] = False

    def over(event):
        cell = event.target.closest("#cnn-map rect")
        if cell and int(cell.dataset.i) != state["spot"]:
            state["spot"] = int(cell.dataset.i)
            show()

    def clicked(event):
        cell = event.target.closest("#cnn-map rect")
        chosen = event.target.closest("[data-f]")
        if cell:
            state["spot"] = int(cell.dataset.i)
        if chosen:
            state["filter"] = int(chosen.dataset.f)
        if cell or chosen:
            show()
        if chosen:
            net.querySelector(f'[data-f="{state["filter"]}"]').focus(js_object(preventScroll=True))

    def digit(event):
        i = child_number(by_id("cnn-digits"), event.target)
        if i >= 0:
            state["img"] = picture(C["pictures"][first[i]])
            state["loaded"] = i
            show()

    def clear(event):
        state["img"] = [0] * 64
        state["loaded"] = -1
        show()

    on(pad, "pointerdown", down)
    on(pad, "pointermove", move)
    on(net, "pointermove", over)
    on(pad, "pointerup", up)
    on(pad, "pointercancel", up)
    on(net, "click", clicked)
    on(by_id("cnn-digits"), "click", digit)
    on(by_id("cnn-clear"), "click", clear)
    show()


# ---- 3. Recurrent
ABC = ".abcdefghijklmnopqrstuvwxyz"


def letter_name(i):
    return ABC[i] if i else "end"


def setup_recurrent():
    R = D["recurrent"]
    curve("rnn-curve", [("", R["losses"], "pos")], lambda i: i + 1, "rounds")
    state = {"step": 1, "focus": False}
    box, net = by_id("rnn-text"), by_id("rnn-net")

    def ids():
        return [ABC.index(c) for c in box.value]

    def wipe_at():
        return state["step"] if by_id("rnn-wipe").checked and state["step"] > 0 else -1

    def show(*ignored):
        word = box.value
        count = len(word)
        state["step"] = step = clamp(state["step"], 0, max(0, count - 1))
        wipe = by_id("rnn-wipe").checked and step > 0
        out = recurrent(R["weights"], ids(), step if wipe else -1)
        w = max(420, count * 62 + 20)
        letters = memory = loop = guesses = ""
        for t, (h, chances) in enumerate(out):
            x = 34 + t * 62
            g = top(chances)
            me = t == step
            letters += (f'<g role="button" tabindex="0" data-t="{t}" aria-pressed="{"true" if me else "false"}" '
                        f'aria-label="Letter {t + 1}, {word[t]}" style="cursor:pointer"><rect x="{x - 19}" y="226" width="38" height="38" '
                        f'class="{"full" if me else "box"}" style="stroke:var(--ink);stroke-width:2"/>'
                        + text(x, 251, word[t], "m b " + ("inv" if me else "")) + "</g>" + arrow(f"M{x} 226V202"))
            memory += (f'<g data-t="{t}" style="cursor:pointer">' + cells(h, 4, x - 18, 144, 9, heat)
                       + f'<rect x="{x - 18}" y="144" width="36" height="54" style="fill:none;stroke:var(--{"sign" if me else "ink"});'
                       f'stroke-width:{n(4 if me else 1.5)}"/></g>')
            if t:
                if wipe and t == step:
                    loop += (f'<path class="wire" d="M{x - 42} 171H{x - 34}" /><path class="wire" d="M{x - 35} 164l10 14m0-14l-10 14" '
                             'style="stroke:var(--sign);stroke-width:3"/>')
                else:
                    loop += arrow(f"M{x - 43} 171H{x - 20}")
            guesses += arrow(f"M{x} 143V106") + text(x, 82, letter_name(g), "m b") + text(x, 98, pct(chances[g]), "m s")
        if count:
            net.innerHTML = svg(w, 300, "The network unrolled over %d letters" % count,
                                text(14, 54, "Best guess for the next letter", "s")
                                + f'<g data-g="output">{guesses}</g><g data-g="memory">{memory}</g><g data-g="loop">{loop}</g>'
                                f'<g data-g="input">{letters}{text(14, 288, "Letters read so far. Click one.", "s")}</g>')
            net.firstChild.style.minWidth = "%dpx" % (count * 52) if count > 6 else ""
        else:
            net.innerHTML = ""
        if state["focus"]:
            state["focus"] = False
            button = net.querySelector(f'[role=button][data-t="{step}"]')
            if button:
                button.focus(js_object(preventScroll=True))
        chances = out[step][1] if count else None
        so = word[:step + 1]
        fits = [known for known in R["words"] if known.startswith(so)]
        by_id("rnn-cap").textContent = (f'Graph: chance of each letter after "{word[step] if wipe else so}"' if count
                                        else "Graph: chance of each next letter")
        if chances:
            order = sorted(range(len(chances)), key=lambda i: (-chances[i], i))[:8]
            by_id("rnn-bars").innerHTML = bars([(letter_name(i), chances[i]) for i in order])
        else:
            by_id("rnn-bars").innerHTML = ""
        by_id("rnn-add").disabled = not count or count > 9 or not top(out[-1][1])
        if not count:
            say = "Type a letter to start."
        elif wipe:
            say = f'With its memory wiped, the network knows only the letter "{word[step]}" and has forgotten "{word[:step]}".'
        elif fits:
            say = f'Words it learned that start with "{so}": {", ".join(fits[:4])}{" and more" if len(fits) > 4 else ""}.'
        else:
            say = f'None of its 19 words starts with "{so}", so this guess is a shot in the dark.'
        by_id("rnn-say").textContent = say

    def typed(event):
        lower = js.String.prototype.toLowerCase.call(box.value)
        clean = "".join([c for c in lower if "a" <= c <= "z"])[:10]
        if clean != box.value:
            box.value = clean
        state["step"] = len(clean) - 1
        show()

    def add_letter(event):
        out = recurrent(R["weights"], ids(), wipe_at())
        box.value = box.value + ABC[top(out[-1][1])]
        state["step"] = len(box.value) - 1
        show()

    def clicked(event):
        chosen = event.target.closest("[data-t]")
        if chosen:
            state["step"] = int(chosen.dataset.t)
            state["focus"] = True
            show()

    on(box, "input", typed)
    on(by_id("rnn-wipe"), "change", show)
    on(by_id("rnn-add"), "click", add_letter)
    on(net, "click", clicked)
    show()


# ---- 4. Autoencoder
def setup_autoencoder():
    A = D["autoencoder"]
    P = A["weights"]
    pictures = [picture(p) for p in A["pictures"]]
    codes = [encode(P, p) for p in pictures]
    picture_map = plot("ae-map", "Map of 397 scans, each shown as its digit")
    curve("ae-curve", [("", A["losses"], "pos")], lambda i: i + 1, "rounds")
    lo = [min([c[d] for c in codes]) for d in (0, 1)]
    hi = [max([c[d] for c in codes]) for d in (0, 1)]
    span = [(hi[d] - lo[d]) * 1.1 for d in (0, 1)]
    base = [lo[d] - (hi[d] - lo[d]) * 0.05 for d in (0, 1)]

    def X(c):
        return (c[0] - base[0]) / span[0] * 400

    def Y(c):
        return 400 - (c[1] - base[1]) / span[1] * 400

    for d, element_id in enumerate(("ae-a", "ae-b")):
        by_id(element_id).min = fixed(base[d], 2)
        by_id(element_id).max = fixed(base[d] + span[d], 2)
    places = [(fixed(X(c), 1), fixed(Y(c) + 4, 1)) for c in codes]  # where each scan sits on the map
    pick = A["digits"].index(0)
    state = {"pick": pick, "code": codes[pick], "moved": False}
    by_id("ae-digits").innerHTML = "".join([f'<button type="button">{d}</button>' for d in range(10)])

    def labels():
        plain, chosen = "", ""  # the chosen digit is drawn last, on top
        for i, (x, y) in enumerate(places):
            me = A["digits"][i] == A["digits"][state["pick"]]
            style = "fill:var(--sign);font-size:15px" if me else "font-size:11px"  # MicroPython cannot have ':' inside {}
            label = (f'<text x="{x}" y="{y}" class="m {"b" if me else "s"}" '
                     f'style="{style}">{A["digits"][i]}</text>')
            if me:
                chosen += label
            else:
                plain += label
        picture_map["back"].innerHTML = '<rect width="400" height="400" style="fill:var(--wash)"/>' + plain + chosen

    def show():
        code, pick, moved = state["code"], state["pick"], state["moved"]
        out = decode(P, code)
        img = pictures[pick]
        error = sum([(v - out[i]) ** 2 for i, v in enumerate(img)]) / 64
        strongest = max([hi[0], hi[1], abs(lo[0]), abs(lo[1])])
        faded = 'opacity=".35"'
        s = f'<g data-g="input" {faded if moved else ""}>{text(2, 42, "Original", "s")}{cells(img, 8, 2, 52, 14, gray)}</g>'
        s += f'<g data-g="encoder"><path class="box" d="M122 52 176 92V124L122 164Z"/>{text(147, 42, "Encoder", "m s")}</g>'
        s += f'<g data-g="code">{text(210, 42, "Code", "m s")}'
        for i, v in enumerate(code):
            s += (f'<rect x="183" y="{76 + i * 32}" width="54" height="32" style="fill:{heat(v, strongest * 1.6)};stroke:var(--ink);stroke-width:2"/>'
                  + text(210, 97 + i * 32, f2(v), "m b"))
        s += "</g>"
        s += f'<g data-g="decoder"><path class="box" d="M298 52 244 92V124L298 164Z"/>{text(273, 42, "Decoder", "m s")}</g>'
        s += f'<g data-g="output">{text(306, 42, "Copy", "s")}{cells(out, 8, 306, 52, 14, gray)}</g>'
        s += text(58, 190, "64 numbers", "m s") + text(210, 190, "2 numbers", "m s") + text(362, 190, "64 numbers", "m s")
        by_id("ae-net").innerHTML = svg(420, 200, "A picture is squeezed into 2 numbers and rebuilt", s)
        set_range("ae-a", code[0])
        set_range("ae-b", code[1])
        ring(picture_map, X(code), Y(code))
        press("ae-digits", A["digits"][pick])
        digit = A["digits"][pick]
        by_id("ae-say").textContent = (
            "You moved the code by hand, so the encoder is out of the picture. The decoder draws whatever this place on the map means to it."
            if moved else
            f"A scan of {'an' if digit == 8 else 'a'} {digit} it had never seen. A pixel of the copy is typically off by about "
            f"{pct(math.sqrt(error))} of full brightness.")

    def load(i):
        state["pick"] = i
        state["code"] = codes[i]
        state["moved"] = False
        labels()
        show()

    turn = [0] * 10

    def digit_clicked(event):
        d = child_number(by_id("ae-digits"), event.target)
        if d < 0:
            return
        same = [i for i in range(len(A["digits"])) if A["digits"][i] == d]
        load(same[turn[d] % len(same)])
        turn[d] += 1

    def moved_to(code):
        state["code"] = code
        state["moved"] = True
        show()

    def slid(event):
        moved_to([float(by_id("ae-a").value), float(by_id("ae-b").value)])

    on(by_id("ae-digits"), "click", digit_clicked)
    drag(picture_map["box"], lambda u, v: moved_to([base[0] + u * span[0], base[1] + (1 - v) * span[1]]))
    for element_id in ("ae-a", "ae-b"):
        on(by_id(element_id), "input", slid)
    turn[0] = 1
    load(pick)


# ---- 5. GAN
def setup_gan():
    G = D["gan"]
    picture_map = plot("gan-map", "Real dots on a ring and fake dots from the generator")
    count = len(G["snapshots"])
    mark = curve("gan-curve", [("Forger", G["g"], "neg"), ("Detective", G["d"], "pos")], lambda i: thousands(i * 200), "steps")
    seed = [7]

    def rnd():
        seed[0] = (seed[0] * 16807) % 2147483647
        return seed[0] / 2147483647

    def gauss():
        length = math.sqrt(-2 * math.log(rnd()))
        return length * math.cos(2 * math.pi * rnd())

    noise = [[gauss(), gauss()] for _ in range(220)]

    def real_dot():
        a = rnd() * 2 * math.pi
        x = math.cos(a) + gauss() * 0.05
        return [x, math.sin(a) + gauss() * 0.05]

    real = [real_dot() for _ in range(220)]

    def X(x):
        return 200 + x * 125

    def Y(y):
        return 200 - y * 125

    def dots(points, color):
        return "".join([f'<circle cx="{fixed(X(x), 1)}" cy="{fixed(Y(y), 1)}" r="4" '
                        f'style="fill:var(--{color});stroke:var(--bg);stroke-width:1.2"/>' for x, y in points])

    real_picture = dots(real, "pos")  # the real dots never move
    by_id("gan-step").max = count - 1
    by_id("gan-step").value = count - 1
    state = {"shaded": ""}

    def box(x, y, w, h, a, b, classes="box"):
        full = classes == "full"
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" class="{classes}"/>'
                + text(x + w / 2, y + h / 2 - 3, a, "m b " + ("inv" if full else ""))
                + text(x + w / 2, y + h / 2 + 14, b, "m " + ("inv" if full else "s")))

    def show(force=False):
        k = int(by_id("gan-step").value)
        P = G["snapshots"][k]
        z = [float(by_id("gan-a").value), float(by_id("gan-b").value)]
        fake = generate(P, z)
        p = detect(P, fake)
        step = thousands(k * 200)
        by_id("gan-step-o").textContent = step
        set_range("gan-a", z[0])
        set_range("gan-b", z[1])
        if state["shaded"] != k or force is True:
            state["shaded"] = k
            paint(picture_map["canvas"], G["shading"][k], lambda chance: ("ink", chance * 0.5))
            picture_map["back"].innerHTML = real_picture + dots([generate(P, q) for q in noise], "neg")
        ring(picture_map, X(fake[0]), Y(fake[1]))
        s = f'<g data-g="noise">{box(2, 30, 96, 58, "Noise", f2(z[0]) + ", " + f2(z[1]))}{arrow("M98 59H137")}</g>'
        s += f'<g data-g="generator">{box(140, 30, 118, 58, "Generator", "the forger", "full")}{arrow("M258 59H297")}</g>'
        s += ('<g><rect x="300" y="30" width="118" height="58" style="fill:var(--bg);stroke:var(--neg);stroke-width:4"/>'
              + text(359, 56, "Fake dot", "m b") + text(359, 73, f2(fake[0]) + ", " + f2(fake[1]), "m s") + arrow("M359 90V145") + "</g>")
        s += ('<g data-g="real"><rect x="2" y="148" width="118" height="58" style="fill:var(--bg);stroke:var(--pos);stroke-width:4"/>'
              + text(61, 174, "Real dots", "m b") + text(61, 191, "from the ring", "m s") + arrow("M122 177H277") + "</g>")
        s += f'<g data-g="detective">{box(280, 148, 138, 58, "Discriminator", "the detective", "full")}{arrow("M349 206V243")}</g>'
        s += '<rect x="280" y="246" width="138" height="40" class="box"/>' + text(349, 271, pct(p) + " real", "m b")
        s += ('<g data-g="feedback"><path class="wire" d="M280 266H199V91" marker-end="url(#ah)" style="stroke-dasharray:6 5;stroke:var(--sign);stroke-width:2.5"/>'
              + text(190, 240, "how to fool", "e") + text(190, 256, "the detective", "e") + "</g>")
        by_id("gan-net").innerHTML = svg(420, 292, "Noise goes to the generator, fakes and real dots go to the discriminator", s)
        far = abs(math.sqrt(fake[0] * fake[0] + fake[1] * fake[1]) - 1)
        by_id("gan-say").textContent = (
            f"At step {step}, the forger puts this fake {'on the ring' if far < 0.12 else 'off the ring'}. "
            f"The detective finds it {pct(p)} likely to be real.{' Near 50% means it can only guess.' if k == count - 1 else ''}")
        mark(k)

    for element_id in ("gan-a", "gan-b"):
        on(by_id(element_id), "input", lambda event: show())
    player("gan-play", "gan-step", show)
    show()
    redraw.append(lambda: show(True))


# ---- 6. Transformer
def setup_transformer():
    T = D["transformer"]
    state = {"swap": False, "ask": 8}
    curve("tf-curve", [("", T["losses"], "pos")], lambda i: i + 1, "steps")

    def value(name):
        return by_id("tf-" + name).value

    def show(refocus=False):
        ask = state["ask"]
        nouns = [value("animal"), value("object")]
        if state["swap"]:
            nouns.reverse()
        words = f"the {nouns[0]} {value('verb')} the {nouns[1]} because it was {value('end')}".split(" ")
        embedded, weights, chances = transformer(T["weights"], [T["vocab"].index(w) for w in words])
        W = weights[ask]
        best = top(chances)
        em = max([abs(v) for row in embedded for v in row])

        def y(i):
            return 42 + i * 33

        left = squares = lines = right = ""
        clear = 'fill="transparent"'
        for i, word in enumerate(words):
            me = i == ask
            left += (f'<g role="button" tabindex="0" data-w="{i}" aria-pressed="{"true" if me else "false"}" '
                     f'aria-label="Word {i + 1}, {word}" style="cursor:pointer"><rect x="0" y="{y(i) - 15}" width="76" height="29" '
                     f'class="{"full" if me else ""}" {"" if me else clear}/>'
                     + text(7, y(i) + 4.5, word, "b inv" if me else "") + "</g>")
            squares += "".join([f'<rect x="{84 + d * 4}" y="{y(i) - 9}" width="4" height="18" style="fill:{heat(v, em * 0.7)}"/>'
                                for d, v in enumerate(embedded[i])])
            if W[i] > 0.01:
                lines += (f'<path d="M152 {y(ask)}C205 {y(ask)} 215 {y(i)} 268 {y(i)}" '
                          f'style="fill:none;stroke:var(--pos);stroke-width:{fixed(W[i] * 16, 1)}"/>')
            strong = W[i] > 0.3
            right += text(276, y(i) + 4.5, word, "b" if strong else "") + text(416, y(i) + 4.5, pct(W[i]), "e " + ("b" if strong else "s"))
        s = (text(7, 16, "This word…", "s") + text(276, 16, "…looks at", "s")
             + f'{left}<g data-g="embed">{squares}</g><g data-g="attend">{lines}{right}</g>')
        s += (f'{arrow("M39 321V347")}<g data-g="attend"><rect x="2" y="350" width="112" height="40" class="box"/>{text(58, 375, "Collect", "m")}</g>'
              f'{arrow("M114 370H147")}<g data-g="think"><rect x="150" y="350" width="112" height="40" class="box"/>{text(206, 375, "Think", "m")}</g>'
              f'{arrow("M262 370H295")}<g data-g="answer"><rect x="298" y="350" width="120" height="40" class="full"/>{text(358, 375, T["vocab"][best], "m b inv")}</g>')
        by_id("tf-net").innerHTML = svg(420, 394, "Attention from one word to all nine words", s)
        if refocus is True:
            by_id("tf-net").querySelector(f'[data-w="{ask}"]').focus(js_object(preventScroll=True))
        m = ""
        for i, row in enumerate(weights):
            m += text(74, 92 + i * 28, words[i], "e " + ("b" if i == ask else "")) + f'<g data-row="{i}" style="cursor:pointer">'
            for j, w in enumerate(row):
                m += (f'<rect x="{82 + j * 37}" y="{74 + i * 28}" width="36" height="27" style="fill:{heat(w)};stroke:var(--line);stroke-width:.7">'
                      f'<title>{esc(words[i])} looks at {esc(words[j])}: {pct(w)}</title></rect>')
            m += "</g>"
        m += "".join([f'<text transform="translate({104 + j * 37} 68) rotate(-55)">{esc(w)}</text>' for j, w in enumerate(words)])
        m += f'<rect x="82" y="{74 + ask * 28}" width="332" height="27" style="fill:none;stroke:var(--sign);stroke-width:3.5;pointer-events:none"/>'
        by_id("tf-map").innerHTML = svg(420, 328, "Table of attention: rows look at columns", m)
        by_id("tf-bars").innerHTML = "".join([bars([(w, chances[T["vocab"].index(w)])]) for w in nouns])
        for i, bar in enumerate(find_all(".bar", by_id("tf-bars"))):
            bar.classList.toggle("top", nouns[i] == T["vocab"][best])
        at = top(W)
        if ask == 8:
            say = (f'"{" ".join(words)}." Who or what was {words[8]}? The network says the {T["vocab"][best]}. '
                   f'The word "{words[8]}" put {pct(W[at])} of its attention on "{words[at]}".')
        else:
            say = (f'"{words[ask]}" looks mostly at "{words[at]}" ({pct(W[at])}). Only the last word is used for the answer, '
                   "so training never gave this word a job, and its pattern means little.")
        by_id("tf-say").textContent = say

    def changed(event):
        if event.target.id == "tf-end":
            state["ask"] = 8
        show()

    def fill(element_id, choices, chosen):
        element = by_id(element_id)
        element.innerHTML = "".join([f"<option>{w}</option>" for w in choices])
        element.value = chosen
        on(element, "change", changed)

    fill("tf-animal", T["animals"], "cat")
    fill("tf-verb", T["verbs"], "dropped")
    fill("tf-object", T["objects"], "ball")
    ending = by_id("tf-end")
    ending.innerHTML = "".join([
        f'<optgroup label="{label}">{"".join(["<option>%s</option>" % w for w in words])}</optgroup>'
        for label, words in (("Fits an animal", T["feelings"]), ("Fits an object", T["features"]))])
    ending.value = "hungry"
    on(ending, "change", changed)

    def swap(event):
        state["swap"] = not state["swap"]
        state["ask"] = 8
        show()

    def word_clicked(event):
        chosen = event.target.closest("[data-w]")
        if chosen:
            state["ask"] = int(chosen.dataset.w)
            show(True)

    def row_clicked(event):
        chosen = event.target.closest("[data-row]")
        if chosen:
            state["ask"] = int(chosen.dataset.row)
            show()

    on(by_id("tf-swap"), "click", swap)
    on(by_id("tf-net"), "click", word_clicked)
    on(by_id("tf-map"), "click", row_clicked)
    show()


# ---- Buttons that light up a part in the diagram and in the code
FIGURES = {"feedforward": "ff-net", "convolutional": "cnn-net", "recurrent": "rnn-net",
           "autoencoder": "ae-net", "gan": "gan-net", "transformer": "tf-net"}


def setup_parts(box):
    net = box.dataset.net
    figure = by_id(FIGURES[net])
    code = by_id(net).querySelector(".code")
    state = {"part": ""}

    def light(*ignored):
        part = state["part"]
        for group in find_all("[data-g]", figure):
            group.classList.toggle("dim", bool(part) and part != "train" and group.dataset.g != part)

    def clicked(event):
        button = event.target.closest("button")
        if not button:
            return
        state["part"] = part = "" if state["part"] == button.dataset.part else button.dataset.part
        for other in items(box.children):
            other.setAttribute("aria-pressed", "true" if other.dataset.part == part else "false")
        first = None
        for row in items(code.children):
            lit = bool(part) and part in (row.getAttribute("data-p") or "").split(" ")
            row.classList.toggle("on", lit)
            if lit and first is None:
                first = row
        if first:
            code.scrollTop = first.offsetTop - 60
        light()

    js.MutationObserver.new(create_proxy(light)).observe(figure, js_object(childList=True))
    on(box, "click", clicked)


def key_pressed(event):
    target = event.target
    if event.key in ("Enter", " ") and getattr(target, "matches", None) and target.matches("g[role=button]"):
        event.preventDefault()
        target.dispatchEvent(js.MouseEvent.new("click", js_object(bubbles=True)))


async def copy_code(button):
    code = button.closest(".under").querySelector(".code")
    try:
        await js.navigator.clipboard.writeText(code.textContent)
        button.textContent = "Copied"
    except Exception:
        js.window.getSelection().selectAllChildren(code)
        button.textContent = "Selected, now copy"
    await asyncio.sleep(2)
    button.textContent = "Copy"


def recolor(*ignored):
    for again in redraw:
        again()


setup_feedforward()
setup_convolutional()
setup_recurrent()
setup_autoencoder()
setup_gan()
setup_transformer()
for box in find_all(".parts"):
    setup_parts(box)
on(document, "keydown", key_pressed)
for button in find_all(".copy"):
    on(button, "click", lambda event: asyncio.create_task(copy_code(event.currentTarget)))
on(js.window.matchMedia("(prefers-color-scheme:dark)"), "change", recolor)
js.MutationObserver.new(create_proxy(recolor)).observe(
    document.documentElement, js_object(attributes=True, attributeFilter=to_js(["data-theme"])))
