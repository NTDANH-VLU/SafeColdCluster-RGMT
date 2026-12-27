"""Check the numbers printed in the paper tables against the saved results.

    python paper_results/verify_tables.py            summary and problems
    python paper_results/verify_tables.py --all      every number

Needs Python 3.9 or later and no other package. The paper values and the
location of each saved value are in paper_values.csv.

Results
  MATCH       equals the saved value at the precision printed in the paper
  ROUNDED     equals it after coarser rounding (or, for a difference of two
              means, within 0.0005)
  SCREENSHOT  equals a value transcribed from a saved screenshot; open the
              image to confirm it
  DIFFERENT   the saved value is not the value in the paper
  NO SOURCE   no saved value was found

The script reads saved outputs. It does not train a model.
"""
import argparse, csv, json, math, pathlib, re, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent


def table(path):
    with open(HERE / path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(text):
    return float(str(text).replace(",", "").replace("\u2212", "-"))


def wilcoxon(a, b):
    """Two-sided signed-rank test, normal approximation, zeros dropped."""
    d = [x - y for x, y in zip(a, b) if x != y]
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    rank, i, ties = [0.0] * len(d), 0, 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        ties += (j - i + 1) ** 3 - (j - i + 1)
        i = j + 1
    n = len(d)
    w = min(sum(r for r, x in zip(rank, d) if x > 0), sum(r for r, x in zip(rank, d) if x < 0))
    z = (w - n * (n + 1) / 4) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
    return math.erfc(abs(z) / math.sqrt(2))


def read(source):
    kind, rest = source.split(":", 1)
    if kind == "image":
        return number(rest.split("|")[1])
    if kind == "difference":
        a, b = rest.split(" minus ")
        return read(a) - read(b)
    if kind == "sum":
        a, b = rest.split(" plus ")
        return read(a) + read(b)
    if kind == "json":
        path, keys = rest.split("|")
        value = json.loads((HERE / path).read_text(encoding="utf-8"))
        for k in keys.split("."):
            value = value[k]
        return float(value)
    if kind == "notebook":
        path, pattern = rest.split("|", 1)
        cells = json.loads((HERE / path).read_text(encoding="utf-8"))["cells"]
        text = "\n".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []))
        return number(re.search(pattern, text, re.M).group(1))
    if kind == "wilcoxon":
        path, a, b = rest.split("|")
        rows = table(path)
        get = lambda m: [float(r["Silhouette"]) for r in rows if r["model"] == m]
        return wilcoxon(get(a), get(b))
    path, where, column, *how = rest.split("|")
    rows = table(path)
    if where:
        for part in where.split(";"):
            key, wanted = part.split("=", 1)
            rows = [r for r in rows if r[key].strip() == wanted]
    values = [number(r[column]) for r in rows]
    how = how[0] if how else "cell"
    if how == "mean":
        return statistics.fmean(values)
    if how == "sd":
        return statistics.stdev(values)
    if how.startswith("percent above "):
        return 100 * sum(v > float(how[14:]) for v in values) / len(values)
    if how.startswith("percent below "):
        return 100 * sum(v < float(how[14:]) for v in values) / len(values)
    if len(values) != 1:
        raise ValueError(f"{source}: {len(values)} rows")
    return values[0] * (100 if how == "percent" else -1 if how == "negative" else 1)


def compare(paper, value, source):
    if paper.startswith("<"):
        ok = "MATCH" if value < float(paper[1:]) else "DIFFERENT"
    else:
        body = paper.lower().replace(",", "").replace("+", "")
        mantissa, _, exponent = body.partition("e")
        scale = 10.0 ** int(exponent or 0)
        def unit(m):
            return 10.0 ** -(len(m.split(".")[1]) if "." in m else 0) * scale
        gap = abs(float(body) - value)
        short = mantissa.rstrip("0").rstrip(".") if "." in mantissa else mantissa
        eps = 1e-9 * max(1.0, abs(value) * 1e-3) if scale == 1 else 0
        if gap <= unit(mantissa) / 2 + eps:
            ok = "MATCH"
        elif gap <= unit(short) / 2 + eps and short != mantissa and unit(short) <= 0.0101:
            ok = "ROUNDED"
        elif source.startswith("difference") and gap <= 0.0005 + eps:
            ok = "ROUNDED"
        else:
            ok = "DIFFERENT"
    if "image:" in source and ok in ("MATCH", "ROUNDED"):
        ok = "SCREENSHOT"
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="print every number")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    kinds = ["MATCH", "ROUNDED", "SCREENSHOT", "DIFFERENT", "NO SOURCE"]
    count, changed = {}, 0
    for r in table("paper_values.csv"):
        if r["source"]:
            value = read(r["source"])
            result = compare(r["paper"], value, r["source"])
        else:
            value, result = None, "NO SOURCE"
        count.setdefault(r["table"], dict.fromkeys(kinds, 0))[result] += 1
        if r["expected"] != result:
            changed += 1
            print(f"CHANGED  {r['table']} | {r['item']} | {r['metric']}: recorded {r['expected']}, now {result}")
        if args.all or result in ("DIFFERENT", "NO SOURCE"):
            saved = "" if value is None else f", saved {value:.6g}"
            print(f"{result:<10} {r['table']} | {r['item']} | {r['metric']}: paper {r['paper']}{saved}")
    width = max(map(len, count))
    print("\n" + " " * width + "".join(f"{k:>12}" for k in kinds) + "      traced")
    total = dict.fromkeys(kinds, 0)
    for name, c in count.items():
        for k in kinds:
            total[k] += c[k]
        print(f"{name:<{width}}" + "".join(f"{c[k]:>12}" for k in kinds) + f"{sum(c[k] for k in kinds[:3]):>8}/{sum(c.values())}")
    n = sum(total.values()); t = sum(total[k] for k in kinds[:3])
    print(f"{'All':<{width}}" + "".join(f"{total[k]:>12}" for k in kinds) + f"{t:>8}/{n} ({100 * t / n:.0f}%)")
    print("\nThis checks where numbers come from, not whether a method is better.")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
