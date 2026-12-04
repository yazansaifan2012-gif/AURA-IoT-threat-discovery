"""Bold the best value(s) in the result tables produced by build_tables_v5.py and build_runtime_table.py.
Run after both builders:  python3 bold_best.py <tables_dir>
Ties are judged on the printed (rounded) values. tab_main is already bolded by build_tables_v5.py."""
import re, sys, os

NUM = re.compile(r"^(\s*)(-?[0-9][0-9,]*\.?[0-9]*(?:\$\\pm\$[0-9.]+)?)")

def val(cell):
    m = NUM.match(cell)
    return None if m is None else float(m.group(2).split("$")[0].replace(",", ""))

def embolden(cell):
    return NUM.sub(lambda m: m.group(1) + "\\textbf{" + m.group(2) + "}", cell, count=1)

def body_rows(lines):
    """indices of data rows: between the first \\midrule and \\bottomrule, excluding rule/space lines."""
    start = next(i for i, l in enumerate(lines) if l.startswith("\\midrule"))
    end = next(i for i, l in enumerate(lines) if l.startswith("\\bottomrule"))
    return [i for i in range(start + 1, end) if "&" in lines[i] and lines[i].rstrip().endswith("\\\\")]

def split(line):
    return line.rstrip()[:-2].split("&")

def join(cells):
    return "&".join(cells) + "\\\\"

def bold_groups(lines, groups, cols, mode="max"):
    for g in groups:
        for c in cols:
            vals = {i: val(split(lines[i])[c]) for i in g}
            vals = {i: v for i, v in vals.items() if v is not None}
            if not vals: continue
            best = (max if mode == "max" else min)(vals.values())
            for i, v in vals.items():
                if v == best:
                    cells = split(lines[i]); cells[c] = embolden(cells[c]); lines[i] = join(cells)

def caption_add(text, sentence):
    i = text.index("\\caption{"); depth, j = 0, i + len("\\caption")
    while True:
        ch = text[j]
        depth += ch == "{"; depth -= ch == "}"
        if depth == 0: break
        j += 1
    return text if sentence in text else text[:j] + " " + sentence + text[j:]

def blocks(lines, rows, sep="\\midrule"):
    """split data rows into blocks separated by lines starting with sep (after the first midrule)."""
    out, cur = [], []
    for i in range(rows[0], rows[-1] + 1):
        if lines[i].startswith(sep) or lines[i].startswith("\\addlinespace"):
            if cur: out.append(cur); cur = []
        elif i in rows: cur.append(i)
    if cur: out.append(cur)
    return out

def process(path, fn, sentence):
    t = open(path).read(); lines = t.split("\n")
    fn(lines)
    t = "\n".join(lines)
    open(path, "w").write(caption_add(t, sentence))

def main(d):
    P = lambda n: os.path.join(d, n)
    # summary: first block only (GBDT ceiling excluded); higher is better except average rank
    def f_summary(L):
        g = blocks(L, body_rows(L))[0]
        bold_groups(L, [g], [1, 2, 3, 4], "max"); bold_groups(L, [g], [5], "min")
    process(P("tab_summary.tex"), f_summary, "Bold marks the best value in each column among the ten detectors (lowest for the average rank).")
    # ablation: best per dataset and best mean
    def f_abl(L):
        g = body_rows(L); bold_groups(L, [g], [1, 2, 3, 4, 5], "max")
    process(P("tab_ablation.tex"), f_abl, "Bold marks the best variant per dataset and on the mean.")
    # operating rules: best Macro-F1 per dataset among the operating rules (oracle row excluded)
    def f_op(L):
        g = blocks(L, body_rows(L))[0]; bold_groups(L, [g], [2, 5, 8, 11], "max")
    process(P("tab_operating.tex"), f_op, "Bold marks the best Macro-F1 per dataset among the operating rules (the oracle row is excluded).")
    # temporal: best Macro-F1 and ROC-AUC per day
    def f_tmp(L):
        g = body_rows(L); bold_groups(L, [g], [1, 2, 5, 6], "max")
    process(P("tab_temporal.tex"), f_tmp, "Bold marks the best Macro-F1 and ROC-AUC per day.")
    # sensitivity: best setting per dataset
    def f_sen(L):
        g = body_rows(L); bold_groups(L, [g], [2, 3, 4, 5], "max")
    process(P("tab_sensitivity.tex"), f_sen, "Bold marks the best setting per dataset.")
    # holdout: per family, the higher recall of the two rules
    def f_hold(L):
        for i in body_rows(L):
            bold_groups(L, [[i]], [3, 6], "max") if False else None
            cells = split(L[i]); a, b = val(cells[3]), val(cells[6])
            for c, v in ((3, a), (6, b)):
                if v is not None and v == max(a, b): cells[c] = embolden(cells[c])
            L[i] = join(cells)
    process(P("tab_holdout.tex"), f_hold, "Bold marks the higher recall of the two rules for each family.")
    # runtime: per dataset, fastest training, lowest latency and highest throughput
    def f_rt(L):
        g = blocks(L, body_rows(L), sep="\\addlinespace")
        bold_groups(L, g, [2, 3], "min"); bold_groups(L, g, [4], "max")
    process(P("tab_runtime.tex"), f_rt, "Bold marks, per dataset, the shortest training time, the lowest latency and the highest throughput.")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tables")
