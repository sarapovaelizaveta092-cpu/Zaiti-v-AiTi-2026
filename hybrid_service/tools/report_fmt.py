"""Печать таблиц в том же виде, что в презентации: запятая в дробях, выравнивание по колонкам."""


def num(x, d=1):
    if isinstance(x, str):
        return x
    if x is None or x != x:
        return "—"
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def table(title, header, rows, aligns=None, indent="  "):
    """header: список заголовков; rows: список списков строк; aligns: 'l'/'r' по колонкам."""
    cols = len(header)
    aligns = aligns or ["l"]+["r"]*(cols-1)
    w = [max(len(str(r[i])) for r in [header]+rows) for i in range(cols)]
    fmt = lambda r: indent+"  ".join(str(c).ljust(w[i]) if aligns[i] == "l" else str(c).rjust(w[i])
                                      for i, c in enumerate(r)).rstrip()
    out = [title, ""] if title else []
    out += [fmt(header), indent+"-"*(sum(w)+2*(cols-1))] + [fmt(r) for r in rows]
    print("\n".join(out)+"\n")
