"""Singular forms for product search: "teacups" also finds "teacup", "boxes" also "box". Standard library only."""


def word_forms(word: str) -> set[str]:
    """The word and its likely singular. "-es" is dropped only after x, z, ch, sh or ss (boxes, dishes, glasses), as in
    English; otherwise only the "s" goes, so "shoes" becomes "shoe" and not "sho", which would also find "shopper"."""
    w = word.upper()
    forms = {w}
    if w.endswith("S") and not w.endswith("SS") and len(w) >= 4:
        forms.add(w[:-1])
    if w.endswith("ES") and w[:-2].endswith(("X", "Z", "CH", "SH", "SS")) and len(w) >= 5:
        forms.add(w[:-2])
    return forms
