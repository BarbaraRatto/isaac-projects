"""Stampa i confronti delle stesse missioni presenti nelle tabelle della tesi."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from scipy.stats import binomtest, sem, t, ttest_1samp


def analizza(distanza):
    archivio = Path(__file__).with_name(f"big_map_{distanza}m_rettilineo_confermato.json")
    casi = json.loads(archivio.read_text())["panel"]["cases"]
    assert sorted(c["episode"] for c in casi) == list(range(1, 41))
    assert sorted(Counter(c["category"] for c in casi).values()) == [10] * 4
    esiti = Counter()
    risparmi = []
    for caso in casi:
        policy = caso["reference_policy_result"]
        retta = caso["confirmed_straight_line_result"]
        coppia = (policy["reason"] == "goal", retta["reason"] == "goal")
        esiti[coppia] += 1
        if all(coppia):
            risparmi.append(float(retta["energy_j"]) - float(policy["energy_j"]))
    n = len(risparmi)
    test = ttest_1samp(risparmi, 0)
    media = mean(risparmi)
    margine = t.ppf(0.975, n - 1) * sem(risparmi)
    solo_policy = esiti[True, False]
    solo_retta = esiti[False, True]
    print(f"{distanza} m: E_retta - E_policy, n={n}, media={media:.3f} J,"
          f" IC95%=({media-margine:.3f}, {media+margine:.3f}) J,"
          f" t({n-1})={test.statistic:.4f}, p={test.pvalue:.8g}")
    print(f"  Esiti appaiati: {dict(esiti)}; p McNemar esatto bilaterale="
          f"{binomtest(solo_policy, solo_policy + solo_retta, 0.5).pvalue:.8g}")


if __name__ == "__main__":
    for distanza in (12, 18):
        analizza(distanza)
