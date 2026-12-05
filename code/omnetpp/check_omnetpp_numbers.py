#!/usr/bin/env python3
"""Check the numbers of Section 3.2.4 (packet-level check) against
comparaison.csv, as compare_resultats.py writes it.

    python check_omnetpp_numbers.py <comparaison.csv> <article.tex>
"""
import re
import sys

import pandas as pd

csv, tex_path = sys.argv[1], sys.argv[2]
c = pd.read_csv(csv)
tex = " ".join(open(tex_path, encoding="utf-8").read().split())

over = 100 * (c.conn_frac_model - c.conn_frac_omnetpp).abs().max()   # largest gap, either sign
expect = {
    "probe instants (sum)": (f"\\num{{{int(c.probes.sum())}}} probe instants", None),
    "agreement range": (f"\\SIrange{{{100 * c.agreement.min():.1f}}}{{{100 * c.agreement.max():.1f}}}{{\\percent}}", None),
    "agreement mean": (f"\\SI{{{100 * c.agreement.mean():.1f}}}{{\\percent}}", None),
    "PDR when reachable": (f"\\SIrange{{{100 * c.pdr_if_model_reachable.min():.1f}}}{{{100 * c.pdr_if_model_reachable.max():.1f}}}{{\\percent}}", None),
    "PDR when unreachable (max)": (f"at most \\SI{{{100 * c.pdr_if_model_unreachable.max():.1f}}}{{\\percent}}", None),
    "connectivity gap model vs simulator": (f"at most \\num{{{over:.1f}}} points", None),
    "median delay below 2 ms": ("below \\SI{2}{\\milli\\second}", c.delay_median_ms.max() < 2.0),
}
bad = 0
for name, (s, extra) in expect.items():
    ok = s in tex and (extra is None or bool(extra))
    bad += not ok
    print(f"{'OK    ' if ok else 'ABSENT'} {name:36s} {s}")
# the mean agreement is quoted in the abstract, Section 3.2.4 and the conclusion
mean_s = f"\\SI{{{100 * c.agreement.mean():.1f}}}{{\\percent}} of"
n_mean = tex.count(mean_s)
ok = n_mean >= 3
bad += not ok
expect["mean quoted in abstract, 3.2.4, conclusion"] = (mean_s, None)
print(f"{'OK    ' if ok else 'ABSENT'} {'mean quoted 3 times (found ' + str(n_mean) + ')':36s} {mean_s}")
print(f"\n{len(expect) - bad}/{len(expect)} numbers of Section 3.2.4 agree with comparaison.csv")
sys.exit(1 if bad else 0)
