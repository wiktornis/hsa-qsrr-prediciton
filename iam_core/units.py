"""Przeliczenie logKHSA na procent zwiazania z albumina.

Obie wielkosci sa w danych zrodlowych, wiec zaleznosc nie jest zakladana, tylko
dopasowana: logKHSA = a*t^2 + b*t + c, gdzie t = log10(%HSA / (100 - %HSA)),
RMSE dopasowania 0,043 jednostki log na 1966 parach. Tutaj odwracamy to
dopasowanie, zeby obok predykcji pokazac liczbe, ktora czyta sie bez wprawy.

Nie jest to osobny model: to przeliczenie jednostek, z ta sama niepewnoscia,
co predykcja logKHSA, i z plaska gornia czescia skali - powyzej 99% procent
przestaje rozrozniac zwiazki, dlatego odczyt jest obciety.
"""
import numpy as np

#  Dopasowanie kwadratowe z danych zrodlowych (logit -> logKHSA).
A, B, C = -0.09149, 1.01281, 0.03496

#  Powyzej tej wartosci procent nie niesie juz informacji.
PERCENT_CAP = 99.5


def percent_hsa(values):
    """logKHSA -> %HSA. NaN tam, gdzie dopasowania nie da sie odwrocic."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    #  a*t^2 + b*t + (c - y) = 0; przy a < 0 sensowny jest pierwiastek z minusem
    #  przed pierwiastkiem kwadratowym - to ta galaz, ktora rosnie monotonicznie.
    delta = B ** 2 - 4.0 * A * (C - values[finite])
    ok = delta >= 0
    t = np.full(delta.shape, np.nan)
    t[ok] = (-B + np.sqrt(delta[ok])) / (2.0 * A)
    percent = 100.0 * np.power(10.0, t) / (1.0 + np.power(10.0, t))
    out[finite] = np.minimum(percent, PERCENT_CAP)
    return out
