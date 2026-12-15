Tu wchodzi katalog HSA_logKHSA_consensus_v2 z app_bundle.

Bundle nie jest w tym zipie celowo: meta.json zapisuje wersje bibliotek ze
srodowiska, w ktorym puszczono chunk 4, wiec musi powstac na tej maszynie,
na ktorej liczono modele. Skopiuj go chunkiem 9, a potem sprawdz:

    python smoke_test.py
