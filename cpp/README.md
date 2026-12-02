# MAR CT MLP – C++-Grundversion

Eigenständige Kommandozeilen-Fassung der CT-Metallartefakt-Simulation, **ohne externe Abhängigkeiten**: nur C++17 und die Standardbibliothek. Kein Geant4, kein ASTRA, keine Build-Tools jenseits von g++/Make/CMake nötig.

Die C++-Version ist bewusst als **Referenz-Grundgerüst** für den späteren Einsatz echter Simulationskerne gedacht: Die Vorwärtsprojektion ist die Stelle, an der Geant4 (Monte-Carlo-Partikeltransport) andockt, und die FBP-Rückprojektion die Stelle für die ASTRA Toolbox (Fan-/Cone-Beam, GPU).

## Bauen und starten

```bash
make run                      # baut und startet: 120 kVp, 100 mAs, 256 px
./mar-ct 70 100 256           # niedriges kVp: deutliche Metallartefakte
./mar-ct 150 100 256          # hohes kVp: Strahlhärtung reduziert
./mar-ct 120 50 256           # wenig mAs: Photon Starvation
```

Alternativ mit CMake:

```bash
cmake -B build && cmake --build build && ./build/mar-ct
```

## Verifizierte Kennwerte

Die Numerik wurde mit einer identischen Portierung der Algorithmen getestet (jeweils 256 px, 100 mAs):

| kVp | effektives μ Wasser (Rand) | RMSE Wasser (mit vs. ohne Metall) |
|---|---|---|
| 70 | 0.0415 mm⁻¹ | 0.0173 mm⁻¹ |
| 120 | 0.0294 mm⁻¹ | 0.0219 mm⁻¹ |
| 150 | 0.0259 mm⁻¹ | 0.0227 mm⁻¹ |

Das steigende effektive μ bei sinkendem kVp ist die Strahlhärtung im Wasser (Cupping). Der Artefakt-RMSE ist über alle kVp ähnlich, weil das Metall das Spektrum bei jeder Röhrenspannung praktisch vollständig auslöscht (Photon Starvation sättigt), die dunklen Bänder und Streifen also konstant bleiben.

## Ausgaben

| Datei | Inhalt |
|---|---|
| `sinogram.pgm` | Log-Intensitäts-Sinogramm (180 Winkel × 256 Detektoren), Metallspuren als helle Bänder |
| `recon_metal.pgm` | FBP-Rekonstruktion **mit** Metall: dunkle Auslöschungsbänder zwischen den Metallen, Streifen, Cupping |
| `recon_clean.pgm` | FBP-Rekonstruktion **ohne** Metall (Referenz) |
| stdout | p-Wertebereich des Sinogramms, mittlere Schwächung, Artefakt-RMSE gegen die Referenz |

Die PGM-Dateien (8 Bit, Format P5) öffnen GIMP, ImageMagick, IrfanView u. v. m.

## Was hier physikalisch drinsteckt

- **Polychromatische Vorwärtsprojektion:** Kramers-Spektrum I(E) ∝ (kVp − E) von 10 keV bis kVp (1-keV-Raster), Integration über energiespezifische Schwächung:
  - μ_Wasser(E) = 0.0145 + 0.0868·exp(−E/22.6) mm⁻¹
  - μ_Metall(E) = 6·[0.75·(70/E)³ + 0.25·(70/E)] mm⁻¹ (Photoeffekt/Compton-Gemisch, Titan/Stahl-Größenordnung)
- **Strahlhärtung, Cupping und Photon Starvation entstehen emergent**, nicht durch Artefakt-Heuristiken: hinter Metall kollabiert die Photonenzahl, die Klemme n ≥ 0.25 erzeugt die bekannten Auslöschungsbänder.
- **Poisson-Quantenrauschen:** N₀ = 200·mAs Photonen pro Strahl, energiespezifisch gezogen (deterministischer Seed 42, reproduzierbar).
- **FBP:** eigene Radix-2-FFT, Rampe mit Hamming-Fenster (α = 0.54), bilineare Rückprojektion. Zweimal gerechnet (mit/ohne Metall), damit der Artefakt-RMSE direkt messbar ist.

## Bewusste Vereinfachungen

- Parallelstrahl statt Fan-/Cone-Beam (ASTRA würde hier liefern)
- Photonenzahl skaliert nur mit mAs, nicht mit kVp
- Kein Scatter, kein Detektor-Afterglow, keine Charakteristikstrahlung, keine Filterkurven
- Analytisches Phantom statt Bild-Upload (die HTML-Version nimmt beliebige Bilder)

## Ausblick: echte Simulationskerne andocken

| Baustein | Ersatz durch | Schnittstelle |
|---|---|---|
| Spektrum + Detektorresponse | **Geant4** (C++ nativ oder `geant4-pybind`) | liefert pro Strahl energieaufgelöste Detektorzählwerte statt `sinogram`-Zeile |
| Projektion + FBP | **ASTRA Toolbox** (`pip install astra-toolbox`, CUDA) | Fan-/Cone-Beam-Geometrie, GPU-FBP, SIRT/CGLS als Vergleich |

## Versionierung

v0.1.1 (Patch, gemäß Projekt-Versionsschema). Siehe Haupt-README.
