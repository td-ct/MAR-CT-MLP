# MAR CT MLP

**Metal-Artefact-Reduction am Computertomographen, didaktisch simuliert: Sinogramm, gefilterte Rückprojektion, polychromatische Physik und ein Multi-Layer-Perzeptron mit Continual Learning.**

Version: **v0.1.13** (Pre-Release)

Eine vollständig lokal laufende, einzelne HTML-Seite (`HTML/index.html`), die den Weg von der Röntgenaufnahme über das Sinogramm zur Rekonstruktion nachbaut und zeigt, warum Metallimplantate die Bildqualität zerstören, und wie ein kleines neuronales Netz die Metallspuren im Sinogramm sinnvoll interpolieren lernt.

---

## 1. Hintergrund: Warum Metallartefakte?

In der CT werden Röntgenstrahlen aus vielen Winkeln durch das Objekt geschickt. Aus den gemessenen Restintensitäten berechnet die gefilterte Rückprojektion (FBP) die Schwächungskoeffizienten. Zwei physikalische Realitäten brechen dabei die mathematischen Annahmen der FBP:

1. **Polychromatik & Strahlhärtung (Beam Hardening):** Die Röhre strahlt ein ganzes Energiespektrum aus. Weiche Anteile werden bevorzugt absorbiert, das Spektrum „härtet" auf dem Weg durch das Objekt. Bei Metallen (μ bis zu 30-fach höher als Weichteil) kollabiert die Messung lokal, es entstehen **dunkle Auslöschungsbänder (Photon Starvation)** zwischen benachbarten Metallkörpern sowie Aufhellungs- und Cupping-Artefakte.
2. **Quantenrauschen:** Die Detektorzählung ist ein Poisson-Prozess. In den fast vollständig geschwächten Strahlen hinter Metall bleibt fast kein Photon, das Rauschen explodiert.

MAR (Metal Artefact Reduction) ist eines der klassischen Bildrekonstruktionsprobleme. Die hier simulierte Lernstrategie: Die Metallspuren im Sinogramm werden **gelöscht**, und ein Multi-Layer-Perzeptron (MLP) lernt aus den intakten Rand- und Kontextwerten, die gelöschten Spuren physikalisch plausibel aufzufüllen.

---

## 2. Die Pipeline im Detail

### 2.1 Vorverarbeitung
Upload eines beliebigen Bildes → Graustufenkonvertierung (Luminanz) → Letterbox-Einpassung auf 512×512 Pixel Anzeige (interne Verarbeitungsauflösung wählbar: 128/256/512, Standard 256 für Echtzeitfähigkeit).

### 2.2 Radon-Transformation (Vorwärtsprojektion)
Für 180 Winkel (0°–180°) wird das Bild entlang paralleler Strahlen aufsummiert (eigene Implementierung, bilineares Sampling). Ergebnis: das **Sinogramm** (Detektorposition × Winkel). Dank der Linearität der Radon-Transformation kann die Metallmaske separat projiziert und rot in das Sinogramm geblendet werden.

### 2.3 Polychromatisches Detektormodell
Statt I = I₀·e^(−μ·d) mit einem einzigen μ wird über ein Spektrum integriert:

- **Röhrenspektrum:** Kramers-Kontinuum (I(E) ∝ kVp − E) mit Aluminium-Vorfilterung, modelliert den Bremsstrahlungsanteil einer CT-Röhre.
- **Schwächung Wasser:** μ_Wasser(E) = 0.0145 + 0.0868·exp(−E/22.6) keV-Fit (mm⁻¹).
- **Schwächung Metall:** pro Metal separat, μ(E) = mu·[(1−w)·(70/E)³ + w·(70/E)] — Photoeffekt (∝ E⁻³) und Compton (∝ E⁻¹) gemischt, mit typischen Werten je Material. Genau diese starke Energieabhängigkeit erzeugt die Strahlhärtung.
- **Auswählbare Metalle** (Dropdown oben, zeichenaktuell): Titan, Stahl (Edelstahl), Kobalt-Chrom (Implantate), Gold (Zahnfüllungen), Kupfer (EKG-Elektroden), Aluminium (Schiene/Folie). Verschiedene Metalle gleichzeitig im Bild werden als getrennte Schwächungskanäle durch das Spektrum integriert.

Der MonoE-Schalter an der kVp-Reglung strahlt stattdessen **monoenergetisch** mit der eingestellten Energie ab — damit verschwinden Beam-Hardening-Artefakte fast vollständig, was eindrucksvoll zeigt, woher sie kommen (prinizip der spektralen CT / Dual-Energy-MAR).

### 2.4 Quantenrauschen
Poisson-artiges Rauschen mit N₀ = 200·mAs Photonen pro Strahl; mAs emergent aus den Reglern mA (50–500) und ms (100–1000). Unterhalb von 0.25 erwarteten Photonen kollabiert die Messung in die Photon-Starvation-Klemme. Das Rauschen ist pro Bild/Geometrie deterministisch (Gauss-Reservoir, Box-Muller), damit Training und Vergleich reproduzierbar bleiben.

### 2.5 Scanner-Konsole & Dosis
- **kVp:** 70–150 kVp (klinische Extrema gängiger CT-Röhren; untere Grenze 70, obere 150).
- **mA/ms:** Röhrenstrom und Rotationszeit, ergeben mAs.
- **CTDIvol-Abschätzung:** ≈ 12 mGy·(mAs/100)·(kVp/120)^2.5, kalibriert am BfS-Dosisreferenzwert Abdomen (12 mGy). Referenzpunkte: 70 kVp/100 mAs ≈ 3,1 mGy · 120 kVp/100 mAs ≈ 12 mGy · 150 kVp/100 mAs ≈ 21 mGy. Die Abschätzung bewusst vereinfacht (keine Filterkurven-/Körpergeometrie-Abhängigkeit).

### 2.6 Gefilterte Rückprojektion (FBP)
Eigene Radix-2-FFT, **Rampenfilter mit Hamming-Fenster** gegen Rauschen, dann Rückprojektion über alle 180 Winkel. Keine externen Bibliotheken — die komplette Rekonstruktionskette ist im Quelltext les- und lehrbar.

---

## 3. Das MLP zur Spurinterpolation

**Architektur:** 17 Eingangs-Features → Hidden (64) → Hidden (64) → 1 Ausgang, ReLU-Aktivierung, He-Initialisierung, Adam-Optimierer, Mini-Batch 32. Das Training läuft in 40-ms-Chunks über requestAnimationFrame, damit die Seite nie einfriert.

**Features (17):** Detektorposition und Winkel der gelöschten Spur, Spurbreite, Abstände zu den Spurrändern und 10 Kontextwerte aus der intakten Nachbarschaft des Sinogramms.

**Lernziel:** Das Netz sieht nur das **verrauschte, metallgestörte Sinogramm** und lernt, die gelöschten Spuren mit den Werten des **sauberen Ground-Truth-Sinogramms** (ohne Metall) zu füllen. Nach dem Training wird automatisch auf die korrigierte Ansicht umgeschaltet; die Seite zeigt den RMSE in den Metallspuren vorher → nachher (typisch ~1.0 → ~0.02 nach suffizientem Training).

**Warum ein MLP und kein MAR-Algorithmus?** Klassische MAR (z. B. Linear Interpolation, NMAR) füllen Spuren mit heuristischen Annahmen. Das MLP lernt die lokale Sinogramm-Statistik selbst und wird mit jedem weiteren Datensatz besser — und genau dieser Lernfortschritt ist der didaktische Kern.

---

## 4. Continual Learning: Das MLP weitertrainieren

Der interessanteste Teil: Nach dem ersten Training kann man **neue Bilder laden, beliebig Metall einzeichnen und das MLP mit dem neuen Datensatz weitertrainieren**. Das führt zum klassischen Problem des **katastrophalen Vergessens** — die Auswahl lässt genau das experimentell erleben:

| Strategie | Prinzip | Typische Beobachtung |
|---|---|---|
| **Naives Fortsetzen (Baseline)** | Reines Weiters Training auf dem neuen Datensatz | RMSE auf dem alten Datensatz verschlechtert sich von ~0.021 auf ~0.05 — katastrophales Vergessen |
| **Replay (70/30)** | Jeder Batch misst 70 % neue Daten, 30 % zufällig aus einer Datenbank alter Datensätze | RMSE bleibt stabil ~0.024 |
| **Alles gemischt** | Batch enthält Daten aller gespeicherten Datensätze gleichgewichtet | Stabil, aber Batch-Diversität hoch |
| **Nur letzte Schicht trainieren** | Hidden-Layer eingefroren, nur Ausgangsschicht lernt | Sehr stabil, aber geringer Flexibilität bei völlig neuen Strukturen |
| **Gentle (10 % Lernrate)** | Weiters Training mit reduzierter Lernrate | Vermindert, aber verhindert Vergessen nicht |
| **L2-SP-Anker** | Quadratische Bestrafung der Gewichtsabweichung von einem Ankersnapshot (λ = 0.01) | Ähnlich Replay, ohne Speicherbedarf für Daten |

Die Datenbank fasst bis zu 12 Datensatz-Snapshots (Wiedereinlesen desselben Motivs ersetzt den alten Snapshot), damit Replay und Mischstrategien realistisch arbeiten können.

---

## 5. Bedienung (Kurzfassung)

1. **Bild hochladen** → erscheint graustufig, auf 512×512 eingepasst.
2. **Scanner konfigurieren:** kVp (70–150), mA, ms, optional MonoE. Rauschen und CTDIvol passen sich live an.
3. **Metall einzeichnen:** Metall oben auswählen, mit dem Finger/der Maus auf dem Bild malen — Sinogramm (dünne farbige Umrisslinie der Spuren) und Rekonstruktion aktualisieren in Echtzeit.
4. **Vergleichsbasis:** Bild, gemessenes Sinogramm (rote Vollmaske) und artefaktbelastete FBP-Rekonstruktion bleiben als Referenz fix stehen.
5. **MLP-Training im Sinogramm-Raum (Bereich 4):** Epochen/Hidden/Lernrate einstellen, Training starten — das korrigierte Sinogramm füllt die gelöschten Spuren live auf (halbtransparente rote Maske, die Vorhersage scheint durch), darunter läuft die FBP-Rekonstruktion des aktuellen Stands mit. Continual-Learning-Strategie und Datensatz-Datenbank fürs Weitertrainieren mit anderen Bildern.
6. **MLP-Training im Bildraum (Bereich 5):** Ein eigenes MLP korrigiert die Artefakte direkt im rekonstruierten Bild; darüber läuft die Radon-Rückprojektion des korrigierten Bildes mit. Unabhängig vom Sinogramm-MLP und naiv auf dem aktuellen Bild weitertrainierbar.
7. **Zoom-Vergleich:** In einem Sinogramm einen Rahmen aufziehen → Pop-up mit genau dieser Stelle vergrößert in allen drei Sinogramm-Versionen (Messung / Sinogramm-MLP / Bildraum-MLP). Im Bildraum analog mit vier Bildern (Original / Artefakte / Sinogramm-MLP-Rekonstruktion / Bildraum-MLP-Rekonstruktion).

Sprachumschaltung 🇩🇪/🇬🇧, Disclaimer und Impressum sind Teil der Seite.

---

## 6. Bewusste Vereinfachungen

Diese Simulation ist ein **Lehrmittel**, kein Forschungs-/Produktions-MAR:

- Parallele statt Fächerstrahlgeometrie (Fan-/Cone-Beam weggelassen).
- Photonenzahl skaliert nur mit mAs, nicht mit kVp (real steigt die Ausbeute stark mit kVp).
- Kein Detektor-Afterglow, kein Scatter, kein Teilvolumeneffekt; Spektrum nur Kramers + Al-Filter (keine Charakteristikstrahlung).
- CTDIvol-Abschätzung als Potenz-Ansatz, keine Phantomgeometrie.
- μ(E)-Funktionen sind Fits an typische Literaturwerte, keine tabellierten NIST-Daten.
- Die „Metall"-Schwächung ist ein generisches Hoch-Z-Modell, kalibriert auf Titan/Stahl-Größenordnung.

---

## 7. Technologie

- **100 % Vanilla:** HTML + CSS + JavaScript (ES2020), keine Build-Tools, keine Abhängigkeiten, kein Server, kein Tracking. Einfach `HTML/index.html` im Browser öffnen.
- Eigene Implementierungen: Radon-Transformation, Radix-2-FFT, Rampenfilter-FBP, Poisson-Rauschen, polychromatische Integration, MLP mit Adam (Forward, Backward, Training-Chunks).
- Alles rechnet lokal im Browser; hochgeladene Bilder verlassen das Gerät nicht.

---

## Versionierung

Dieses Projekt folgt einem verbindlichen Versionsschema auf SemVar-Basis (kurz: **SemVar-Variante**):

| Ebene | Wer vergibt? | Regel |
|---|---|---|
| MAJOR | Nur der Projektinhaber (Mensch) | Sprünge nur auf Kommando, auch bei Breaking Changes |
| MINOR | Nur der Projektinhaber (Mensch) | Sprünge nur auf Kommando (z. B. v0.3.132 auf v0.4.0) |
| PATCH | AI-Agent / Automatisierung | Darf frei hochgezählt werden, beliebig groß (v0.2.91894123 ist gültig) |

**Kernregeln:**

1. Format: `vMAJOR.MINOR.PATCH`, z. B. `v0.1.0`.
2. Neue Projekte starten bei **v0.1.0**.
3. **Alles mit MAJOR = 0 (`v0.x.x`) gilt als Pre-Release** (Alpha/Beta-Phase), nicht als stabil.
4. Alpha-/Beta-Phasen werden **nur textuell** dokumentiert (Changelog, Kommentar, Release-Notiz), nie als Versionssuffix (`-alpha.1` etc. entfällt).
5. Der Phasenwechsel (alpha → beta → stabil) entscheidet der Projektinhaber.
6. Ab **v1.0.0** gilt klassisches SemVer: Breaking Change = Major, Erweiterung = Minor, Fix = Patch (Major/Minor weiterhin nur per Kommando).
7. Bei Unsicherheit über die nächste Version: **nachfragen, niemals raten.**

**Branch-Workflow:**

- Entwicklung läuft auf dem Entwicklungszweig; dort werden Versionsnummern hochgezogen.
- Der Branch `production` erhält Releases **ausschließlich auf Kommando des Projektinhabers** (Merge/Tag mit gesetzter Versionsnummer).
- AI-Agenten fragen nach, ob released wird, statt stillschweigend auf `production` zu mergen.

---

## Changelog

- **v0.1.13** — HTML: Architektur-Ansicht der konkreten MLPs in beiden Trainingsbereichen: die 17 benannten Eingabepunkte in einer Zeile (mit vollständiger Beschreibung je Domäne), die verdeckten Schichten und alle Verbindungslinien darunter, an jedem Knoten der Offset (Bias) samt Veränderung seit Trainingsbeginn (blauer Ring), Liniendicke/Farbe/Helligkeit zeigen Gewichtsbetrag, Vorzeichen und Veränderung; ganz unten das Ausgabeneuron (Pixel-Grauwert). Vor dem Training zeigt die Bildraum-Seite jetzt ausdrücklich die metallartefakt-belastete Anfangsrekonstruktion (FBP der Messung) samt Radon-Rückprojektion und passender Beschriftung.
- **v0.1.12** — HTML: Continual-Learning-Strategien jetzt auch für das Bildraum-MLP, komplett analog zum Sinogramm-MLP und getrennt wählbar: eigener Strategie-Selector mit Beschreibung oben im Bildraum-Panel, eigene Datensatz-Bank (Replay/alle Datensätze), eigene Frozen-/L2-SP-Zustände. Der "How it works"-Text des Bildraum-MLP steht jetzt wie beim Sinogramm-MLP unterhalb des Loss-Verlaufs.
- **v0.1.11** — HTML: Bugfix Mobile-Reiter "Sinogramm-MLP". Zwei fehlende </div> ließen das Sinogramm-Panel im DOM innerhalb des Bildraum-Panels liegen und den trainWrap bis zum Seitenende offen; in der mobilen Ansicht versteckte das display:none des Bildraum-Panels darum auch das Sinogramm-Panel, sodass der Sinogramm-Reiter scheinbar nicht reagierte. Beide Panels sind jetzt direkte Kinder von trainWrap, die Div-Bilanz des Dokuments ist ausgeglichen.
- **v0.1.10** — HTML: Eingemalte Metalle erscheinen jetzt auch im Bildpanel in ihrer jeweiligen Metallfarbe (gleiche Farbcodierung wie die Spur-Umrisslinien). Desktop-Zwei-Spalten-Layout der Trainingsbereiche zusätzlich per Inline-Style erzwungen (unabhängig von der CSS-Kaskade).
- **v0.1.9** — HTML: Bugfix Mobile-Reiter. Das Bildraum-Panel trug noch die CSS-Klasse `off`; das leere Inline-Style verlor gegen die Regel `.panel.off { display:none }`, sodass in der mobilen Ansicht nach dem Tap keines der Trainings-Bedienfelder mehr öffnete. Die 'off'-Klasse wird jetzt beim Layout-Wechsel mitgeführt (zusammen mit dem Inline-display), getestet per CSS-Simulation in beide Richtungen.
- **v0.1.8** — HTML: Spur-Umrisslinien jetzt in der Farbe des jeweiligen Metalls in ALLEN Sinogrammen (statt der alten Rot/Grün/Blau-Codierung): grün = Aluminium (am besten durchdringbar), gelbgrün = Titan, gelb = Stahl, orange = Kobalt-Chrom, rot = Kupfer, lila = Gold (stärkste Schwächung). Mehrere Metalle im selben Bild zeigen ihre Spuren in ihren jeweiligen Farben, auch im Zoom-Pop-up. Mobile-Reiter robuster gemacht: Umschalten jetzt JS-gesteuert über matchMedia + Inline-display (statt reiner CSS-Klasse), Tab-Leiste wird auf Mobil zuverlässig sichtbar und die Panels schalten garantiert um; Farblegende im Status unter dem Mess-Sinogramm.
- **v0.1.7** — HTML: Metallspuren-Masken in den Sinogrammen sind jetzt sehr dünne halbtransparente Umrisslinien statt Vollflächen, in drei Farben: rot (Messung, Panel 2), grün (Sinogramm-MLP) und blau (Rückprojektion des Bildraum-MLP) — die Daten scheinen überall durch. Neue Metall-Auswahl (Titan, Stahl, Kobalt-Chrom, Gold, Kupfer, Aluminium): jedes Metall hat eigene Schwächungs-Parameter (μ, Photo-/Compton-Anteil), verschiedene Metalle im selben Bild werden als getrennte Kanäle durch das Spektrum integriert. Der Erklärtext „Wie das MLP wirkt – zwei Wege" ist in zwei getrennte Texte aufgeteilt: „Wirkung im Sinogramm-Raum" (Bereich 4) und „Wirkung im Bildraum" (Bereich 5). Layout: die beiden Trainingsbereiche stehen in der Webansicht nebeneinander (Bildraum links, Sinogramm rechts); auf Mobilgeräten schalten zwei Reiter unterhalb der ersten drei Panels zwischen ihnen um. Logik-Fix: Wird das Metall entfernt, verwirfen die trainierten MLPs ihre alten Ausgaben (Spuren verschwinden); zeichnet man neues Metall, wenden die trainierten MLPs ihre Einstellungen sofort auf die neuen Spuren an.
- **v0.1.6** — HTML: Großer Umbau des Trainings-UIs. Die ersten drei Panels (Bild, gemessenes Sinogramm mit roter Vollmaske, artefaktbelastete FBP-Rekonstruktion) bleiben fix als Vergleich stehen. Zwei getrennte Trainingsbereiche mit je eigenem MLP, eigenen Reglern und Loss-Verlauf: „4 · MLP-Training im Sinogramm-Raum" (inkl. Continual-Learning-Strategien und Datensatz-Datenbank) und „5 · MLP-Training im Bildraum" (eigenes MLP, naiv weitertrainierbar). Jeder Bereich zeigt zwei Live-Canvases: oben ein Sinogramm (Sinogramm-MLP: korrigiertes Sinogramm; Bildraum-MLP: Radon-Rückprojektion des korrigierten Bildes), unten das Ergebnisbild (FBP bzw. korrigiertes Bild), die sich beim Training sichtbar verbessern. Die Metallspuren-Maske ist in den Trainingsbereichen halbtransparent — die gelöschten Daten scheinen unter der roten Löschung durch. Zoom-Rahmen: Aufziehen in einem Sinogramm öffnet ein Pop-up mit derselben Stelle vergrößert in allen drei Sinogramm-Versionen; im Bildraum erscheinen vier Bilder (Original, Artefakte, beide MLP-Korrekturen) im direkten Vergleich.
- **v0.1.5** — HTML: Live-Vorschau während des Trainings respektiert jetzt die Panel-Umschalter („Artefakte" zeigt die originale rote Vollmaske, auch mitten im Training; die dünne Begrenzungslinie erscheint nur in der korrigierten Ansicht).
- **v0.1.4** — HTML: Bugfix der Ansichts-Umschalter (Wechsel zurück zur Artefakt-Ansicht zeichnete nicht neu) und neues **Bildraum-MLP**: Über „MLP wirkt im: Sinogramm | Bildraum" wählbar; es lernt für jedes Pixel aus 17 Nachbarschafts-Merkmalen des artefaktreichen Bildes den Wert des sauberen Bildes zuzuordnen und korrigiert die Artefakte direkt im rekonstruierten Bild. Panel 3 hat jetzt drei Ansichten (Artefakte | Korrigiert | Bildraum), die Statuszeilen sind pro Panel getrennt (Spuren-RMSE unter dem Sinogramm, Bild-RMSE unter der Rekonstruktion). Erklärungsfeld „Wie das MLP wirkt" dokumentiert beide Wege (Sinogramm-Inpainting vs. direkte Bildkorrektur). Continual-Learning-Strategien gelten weiterhin nur für das Sinogramm-MLP.
- **v0.1.3** — HTML: Getrennte Ansichts-Umschalter für Sinogramm und Rekonstruktion (je „Artefakte"/„Korrigiert", der bisherige globale Umschalter bleibt als Master). In der korrigierten Sinogramm-Ansicht wird der auffgefüllte Bereich nicht mehr komplett rot überdeckt, sondern nur noch durch eine dünne rote Begrenzungslinie markiert — die MLP-Ausgabe wird innerhalb der Spuren sichtbar, sodass man beim Training sieht, wie und wo die Werte sich annähern.
- **v0.1.2** — HTML: Live-Visualisierung während des MLP-Trainings. Das MLP wirkt im Sinogramm-Raum; während des Trainings wird jetzt alle ~150 ms das aktuell korrigierte Sinogramm (sichtbares Auffüllen der gelöschten Metallspuren) und alle ~400 ms die FBP des aktuellen Stands gezeichnet, inkl. live fallendem RMSE in den Spuren. Die Ansicht schaltet beim Trainingsstart automatisch auf „MLP-korrigiert".
- **v0.1.1** — Neue C++-Grundversion im Ordner `cpp/`: eigenständige Kommandozeilen-Simulation (C++17, keine Abhängigkeiten) mit polychromatischer Vorwärtsprojektion, Poisson-Rauschen und eigener FBP; Ausgabe als PGM. Verifizierte Kennwerte im `cpp/README.md`. Struktur jetzt: `HTML/` (Browser-Simulation) + `cpp/` (Konsolen-Referenz, Andockstelle für Geant4/ASTRA).
- **v0.1.0** — Erste Version: Radon/FBP-Pipeline, polychromatisches Modell mit Strahlhärtung und Photon Starvation, Quantenrauschen emergent aus mA/ms, Scanner-Konsole (kVp 70–150, MonoE, CTDIvol-Schätzung), Metall-Zeichenwerkzeug, MLP-Spurinterpolation, 6 Continual-Learning-Strategien mit Datensatz-Datenbank, DE/EN, Disclaimer & Impressum.

---

*Autor: Timo Damm · Impressum und Datenschutzhinweis sind Bestandteil von `HTML/index.html`.*
