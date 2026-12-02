// ---------------------------------------------------------------------------
// MAR CT MLP – C++-Grundversion (v0.1.1)
// ---------------------------------------------------------------------------
// Didaktische CT-Metallartefakt-Simulation als eigenständige Kommandozeilen-
// Anwendung, ohne externe Abhängigkeiten (kein Geant4, kein ASTRA nötig).
//
// Pipeline:
//   1. Analytisches Phantom: Wasserphantom mit zwei Metallkugeln (Titan/Stahl-
//      Größenordnung), Pixelgröße 1 mm.
//   2. Polychromatische Vorwärtsprojektion (Parallelstrahl, 180 Winkel):
//      Kramers-Spektrum bei einstellbarem kVp, energiespezifische
//      Schwächungsfunktionen für Wasser und Metall -> Strahlhärtung,
//      Cupping und Photon Starvation entstehen physikalisch emergent.
//   3. Poisson-Quantenrauschen: N0 = 200 * mAs Photonen pro Strahl.
//   4. Gefilterte Rückprojektion (FBP) mit Hamming-geeilter Rampenfilterung
//      über eine eigene Radix-2-FFT. Zweimal gerechnet:
//        a) mit Metall  -> Artefakte sichtbar
//        b) ohne Metall -> Referenz (Ground Truth)
//   5. Ausgabe als PGM-Bilder (8 Bit, einfach überall lesbar):
//        sinogram.pgm, recon_metal.pgm, recon_clean.pgm
//
// Bewusste Vereinfachungen (wie in der HTML-Version): Parallelstrahl statt
// Fan-/Cone-Beam, Photonenzahl skaliert nur mit mAs (nicht kVp), kein Scatter.
//
// Build:  g++ -O2 -std=c++17 -o mar-ct main.cpp
// Run:    ./mar-ct [kVp] [mAs] [Auflösung]   (Defaults: 120 100 256)
// ---------------------------------------------------------------------------

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// ----------------------------- Konfiguration -------------------------------

static const double PI = 3.14159265358979323846;

// Schwächungskoeffizienten (1/mm), Fits wie in der HTML-Simulation:
//  Wasser: Compton-Anteil (konstant) + Photoeffekt-Exponentialfit
static double muWater(double E_keV) {              // E in keV
    return 0.0145 + 0.0868 * std::exp(-E_keV / 22.6);
}
//  Metall: generisches Hoch-Z-Modell (Titan/Stahl-Größenordnung),
//  Gemisch aus Photoeffekt (~E^-3) und Compton (~E^-1), skaliert auf 6/mm
//  bei 70 keV (METAL_MU = 6, PEFF = 70 keV).
static double muMetal(double E_keV) {
    const double METAL_MU = 6.0, PEFF = 70.0;
    return METAL_MU * (0.75 * std::pow(PEFF / E_keV, 3.0)
                     + 0.25 * (PEFF / E_keV));
}

// ------------------------------- Phantom -----------------------------------
// Liefert 0 = Luft, 1 = Wasser, 2 = Metall für einen Punkt (x, y) in mm,
// Ursprung in der Bildmitte.

static const double R_WATER = 110.0;                     // Wasserphantom-Radius
static const double METAL_X[2] = { -40.0, 40.0 };        // Metallzentren
static const double METAL_Y[2] = { -20.0, -20.0 };
static const double R_METAL  = 12.0;

static int phantom(double x, double y) {
    for (int i = 0; i < 2; ++i) {
        const double dx = x - METAL_X[i], dy = y - METAL_Y[i];
        if (dx * dx + dy * dy <= R_METAL * R_METAL) return 2;
    }
    if (x * x + y * y <= R_WATER * R_WATER) return 1;
    return 0;
}

// ------------------------------- Hilfsfunktionen ---------------------------

// Schreibt ein Grauwertbild als 8-Bit-PGM (P5).
static void writePGM(const std::string& path,
                     const std::vector<double>& img, int w, int h,
                     double lo, double hi) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "writePGM: %s nicht schreibbar\n", path.c_str()); std::exit(1); }
    std::fprintf(f, "P5\n%d %d\n255\n", w, h);
    std::vector<unsigned char> buf(w * h);
    const double scale = (hi > lo) ? 255.0 / (hi - lo) : 0.0;
    for (int i = 0; i < w * h; ++i) {
        double v = (img[i] - lo) * scale;
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        buf[i] = (unsigned char)(v + 0.5);
    }
    std::fwrite(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    std::printf("  -> %s (Range %.4f .. %.4f)\n", path.c_str(), lo, hi);
}

// Eigene iterative Radix-2-FFT (in-place, re|im gepaart).
static void fft(std::vector<double>& re, std::vector<double>& im, bool inverse) {
    const int n = (int)re.size();
    for (int i = 1, j = 0; i < n; ++i) {              // Bitreversierung
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]); std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * PI / len * (inverse ? 1 : -1);
        const double wr = std::cos(ang), wi = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            double cwr = 1.0, cwi = 0.0;
            for (int k = 0; k < len / 2; ++k) {
                const int a = i + k, b = i + k + len / 2;
                const double tr = re[b] * cwr - im[b] * cwi;
                const double ti = re[b] * cwi + im[b] * cwr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr;          im[a] += ti;
                const double nwr = cwr * wr - cwi * wi;
                cwi = cwr * wi + cwi * wr;
                cwr = nwr;
            }
        }
    }
    if (inverse) for (int i = 0; i < n; ++i) { re[i] /= n; im[i] /= n; }
}

// --------------------------------- main ------------------------------------

int main(int argc, char** argv) {
    const double kVp   = (argc > 1) ? std::atof(argv[1]) : 120.0;  // 70 .. 150
    const double mAs   = (argc > 2) ? std::atof(argv[2]) : 100.0;  // 50 .. 500
    const int    N     = (argc > 3) ? std::atoi(argv[3]) : 256;    // Bildkante
    const int    A     = 180;                                      // Winkel
    const int    D     = N;                                        // Detektoren

    std::printf("MAR CT MLP (C++-Grundversion): kVp=%.0f, mAs=%.0f, N=%d\n",
                kVp, mAs, N);

    // --- Spektrum: Kramers-Kontinuum I(E) ~ (kVp - E), 10 keV .. kVp, 1-keV-Raster
    const double E0 = 10.0;
    const int nE = (int)(kVp - E0);
    std::vector<double> E(nE), wE(nE);
    double wSum = 0.0;
    for (int e = 0; e < nE; ++e) {
        E[e] = E0 + e + 0.5;
        wE[e] = kVp - E[e];
        if (wE[e] < 0) wE[e] = 0;
        wSum += wE[e];
    }
    const double N0 = 200.0 * mAs;                  // Photonen gesamt pro Strahl
    for (int e = 0; e < nE; ++e) wE[e] *= N0 / wSum;

    const std::vector<double> muW(nE), muM(nE);
    for (int e = 0; e < nE; ++e) { muW[e] = muWater(E[e]); muM[e] = muMetal(E[e]); }

    // --- Vorwärtsprojektion: pro Strahl Pfadlängen (Wasser, Metall) samplen,
    //     dann über das Spektrum integrieren -> Detektorphotonenzahl.
    std::vector<double> sinoM((size_t)A * D, 0.0); // mit Metall
    std::vector<double> sinoC((size_t)A * D, 0.0); // ohne Metall (Referenz)
    std::mt19937 rng(42);
    const double step = 0.5;                       // Sampling-Schritt in mm
    const double tMax = R_WATER + R_METAL + 5.0;

    std::printf("Vorwaertsprojektion (%d Winkel x %d Detektoren) ...\n", A, D);
    for (int a = 0; a < A; ++a) {
        const double th = PI * a / A;
        const double nx = std::cos(th), ny = std::sin(th);   // Normalenrichtung
        const double ux = -ny,    uy = nx;                   // Strahlrichtung
        for (int d = 0; d < D; ++d) {
            const double s = (d - (D - 1) * 0.5);            // Detektorposition (mm)
            const double cx = nx * s, cy = ny * s;           // Strahl-Fußpunkt
            double dW = 0.0, dM = 0.0;
            for (double t = -tMax; t <= tMax; t += step) {
                const int mat = phantom(cx + ux * t, cy + uy * t);
                if (mat == 1) dW += step;
                else if (mat == 2) { dM += step; dW += step; } // Metall sitzt im Wasser
            }
            // Polychromatische Integration mit Poisson-Rauschen
            double iM = 0.0, iC = 0.0;
            for (int e = 0; e < nE; ++e) {
                const double attM = std::exp(-(muW[e] * dW + muM[e] * dM));
                const double attC = std::exp(-(muW[e] * dW));
                iM += (double)std::poisson_distribution<double>(wE[e] * attM)(rng);
                iC += (double)std::poisson_distribution<double>(wE[e] * attC)(rng);
            }
            const double iMclamp = iM < 0.25 ? 0.25 : iM;    // Photon-Starvation-Klemme
            const double iCclamp = iC < 0.25 ? 0.25 : iC;
            sinoM[(size_t)a * D + d] = -std::log(iMclamp / N0);
            sinoC[(size_t)a * D + d] = -std::log(iCclamp / N0);
        }
    }

    // Sinogramm ausgeben (p-Werte, grob 0 .. 1/mm * Weg).
    {
        double lo = 1e30, hi = -1e30;
        for (double v : sinoM) { if (v < lo) lo = v; if (v > hi) hi = v; }
        writePGM("sinogram.pgm", sinoM, D, A, lo, hi);
        std::printf("  Sinogramm p: %.3f .. %.3f (1)\n", lo, hi);
    }

    // --- FBP: Rampenfilter mit Hamming-Fenster, dann Rückprojektion.
    std::printf("FBP (Rampenfilter + Hamming, Radix-2-FFT) ...\n");
    std::vector<double> reconM((size_t)N * N, 0.0), reconC((size_t)N * N, 0.0);
    {
        const int pad = 1; while (pad < 2 * D) pad <<= 1;     // Zero-Padding auf Radix-2
        const double dt = 1.0;                               // Detektorpixel = 1 mm
        const double alpha = 0.54;                           // Hamming-Konstante

        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double>& sino = (pass == 0) ? sinoM : sinoC;
            std::vector<double>& recon = (pass == 0) ? reconM : reconC;

            // Filtern jeder Winkel-Zeile
            std::vector<double> fM((size_t)A * D, 0.0);
            for (int a = 0; a < A; ++a) {
                std::vector<double> re(pad, 0.0), im(pad, 0.0);
                for (int d = 0; d < D; ++d) re[d] = sino[(size_t)a * D + d];
                fft(re, im, false);
                for (int k = 0; k < pad; ++k) {
                    int f = k <= pad / 2 ? k : k - pad;      // Frequenzindex
                    double ramp = std::abs((double)f) / (pad * dt); // |f| in 1/mm
                    // (Normierung: df = 1/(pad*dt), Rampe = |f| * dt, s. u.)
                    ramp *= dt * dt;
                    const double hamm = alpha
                        + (1.0 - alpha) * std::cos(2.0 * PI * f / pad);
                    re[k] *= ramp * hamm;
                    im[k] *= ramp * hamm;
                }
                fft(re, im, true);
                for (int d = 0; d < D; ++d) fM[(size_t)a * D + d] = re[d];
            }

            // Rückprojektion mit bilinearem Detektor-Sampling
            for (int y = 0; y < N; ++y) {
                for (int x = 0; x < N; ++x) {
                    const double px = x - (N - 1) * 0.5;
                    const double py = y - (N - 1) * 0.5;
                    double acc = 0.0;
                    for (int a = 0; a < A; ++a) {
                        const double th = PI * a / A;
                        const double s = px * std::cos(th) + py * std::sin(th);
                        const double u = (s + (D - 1) * 0.5) / dt;
                        if (u < 0) { acc += fM[(size_t)a * D]; continue; }
                        if (u >= D - 1) { acc += fM[(size_t)a * D + D - 1]; continue; }
                        const int u0 = (int)u;
                        const double fr = u - u0;
                        const double v0 = fM[(size_t)a * D + u0];
                        const double v1 = fM[(size_t)a * D + u0 + 1];
                        acc += v0 * (1.0 - fr) + v1 * fr;
                    }
                    recon[(size_t)y * N + x] = acc * PI / A;
                }
            }
        }
    }

    // --- Ausgabe: Rekonstruktionen. Anzeigebereich am Referenzbild kalibriert.
    // Artefakt-RMSE nur im Wasser außerhalb der Metalle gemessen (Streifen
    // und dunkle Baender leben dort; der Metallkern wuerde die Metrik
    // dominieren).
    double hiC = -1e30, sumM = 0.0, sumD2 = 0.0;
    long nW = 0;
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            const size_t i = (size_t)y * N + x;
            if (reconC[i] > hiC) hiC = reconC[i];
            sumM += reconM[i];
            if (phantom(x - (N - 1) * 0.5, y - (N - 1) * 0.5) == 1) {
                const double dv = reconM[i] - reconC[i];
                sumD2 += dv * dv;
                ++nW;
            }
        }
    }
    const double rmse = std::sqrt(sumD2 / (double)nW);
    const double lo = 0.0;                                  // Luft bleibt schwarz
    const double hi = hiC * 1.2;                            // Kopfraum
    writePGM("recon_clean.pgm", reconC, N, N, lo, hi);
    writePGM("recon_metal.pgm", reconM, N, N, lo, hi);
    std::printf("\nErgebnisse:\n");
    std::printf("  effektives mu(Wasser, Rand)     : %.4f 1/mm\n", hiC);
    std::printf("  RMSE Wasser (mit vs. ohne Metall): %.4f 1/mm\n", rmse);
    std::printf("\nInterpretation:\n");
    std::printf("  - Strahlhaertung: effektives mu steigt bei sinkendem kVp\n");
    std::printf("    (weicheres Spektrum, mehr Cupping).\n");
    std::printf("  - Der Artefakt-RMSE ist bei allen kVp aehnlich hoch, weil\n");
    std::printf("    Metall hier das Spektrum voellig ausloescht (Photon\n");
    std::printf("    Starvation) - die Streifen sind dafuer in recon_metal.pgm\n");
    std::printf("    direkt sichtbar: dunkle Baender zwischen den Metallen.\n");
    return 0;
}
