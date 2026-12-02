# MAR CT MLP – C++-Grundversion
#   make        baut ./mar-ct (Optimierung -O2)
#   make run    baut und startet (120 kVp, 100 mAs, 256 px)
#   make clean  entfernt Build-Artefakte
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall

all: mar-ct

mar-ct: main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

run: mar-ct
	./mar-ct 120 100 256

clean:
	rm -f mar-ct sinogram.pgm recon_metal.pgm recon_clean.pgm
