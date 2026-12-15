#!/bin/sh -e
# casacore 3.9.0 replaced casacore::String with std::string in its Table API
# (casacore #1578), but DP3 does not build against it yet. Pin casacore to the
# commit before that change, and AOFlagger and python-casacore to their commits
# before they required casacore 3.9.0. Restore the git ls-remote lines once
# DP3 builds against casacore 3.9.0.
echo AOFLAGGER_COMMIT=654fa7476fe1fa502e84473bb4d9f3b2c67e7c78
echo CASACORE_COMMIT=ba17e6d39545d4b9a445682771b4b72afc6dc97d
git ls-remote https://git.astron.nl/RD/DP3.git                HEAD | awk '{ print "DP3_COMMIT="$1 }'
git ls-remote https://git.astron.nl/RD/EveryBeam.git          HEAD | awk '{ print "EVERYBEAM_COMMIT="$1 }'
git ls-remote https://git.astron.nl/RD/idg.git                HEAD | awk '{ print "IDG_COMMIT="$1 }'
echo PYTHONCASACORE_COMMIT=4e869e80a8b9a28f90bd8e66c1fffac3fc823433
git ls-remote https://github.com/nlesc-dirac/sagecal.git      HEAD | awk '{ print "SAGECAL_COMMIT="$1 }'
git ls-remote https://gitlab.com/aroffringa/wsclean.git       HEAD | awk '{ print "WSCLEAN_COMMIT="$1 }'
