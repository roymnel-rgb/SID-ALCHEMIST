#!/bin/sh
# Compile the SID engine into sidalchemist/native/libsidshim.so
set -e
cd "$(dirname "$0")/.."
R=third_party/libresidfp
${CXX:-g++} -std=c++17 -DHAVE_CXX17 -O3 ${SID_ARCH_FLAGS:--march=x86-64-v2} -fPIC -shared -pthread \
  -I$R/config -I$R/src \
  $R/src/*.cpp $R/src/resample/SincResampler.cpp $R/src/residfp/residfp.cpp $R/src/version.cc \
  sidalchemist/native/sidshim.cpp -o sidalchemist/native/libsidshim.so
echo "built sidalchemist/native/libsidshim.so"
