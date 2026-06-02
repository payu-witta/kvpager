export KVPAGER_ROOT=${KVPAGER_ROOT:-$HOME/kv}
export KVPAGER_PREFIX=${KVPAGER_PREFIX:-$KVPAGER_ROOT/toolchain/envs/kvpager}
# Windows tools leak into PATH under WSL and confuse CMake
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)
export PATH=$KVPAGER_PREFIX/bin:$PATH
export CC=$KVPAGER_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$KVPAGER_PREFIX/bin/x86_64-conda-linux-gnu-g++
export CUDACXX=$KVPAGER_PREFIX/bin/nvcc
export CUDAHOSTCXX=$CXX
export LDFLAGS="-Wl,-rpath,$KVPAGER_PREFIX/lib"
