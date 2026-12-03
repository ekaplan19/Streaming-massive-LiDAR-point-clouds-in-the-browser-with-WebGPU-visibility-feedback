#!/bin/bash
# İstemciyi donmuş bir kopyaya alır: build/<ad>/{client,shared} + commit kaydı
set -e
cd "$(dirname "$0")/.."
name=$1
rm -rf build/$name && mkdir -p build/$name
cp -r client shared build/$name/
git rev-parse HEAD > build/$name/COMMIT
git status --porcelain client shared > build/$name/DIRTY
echo "build/$name @ $(cat build/$name/COMMIT)"
