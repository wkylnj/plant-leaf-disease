#!/system/bin/sh
set -e
PKG=com.wkylnj.plantdoctor
DIR=no_backup/leaf-gate/qwen3-vl-2b-q4km-q8-v1
SRC=/storage/emulated/0/Download/leaf-gate-models
run-as $PKG mkdir -p $DIR
cat $SRC/Qwen3VL-2B-Instruct-Q4_K_M.gguf | run-as $PKG sh -c "cat > $DIR/Qwen3VL-2B-Instruct-Q4_K_M.gguf"
echo "LANG_DONE"
cat $SRC/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf | run-as $PKG sh -c "cat > $DIR/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"
echo "VISION_DONE"
run-as $PKG ls -l $DIR
echo "=== hashes ==="
run-as $PKG sh -c "cd $DIR && sha256sum *.gguf"
