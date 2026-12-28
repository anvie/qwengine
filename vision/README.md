# Experimental Qwen4-35B single-image vision probe

Standalone, not connected to the server. Build with CUDA 13, cuBLAS, CMake and C++17. Example for SM120, with a fresh output directory and MODEL set to a trusted local safetensors directory:

```sh
cmake -S vision -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build "$BUILD"
python3 vision/preprocess.py image.png "$OUT/test.rgb"
"$BUILD/vision_probe" "$MODEL" "$OUT/test.rgb" "$OUT/test.out" "$OUT/test.hidden"
python3 vision/validate.py "$MODEL" "$OUT/test"
```

Pillow is for decode, EXIF orientation, RGB conversion and resize. C++ normalizes, duplicates temporal frames and packs merge-ordered patches. RGB file: two little-endian uint32 patch grid dimensions (height, width), RGB8 interleaved. Limit 256–4096 patches (1 MP maximum). CUDA output: raw row-major BF16 [patches/4,2048], optional hidden [patches,1152]. Use fresh output paths (binary outputs overwrite). Only trusted local inputs. Fixed model dimensions, no video, no text mRoPE or cache integration.

Reference: Hugging Face Transformers modeling_qwen4_moe.py and Qwen/Qwen4-35B-A3B preprocessor_config.json. CPU check requires PyTorch and safetensors. It computes independent equations on the same resized RGB bytes, not an official processor or an end-to-end validation. Thresholds (>0.99 flattened cosine and <0.15 relative L2) are smoke tests only. Bias is added after BF16 GEMM rounding in CUDA. Inspect token outliers before integration. GPU memory guard uses cudaMemGetInfo which may overreport free physical VRAM under WSL; check physical headroom independently before use.
