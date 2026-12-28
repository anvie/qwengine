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

## Experimental server (3C/3D)

Build the main `qwengine-serve` target, not the probe. Run one engine per CUDA device; QSA position constants are device-global. Set `QWE_VISION_HELPER` to the absolute path to `vision/preprocess.py` before starting the server to enable inline images. Requires Linux, Python 3.11+ on PATH and Pillow. Keep this experimental server on loopback. Use one `image_url` user content part with `image_url.url` a base64 PNG/JPEG data URL (<=8 MiB encoded, <=16 MP decoded, resized to <=1 MP). No remote URLs. RGB decode runs via a local Python helper, weights load on demand on the serialized GPU worker. No prefix snapshots for image requests. Not validated for concurrent use, video, DFlash or general OCR accuracy.

Tested with TieredKV pool 16, ctx 250000, chunk 1024, K8V8, spec auto. Run `python3 vision/api_smoke.py` against a disposable test server on 127.0.0.1:18086 with model ID qwen4-35b-a3b. This checks colors and OCR digits, not exact whitespace. It does not launch or stop services.
