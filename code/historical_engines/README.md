# Historical engines

The two simulation engines, byte for byte as they produced the saved results:

| File | SHA-256 |
|---|---|
| `stage1/uav_wsn_moo_v2.py` | `86f75a3b7a18c998d900f5e2e617dc22a5a43936d997f097a3bf51cfde7bb229` (the Stage-1 campaign engine) |
| `stage2/uav_wsn_moo_v3.py` | `0c357051985262c2b7e241f165628db0f4aaa80f3e1c882ef7908dacc9243cad` (the value recorded in the saved Stage-2 run manifests, `data/**/manifest.json`, key `sha256_code`) |

They are kept for provenance and are not imported by any script. The engines in use, `code/stage1/uav_wsn_moo_v2.py` and `code/stage2/src/uav_wsn_moo_v3.py`, differ from them only in comments and in one docstring line. Their executable code is equivalent, with byte-identical bytecode, and they compute the same values. `code/PATCHES.md` gives the changes, the SHA-256 before and after, and how this was checked.
