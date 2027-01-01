# Third-Party Licences and Provenance

`siren` is licensed under the MIT License (see [LICENSE](LICENSE)). This file records the licence texts of
all pinned entries in `third_party/pins.json` and every file copied or adapted from other open-source projects.
`siren` uses no `ggml`, no `llama.cpp`, and no external crates in `Cargo.lock`.

## Copied and adapted files

Files copied or adapted into `siren` retain their original licence notices.

| File in `siren` | Source | Licence |
|---|---|---|
| `crates/siren-core/src/error.rs` | Adapted from Roar snapshot `crates/roar-core/src/error.rs` | MIT |
| `crates/siren-core/src/cancel.rs` | Adapted from Roar snapshot `crates/roar-core/src/cancel.rs` | MIT |
| `crates/siren-core/src/wav.rs` | Adapted from Roar snapshot `crates/roar-core/src/audio/wav.rs` | MIT |
| `crates/siren-core/src/gguf/kv.rs` | Adapted from Roar snapshot `crates/roar-core/src/gguf/kv.rs` | MIT |
| `crates/siren-core/src/gguf/quant.rs` | Adapted from Roar snapshot `crates/roar-core/src/gguf/quant.rs` | MIT |
| `crates/siren-core/src/gguf/mod.rs` | Adapted from Roar snapshot `crates/roar-core/src/gguf/mod.rs` | MIT |
| `crates/siren-cpu/src/pool.rs` | Adapted from Roar snapshot `crates/roar-cpu/src/pool.rs` | MIT |
| `crates/siren-cpu/src/kernels.rs` | Adapted from Roar snapshot `crates/roar-cpu/src/kernels.rs` | MIT |
| `crates/siren-abi/build.rs` | Adapted from Roar snapshot `crates/roar-abi/build.rs` | MIT |
| `crates/siren-abi/src/types.rs` | Adapted from Roar snapshot `crates/roar-abi/src/types.rs` | MIT |
| `crates/siren-abi/src/log.rs` | Adapted from Roar snapshot `crates/roar-abi/src/log.rs` | MIT |
| `crates/siren-abi/src/lib.rs` | Adapted from Roar snapshot `crates/roar-abi/src/lib.rs` | MIT |
| `dsp/README.md` | Adapted from Roar (MIT) | MIT |
| `dsp/add_swiv.py` | Clean-room `siren` Hexagon SWIV section appender | MIT |
| `dsp/check_dsp_elf.py` | Adapted from Roar `dsp/check_dsp_elf.py` | MIT |
| `dsp/exports.map` | Adapted from Roar `dsp/exports.map` | MIT |
| `dsp/imports-allowlist.txt` | Adapted from Roar `dsp/imports-allowlist.txt` | MIT |
| `dsp/hvx_host_emu.h` | Adapted from Roar snapshot `dsp/roar_dsp/verify/hvx_host_emu.h` (MIT) | MIT |
| `dsp/siren_bench.inc` | Clean-room `siren` Hexagon DSP bring-up and memory micro-benchmarks | MIT |
| `dsp/siren_bilstm.inc` | Clean-room `siren` 2-thread HVX BiLSTM kernel | MIT |
| `dsp/siren_dcache.inc` | Clean-room `siren` buffer-list 64B-line D-cache coherency | MIT |
| `dsp/siren_dsp_skel.c` | Clean-room `siren` Hexagon v75 FastRPC skeleton | MIT |
| `dsp/siren_hmx_attn.inc` | Adapted from Roar snapshot `dsp/roar_dsp/roar_hmx_attn.inc` (MIT) | MIT |
| `dsp/siren_hmx_f16.inc` | Adapted from Roar snapshot `dsp/roar_dsp/roar_hmx_f16.inc` (MIT) | MIT |
| `dsp/siren_internal.h` | Clean-room `siren` Hexagon DSP internal contracts | MIT |
| `dsp/siren_layout.inc` | Adapted from Roar snapshot `dsp/roar_dsp/roar_layout.inc` (MIT) | MIT |
| `dsp/siren_math.inc` | Adapted from Roar snapshot `dsp/roar_dsp/roar_math.inc` and `roar_q8_hvx.inc` (MIT) | MIT |
| `dsp/siren_udma.inc` | Adapted from Roar snapshot `dsp/roar_dsp/roar_udma.inc` (MIT) | MIT |
| `dsp/siren_vec_ops.inc` | Clean-room `siren` HVX-vectorized vector-unit kernels | MIT |
| `dsp/siren_wire.h` | Clean-room `siren` host-to-Hexagon DSP wire contract | MIT |
| `dsp/siren_workers.inc` | Adapted from Roar snapshot `dsp/roar_dsp/roar_workers.inc` (MIT) | MIT |
| `dsp/v75.ld` | Copied from Roar `dsp/v75.ld` (based on `oxstack/oxe` MIT) | MIT |
| `dsp/rt.c` | Copied from Roar `dsp/rt.c` (includes LLVM `compiler-rt`) | Apache-2.0 WITH LLVM-exception |
| `dsp/rt_div.inc` | Copied from Roar `dsp/rt_div.inc` | Apache-2.0 WITH LLVM-exception |
| `dsp/rt_half.inc` | Copied from Roar `dsp/rt_half.inc` (ported from LLVM `compiler-rt`) | Apache-2.0 WITH LLVM-exception |
| `dsp/rt_math.inc` | Copied from Roar `dsp/rt_math.inc` | Apache-2.0 WITH LLVM-exception |
| `dsp/rt_printf.inc` | Adapted from Roar `dsp/rt_printf.inc` | Apache-2.0 WITH LLVM-exception |
| `dsp/test_rt.c` | Adapted from Roar `dsp/test_rt.c` | MIT |
| `dsp/include/AEEStdDef.h` | Adapted from Roar `dsp/include/AEEStdDef.h` | MIT |
| `dsp/include/AEEStdErr.h` | Clean-room FastRPC error codes matching BSD-3 public definitions | MIT |
| `dsp/include/HAP_compute_res.h` | Adapted from Roar `dsp/include/HAP_compute_res.h` (`oxstack/oxe` MIT, XNNPACK BSD-3) | MIT |
| `dsp/include/HAP_dcvs.h` | Copied from Roar `dsp/include/HAP_dcvs.h` | MIT |
| `dsp/include/HAP_etm_config.h` | Adapted from Roar `dsp/include/HAP_etm_config.h` | MIT |
| `dsp/include/HAP_farf.h` | Clean-room self-contained `HAP_farf.h` for `siren` | MIT |
| `dsp/include/HAP_mem.h` | Adapted from Roar `dsp/include/HAP_mem.h` | MIT |
| `dsp/include/HAP_perf.h` | Copied from Roar `dsp/include/HAP_perf.h` (`oxstack/oxe` MIT) | MIT |
| `dsp/include/HAP_power.h` | Adapted from Roar `dsp/include/HAP_power.h` (`oxstack/oxe` MIT, `hexagon-mlir` BSD-3) | MIT |
| `dsp/include/HAP_ps.h` | Adapted from Roar `dsp/include/HAP_ps.h` | MIT |
| `dsp/include/assert.h` | Copied from Roar `dsp/include/assert.h` (`oxstack/oxe` MIT) | MIT |
| `dsp/include/hmx-utils.h` | Adapted from Roar `hmx-utils.h` (clean-room; references XNNPACK BSD-3 and LLVM Apache-2.0) | MIT |
| `dsp/include/malloc.h` | Copied from Roar `dsp/include/malloc.h` | MIT |
| `dsp/include/math.h` | Adapted from Roar `dsp/include/math.h` | MIT |
| `dsp/include/qurt.h` | Copied from Roar `dsp/include/qurt.h` (`oxstack/oxe` MIT) | MIT |
| `dsp/include/qurt_futex.h` | Adapted from Roar `dsp/include/qurt_futex.h` | MIT |
| `dsp/include/qurt_hvx.h` | Copied from Roar `dsp/include/qurt_hvx.h` (`oxstack/oxe` MIT) | MIT |
| `dsp/include/qurt_memory.h` | Copied from Roar `dsp/include/qurt_memory.h` | MIT |
| `dsp/include/qurt_thread.h` | Copied from Roar `dsp/include/qurt_thread.h` (`oxstack/oxe` MIT) | MIT |
| `dsp/include/remote.h` | Clean-room FastRPC `remote.h` definitions matching BSD-3 public definitions | MIT |
| `dsp/include/stdio.h` | Adapted from Roar `dsp/include/stdio.h` | MIT |
| `dsp/include/stdlib.h` | Copied from Roar `dsp/include/stdlib.h` | MIT |
| `dsp/include/string.h` | Copied from Roar `dsp/include/string.h` | MIT |
| `dsp/include/sys/types.h` | Adapted from Roar `dsp/include/sys/types.h` | MIT |
| `scripts/policy/`, `.editorconfig`, `.ignore`, `ruff.toml`, `scripts/setup-linters.sh` | Adapted from Aegon and Roar conventions (same author) | MIT |
| `docs/assets/siren-logo-*.svg` | siren logo; the face is traced from a photograph of the Wedgwood "Medallion with Arethusa", Art Institute of Chicago (CC0) | CC0 source |
| `shaders/vk_gemm_f32.comp` | Adapted from Aegon `shaders/vk_vis_gemm_f32.comp` | MIT |
| `shaders/vk_gemm_f16.comp` | Adapted from Aegon `shaders/vk_vis_gemm_f16.comp` | MIT |
| `shaders/vk_bidir_attn.comp` | Adapted from Aegon `shaders/vk_vis_attn_f16.comp` | MIT |
| `android-core/src/main/java/dev/azaeldrm/siren/DspAssets.kt` | Adapted from Roar `android-core/.../DspAssets.kt` | MIT |
| `android-core/src/main/java/dev/azaeldrm/siren/GpuCrashGuard.kt` | Adapted from Roar `android-core/.../GpuCrashGuard.kt` | MIT |
| `android-models/src/main/java/dev/azaeldrm/siren/ModelDownloader.kt`, `ModelUrlPolicy.kt`, `AndroidDownloadHost.kt`, `SirenModels.kt` | Adapted from Roar `ModelDownload.kt`, `ModelPin.kt`, `ModelValidation.kt`, `ModelStore.kt` | MIT |
| `scripts/build-aar.sh`, `scripts/verify-aar.sh`, `scripts/verify-aar/` | Adapted from Roar `scripts/build-aar.sh` and `scripts/verify-aar/` | MIT |
| `android-core/gradlew*`, `android-core/gradle/wrapper/`, `android-models/gradlew*`, `android-models/gradle/wrapper/` | Gradle Wrapper 9.4.1 (build-time only; not shipped in AARs) | Apache-2.0 |

## Host-only developer tools

External linters pinned in `third_party/pins.json` under `dev_tools` are fetched locally into
`.toolchain/` strictly for repository checks and are never linked, bundled, or distributed with `siren`.

- **ShellCheck** (`v0.11.0`): GPL-3.0-or-later standalone binary; never shipped, linked, or bundled.

## Pinned entries in `third_party/pins.json`

### Phonemis (data only) (`phonemis_data`)

Version `0.4.0`, commit `5ec260e33127de044bda7147f52cea27a7e2e491` (data-only subset, used without `tagger.json`):

- `en-us/lexicon_full.json` and `en-gb/lexicon_full.json`: derived from `hexgrad/misaki` (Apache License 2.0, see Apache License 2.0 text below) via Phonemis.
- `en-us/phonemizer_en_us.bin` and `en-gb/phonemizer_en_gb.bin`: Protophone neural G2P models (MIT License, Phonemis v0.4.0).
- `es/phonemizer_es.bin`: Protophone neural G2P model (MIT License, Phonemis v0.4.0, commit `5ec260e33127de044bda7147f52cea27a7e2e491`; separate pinned download not shipped in repo or AAR, no `espeak-ng` code or runtime included — weights trained on `espeak-ng` output).

```
MIT License

Copyright (c) 2026 IgorSwat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Verbalis (clean-room Spanish text normalization reference)

Clean-room reference for Spanish text normalization rules (`crates/siren-core/src/normalize/spanish.rs` and `spanish_tables.rs`): `software-mansion-labs/Verbalis` (MIT License).

### Kokoro Spanish voices (`hexgrad/Kokoro-82M`)

External voice tables referenced in `models/catalog.json` (`kokoro-82m`, not stored in this repository): `ef_dora`, `em_alex`, and `em_santa` from `hexgrad/Kokoro-82M` (Apache License 2.0, pinned rev `f3ff3571791e39611d31c381e3a41a3af07b4987`).

### Roar (zero-SDK Hexagon DSP support and Rust engine snapshot)

Zero-SDK Hexagon DSP headers/runtime/verifier (`dsp/`) and the initial Rust engine snapshot are
copied/adapted from Roar (MIT).

```
MIT License

Copyright (c) 2026 Roar contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### oxstack/oxe (`open_abi` declarations)

DSP runtime ABI declarations referenced in `dsp/include/` and linker script base in `dsp/v75.ld`.

```
MIT License

Copyright (c) 2026 Oscar Nordström (n0rpan)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### qualcomm/hexagon-mlir (`HMXPower.h` constants)

Public HMX power-vote constants referenced in `dsp/include/HAP_power.h`.

```
Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
* Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above
  copyright notice, this list of conditions and the following
  disclaimer in the documentation and/or other materials provided
  with the distribution.
* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived
  from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR
A PARTICULAR PURPOSE AND NON-INFRINGEMENT ARE DISCLAIMED.  IN NO EVENT
SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Google XNNPACK (HMX microkernel templates)

HMX microkernel templates referenced in `dsp/include/hmx-utils.h` and `dsp/include/HAP_compute_res.h`.

```
BSD License

For XNNPACK software

Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
Copyright 2019 Google LLC

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Apache License 2.0 and LLVM Exceptions (`llvm_hexagon`)

Applies to the external LLVM Hexagon toolchain (`llvm_hexagon`, commit
`a3d24e4a4eb6066c4f3cb0cab31c452994c1c635`), `compiler-rt` routines in `dsp/rt_half.inc`, and
Android NDK `libc++`, with the LLVM Exceptions below.

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or
      Object form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to the Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by the Licensor for the
      purpose of discussing and improving the Work, but excluding communication
      that is conspicuously marked or otherwise designated in writing by
      the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any Legal Entity on behalf of
      whom a Contribution has been received by Licensor and subsequently
      incorporated into the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) were submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You modified the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices, excluding those notices that do not pertain to any
          part of the Derivative Works, alongside or as part of the NOTICE
          file, provided that such additional attribution notices cannot
          be construed as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, or distribution of the Work is otherwise compliant with
      the conditions stated in the License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to Licensor unconditionally under the terms of this License,
      under the terms of the License, shall be under the terms of this License
      without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of this License.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, software distributed under the License is
      distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
      ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION,
      ANY WARRANTIES OR CONDITIONS OF TITLE, NON-INFRINGEMENT,
      MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. You are solely
      responsible for determining the appropriateness of the Work and
      assessing the appropriateness of using or distributing the Work and
      assume any risks associated with your exercise of permissions under
      this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and gross
      negligence) or agreed to in writing, shall any Contributor be liable
      to You for any damages, including any direct, indirect, special,
      incidental, or consequential damages of any kind arising as a result
      of this License or out of the use or inability to use the Work
      (including but not limited to damages for loss of goodwill, work
      stoppage, computer failure or malfunction, or any and all other
      commercial damages or losses), even if such Contributor has been
      advised of the possibility of such DAMAGE.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and accept appropriate liability obligations and/or rights consistent
      with this License. However, in accepting such obligations, You may
      act only on Your own behalf and on Your own responsibility, and not
      on behalf of any other Contributor, and not in your capacity as an
      agent of any other Contributor.

   END OF TERMS AND CONDITIONS

---- LLVM Exceptions to the Apache 2.0 License ----

As an exception, if, as a result of your compiling your source code, portions
of this Software are embedded into an Object form of such source code, you
may redistribute such embedded portions in such Object form without complying
with the conditions of Sections 4(a), 4(b) and 4(d) of the License.

In addition, if you combine or link compiled forms of this Software with
software that is licensed under the GPLv2 ("Combined Software") and if a
court of competent jurisdiction determines that the patent provision (Section
3), the indemnity provision (Section 9) or other Section of the License
conflicts with the conditions of the GPLv2, you may retroactively and
prospectively choose to deem waived or otherwise exclude such Section(s) of
the License, but only in their entirety and only with respect to the Combined
Software.
```
