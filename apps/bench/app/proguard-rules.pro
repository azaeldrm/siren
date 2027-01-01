# SPDX-License-Identifier: MIT
# Keep bench app classes and public Siren API classes so release androidTest
# can invoke them against the R8-minified release APK.
#
# Do NOT keep NativeCore or NativeAudioCallback here: those must be preserved
# strictly by siren-android's own consumer ProGuard rules.

-keep class dev.azaeldrm.siren.bench.** { *; }

# Keep Kotlin stdlib intact in the bench app APK so the instrumented androidTest APK
# (which shares the app APK's kotlin-stdlib at runtime) never hits NoClassDefFoundError
# after R8 shrinks the app APK. Siren's own internal classes remain shrunk.
-keep class kotlin.** { *; }
-keep interface kotlin.** { *; }
-keep enum kotlin.** { *; }
-keep @interface kotlin.** { *; }

# Public Siren API
-keep class dev.azaeldrm.siren.Siren { *; }
-keep class dev.azaeldrm.siren.Siren$Companion { *; }
-keep class dev.azaeldrm.siren.SirenOptions { *; }
-keep class dev.azaeldrm.siren.SpeakOptions { *; }
-keep class dev.azaeldrm.siren.AudioChunk { *; }
-keep interface dev.azaeldrm.siren.SpeakListener { *; }
-keep class dev.azaeldrm.siren.SpeakResult { *; }
-keep class dev.azaeldrm.siren.ModelInfo { *; }
-keep class dev.azaeldrm.siren.Voice { *; }
-keep class dev.azaeldrm.siren.Route { *; }
-keep class dev.azaeldrm.siren.ErrorKind { *; }
-keep class dev.azaeldrm.siren.LogLevel { *; }
-keep interface dev.azaeldrm.siren.LogListener { *; }
-keep class dev.azaeldrm.siren.HardwareEventType { *; }
-keep class dev.azaeldrm.siren.HardwareReason { *; }
-keep class dev.azaeldrm.siren.HardwareEvent { *; }
-keep interface dev.azaeldrm.siren.HardwareListener { *; }
-keep class dev.azaeldrm.siren.SirenException { *; }
-keep class dev.azaeldrm.siren.TypesKt { *; }

# Public Siren models API
-keep class dev.azaeldrm.siren.SirenModels { *; }
-keep class dev.azaeldrm.siren.CatalogEntry { *; }
-keep class dev.azaeldrm.siren.CatalogFile { *; }
-keep class dev.azaeldrm.siren.CatalogVoice { *; }
-keep interface dev.azaeldrm.siren.ModelState { *; }
-keep class dev.azaeldrm.siren.ModelState$* { *; }
-keep class dev.azaeldrm.siren.DownloadError { *; }
