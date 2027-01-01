# SPDX-License-Identifier: MIT
# Keep test app classes and public Siren/Roar/Aegon Kotlin contract API classes so androidTest
# can invoke them against the R8-minified release APK.
#
# Do NOT keep NativeCore, NativeAudioCallback, dev.azaeldrm.roar.Core,
# dev.azaeldrm.roar.Speech*, or Aegon internal classes (DspAssetExtractor,
# HexagonSupport, JniAegonNativeBridge, AegonNative) here: those must be
# preserved strictly by each AAR's own consumer ProGuard rules.

-keep class dev.azaeldrm.siren.testapp.** { *; }

# Keep Kotlin stdlib intact in the test app APK so the instrumented androidTest APK
# (which shares the app APK's kotlin-stdlib at runtime) never hits NoClassDefFoundError
# or NoSuchMethodError after R8 shrinks the app APK. Siren's and Roar's own internal
# classes remain shrunk.
-keep class kotlin.** { *; }
-keep interface kotlin.** { *; }
-keep enum kotlin.** { *; }
-keep @interface kotlin.** { *; }

# Public Siren contract API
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

# Public Roar contract API
-keep class dev.azaeldrm.roar.Roar { *; }
-keep class dev.azaeldrm.roar.Roar$Companion { *; }
-keep class dev.azaeldrm.roar.RoarOptions { *; }
-keep class dev.azaeldrm.roar.TranscribeOptions { *; }
-keep class dev.azaeldrm.roar.TranscribeResult { *; }
-keep interface dev.azaeldrm.roar.TranscribeListener { *; }
-keep class dev.azaeldrm.roar.Route { *; }
-keep class dev.azaeldrm.roar.ErrorKind { *; }
-keep class dev.azaeldrm.roar.RoarException { *; }
-keep class dev.azaeldrm.roar.RoarException$Companion { *; }
-keep class dev.azaeldrm.roar.ModelInfo { *; }
-keep interface dev.azaeldrm.roar.HardwareListener { *; }
-keep class dev.azaeldrm.roar.HardwareEvent { *; }
-keep class dev.azaeldrm.roar.HardwareEventType { *; }
-keep class dev.azaeldrm.roar.HardwareReason { *; }
-keep interface dev.azaeldrm.roar.LogListener { *; }
-keep class dev.azaeldrm.roar.LogLevel { *; }
-keep class dev.azaeldrm.roar.ContractKt { *; }

# Public Aegon contract API
-keep class dev.aegoninfer.aegon.Aegon { *; }
-keep class dev.aegoninfer.aegon.Aegon$Companion { *; }
-keep class dev.aegoninfer.aegon.AegonOptions { *; }
-keep class dev.aegoninfer.aegon.AegonOptionsKt { *; }
-keep class dev.aegoninfer.aegon.AegonSession { *; }
-keep class dev.aegoninfer.aegon.AegonSession$Companion { *; }
-keep class dev.aegoninfer.aegon.AegonSessionOptions { *; }
-keep class dev.aegoninfer.aegon.GenerateOptions { *; }
-keep class dev.aegoninfer.aegon.GenerateResult { *; }
-keep interface dev.aegoninfer.aegon.GenerateListener { *; }
-keep class dev.aegoninfer.aegon.AegonStats { *; }
-keep class dev.aegoninfer.aegon.AegonChatTemplate { *; }
-keep class dev.aegoninfer.aegon.AegonChatTemplate$Companion { *; }
-keep class dev.aegoninfer.aegon.AegonChatMessage { *; }
-keep class dev.aegoninfer.aegon.AegonChatMessage$Companion { *; }
-keep class dev.aegoninfer.aegon.AegonChatRole { *; }
-keep class dev.aegoninfer.aegon.Route { *; }
-keep class dev.aegoninfer.aegon.ErrorKind { *; }
-keep class dev.aegoninfer.aegon.AegonException { *; }
-keep class dev.aegoninfer.aegon.AegonException$Companion { *; }
-keep class dev.aegoninfer.aegon.ModelInfo { *; }
-keep interface dev.aegoninfer.aegon.HardwareListener { *; }
-keep class dev.aegoninfer.aegon.HardwareEvent { *; }
-keep class dev.aegoninfer.aegon.HardwareEventType { *; }
-keep class dev.aegoninfer.aegon.HardwareReason { *; }
-keep interface dev.aegoninfer.aegon.LogListener { *; }
-keep class dev.aegoninfer.aegon.LogLevel { *; }
-keep class dev.aegoninfer.aegon.SpeculativeMode { *; }
