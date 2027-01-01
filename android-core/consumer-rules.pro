# SPDX-License-Identifier: MIT
# Keep JNI bridge methods and callback interfaces invoked from libsiren.so.
-keep class dev.azaeldrm.siren.NativeCore {
    native <methods>;
}
-keep interface dev.azaeldrm.siren.NativeAudioCallback {
    boolean onChunk(short[], int, int, int, int, boolean);
}
-keep class * implements dev.azaeldrm.siren.NativeAudioCallback {
    boolean onChunk(short[], int, int, int, int, boolean);
}
-keep interface dev.azaeldrm.siren.NativeHardwareCallback {
    void onEvent(int, int, int, double, long);
}
-keep class * implements dev.azaeldrm.siren.NativeHardwareCallback {
    void onEvent(int, int, int, double, long);
}
-keep interface dev.azaeldrm.siren.NativeLogCallback {
    void onLog(int, java.lang.String);
}
-keep class * implements dev.azaeldrm.siren.NativeLogCallback {
    void onLog(int, java.lang.String);
}
