// SPDX-License-Identifier: MIT
// Clean-room self-contained HAP_farf.h for zero-SDK Hexagon DSP builds.
// - Self-contained header; no external FastRPC headers required.
// - Makes HAP_setFARFRuntimeLoggingParams weak, returning AEE_EUNSUPPORTED when absent.
// - Disables FARF in release builds so no unchecked HAP_debug / vsnprintf calls are emitted.
// - In HTP_DEBUG builds, routes FARF only through weak HAP_debug_v2 when non-null.
#ifndef SIREN_DSP_HAP_FARF_H
#define SIREN_DSP_HAP_FARF_H

#include <AEEStdErr.h>

#define HAP_LEVEL_LOW      0
#define HAP_LEVEL_MEDIUM   1
#define HAP_LEVEL_HIGH     2
#define HAP_LEVEL_ERROR    3
#define HAP_LEVEL_FATAL    4
#define HAP_LEVEL_CRITICAL 5

#define FARF_LOW_LEVEL      HAP_LEVEL_LOW
#define FARF_MEDIUM_LEVEL   HAP_LEVEL_MEDIUM
#define FARF_HIGH_LEVEL     HAP_LEVEL_HIGH
#define FARF_ERROR_LEVEL    HAP_LEVEL_ERROR
#define FARF_FATAL_LEVEL    HAP_LEVEL_FATAL
#define FARF_CRITICAL_LEVEL HAP_LEVEL_CRITICAL
#define FARF_ALWAYS_LEVEL   HAP_LEVEL_HIGH

#ifndef FARF_LOW
#define FARF_LOW 0
#endif
#ifndef FARF_MEDIUM
#define FARF_MEDIUM 0
#endif
#ifndef FARF_HIGH
#define FARF_HIGH 0
#endif
#ifndef FARF_ERROR
#define FARF_ERROR 1
#endif
#ifndef FARF_FATAL
#define FARF_FATAL 1
#endif
#ifndef FARF_CRITICAL
#define FARF_CRITICAL 1
#endif
#ifndef FARF_ALWAYS
#define FARF_ALWAYS 1
#endif

#ifndef __FILENAME__
#define __FILENAME__ __FILE__
#endif

#define _SIREN_FARF_PASTE2(a, b) a##b
#define _SIREN_FARF_PASTE(a, b)  _SIREN_FARF_PASTE2(a, b)
#define _SIREN_FARF_VAL(x)       x

extern int siren_weak_HAP_setFARFRuntimeLoggingParams(
    unsigned int mask, const char *files[], unsigned short numberOfFiles)
    __asm__("HAP_setFARFRuntimeLoggingParams") __attribute__((weak, visibility("default")));

static inline int siren_HAP_setFARFRuntimeLoggingParams(
    unsigned int mask, const char *files[], unsigned short numberOfFiles) {
    if (siren_weak_HAP_setFARFRuntimeLoggingParams) {
        return siren_weak_HAP_setFARFRuntimeLoggingParams(mask, files, numberOfFiles);
    }
    return AEE_EUNSUPPORTED;
}

#define HAP_setFARFRuntimeLoggingParams siren_HAP_setFARFRuntimeLoggingParams

extern void siren_weak_HAP_debug_v2(int level, const char *file, int line, const char *format, ...)
    __asm__("HAP_debug_v2") __attribute__((weak, visibility("default")));

#if defined(HTP_DEBUG) && HTP_DEBUG
#define _SIREN_FARF_0(x, ...) ((void)0)
#define _SIREN_FARF_1(x, ...) \
    do { \
        if (siren_weak_HAP_debug_v2) { \
            siren_weak_HAP_debug_v2(FARF_##x##_LEVEL, __FILENAME__, __LINE__, ##__VA_ARGS__); \
        } \
    } while (0)
#define FARF(x, ...) _SIREN_FARF_PASTE(_SIREN_FARF_, _SIREN_FARF_VAL(FARF_##x))(x, ##__VA_ARGS__)
#else
#define FARF(x, ...) ((void)0)
#endif

#endif /* SIREN_DSP_HAP_FARF_H */
