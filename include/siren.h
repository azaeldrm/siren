/* SPDX-License-Identifier: MIT */
/* Shared engine contract C ABI v1. */

#ifndef SIREN_H
#define SIREN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIREN_ABI_VERSION 1

typedef enum siren_status {
    SIREN_OK = 0,
    SIREN_ERR_INVALID_USE = 1,
    SIREN_ERR_OUT_OF_MEMORY = 2,
    SIREN_ERR_MODEL_INVALID = 3,
    SIREN_ERR_HARDWARE_FAILED = 4,
    SIREN_ERR_NPU_BUSY = 5,
    SIREN_ERR_ENGINE_BUSY = 6,
    SIREN_ERR_CANCELLED = 7,
    SIREN_ERR_TIMEOUT = 8,
    SIREN_ERR_INPUT = 9,
    SIREN_ERR_INPUT_TOO_LONG = 10,
    SIREN_ERR_PERMISSION = 11,
    SIREN_ERR_INTERNAL = 12
} siren_status;

typedef enum siren_route {
    SIREN_ROUTE_AUTO = 0,
    SIREN_ROUTE_NPU = 1,
    SIREN_ROUTE_GPU = 2,
    SIREN_ROUTE_CPU = 3
} siren_route;

/* Bit flags for siren_options.skip_routes (1 << siren_route). */
#define SIREN_SKIP_NPU 0x02
#define SIREN_SKIP_GPU 0x04
#define SIREN_SKIP_CPU 0x08

/* Bit flags for siren_speak_params.flags (default 0: pronunciation rules on). */
#define SIREN_SPEAK_NO_PRONUNCIATION_RULES 0x01

typedef enum siren_log_level {
    SIREN_LOG_INFO = 0,
    SIREN_LOG_WARN = 1
} siren_log_level;

typedef enum siren_hardware_event_type {
    SIREN_EVENT_YIELDED = 0,
    SIREN_EVENT_RESUMED = 1,
    SIREN_EVENT_WAITING = 2,
    SIREN_EVENT_FELL_BACK = 3,
    SIREN_EVENT_RETURNED = 4,
    SIREN_EVENT_NPU_DROPPED = 5
} siren_hardware_event_type;

typedef enum siren_hardware_reason {
    SIREN_REASON_NONE = 0,
    SIREN_REASON_NPU_BUSY = 1,
    SIREN_REASON_NPU_FAILED = 2,
    SIREN_REASON_NOT_SUPPORTED = 3,
    SIREN_REASON_APP_REQUEST = 4
} siren_hardware_reason;

typedef struct siren_engine siren_engine;

typedef struct siren_hardware_event {
    size_t  struct_size;
    int32_t type;        /* siren_hardware_event_type */
    int32_t route;       /* siren_route */
    int32_t reason;      /* siren_hardware_reason */
    int64_t job;         /* 0: no job */
    double  waited_ms;
} siren_hardware_event;

typedef void (*siren_hardware_fn)(const siren_hardware_event *event, void *user);

typedef struct siren_options {
    size_t struct_size;
    const char *model_dir;          /* folder holding siren.json */
    int32_t route;                  /* siren_route; default SIREN_ROUTE_AUTO */
    int32_t threads;                /* 0: engine picks (2); or 1..8 */
    int32_t low_priority;           /* default 1: yields the GPU to the screen */
    int32_t npu_wait_ms;            /* ms to wait for a busy NPU; default 1000 */
    const char *dsp_lib_dir;        /* folder with libsiren-htp-v75.so */
    const char *pipeline_cache_dir; /* GPU shader cache; NULL for none */
    int32_t skip_routes;            /* bit mask of routes AUTO must not try (ignored for fixed routes; AUTO bit or all three is INVALID_USE); default 0 */
} siren_options;

typedef struct siren_model_info {
    size_t struct_size;
    const char *id;
    const char *name;
    const char *family;
    const char *license;
    int64_t memory_bytes;           /* rough load-peak RAM used while loading/loaded, 0 if unknown */
    int32_t sample_rate;            /* audio is always mono */
    float min_speed;                /* equal to max_speed when speed is fixed */
    float max_speed;
    int32_t voices;
    const char *default_voice;      /* default voice identifier */
} siren_model_info;

typedef struct siren_voice {
    size_t struct_size;
    const char *id;                 /* voice identifier */
    const char *name;               /* display name */
    const char *language;           /* BCP 47 language tag */
} siren_voice;

typedef struct siren_chunk {
    size_t struct_size;
    const int16_t *samples;         /* mono, valid only during the callback */
    size_t count;
    int32_t sample_rate;
    size_t text_start;              /* UTF-8 byte offset in caller's text */
    size_t text_end;
    int32_t segment;                /* sentence number, from 0 */
    int32_t segment_end;            /* 1 on the sentence's last chunk */
} siren_chunk;

/* Return 1 to continue, 0 to stop. */
typedef int32_t (*siren_audio_fn)(const siren_chunk *chunk, void *user);

typedef struct siren_speak_params {
    size_t struct_size;
    const char *text;
    const char *voice;              /* NULL: the model's default */
    float speed;                    /* within the model's range; default 1.0 */
    int64_t job;                    /* monotonic non-zero id < 2^53 */
    int32_t route;                  /* siren_route; default SIREN_ROUTE_AUTO */
    siren_audio_fn on_audio;        /* may be NULL */
    void *user;
    int32_t flags;                  /* default 0 (rules on); families without rules ignore this flag */
} siren_speak_params;

typedef struct siren_result {
    size_t struct_size;
    int64_t job;
    int32_t route;                  /* siren_route that finished the job */
    int32_t fell_back;              /* 1 if this job ran on a fallback route, else 0 */
    int32_t fallback_reason;        /* siren_hardware_reason (0 if none) */
    int32_t stopped;                /* 1 if stopped by audio listener returning 0 */
    double hardware_wait_ms;        /* ms spent waiting for busy hardware */
    double first_output_ms;         /* ms from start to first audio chunk */
    double total_ms;                /* total wall time in ms */
    int32_t fallbacks;              /* route changes during this job */
    int32_t unknown_symbols;
    size_t text_done;               /* byte offset up to which all audio was delivered */
    int64_t samples;
    double cpu_ms;
} siren_result;

typedef void (*siren_log_fn)(int32_t level, const char *line, void *user);

int32_t      siren_abi_version(void);
const char  *siren_status_name(siren_status status);
void         siren_log_set(siren_log_fn fn, void *user);
void         siren_options_init(siren_options *p, size_t struct_size);
void         siren_speak_params_init(siren_speak_params *p, size_t struct_size);
siren_status siren_load(const siren_options *p, siren_engine **out);
/* Cancels any active speech, waits for it to end, and frees the engine.
 * The caller must make no other call on this engine during or after siren_unload. */
void         siren_unload(siren_engine *engine);
siren_status siren_verify_model(const char *model);
const char  *siren_last_error(void);
siren_status siren_get_model_info(const siren_engine *engine, siren_model_info *out);
siren_status siren_speak(siren_engine *engine, const siren_speak_params *p, siren_result *out);
void         siren_cancel(siren_engine *engine, int64_t job);
siren_status siren_yield(siren_engine *engine, int32_t timeout_ms);
siren_status siren_resume(siren_engine *engine);
void         siren_hardware_listener_set(siren_engine *engine, siren_hardware_fn fn, void *user);

/* Siren engine-only extras. */
siren_route  siren_active_route(const siren_engine *engine);
int32_t      siren_is_hardware_yielded(const siren_engine *engine);
int32_t      siren_supports_family(const char *family);
siren_status siren_voice_at(const siren_engine *engine, int32_t index, siren_voice *out);
siren_status siren_prepare(siren_engine *engine, siren_route route);
/* Rough load-peak RAM in bytes for one copy on `route` (0 if unknown; AUTO matches model_info). */
int64_t      siren_memory_bytes(const siren_engine *engine, siren_route route);

#ifdef __cplusplus
}
#endif

#endif /* SIREN_H */
