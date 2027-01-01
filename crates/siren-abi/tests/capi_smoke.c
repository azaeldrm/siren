/* SPDX-License-Identifier: MIT */
/* Pure C11 smoke test exercising the shared engine contract siren.h C ABI. */

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "siren.h"

typedef struct log_capture {
    int count;
    int saw_secret;
    const char *secret;
} log_capture;

static void on_log(int32_t level, const char *line, void *user) {
    log_capture *cap = (log_capture *)user;
    assert(level == SIREN_LOG_INFO || level == SIREN_LOG_WARN);
    assert(line != NULL);
    cap->count++;
    if (cap->secret != NULL && strstr(line, cap->secret) != NULL) {
        cap->saw_secret = 1;
    }
}

typedef struct audio_capture {
    int chunks;
    int segment_ends;
    int stop_after_chunks;
    int nonzero_samples;
    int32_t sample_rate;
    size_t total_samples;
    size_t last_text_end;
} audio_capture;

static int32_t on_audio(const siren_chunk *chunk, void *user) {
    audio_capture *cap = (audio_capture *)user;
    assert(chunk != NULL);
    assert(chunk->struct_size == sizeof(siren_chunk));
    assert(chunk->sample_rate > 0);
    assert(chunk->text_start < chunk->text_end);

    cap->chunks++;
    cap->sample_rate = chunk->sample_rate;
    cap->total_samples += chunk->count;
    cap->last_text_end = chunk->text_end;
    if (chunk->segment_end == 1) {
        cap->segment_ends++;
    }
    if (chunk->count > 0) {
        assert(chunk->samples != NULL);
        for (size_t i = 0; i < chunk->count; i++) {
            if (chunk->samples[i] != 0) {
                cap->nonzero_samples = 1;
                break;
            }
        }
    }
    /* Return 0 to stop, 1 to continue. */
    if (cap->stop_after_chunks > 0 && cap->chunks >= cap->stop_after_chunks) {
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2 || argv[1] == NULL || argv[1][0] == '\0') {
        fprintf(stderr, "usage: %s <model_dir>\n", argc > 0 ? argv[0] : "capi_smoke");
        return 2;
    }
    const char *model_dir = argv[1];
    const char *text = "Hello world. Second sentence.";

    assert(siren_abi_version() == SIREN_ABI_VERSION);
    assert(strcmp(siren_status_name(SIREN_OK), "OK") == 0);
    assert(strcmp(siren_status_name(SIREN_ERR_CANCELLED), "CANCELLED") == 0);
    assert(strcmp(siren_status_name((siren_status)999), "UNKNOWN") == 0);

    log_capture logs;
    memset(&logs, 0, sizeof(logs));
    logs.secret = "Hello world";
    siren_log_set(on_log, &logs);

    assert(siren_supports_family("fake") == 1);
    assert(siren_supports_family("nonexistent") == 0);
    assert(siren_supports_family(NULL) == 0);

    siren_status st = siren_verify_model(model_dir);
    assert(st == SIREN_OK);
    assert(siren_last_error() != NULL);
    assert(siren_last_error()[0] == '\0');

    siren_options opt;
    siren_options_init(&opt, sizeof(opt));
    assert(opt.threads == 0);
    assert(opt.low_priority == 1);
    assert(opt.npu_wait_ms == 1000);
    opt.model_dir = model_dir;
    opt.route = SIREN_ROUTE_CPU;
    opt.threads = 2;

    siren_engine *engine = NULL;
    st = siren_load(&opt, &engine);
    assert(st == SIREN_OK);
    assert(engine != NULL);
    assert(siren_last_error()[0] == '\0');
    assert(siren_active_route(engine) == SIREN_ROUTE_CPU);
    assert(siren_is_hardware_yielded(engine) == 0);

    siren_model_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    st = siren_get_model_info(engine, &info);
    assert(st == SIREN_OK);
    assert(info.id != NULL && strlen(info.id) > 0);
    assert(info.name != NULL && strlen(info.name) > 0);
    assert(info.family != NULL && strcmp(info.family, "fake") == 0);
    assert(info.license != NULL && strcmp(info.license, "MIT") == 0);
    assert(info.memory_bytes >= 0);
    assert(siren_memory_bytes(engine, SIREN_ROUTE_AUTO) == info.memory_bytes);
    assert(info.sample_rate > 0);
    assert(info.min_speed <= info.max_speed);
    assert(info.voices >= 1);
    assert(info.default_voice != NULL && strcmp(info.default_voice, "v1") == 0);

    /* Older caller using pre-default_voice struct_size must still succeed cleanly. */
    siren_model_info legacy_info;
    memset(&legacy_info, 0xCC, sizeof(legacy_info));
    legacy_info.struct_size = offsetof(siren_model_info, default_voice);
    st = siren_get_model_info(engine, &legacy_info);
    assert(st == SIREN_OK);
    assert(legacy_info.struct_size == offsetof(siren_model_info, default_voice));
    assert(legacy_info.voices == info.voices);
    const unsigned char *tail = (const unsigned char *)&legacy_info.default_voice;
    for (size_t i = 0; i < sizeof(legacy_info.default_voice); i++) {
        assert(tail[i] == 0xCC);
    }

    siren_voice voice;
    memset(&voice, 0, sizeof(voice));
    voice.struct_size = sizeof(voice);
    st = siren_voice_at(engine, 0, &voice);
    assert(st == SIREN_OK);
    assert(voice.id != NULL && strlen(voice.id) > 0);
    assert(voice.name != NULL && strlen(voice.name) > 0);
    assert(voice.language != NULL && strlen(voice.language) > 0);

    audio_capture audio;
    memset(&audio, 0, sizeof(audio));
    siren_speak_params sp;
    siren_speak_params_init(&sp, sizeof(sp));
    assert(sp.job >= 1);
    sp.text = text;
    sp.voice = voice.id;
    sp.speed = 1.0f;
    sp.route = SIREN_ROUTE_AUTO;
    sp.on_audio = on_audio;
    sp.user = &audio;

    siren_result res;
    memset(&res, 0, sizeof(res));
    res.struct_size = sizeof(res);
    st = siren_speak(engine, &sp, &res);
    assert(st == SIREN_OK);
    assert(res.job == sp.job);
    assert(res.stopped == 0);
    assert(res.fell_back == 0);
    assert(res.fallback_reason == SIREN_REASON_NONE);
    assert(audio.chunks > 0);
    assert(audio.segment_ends == 2);
    assert(audio.nonzero_samples == 1);
    assert(audio.sample_rate == info.sample_rate);
    assert(audio.total_samples == (size_t)res.samples);
    assert(audio.last_text_end == strlen(text));
    assert(res.route == SIREN_ROUTE_CPU);
    assert(res.fallbacks == 0);
    assert(res.text_done == strlen(text));
    assert(res.samples > 0);
    assert(res.first_output_ms >= 0.0);
    assert(res.total_ms >= 0.0);

    /* Stop cleanly via audio callback returning 0 -> SIREN_OK with stopped=1. */
    audio_capture stop_audio;
    memset(&stop_audio, 0, sizeof(stop_audio));
    stop_audio.stop_after_chunks = 1;
    siren_speak_params_init(&sp, sizeof(sp));
    sp.text = text;
    sp.voice = voice.id;
    sp.on_audio = on_audio;
    sp.user = &stop_audio;
    memset(&res, 0, sizeof(res));
    res.struct_size = sizeof(res);
    st = siren_speak(engine, &sp, &res);
    assert(st == SIREN_OK);
    assert(res.stopped == 1);
    assert(stop_audio.chunks == 1);

    /* Yield, resume, and idle cancel. */
    assert(siren_yield(engine, 1000) == SIREN_OK);
    assert(siren_is_hardware_yielded(engine) == 1);
    assert(siren_resume(engine) == SIREN_OK);
    assert(siren_is_hardware_yielded(engine) == 0);
    siren_cancel(engine, 0);

    assert(logs.count > 0);
    assert(logs.saw_secret == 0);
    siren_log_set(NULL, NULL);

    siren_unload(engine);
    return 0;
}
