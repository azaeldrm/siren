// SPDX-License-Identifier: MIT

//! Zero-dependency JNI bridge for `dev.azaeldrm.siren.NativeCore`.
//!
//! Uses standard JNI 1.6 function-table slot indices (verified identical across
//! OpenJDK 17 x86_64 and Android NDK 27 arm64-v8a) and delegates exclusively to
//! the public C ABI functions in this crate plus `siren_hexagon` / `siren_vulkan`
//! probing.
//!
//! Strings crossing from Java/Kotlin to Rust are passed as standard UTF-8
//! `byte[]` (never JNI Modified UTF-8) so supplementary Unicode codepoints such
//! as emoji match Rust UTF-8 byte ranges identically.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::log::siren_log_set;
use crate::{
    SIREN_ERR_CANCELLED, SIREN_ERR_INTERNAL, SIREN_ERR_INVALID_USE, SIREN_OK, SIREN_ROUTE_AUTO,
    SIREN_SPEAK_NO_PRONUNCIATION_RULES, SirenChunk, SirenEngine, SirenHardwareEvent,
    SirenModelInfo, SirenOptions, SirenResult, SirenSpeakParams, SirenVoice, siren_abi_version,
    siren_active_route, siren_cancel, siren_get_model_info, siren_hardware_listener_set,
    siren_is_hardware_yielded, siren_last_error, siren_load, siren_memory_bytes,
    siren_options_init, siren_prepare, siren_resume, siren_speak, siren_speak_params_init,
    siren_status_name, siren_supports_family, siren_unload, siren_verify_model, siren_voice_at,
    siren_yield,
};

pub type JBoolean = u8;
pub type JByte = i8;
pub type JShort = i16;
pub type JInt = i32;
pub type JLong = i64;
pub type JFloat = f32;
pub type JDouble = f64;
pub type JSize = i32;

pub type JObject = *mut c_void;
pub type JClass = JObject;
pub type JString = JObject;
pub type JArray = JObject;
pub type JByteArray = JArray;
pub type JShortArray = JArray;
pub type JIntArray = JArray;
pub type JLongArray = JArray;
pub type JFloatArray = JArray;
pub type JDoubleArray = JArray;
pub type JObjectArray = JArray;
pub type JMethodId = *mut c_void;

pub const JNI_FALSE: JBoolean = 0;
pub const JNI_TRUE: JBoolean = 1;
const JNI_VERSION_1_6: JInt = 0x0001_0006;
const JNI_OK: JInt = 0;
const JNI_EDETACHED: JInt = -2;

/// Standard JNI `jvalue` union (8 bytes on all JNI 1.6 LP64 targets).
#[repr(C)]
#[derive(Clone, Copy)]
pub union JValue {
    pub z: JBoolean,
    pub b: JByte,
    pub c: u16,
    pub s: JShort,
    pub i: JInt,
    pub j: JLong,
    pub f: JFloat,
    pub d: JDouble,
    pub l: JObject,
}

const _: () = {
    assert!(size_of::<JValue>() == 8);
};

// Standard JNI 1.6 `JNINativeInterface` vtable slot indices.
const SLOT_EXCEPTION_CLEAR: usize = 17;
const SLOT_NEW_GLOBAL_REF: usize = 21;
const SLOT_DELETE_GLOBAL_REF: usize = 22;
const SLOT_DELETE_LOCAL_REF: usize = 23;
const SLOT_GET_OBJECT_CLASS: usize = 31;
const SLOT_GET_METHOD_ID: usize = 33;
const SLOT_CALL_BOOLEAN_METHOD_A: usize = 39;
const SLOT_CALL_VOID_METHOD_A: usize = 63;
const SLOT_NEW_STRING_UTF: usize = 167;
const SLOT_GET_ARRAY_LENGTH: usize = 171;
const SLOT_SET_OBJECT_ARRAY_ELEMENT: usize = 174;
const SLOT_NEW_SHORT_ARRAY: usize = 178;
const SLOT_GET_BYTE_ARRAY_REGION: usize = 200;
const SLOT_SET_SHORT_ARRAY_REGION: usize = 210;
const SLOT_SET_INT_ARRAY_REGION: usize = 211;
const SLOT_SET_LONG_ARRAY_REGION: usize = 212;
const SLOT_SET_FLOAT_ARRAY_REGION: usize = 213;
const SLOT_SET_DOUBLE_ARRAY_REGION: usize = 214;
const SLOT_GET_JAVA_VM: usize = 219;
const SLOT_EXCEPTION_CHECK: usize = 228;

// Standard JNI 1.6 `JNIInvokeInterface` (`JavaVM`) vtable slot indices.
const VM_SLOT_ATTACH_CURRENT_THREAD: usize = 4;
const VM_SLOT_DETACH_CURRENT_THREAD: usize = 5;
const VM_SLOT_GET_ENV: usize = 6;

/// Opaque JNI environment pointer (`JNIEnv*` points to a `*const *const c_void` vtable).
pub type JniEnv = *const *const *const c_void;
/// Opaque Java VM pointer (`JavaVM*` points to a `*const *const c_void` vtable).
pub type JavaVm = *const *const *const c_void;

// SAFETY: JNI 1.6 `ExceptionClear` function pointer type.
type FnExceptionClear = unsafe extern "C" fn(JniEnv);
// SAFETY: JNI 1.6 `NewGlobalRef` function pointer type.
type FnNewGlobalRef = unsafe extern "C" fn(JniEnv, JObject) -> JObject;
// SAFETY: JNI 1.6 `DeleteGlobalRef` function pointer type.
type FnDeleteGlobalRef = unsafe extern "C" fn(JniEnv, JObject);
// SAFETY: JNI 1.6 `DeleteLocalRef` function pointer type.
type FnDeleteLocalRef = unsafe extern "C" fn(JniEnv, JObject);
// SAFETY: JNI 1.6 `GetObjectClass` function pointer type.
type FnGetObjectClass = unsafe extern "C" fn(JniEnv, JObject) -> JClass;
// SAFETY: JNI 1.6 `GetMethodID` function pointer type.
type FnGetMethodId =
    unsafe extern "C" fn(JniEnv, JClass, *const c_char, *const c_char) -> JMethodId;
// SAFETY: JNI 1.6 `CallBooleanMethodA` function pointer type.
type FnCallBooleanMethodA =
    unsafe extern "C" fn(JniEnv, JObject, JMethodId, *const JValue) -> JBoolean;
// SAFETY: JNI 1.6 `CallVoidMethodA` function pointer type.
type FnCallVoidMethodA = unsafe extern "C" fn(JniEnv, JObject, JMethodId, *const JValue);
// SAFETY: JNI 1.6 `NewStringUTF` function pointer type.
type FnNewStringUtf = unsafe extern "C" fn(JniEnv, *const c_char) -> JString;
// SAFETY: JNI 1.6 `GetArrayLength` function pointer type.
type FnGetArrayLength = unsafe extern "C" fn(JniEnv, JArray) -> JSize;
// SAFETY: JNI 1.6 `SetObjectArrayElement` function pointer type.
type FnSetObjectArrayElement = unsafe extern "C" fn(JniEnv, JObjectArray, JSize, JObject);
// SAFETY: JNI 1.6 `NewShortArray` function pointer type.
type FnNewShortArray = unsafe extern "C" fn(JniEnv, JSize) -> JShortArray;
// SAFETY: JNI 1.6 `GetByteArrayRegion` function pointer type.
type FnGetByteArrayRegion = unsafe extern "C" fn(JniEnv, JByteArray, JSize, JSize, *mut JByte);
// SAFETY: JNI 1.6 `SetShortArrayRegion` function pointer type.
type FnSetShortArrayRegion = unsafe extern "C" fn(JniEnv, JShortArray, JSize, JSize, *const JShort);
// SAFETY: JNI 1.6 `SetIntArrayRegion` function pointer type.
type FnSetIntArrayRegion = unsafe extern "C" fn(JniEnv, JIntArray, JSize, JSize, *const JInt);
// SAFETY: JNI 1.6 `SetLongArrayRegion` function pointer type.
type FnSetLongArrayRegion = unsafe extern "C" fn(JniEnv, JLongArray, JSize, JSize, *const JLong);
// SAFETY: JNI 1.6 `SetFloatArrayRegion` function pointer type.
type FnSetFloatArrayRegion = unsafe extern "C" fn(JniEnv, JFloatArray, JSize, JSize, *const JFloat);
// SAFETY: JNI 1.6 `SetDoubleArrayRegion` function pointer type.
type FnSetDoubleArrayRegion =
    unsafe extern "C" fn(JniEnv, JDoubleArray, JSize, JSize, *const JDouble);
// SAFETY: JNI 1.6 `GetJavaVM` function pointer type.
type FnGetJavaVm = unsafe extern "C" fn(JniEnv, *mut JavaVm) -> JInt;
// SAFETY: JNI 1.6 `ExceptionCheck` function pointer type.
type FnExceptionCheck = unsafe extern "C" fn(JniEnv) -> JBoolean;
// SAFETY: JNI 1.6 `AttachCurrentThread` function pointer type.
type FnAttachCurrentThread = unsafe extern "C" fn(JavaVm, *mut *mut c_void, *mut c_void) -> JInt;
// SAFETY: JNI 1.6 `DetachCurrentThread` function pointer type.
type FnDetachCurrentThread = unsafe extern "C" fn(JavaVm) -> JInt;
// SAFETY: JNI 1.6 `GetEnv` function pointer type.
type FnGetEnv = unsafe extern "C" fn(JavaVm, *mut *mut c_void, JInt) -> JInt;

#[inline]
// SAFETY: Caller guarantees `env` is a valid non-null `JNIEnv*` for the current JVM thread
// and `slot` is a valid JNI 1.6 function-table index.
unsafe fn jni_slot(env: JniEnv, slot: usize) -> *const c_void {
    // SAFETY: Valid `JNIEnv*` points to the JNI function pointer table with >= 229 slots.
    unsafe { *(*env).add(slot) }
}

#[inline]
// SAFETY: Caller guarantees `vm` is a valid non-null `JavaVM*` and `slot` is a valid index.
unsafe fn vm_slot(vm: JavaVm, slot: usize) -> *const c_void {
    // SAFETY: Valid `JavaVM*` points to the `JNIInvokeInterface` table with >= 7 slots.
    unsafe { *(*vm).add(slot) }
}

#[inline]
// SAFETY: Caller guarantees `env` is a valid non-null `JNIEnv*`.
unsafe fn exception_check(env: JniEnv) -> bool {
    // SAFETY: Slot 228 is JNI `ExceptionCheck(JNIEnv*) -> jboolean`.
    let f: FnExceptionCheck = unsafe { std::mem::transmute(jni_slot(env, SLOT_EXCEPTION_CHECK)) };
    // SAFETY: Invokes JNI `ExceptionCheck` on a valid `JNIEnv*`.
    unsafe { f(env) != JNI_FALSE }
}

#[inline]
// SAFETY: Caller guarantees `env` is a valid non-null `JNIEnv*`.
unsafe fn exception_clear(env: JniEnv) {
    // SAFETY: Slot 17 is JNI `ExceptionClear(JNIEnv*)`.
    let f: FnExceptionClear = unsafe { std::mem::transmute(jni_slot(env, SLOT_EXCEPTION_CLEAR)) };
    // SAFETY: Invokes JNI `ExceptionClear` on a valid `JNIEnv*`.
    unsafe { f(env) };
}

#[inline]
// SAFETY: Caller guarantees `env` is valid and `obj` is a valid Java object reference.
unsafe fn new_global_ref(env: JniEnv, obj: JObject) -> JObject {
    // SAFETY: Slot 21 is JNI `NewGlobalRef(JNIEnv*, jobject) -> jobject`.
    let f: FnNewGlobalRef = unsafe { std::mem::transmute(jni_slot(env, SLOT_NEW_GLOBAL_REF)) };
    // SAFETY: Invokes JNI `NewGlobalRef` on valid `env` and `obj`.
    unsafe { f(env, obj) }
}

#[inline]
// SAFETY: Caller guarantees `env` is valid and `obj` is a valid global ref or null.
unsafe fn delete_global_ref(env: JniEnv, obj: JObject) {
    if obj.is_null() {
        return;
    }
    // SAFETY: Slot 22 is JNI `DeleteGlobalRef(JNIEnv*, jobject)`.
    let f: FnDeleteGlobalRef =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_DELETE_GLOBAL_REF)) };
    // SAFETY: `obj` is a non-null global reference owned by this bridge.
    unsafe { f(env, obj) };
}

#[inline]
// SAFETY: Caller guarantees `env` is a valid non-null `JNIEnv*` and `obj` is a valid local ref or null.
unsafe fn delete_local_ref(env: JniEnv, obj: JObject) {
    if obj.is_null() {
        return;
    }
    // SAFETY: Slot 23 is JNI `DeleteLocalRef(JNIEnv*, jobject)`.
    let f: FnDeleteLocalRef = unsafe { std::mem::transmute(jni_slot(env, SLOT_DELETE_LOCAL_REF)) };
    // SAFETY: `obj` is a non-null local reference owned by the current JNI frame.
    unsafe { f(env, obj) };
}

#[inline]
// SAFETY: Caller guarantees `env` is valid and `obj` is a non-null Java object reference.
unsafe fn get_object_class(env: JniEnv, obj: JObject) -> JClass {
    // SAFETY: Slot 31 is JNI `GetObjectClass(JNIEnv*, jobject) -> jclass`.
    let f: FnGetObjectClass = unsafe { std::mem::transmute(jni_slot(env, SLOT_GET_OBJECT_CLASS)) };
    // SAFETY: `env` and `obj` are valid non-null JNI arguments.
    unsafe { f(env, obj) }
}

#[inline]
// SAFETY: Caller guarantees `env`, `cls`, `name`, and `sig` are valid JNI arguments.
unsafe fn get_method_id(env: JniEnv, cls: JClass, name: &CStr, sig: &CStr) -> JMethodId {
    // SAFETY: Slot 33 is JNI `GetMethodID(JNIEnv*, jclass, const char*, const char*) -> jmethodID`.
    let f: FnGetMethodId = unsafe { std::mem::transmute(jni_slot(env, SLOT_GET_METHOD_ID)) };
    // SAFETY: `name` and `sig` are valid NUL-terminated ASCII strings.
    unsafe { f(env, cls, name.as_ptr(), sig.as_ptr()) }
}

#[inline]
// SAFETY: Caller guarantees `env`, `obj`, `mid`, and `args` match the Java method signature.
unsafe fn call_boolean_method_a(
    env: JniEnv,
    obj: JObject,
    mid: JMethodId,
    args: &[JValue],
) -> JBoolean {
    // SAFETY: Slot 39 is JNI `CallBooleanMethodA(JNIEnv*, jobject, jmethodID, const jvalue*) -> jboolean`.
    let f: FnCallBooleanMethodA =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_CALL_BOOLEAN_METHOD_A)) };
    // SAFETY: `args.as_ptr()` points to initialized `JValue` slots matching `mid`.
    unsafe { f(env, obj, mid, args.as_ptr()) }
}

#[inline]
// SAFETY: Caller guarantees `env`, `obj`, `mid`, and `args` match the Java method signature.
unsafe fn call_void_method_a(env: JniEnv, obj: JObject, mid: JMethodId, args: &[JValue]) {
    // SAFETY: Slot 63 is JNI `CallVoidMethodA(JNIEnv*, jobject, jmethodID, const jvalue*)`.
    let f: FnCallVoidMethodA =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_CALL_VOID_METHOD_A)) };
    // SAFETY: `args.as_ptr()` points to initialized `JValue` slots matching `mid`.
    unsafe { f(env, obj, mid, args.as_ptr()) };
}

#[inline]
// SAFETY: Caller guarantees `env` is a valid non-null `JNIEnv*`.
unsafe fn get_java_vm(env: JniEnv) -> Option<JavaVm> {
    let mut vm: JavaVm = ptr::null();
    // SAFETY: Slot 219 is JNI `GetJavaVM(JNIEnv*, JavaVM**) -> jint`.
    let f: FnGetJavaVm = unsafe { std::mem::transmute(jni_slot(env, SLOT_GET_JAVA_VM)) };
    // SAFETY: `vm` is valid writable stack storage for a `JavaVM*`.
    let rc = unsafe { f(env, &mut vm) };
    if rc == JNI_OK && !vm.is_null() {
        Some(vm)
    } else {
        None
    }
}

struct DetachGuard {
    vm: JavaVm,
}

impl Drop for DetachGuard {
    fn drop(&mut self) {
        // SAFETY: `vm` is valid and the current thread was attached by `with_attached_env`.
        let detach: FnDetachCurrentThread =
            unsafe { std::mem::transmute(vm_slot(self.vm, VM_SLOT_DETACH_CURRENT_THREAD)) };
        // SAFETY: Detaches the thread previously attached via `AttachCurrentThread`.
        unsafe {
            let _ = detach(self.vm);
        }
    }
}

// SAFETY: Caller guarantees `vm` is a valid process-lifetime `JavaVM*`.
unsafe fn with_attached_env<F: FnOnce(JniEnv)>(vm: JavaVm, f: F) {
    if vm.is_null() {
        return;
    }
    let mut env_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: Slot 6 is `GetEnv(JavaVM*, void**, jint) -> jint`.
    let get_env: FnGetEnv = unsafe { std::mem::transmute(vm_slot(vm, VM_SLOT_GET_ENV)) };
    // SAFETY: Queries whether the current thread is already attached to `vm`.
    let rc = unsafe { get_env(vm, &mut env_ptr, JNI_VERSION_1_6) };
    if rc == JNI_OK && !env_ptr.is_null() {
        f(env_ptr as JniEnv);
        return;
    }
    if rc != JNI_EDETACHED {
        return;
    }
    // SAFETY: Slot 4 is `AttachCurrentThread(JavaVM*, void**, void*) -> jint`.
    let attach: FnAttachCurrentThread =
        unsafe { std::mem::transmute(vm_slot(vm, VM_SLOT_ATTACH_CURRENT_THREAD)) };
    // SAFETY: Attaches the current native thread with default args (`NULL`).
    let attach_rc = unsafe { attach(vm, &mut env_ptr, ptr::null_mut()) };
    if attach_rc != JNI_OK || env_ptr.is_null() {
        return;
    }
    let _detach = DetachGuard { vm };
    f(env_ptr as JniEnv);
}

/// Encodes a Rust UTF-8 string into NUL-terminated JNI Modified UTF-8.
///
/// BMP characters U+0001..=U+FFFF match standard UTF-8; U+0000 encodes as
/// `0xC0 0x80`, and supplementary codepoints U+10000..=U+10FFFF encode as a
/// pair of 3-byte CESU-8 surrogates as required by JNI `NewStringUTF`.
fn encode_modified_utf8(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 1);
    for ch in s.chars() {
        let cp = ch as u32;
        if cp == 0 {
            out.push(0xC0);
            out.push(0x80);
        } else if cp <= 0xFFFF {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        } else {
            let v = cp - 0x1_0000;
            let hi = 0xD800 + (v >> 10);
            let lo = 0xDC00 + (v & 0x3FF);
            for unit in [hi, lo] {
                out.push(0xE0 | ((unit >> 12) & 0x0F) as u8);
                out.push(0x80 | ((unit >> 6) & 0x3F) as u8);
                out.push(0x80 | (unit & 0x3F) as u8);
            }
        }
    }
    out.push(0);
    out
}

// SAFETY: Caller guarantees `env` is a valid non-null `JNIEnv*` with no pending exception.
unsafe fn new_jstring(env: JniEnv, s: &str) -> JString {
    let mutf8 = encode_modified_utf8(s);
    // SAFETY: Slot 167 is JNI `NewStringUTF(JNIEnv*, const char*) -> jstring`.
    let f: FnNewStringUtf = unsafe { std::mem::transmute(jni_slot(env, SLOT_NEW_STRING_UTF)) };
    // SAFETY: `mutf8` is valid NUL-terminated Modified UTF-8.
    unsafe { f(env, mutf8.as_ptr() as *const c_char) }
}

// SAFETY: Caller guarantees `env` is valid and `ptr` is null or a valid NUL-terminated UTF-8 C string.
unsafe fn cstr_to_jstring(env: JniEnv, ptr: *const c_char) -> JString {
    if ptr.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Caller guarantees non-null `ptr` is a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    // SAFETY: `env` is valid with no pending exception.
    unsafe { new_jstring(env, &s) }
}

// SAFETY: Caller guarantees `env` is valid and `arr` is a valid non-null `jarray`.
unsafe fn array_len(env: JniEnv, arr: JArray) -> JSize {
    // SAFETY: Slot 171 is JNI `GetArrayLength(JNIEnv*, jarray) -> jsize`.
    let f: FnGetArrayLength = unsafe { std::mem::transmute(jni_slot(env, SLOT_GET_ARRAY_LENGTH)) };
    // SAFETY: `env` and `arr` are valid non-null JNI handles.
    unsafe { f(env, arr) }
}

// SAFETY: Caller guarantees `env` is valid and `arr` is null or a valid `jbyteArray`.
unsafe fn read_utf8_cstring(env: JniEnv, arr: JByteArray) -> Result<Option<CString>, ()> {
    if arr.is_null() {
        return Ok(None);
    }
    // SAFETY: `arr` is a non-null `jbyteArray`.
    let len = unsafe { array_len(env, arr) };
    if len < 0 {
        return Err(());
    }
    let ulen = len as usize;
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(ulen).is_err() {
        return Err(());
    }
    bytes.resize(ulen, 0);
    if len > 0 {
        // SAFETY: Slot 200 is JNI `GetByteArrayRegion(JNIEnv*, jbyteArray, jsize, jsize, jbyte*)`.
        let f: FnGetByteArrayRegion =
            unsafe { std::mem::transmute(jni_slot(env, SLOT_GET_BYTE_ARRAY_REGION)) };
        // SAFETY: `bytes` has capacity and length `ulen == len as usize`.
        unsafe { f(env, arr, 0, len, bytes.as_mut_ptr() as *mut JByte) };
        // SAFETY: Check for any JNI exception raised by `GetByteArrayRegion`.
        if unsafe { exception_check(env) } {
            return Err(());
        }
    }
    if std::str::from_utf8(&bytes).is_err() {
        return Err(());
    }
    CString::new(bytes).map(Some).map_err(|_| ())
}

// SAFETY: Caller guarantees `env` is valid, `arr` is null or a `jobjectArray` of Strings,
// and no JNI exception is pending. Returns `false` if the slot write failed or raised a JNI exception.
unsafe fn set_string_array_slot(
    env: JniEnv,
    arr: JObjectArray,
    index: JSize,
    val: *const c_char,
) -> bool {
    if arr.is_null() {
        return false;
    }
    if val.is_null() {
        return true;
    }
    // SAFETY: `arr` is non-null `jobjectArray`.
    let len = unsafe { array_len(env, arr) };
    if index < 0 || index >= len {
        return false;
    }
    // SAFETY: `val` is a valid NUL-terminated C string.
    let jstr = unsafe { cstr_to_jstring(env, val) };
    // SAFETY: Check for OOM or any pending JNI exception after `NewStringUTF`.
    if jstr.is_null() || unsafe { exception_check(env) } {
        return false;
    }
    // SAFETY: Slot 174 is JNI `SetObjectArrayElement(JNIEnv*, jobjectArray, jsize, jobject)`.
    let f: FnSetObjectArrayElement =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_SET_OBJECT_ARRAY_ELEMENT)) };
    // SAFETY: `index` is verified in `0..len` and `jstr` is a valid local `jstring`.
    unsafe { f(env, arr, index, jstr) };
    // SAFETY: `jstr` is a local reference; JNI allows `DeleteLocalRef` with a pending exception.
    unsafe { delete_local_ref(env, jstr) };
    // SAFETY: Check for `ArrayStoreException` or `ArrayIndexOutOfBoundsException`.
    !unsafe { exception_check(env) }
}

// SAFETY: Caller guarantees `env` is valid and `detail_out` is null or a `jobjectArray` of Strings.
// Safe no-op when a JNI exception is already pending.
unsafe fn write_last_error_to_detail(env: JniEnv, detail_out: JObjectArray) {
    if env.is_null() || detail_out.is_null() {
        return;
    }
    // SAFETY: Never invoke JNI array allocation/mutation while an exception is pending.
    if unsafe { exception_check(env) } {
        return;
    }
    // SAFETY: `siren_last_error` always returns a valid NUL-terminated UTF-8 pointer.
    let ptr = unsafe { siren_last_error() };
    // SAFETY: `ptr` is non-null and valid until the next `siren_*` call on this thread.
    if !ptr.is_null() && unsafe { *ptr } != 0 {
        // SAFETY: `detail_out` is non-null and no exception is pending.
        unsafe {
            let _ = set_string_array_slot(env, detail_out, 0, ptr);
        }
    }
}

// SAFETY: Caller guarantees `env` is valid and `arr` is null or a `jintArray`.
unsafe fn write_int_array(env: JniEnv, arr: JIntArray, vals: &[JInt]) -> bool {
    if arr.is_null() {
        return false;
    }
    // SAFETY: `arr` is non-null `jintArray`.
    let len = unsafe { array_len(env, arr) };
    let Ok(need) = JSize::try_from(vals.len()) else {
        return false;
    };
    if len < need {
        return false;
    }
    // SAFETY: Slot 211 is JNI `SetIntArrayRegion(JNIEnv*, jintArray, jsize, jsize, const jint*)`.
    let f: FnSetIntArrayRegion =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_SET_INT_ARRAY_REGION)) };
    // SAFETY: `vals` has `need` elements and `len >= need`.
    unsafe { f(env, arr, 0, need, vals.as_ptr()) };
    // SAFETY: Check for JNI exception.
    !unsafe { exception_check(env) }
}

// SAFETY: Caller guarantees `env` is valid and `arr` is null or a `jlongArray`.
unsafe fn write_long_array(env: JniEnv, arr: JLongArray, vals: &[JLong]) -> bool {
    if arr.is_null() {
        return false;
    }
    // SAFETY: `arr` is non-null `jlongArray`.
    let len = unsafe { array_len(env, arr) };
    let Ok(need) = JSize::try_from(vals.len()) else {
        return false;
    };
    if len < need {
        return false;
    }
    // SAFETY: Slot 212 is JNI `SetLongArrayRegion(JNIEnv*, jlongArray, jsize, jsize, const jlong*)`.
    let f: FnSetLongArrayRegion =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_SET_LONG_ARRAY_REGION)) };
    // SAFETY: `vals` has `need` elements and `len >= need`.
    unsafe { f(env, arr, 0, need, vals.as_ptr()) };
    // SAFETY: Check for JNI exception.
    !unsafe { exception_check(env) }
}

// SAFETY: Caller guarantees `env` is valid and `arr` is null or a `jfloatArray`.
unsafe fn write_float_array(env: JniEnv, arr: JFloatArray, vals: &[JFloat]) -> bool {
    if arr.is_null() {
        return false;
    }
    // SAFETY: `arr` is non-null `jfloatArray`.
    let len = unsafe { array_len(env, arr) };
    let Ok(need) = JSize::try_from(vals.len()) else {
        return false;
    };
    if len < need {
        return false;
    }
    // SAFETY: Slot 213 is JNI `SetFloatArrayRegion(JNIEnv*, jfloatArray, jsize, jsize, const jfloat*)`.
    let f: FnSetFloatArrayRegion =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_SET_FLOAT_ARRAY_REGION)) };
    // SAFETY: `vals` has `need` elements and `len >= need`.
    unsafe { f(env, arr, 0, need, vals.as_ptr()) };
    // SAFETY: Check for JNI exception.
    !unsafe { exception_check(env) }
}

// SAFETY: Caller guarantees `env` is valid and `arr` is null or a `jdoubleArray`.
unsafe fn write_double_array(env: JniEnv, arr: JDoubleArray, vals: &[JDouble]) -> bool {
    if arr.is_null() {
        return false;
    }
    // SAFETY: `arr` is non-null `jdoubleArray`.
    let len = unsafe { array_len(env, arr) };
    let Ok(need) = JSize::try_from(vals.len()) else {
        return false;
    };
    if len < need {
        return false;
    }
    // SAFETY: Slot 214 is JNI `SetDoubleArrayRegion(JNIEnv*, jdoubleArray, jsize, jsize, const jdouble*)`.
    let f: FnSetDoubleArrayRegion =
        unsafe { std::mem::transmute(jni_slot(env, SLOT_SET_DOUBLE_ARRAY_REGION)) };
    // SAFETY: `vals` has `need` elements and `len >= need`.
    unsafe { f(env, arr, 0, need, vals.as_ptr()) };
    // SAFETY: Check for JNI exception.
    !unsafe { exception_check(env) }
}

#[inline]
fn handle_to_ptr(handle: JLong) -> *mut SirenEngine {
    if handle == 0 {
        ptr::null_mut()
    } else {
        handle as usize as *mut SirenEngine
    }
}

struct SpeakCallbackCtx {
    env: JniEnv,
    callback: JObject,
    method: JMethodId,
    exception_thrown: bool,
}

// SAFETY: Invoked synchronously on the same JNI thread inside `siren_speak` with `user`
// pointing to a live `SpeakCallbackCtx` on the caller's stack.
unsafe extern "C" fn jni_audio_trampoline(chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if chunk.is_null() || user.is_null() {
            return 0;
        }
        // SAFETY: `user` points to the stack-pinned `SpeakCallbackCtx` inside `Java_..._speak`.
        let ctx = unsafe { &mut *(user as *mut SpeakCallbackCtx) };
        if ctx.exception_thrown {
            return 0;
        }
        // SAFETY: `siren_speak` passes a valid non-null `SirenChunk` for the callback's duration.
        let c = unsafe { &*chunk };
        let Ok(count_i32) = JSize::try_from(c.count) else {
            return 0;
        };
        // SAFETY: Slot 178 is JNI `NewShortArray(JNIEnv*, jsize) -> jshortArray`.
        let new_short_arr: FnNewShortArray =
            unsafe { std::mem::transmute(jni_slot(ctx.env, SLOT_NEW_SHORT_ARRAY)) };
        // SAFETY: `ctx.env` is the active JNI thread's environment and `count_i32 >= 0`.
        let pcm_arr = unsafe { new_short_arr(ctx.env, count_i32) };
        if pcm_arr.is_null() {
            // SAFETY: Check if allocation threw `OutOfMemoryError`.
            ctx.exception_thrown = unsafe { exception_check(ctx.env) };
            return 0;
        }
        if count_i32 > 0 && !c.samples.is_null() {
            // SAFETY: Slot 210 is JNI `SetShortArrayRegion(JNIEnv*, jshortArray, jsize, jsize, const jshort*)`.
            let set_short: FnSetShortArrayRegion =
                unsafe { std::mem::transmute(jni_slot(ctx.env, SLOT_SET_SHORT_ARRAY_REGION)) };
            // SAFETY: `c.samples` is valid for `c.count` `i16` values during this callback.
            unsafe { set_short(ctx.env, pcm_arr, 0, count_i32, c.samples) };
            // SAFETY: Check for JNI exception before calling back into Kotlin.
            if unsafe { exception_check(ctx.env) } {
                // SAFETY: Release local `jshortArray` reference before unwinding out.
                unsafe { delete_local_ref(ctx.env, pcm_arr) };
                ctx.exception_thrown = true;
                return 0;
            }
        }
        let text_start = JInt::try_from(c.text_start).unwrap_or(JInt::MAX);
        let text_end = JInt::try_from(c.text_end).unwrap_or(JInt::MAX);
        let args = [
            JValue { l: pcm_arr },
            JValue { i: c.sample_rate },
            JValue { i: text_start },
            JValue { i: text_end },
            JValue { i: c.segment },
            JValue {
                z: if c.segment_end != 0 {
                    JNI_TRUE
                } else {
                    JNI_FALSE
                },
            },
        ];
        // SAFETY: `ctx.method` has signature `([SIIIIZ)Z`, matching `args` exactly.
        let keep_going = unsafe { call_boolean_method_a(ctx.env, ctx.callback, ctx.method, &args) };
        // SAFETY: Always free the per-chunk local `jshortArray` reference immediately so long
        // utterances cannot exhaust the JNI local reference table.
        unsafe { delete_local_ref(ctx.env, pcm_arr) };
        // SAFETY: Check if Kotlin `NativeAudioCallback.onChunk` threw an exception.
        if unsafe { exception_check(ctx.env) } {
            ctx.exception_thrown = true;
            return 0;
        }
        // Draft 6 polarity: return 1 to continue, 0 to stop.
        if keep_going != JNI_FALSE { 1 } else { 0 }
    }));
    res.unwrap_or(0)
}

struct JniLogTarget {
    vm: JavaVm,
    cb_global: JObject,
    method: JMethodId,
}

// SAFETY: `vm`, `cb_global` (a JNI GlobalRef), and `method` (a `jmethodID`) are safe to share
// across JVM threads once attached via `AttachCurrentThread`.
unsafe impl Send for JniLogTarget {}
// SAFETY: All fields of `JniLogTarget` are immutable after construction and only read across threads.
unsafe impl Sync for JniLogTarget {}

impl Drop for JniLogTarget {
    fn drop(&mut self) {
        // SAFETY: `vm` is a valid process-lifetime `JavaVM*` and `cb_global` is owned by this target.
        unsafe { release_global_ref(ptr::null(), self.vm, self.cb_global) };
    }
}

struct JniHwTarget {
    vm: JavaVm,
    cb_global: JObject,
    method: JMethodId,
}

// SAFETY: `vm`, `cb_global` (a JNI GlobalRef), and `method` (a `jmethodID`) are safe to share
// across JVM threads once attached via `AttachCurrentThread`.
unsafe impl Send for JniHwTarget {}
// SAFETY: All fields are immutable after construction and only read across threads.
unsafe impl Sync for JniHwTarget {}

impl Drop for JniHwTarget {
    fn drop(&mut self) {
        // SAFETY: `vm` is a valid process-lifetime `JavaVM*` and `cb_global` is owned by this target.
        unsafe { release_global_ref(ptr::null(), self.vm, self.cb_global) };
    }
}

struct JniHwSlot {
    target: Mutex<Option<Arc<JniHwTarget>>>,
    installed: AtomicBool,
}

static CUSTOM_LOGGER_INSTALLED: AtomicBool = AtomicBool::new(false);
static JNI_LOG_TARGET: Mutex<Option<Arc<JniLogTarget>>> = Mutex::new(None);
static JNI_HW_LISTENERS: Mutex<Option<HashMap<usize, Arc<JniHwSlot>>>> = Mutex::new(None);

// SAFETY: Clones the current `Arc<JniLogTarget>` under a nanosecond lock and drops the lock before
// invoking Java, so re-entrant `setLogger` never deadlocks and targets outlive in-flight calls.
unsafe extern "C" fn jni_log_trampoline(level: i32, line: *const c_char, _user: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if line.is_null() {
            return;
        }
        let target = {
            let slot = JNI_LOG_TARGET.lock().unwrap_or_else(|e| e.into_inner());
            slot.clone()
        };
        let Some(target) = target else {
            return;
        };
        // SAFETY: `target.vm` is a valid process-lifetime `JavaVM*` and `target` keeps `cb_global` alive.
        unsafe {
            with_attached_env(target.vm, |env| {
                if exception_check(env) {
                    return;
                }
                let jstr = cstr_to_jstring(env, line);
                if jstr.is_null() || exception_check(env) {
                    if exception_check(env) {
                        exception_clear(env);
                    }
                    return;
                }
                let args = [JValue { i: level }, JValue { l: jstr }];
                call_void_method_a(env, target.cb_global, target.method, &args);
                if exception_check(env) {
                    exception_clear(env);
                }
                delete_local_ref(env, jstr);
            });
        }
    }));
}

// SAFETY: `user` points to a `JniHwSlot` kept alive by `JNI_HW_LISTENERS` until `unload` removes
// the map entry and finishes `siren_unload` (which joins `EventDispatcher`) before dropping the `Arc`.
unsafe extern "C" fn jni_hardware_trampoline(event: *const SirenHardwareEvent, user: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if event.is_null() || user.is_null() {
            return;
        }
        // SAFETY: `user` points to the live `JniHwSlot` retained across `siren_unload`.
        let slot = unsafe { &*(user as *const JniHwSlot) };
        let target = {
            let guard = slot.target.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        let Some(target) = target else {
            return;
        };
        // SAFETY: `event` is a valid `SirenHardwareEvent` for the duration of this callback.
        let ev = unsafe { &*event };
        // SAFETY: `target.vm` is a valid process-lifetime `JavaVM*` and `target` keeps `cb_global` alive.
        unsafe {
            with_attached_env(target.vm, |env| {
                if exception_check(env) {
                    return;
                }
                let args = [
                    JValue { i: ev.r#type },
                    JValue { i: ev.route },
                    JValue { i: ev.reason },
                    JValue { d: ev.waited_ms },
                    JValue { j: ev.job },
                ];
                call_void_method_a(env, target.cb_global, target.method, &args);
                if exception_check(env) {
                    exception_clear(env);
                }
            });
        }
    }));
}

// SAFETY: Releases a JNI global ref using `env` if valid, otherwise attaching via `vm`.
unsafe fn release_global_ref(env: JniEnv, vm: JavaVm, global_ref: JObject) {
    if global_ref.is_null() {
        return;
    }
    if !env.is_null() {
        // SAFETY: `env` is a valid `JNIEnv*` for the current JVM thread.
        unsafe { delete_global_ref(env, global_ref) };
    } else if !vm.is_null() {
        // SAFETY: `vm` is a valid process-lifetime `JavaVM*`.
        unsafe {
            with_attached_env(vm, |attached| {
                delete_global_ref(attached, global_ref);
            });
        }
    }
}

#[cfg(target_os = "android")]
mod android_log {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::Once;
    use std::sync::atomic::Ordering;

    use crate::log::{install_default_log_sink, siren_log_set};
    use crate::types::SIREN_LOG_WARN;

    use super::CUSTOM_LOGGER_INSTALLED;

    const ANDROID_LOG_INFO: c_int = 4;
    const ANDROID_LOG_WARN: c_int = 5;

    #[link(name = "log")]
    // SAFETY: Android NDK `liblog` exposes `__android_log_write(prio, tag, text)`.
    unsafe extern "C" {
        fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
    }

    // SAFETY: Called by `siren_log_set` with a valid NUL-terminated UTF-8 `line` pointer.
    pub(super) unsafe extern "C" fn android_log_sink_cb(
        level: i32,
        line: *const c_char,
        _user: *mut c_void,
    ) {
        if line.is_null() {
            return;
        }
        let prio = if level >= SIREN_LOG_WARN {
            ANDROID_LOG_WARN
        } else {
            ANDROID_LOG_INFO
        };
        // SAFETY: `c"Siren"` and `line` are valid NUL-terminated C strings during this call.
        unsafe {
            let _ = __android_log_write(prio, c"Siren".as_ptr(), line);
        }
    }

    static DEFAULT_LOG_ONCE: Once = Once::new();

    pub(super) fn install_default_android_log_sink() {
        DEFAULT_LOG_ONCE.call_once(|| {
            if !CUSTOM_LOGGER_INSTALLED.load(Ordering::Acquire) {
                // `android_log_sink_cb` is a static `extern "C"` callback valid for the
                // process lifetime and ignores `user` (NULL).
                let _ = install_default_log_sink(android_log_sink_cb);
            }
        });
    }

    pub(super) fn restore_default_log_sink() {
        // SAFETY: `android_log_sink_cb` is a static `extern "C"` callback valid for the
        // process lifetime and ignores `user` (NULL).
        unsafe {
            siren_log_set(Some(android_log_sink_cb), std::ptr::null_mut());
        }
    }
}

#[cfg(target_os = "android")]
use android_log::{install_default_android_log_sink, restore_default_log_sink};

#[cfg(not(target_os = "android"))]
fn install_default_android_log_sink() {}

#[cfg(not(target_os = "android"))]
fn restore_default_log_sink() {
    // SAFETY: Passing `None` and null clears the log callback and drains in-flight calls.
    unsafe {
        siren_log_set(None, ptr::null_mut());
    }
}

/// # Safety
/// Must only be invoked by the JVM via JNI for `dev.azaeldrm.siren.NativeCore.abiVersion()`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.abiVersion()`.
#[unsafe(no_mangle)]
// SAFETY: Pure constant return through C ABI; no JNI pointer dereferences.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_abiVersion(
    _env: JniEnv,
    _cls: JClass,
) -> JInt {
    // SAFETY: `siren_abi_version` has no pointer preconditions.
    unsafe { siren_abi_version() }
}

/// # Safety
/// `env` must be a valid `JNIEnv*` for the current JVM thread.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.statusName(Int)`.
#[unsafe(no_mangle)]
// SAFETY: Validates `env` and converts static C status name to a Java String; catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_statusName(
    env: JniEnv,
    _cls: JClass,
    status: JInt,
) -> JString {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `siren_status_name` always returns a valid static NUL-terminated ASCII string.
        let ptr = unsafe { siren_status_name(status) };
        // SAFETY: `env` is valid and `ptr` is a static C string.
        unsafe { cstr_to_jstring(env, ptr) }
    }))
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// `env` must be a valid `JNIEnv*` for the current JVM thread.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.lastError()`.
#[unsafe(no_mangle)]
// SAFETY: Validates `env` and converts thread-local `siren_last_error()` to a Java String; catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_lastError(
    env: JniEnv,
    _cls: JClass,
) -> JString {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `siren_last_error` always returns a non-null NUL-terminated UTF-8 pointer.
        let ptr = unsafe { siren_last_error() };
        // SAFETY: `env` is valid and `ptr` stays valid until the next `siren_*` call on this thread.
        unsafe { cstr_to_jstring(env, ptr) }
    }))
    .unwrap_or(ptr::null_mut())
}

/// # Safety
/// `env` must be a valid `JNIEnv*` and `family_utf8` null or a valid `jbyteArray`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.supportsFamily(ByteArray)`.
#[unsafe(no_mangle)]
// SAFETY: Validates `env` and `family_utf8`, delegates to `siren_supports_family`, catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_supportsFamily(
    env: JniEnv,
    _cls: JClass,
    family_utf8: JByteArray,
) -> JBoolean {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null() || family_utf8.is_null() {
            return JNI_FALSE;
        }
        // SAFETY: `env` and `family_utf8` are non-null JNI arguments.
        let Ok(Some(c_family)) = (unsafe { read_utf8_cstring(env, family_utf8) }) else {
            return JNI_FALSE;
        };
        // SAFETY: `c_family` is a valid NUL-terminated UTF-8 string.
        if unsafe { siren_supports_family(c_family.as_ptr()) } != 0 {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// # Safety
/// `env`, `model_dir_utf8`, and `detail_out` must be valid JNI references from the JVM.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.verifyModel(...)`.
#[unsafe(no_mangle)]
// SAFETY: Validates JNI pointers, delegates to `siren_verify_model`, and catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_verifyModel(
    env: JniEnv,
    _cls: JClass,
    model_dir_utf8: JByteArray,
    detail_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null() || model_dir_utf8.is_null() {
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: `env` and `model_dir_utf8` are non-null JNI arguments.
        let Ok(Some(c_dir)) = (unsafe { read_utf8_cstring(env, model_dir_utf8) }) else {
            return SIREN_ERR_INVALID_USE;
        };
        // SAFETY: `c_dir` is a valid NUL-terminated UTF-8 path.
        let st = unsafe { siren_verify_model(c_dir.as_ptr()) };
        if st != SIREN_OK {
            // SAFETY: Copies `siren_last_error()` into `detail_out[0]` if non-null and no exception pending.
            unsafe { write_last_error_to_detail(env, detail_out) };
        }
        st
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `env` must be a valid `JNIEnv*` and `dsp_lib_dir_utf8` null or a valid `jbyteArray`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.probeNpuArch(ByteArray?)`.
#[unsafe(no_mangle)]
// SAFETY: Probes Hexagon NPU generation via `siren_hexagon::probe_npu_arch`; returns 0 if unavailable.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_probeNpuArch(
    env: JniEnv,
    _cls: JClass,
    dsp_lib_dir_utf8: JByteArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        let dir_opt = if env.is_null() || dsp_lib_dir_utf8.is_null() {
            None
        } else {
            // SAFETY: `env` and `dsp_lib_dir_utf8` are non-null JNI arguments.
            match unsafe { read_utf8_cstring(env, dsp_lib_dir_utf8) } {
                Ok(Some(c)) => c.to_str().ok().filter(|s| !s.is_empty()).map(String::from),
                _ => return 0,
            }
        };
        let path_ref = dir_opt.as_deref().map(Path::new);
        siren_hexagon::probe_npu_arch(path_ref).map_or(0, |arch| arch as JInt)
    }))
    .unwrap_or(0)
}

/// # Safety
/// Pure scalar query; safe to invoke from JNI with any `arch` value.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.isSupportedNpuArch(Int)`.
#[unsafe(no_mangle)]
// SAFETY: Pure query against `siren_hexagon::is_supported_dsp_arch`; no pointer dereferences.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_isSupportedNpuArch(
    _env: JniEnv,
    _cls: JClass,
    arch: JInt,
) -> JBoolean {
    if u32::try_from(arch).is_ok_and(siren_hexagon::is_supported_dsp_arch) {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// # Safety
/// Pure capability probe; safe to invoke from JNI.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.probeGpu()`.
#[unsafe(no_mangle)]
// SAFETY: Delegates to `siren_vulkan::probe_gpu()` and catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_probeGpu(
    _env: JniEnv,
    _cls: JClass,
) -> JBoolean {
    catch_unwind(AssertUnwindSafe(|| {
        if siren_vulkan::probe_gpu() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// # Safety
/// `env` must be a valid `JNIEnv*` and `callback` null or a valid `NativeLogCallback` reference.
// SAFETY: Swaps an `Arc<JniLogTarget>` outside `siren_log_set`; targets self-delete their global
// ref on drop after all in-flight `onLog` clones exit.
#[unsafe(no_mangle)]
// SAFETY: Manages `Arc<JniLogTarget>` without holding any lock across `siren_log_set` or Java calls.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_setLogger(
    env: JniEnv,
    _cls: JClass,
    callback: JObject,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if callback.is_null() {
            let old = {
                let mut slot = JNI_LOG_TARGET.lock().unwrap_or_else(|e| e.into_inner());
                CUSTOM_LOGGER_INSTALLED.store(false, Ordering::Release);
                slot.take()
            };
            restore_default_log_sink();
            drop(old);
            return;
        }
        if env.is_null() {
            return;
        }
        // SAFETY: `env` is non-null; capture process `JavaVM*` without exporting `JNI_OnLoad`.
        let Some(vm) = (unsafe { get_java_vm(env) }) else {
            return;
        };
        // SAFETY: `callback` is a non-null `NativeLogCallback`.
        let cb_cls = unsafe { get_object_class(env, callback) };
        if cb_cls.is_null() {
            return;
        }
        // SAFETY: Look up `NativeLogCallback.onLog(ILjava/lang/String;)V`.
        let cb_mid = unsafe { get_method_id(env, cb_cls, c"onLog", c"(ILjava/lang/String;)V") };
        // SAFETY: Release temporary class ref immediately.
        unsafe { delete_local_ref(env, cb_cls) };
        // SAFETY: Clear any lookup exception and keep the previous logger intact on failure.
        if cb_mid.is_null() || unsafe { exception_check(env) } {
            // SAFETY: Clear pending JNI exception if any.
            if unsafe { exception_check(env) } {
                // SAFETY: `env` is valid.
                unsafe { exception_clear(env) };
            }
            return;
        }
        // SAFETY: Promote `callback` to a global ref so engine threads can invoke it.
        let global_cb = unsafe { new_global_ref(env, callback) };
        // SAFETY: Check for OOM exception.
        if global_cb.is_null() || unsafe { exception_check(env) } {
            return;
        }
        let new_target = Arc::new(JniLogTarget {
            vm,
            cb_global: global_cb,
            method: cb_mid,
        });
        let old = {
            let mut slot = JNI_LOG_TARGET.lock().unwrap_or_else(|e| e.into_inner());
            CUSTOM_LOGGER_INSTALLED.store(true, Ordering::Release);
            slot.replace(new_target)
        };
        // SAFETY: `jni_log_trampoline` ignores `user` and clones `Arc<JniLogTarget>` under its
        // nanosecond lock, so calling `siren_log_set` without holding `JNI_LOG_TARGET` is race-
        // and deadlock-free.
        unsafe { siren_log_set(Some(jni_log_trampoline), ptr::null_mut()) };
        drop(old);
    }));
}

/// # Safety
/// `env` and all non-null array arguments must be valid JNI references for the current thread.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.load(...)`.
#[unsafe(no_mangle)]
// SAFETY: Validates all JNI handles, initializes `SirenOptions`, delegates to `siren_load`, catches panics.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_load(
    env: JniEnv,
    _cls: JClass,
    model_dir_utf8: JByteArray,
    route: JInt,
    threads: JInt,
    low_priority: JBoolean,
    npu_wait_ms: JInt,
    dsp_lib_dir_utf8: JByteArray,
    pipeline_cache_dir_utf8: JByteArray,
    skip_routes: JInt,
    handle_out: JLongArray,
    detail_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        install_default_android_log_sink();
        if env.is_null() || model_dir_utf8.is_null() || handle_out.is_null() {
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: `env` and `model_dir_utf8` are non-null JNI arguments.
        let Ok(Some(c_model_dir)) = (unsafe { read_utf8_cstring(env, model_dir_utf8) }) else {
            return SIREN_ERR_INVALID_USE;
        };
        // SAFETY: `dsp_lib_dir_utf8` is null or a valid `jbyteArray`.
        let Ok(c_dsp_dir) = (unsafe { read_utf8_cstring(env, dsp_lib_dir_utf8) }) else {
            return SIREN_ERR_INVALID_USE;
        };
        // SAFETY: `pipeline_cache_dir_utf8` is null or a valid `jbyteArray`.
        let Ok(c_cache_dir) = (unsafe { read_utf8_cstring(env, pipeline_cache_dir_utf8) }) else {
            return SIREN_ERR_INVALID_USE;
        };

        let mut params = SirenOptions::default();
        // SAFETY: `params` is valid stack storage of `size_of::<SirenOptions>()` bytes.
        unsafe { siren_options_init(&mut params, size_of::<SirenOptions>()) };
        params.model_dir = c_model_dir.as_ptr();
        params.route = route;
        params.threads = threads;
        params.low_priority = i32::from(low_priority != JNI_FALSE);
        params.npu_wait_ms = npu_wait_ms;
        params.dsp_lib_dir = c_dsp_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        params.pipeline_cache_dir = c_cache_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        params.skip_routes = skip_routes;

        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: `params` and `engine` are valid stack variables; all string pointers inside
        // `params` remain alive for the duration of `siren_load`.
        let st = unsafe { siren_load(&params, &mut engine) };
        if st != SIREN_OK {
            // SAFETY: Copies `siren_last_error()` into `detail_out[0]` if non-null.
            unsafe { write_last_error_to_detail(env, detail_out) };
            return st;
        }
        if !engine.is_null() {
            let handle = engine as usize as JLong;
            // SAFETY: Writes the opaque engine pointer to `handle_out[0]`.
            if !unsafe { write_long_array(env, handle_out, &[handle]) } {
                // SAFETY: Roll back the loaded engine handle so it never leaks if `handle_out` was invalid.
                unsafe { siren_unload(engine) };
                return SIREN_ERR_INVALID_USE;
            }
        }
        st
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `handle` must be 0 or a live handle returned by `NativeCore.load`, unloaded at most once after all calls drain.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.unload(Long)`.
#[unsafe(no_mangle)]
// SAFETY: Kotlin guarantees `handle` is 0 or a live handle unloaded at most once after all calls drain.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_unload(
    _env: JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        if !ptr.is_null() {
            // Remove the listener slot BEFORE `siren_unload` frees `Box<SirenEngine>` so a
            // concurrent `load()` that reuses this pointer address gets a fresh map entry (no ABA).
            let removed_slot = {
                let mut map = JNI_HW_LISTENERS.lock().unwrap_or_else(|e| e.into_inner());
                map.as_mut().and_then(|m| m.remove(&(ptr as usize)))
            };
            // SAFETY: Caller guarantees `ptr` came from `load` and is unloaded exactly once.
            // `siren_unload` drains and joins `EventDispatcher` before returning, so
            // `jni_hardware_trampoline` can never touch `removed_slot` afterward.
            unsafe { siren_unload(ptr) };
            drop(removed_slot);
        }
    }));
}

/// # Safety
/// `handle` must be 0 or a live handle returned by `NativeCore.load`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.activeRoute(Long)`.
#[unsafe(no_mangle)]
// SAFETY: Null/0 handle returns `SIREN_ROUTE_AUTO`; valid live handle delegates to `siren_active_route`.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_activeRoute(
    _env: JniEnv,
    _cls: JClass,
    handle: JLong,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        // SAFETY: `siren_active_route` handles null safely and reads atomics from live handles.
        unsafe { siren_active_route(ptr) }
    }))
    .unwrap_or(SIREN_ROUTE_AUTO)
}

/// # Safety
/// `handle` must be 0 or a live handle returned by `NativeCore.load`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.isHardwareYielded(Long)`.
#[unsafe(no_mangle)]
// SAFETY: Null/0 handle returns `JNI_FALSE`; valid handle delegates to `siren_is_hardware_yielded`.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_isHardwareYielded(
    _env: JniEnv,
    _cls: JClass,
    handle: JLong,
) -> JBoolean {
    catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        // SAFETY: `siren_is_hardware_yielded` handles null safely.
        if unsafe { siren_is_hardware_yielded(ptr) } != 0 {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// # Safety
/// `env` and array arguments must be valid JNI references and `handle` a live engine pointer.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.getModelInfo(...)`.
#[unsafe(no_mangle)]
// SAFETY: Validates JNI arrays and handle, copies `SirenModelInfo` fields to Java arrays, catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_getModelInfo(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    strings_out: JObjectArray,
    ints_out: JIntArray,
    floats_out: JFloatArray,
    longs_out: JLongArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null()
            || strings_out.is_null()
            || ints_out.is_null()
            || floats_out.is_null()
            || longs_out.is_null()
        {
            return SIREN_ERR_INVALID_USE;
        }
        let ptr = handle_to_ptr(handle);
        if ptr.is_null() {
            return SIREN_ERR_INVALID_USE;
        }
        let mut info = SirenModelInfo::default();
        // SAFETY: `ptr` is a live engine handle and `info` has full `struct_size`.
        let st = unsafe { siren_get_model_info(ptr, &mut info) };
        if st != SIREN_OK {
            return st;
        }
        // SAFETY: Output arrays are verified non-null and length-checked before writes.
        unsafe {
            if array_len(env, strings_out) < 5 {
                return SIREN_ERR_INVALID_USE;
            }
            for (idx, val) in [
                info.id,
                info.name,
                info.family,
                info.license,
                info.default_voice,
            ]
            .into_iter()
            .enumerate()
            {
                if !set_string_array_slot(env, strings_out, idx as JSize, val) {
                    return if exception_check(env) {
                        SIREN_ERR_INTERNAL
                    } else {
                        SIREN_ERR_INVALID_USE
                    };
                }
            }
            if !write_int_array(env, ints_out, &[info.sample_rate, info.voices]) {
                return if exception_check(env) {
                    SIREN_ERR_INTERNAL
                } else {
                    SIREN_ERR_INVALID_USE
                };
            }
            if !write_float_array(env, floats_out, &[info.min_speed, info.max_speed]) {
                return if exception_check(env) {
                    SIREN_ERR_INTERNAL
                } else {
                    SIREN_ERR_INVALID_USE
                };
            }
            if !write_long_array(env, longs_out, &[info.memory_bytes]) {
                return if exception_check(env) {
                    SIREN_ERR_INTERNAL
                } else {
                    SIREN_ERR_INVALID_USE
                };
            }
        }
        SIREN_OK
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `env` and `strings_out` must be valid JNI references and `handle` a live engine pointer.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.voiceAt(...)`.
#[unsafe(no_mangle)]
// SAFETY: Validates JNI arguments, copies `SirenVoice` strings to `strings_out[0..3]`, catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_voiceAt(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    index: JInt,
    strings_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null() || strings_out.is_null() {
            return SIREN_ERR_INVALID_USE;
        }
        let ptr = handle_to_ptr(handle);
        if ptr.is_null() {
            return SIREN_ERR_INVALID_USE;
        }
        let mut voice = SirenVoice::default();
        // SAFETY: `ptr` is a live engine handle and `voice` has full `struct_size`.
        let st = unsafe { siren_voice_at(ptr, index, &mut voice) };
        if st != SIREN_OK {
            return st;
        }
        // SAFETY: `strings_out` is verified non-null and length-checked before writes.
        unsafe {
            if array_len(env, strings_out) < 3 {
                return SIREN_ERR_INVALID_USE;
            }
            for (idx, val) in [voice.id, voice.name, voice.language]
                .into_iter()
                .enumerate()
            {
                if !set_string_array_slot(env, strings_out, idx as JSize, val) {
                    return if exception_check(env) {
                        SIREN_ERR_INTERNAL
                    } else {
                        SIREN_ERR_INVALID_USE
                    };
                }
            }
        }
        SIREN_OK
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `env`, `callback` (nullable), and output arrays must be valid JNI references and `handle` a live engine pointer.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.speak(...)`.
#[unsafe(no_mangle)]
// SAFETY: Validates JNI handles, bridges optional audio callback synchronously on this thread, catches panics.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_speak(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    text_utf8: JByteArray,
    voice_utf8: JByteArray,
    speed: JFloat,
    job: JLong,
    route: JInt,
    pronunciation_rules: JBoolean,
    callback: JObject,
    ints_out: JIntArray,
    longs_out: JLongArray,
    doubles_out: JDoubleArray,
    detail_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        if env.is_null()
            || text_utf8.is_null()
            || ints_out.is_null()
            || longs_out.is_null()
            || doubles_out.is_null()
        {
            return SIREN_ERR_INVALID_USE;
        }
        let ptr = handle_to_ptr(handle);
        if ptr.is_null() {
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: `env` and `text_utf8` are non-null JNI arguments.
        let Ok(Some(c_text)) = (unsafe { read_utf8_cstring(env, text_utf8) }) else {
            return SIREN_ERR_INVALID_USE;
        };
        // SAFETY: `voice_utf8` is null or a valid `jbyteArray`.
        let Ok(c_voice) = (unsafe { read_utf8_cstring(env, voice_utf8) }) else {
            return SIREN_ERR_INVALID_USE;
        };

        let mut ctx_opt = if !callback.is_null() {
            // SAFETY: `callback` is a non-null `NativeAudioCallback` instance on this thread.
            let cb_cls = unsafe { get_object_class(env, callback) };
            if cb_cls.is_null() {
                return SIREN_ERR_INVALID_USE;
            }
            // SAFETY: Look up `NativeAudioCallback.onChunk([SIIIIZ)Z` on `cb_cls`.
            let cb_mid = unsafe { get_method_id(env, cb_cls, c"onChunk", c"([SIIIIZ)Z") };
            // SAFETY: Release temporary class reference immediately; `cb_mid` stays valid while `cb_cls` is loaded.
            unsafe { delete_local_ref(env, cb_cls) };
            // SAFETY: Check for `NoSuchMethodError` or null method ID.
            if cb_mid.is_null() || unsafe { exception_check(env) } {
                return SIREN_ERR_INVALID_USE;
            }
            Some(SpeakCallbackCtx {
                env,
                callback,
                method: cb_mid,
                exception_thrown: false,
            })
        } else {
            None
        };

        let mut params = SirenSpeakParams::default();
        // SAFETY: `params` is valid stack storage of `size_of::<SirenSpeakParams>()` bytes.
        unsafe { siren_speak_params_init(&mut params, size_of::<SirenSpeakParams>()) };
        params.text = c_text.as_ptr();
        params.voice = c_voice.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        params.speed = speed;
        params.job = job;
        params.route = route;
        if pronunciation_rules == JNI_FALSE {
            params.flags = SIREN_SPEAK_NO_PRONUNCIATION_RULES;
        }
        if let Some(ctx) = ctx_opt.as_mut() {
            params.on_audio = Some(jni_audio_trampoline);
            params.user = (ctx as *mut SpeakCallbackCtx).cast::<c_void>();
        }

        let mut result = SirenResult::default();
        // SAFETY: `ptr` is a live engine handle; `params`, `ctx_opt`, `c_text`, `c_voice`, and `result`
        // all live on this stack frame for the entire synchronous duration of `siren_speak`.
        let st = unsafe { siren_speak(ptr, &params, &mut result) };

        if ctx_opt.as_ref().is_some_and(|c| c.exception_thrown) {
            // Do not call JNI array setters while a Java exception is pending; JVM will rethrow it.
            return SIREN_ERR_CANCELLED;
        }

        let text_done_i64 = JLong::try_from(result.text_done).unwrap_or(JLong::MAX);
        // SAFETY: Output arrays are non-null and length-checked inside `write_*_array`.
        unsafe {
            if !write_int_array(
                env,
                ints_out,
                &[
                    result.route,
                    result.fell_back,
                    result.fallback_reason,
                    result.stopped,
                    result.fallbacks,
                    result.unknown_symbols,
                ],
            ) {
                return if exception_check(env) {
                    SIREN_ERR_INTERNAL
                } else {
                    SIREN_ERR_INVALID_USE
                };
            }
            if !write_long_array(env, longs_out, &[result.job, text_done_i64, result.samples]) {
                return if exception_check(env) {
                    SIREN_ERR_INTERNAL
                } else {
                    SIREN_ERR_INVALID_USE
                };
            }
            if !write_double_array(
                env,
                doubles_out,
                &[
                    result.hardware_wait_ms,
                    result.first_output_ms,
                    result.total_ms,
                    result.cpu_ms,
                ],
            ) {
                return if exception_check(env) {
                    SIREN_ERR_INTERNAL
                } else {
                    SIREN_ERR_INVALID_USE
                };
            }
            if st != SIREN_OK {
                write_last_error_to_detail(env, detail_out);
            }
        }
        st
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `env` and `detail_out` (nullable) must be valid JNI references and `handle` a live engine pointer.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.prepare(...)`.
#[unsafe(no_mangle)]
// SAFETY: Validates engine pointer, delegates to `siren_prepare`, and copies error detail if failed.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_prepare(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    route: JInt,
    detail_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        // SAFETY: `siren_prepare` handles null safely and validates `route`.
        let st = unsafe { siren_prepare(ptr, route) };
        if st != SIREN_OK {
            // SAFETY: Copies `siren_last_error()` into `detail_out[0]` if non-null and no exception pending.
            unsafe { write_last_error_to_detail(env, detail_out) };
        }
        st
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `handle` must be 0 or a live handle returned by `NativeCore.load`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.memoryBytes(Long, Int)`.
#[unsafe(no_mangle)]
// SAFETY: Null handle returns `0`; valid handle delegates to `siren_memory_bytes`.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_memoryBytes(
    _env: JniEnv,
    _cls: JClass,
    handle: JLong,
    route: JInt,
) -> JLong {
    catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        // SAFETY: `siren_memory_bytes` handles null safely and validates `route`.
        unsafe { siren_memory_bytes(ptr, route) }
    }))
    .unwrap_or(0)
}

/// # Safety
/// `handle` must be 0 or a live handle returned by `NativeCore.load`.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.cancel(Long, Long)`.
#[unsafe(no_mangle)]
// SAFETY: Null/0 handle is a no-op; live handle delegates to thread-safe `siren_cancel`.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_cancel(
    _env: JniEnv,
    _cls: JClass,
    handle: JLong,
    job: JLong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        if !ptr.is_null() {
            // SAFETY: `ptr` is a live engine handle protected by Kotlin's active-call refcount.
            unsafe { siren_cancel(ptr, job) };
        }
    }));
}

/// # Safety
/// `env` and `detail_out` (nullable) must be valid JNI references and `handle` a live engine pointer.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.yieldHardware(...)`.
#[unsafe(no_mangle)]
// SAFETY: Live handle delegates to thread-safe `siren_yield`; copies detail on non-OK; catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_yieldHardware(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    timeout_ms: JInt,
    detail_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        // SAFETY: `siren_yield` handles null safely and delegates to thread-safe `Engine::yield_hardware_detailed`.
        let st = unsafe { siren_yield(ptr, timeout_ms) };
        if st != SIREN_OK {
            // SAFETY: Copies `siren_last_error()` into `detail_out[0]` if non-null and no exception pending.
            unsafe { write_last_error_to_detail(env, detail_out) };
        }
        st
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `env` and `detail_out` (nullable) must be valid JNI references and `handle` a live engine pointer.
// SAFETY: Exported JNI entry point for `dev.azaeldrm.siren.NativeCore.resumeHardware(...)`.
#[unsafe(no_mangle)]
// SAFETY: Live handle delegates to thread-safe `siren_resume`; copies detail on non-OK; catches panics.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_resumeHardware(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    detail_out: JObjectArray,
) -> JInt {
    catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        // SAFETY: `siren_resume` handles null safely and delegates to thread-safe `Engine::resume_hardware`.
        let st = unsafe { siren_resume(ptr) };
        if st != SIREN_OK {
            // SAFETY: Copies `siren_last_error()` into `detail_out[0]` if non-null and no exception pending.
            unsafe { write_last_error_to_detail(env, detail_out) };
        }
        st
    }))
    .unwrap_or(SIREN_ERR_INTERNAL)
}

/// # Safety
/// `env` must be a valid `JNIEnv*`, `handle` 0 or a live handle, and `callback` null or a valid
/// `NativeHardwareCallback` instance.
// SAFETY: Uses a stable per-engine `Arc<JniHwSlot>` and swaps `Arc<JniHwTarget>` under a tiny
// leaf lock so re-entrant `setHardwareListener` never deadlocks and targets outlive in-flight calls.
#[unsafe(no_mangle)]
// SAFETY: Installs `jni_hardware_trampoline` once per engine pointing to its stable `JniHwSlot`.
pub unsafe extern "C" fn Java_dev_azaeldrm_siren_NativeCore_setHardwareListener(
    env: JniEnv,
    _cls: JClass,
    handle: JLong,
    callback: JObject,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let ptr = handle_to_ptr(handle);
        if ptr.is_null() {
            return;
        }
        let key = ptr as usize;
        if callback.is_null() {
            let slot = {
                let map = JNI_HW_LISTENERS.lock().unwrap_or_else(|e| e.into_inner());
                map.as_ref().and_then(|m| m.get(&key).cloned())
            };
            if let Some(slot) = slot {
                let old = {
                    let mut guard = slot.target.lock().unwrap_or_else(|e| e.into_inner());
                    guard.take()
                };
                drop(old);
            }
            return;
        }
        if env.is_null() {
            return;
        }
        // SAFETY: `env` is non-null; capture process `JavaVM*`.
        let Some(vm) = (unsafe { get_java_vm(env) }) else {
            return;
        };
        // SAFETY: `callback` is a non-null `NativeHardwareCallback`.
        let cb_cls = unsafe { get_object_class(env, callback) };
        if cb_cls.is_null() {
            return;
        }
        // SAFETY: Look up `NativeHardwareCallback.onEvent(IIIDJ)V`.
        let cb_mid = unsafe { get_method_id(env, cb_cls, c"onEvent", c"(IIIDJ)V") };
        // SAFETY: Release temporary class ref immediately.
        unsafe { delete_local_ref(env, cb_cls) };
        // SAFETY: Clear lookup exception and keep the previous listener intact on failure.
        if cb_mid.is_null() || unsafe { exception_check(env) } {
            // SAFETY: Clear pending JNI exception if any.
            if unsafe { exception_check(env) } {
                // SAFETY: `env` is valid.
                unsafe { exception_clear(env) };
            }
            return;
        }
        // SAFETY: Promote `callback` to a global ref so `siren-events` thread can invoke it.
        let global_cb = unsafe { new_global_ref(env, callback) };
        // SAFETY: Check for OOM exception.
        if global_cb.is_null() || unsafe { exception_check(env) } {
            return;
        }
        let new_target = Arc::new(JniHwTarget {
            vm,
            cb_global: global_cb,
            method: cb_mid,
        });
        let slot = {
            let mut map = JNI_HW_LISTENERS.lock().unwrap_or_else(|e| e.into_inner());
            let entries = map.get_or_insert_with(HashMap::new);
            Arc::clone(entries.entry(key).or_insert_with(|| {
                Arc::new(JniHwSlot {
                    target: Mutex::new(None),
                    installed: AtomicBool::new(false),
                })
            }))
        };
        let old = {
            let mut guard = slot.target.lock().unwrap_or_else(|e| e.into_inner());
            guard.replace(new_target)
        };
        if !slot.installed.swap(true, Ordering::AcqRel) {
            let user_ptr = (Arc::as_ptr(&slot) as *mut JniHwSlot).cast::<c_void>();
            // SAFETY: `slot` remains alive in `JNI_HW_LISTENERS` until `unload` removes it and
            // completes `siren_unload` (which joins `EventDispatcher`) before dropping the `Arc`.
            unsafe { siren_hardware_listener_set(ptr, Some(jni_hardware_trampoline), user_ptr) };
        }
        drop(old);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modified_utf8_encodes_ascii_nul_bmp_and_emoji() {
        assert_eq!(encode_modified_utf8("abc"), b"abc\0");
        assert_eq!(encode_modified_utf8("a\0b"), &[b'a', 0xC0, 0x80, b'b', 0]);
        // U+00E9 ('é') -> 0xC3 0xA9
        assert_eq!(encode_modified_utf8("é"), &[0xC3, 0xA9, 0]);
        // U+1F600 ('😀') -> high surrogate 0xD83D (ED A0 BD), low surrogate 0xDE00 (ED B8 80)
        assert_eq!(
            encode_modified_utf8("😀"),
            &[0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80, 0]
        );
    }
}
