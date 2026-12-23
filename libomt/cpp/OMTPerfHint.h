/**
 * OMTPerfHint.h - one Android performance hint session for the threads that encode a frame.
 *
 * Without a hint the scheduler sees a burst of short tasks on several threads every frame and has
 * no idea they belong together or that they have a deadline, so it may leave them on small cores or
 * at a low clock. APerformanceHint (Android 13, API 33) lets us name those threads, say how long
 * the work may take, and report how long it really took after each frame; the system then picks the
 * cores and clocks that meet the target with the least power.
 *
 * minSdk is 21, so the API is looked up at run time in libandroid.so. On older devices, on devices
 * without hint support, and on host builds every call is a no-op.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace omt {

class PerfHintSession {
public:
    PerfHintSession() = default;
    ~PerfHintSession() { close(); }
    PerfHintSession(const PerfHintSession&) = delete;
    PerfHintSession& operator=(const PerfHintSession&) = delete;

    /// True when this device offers performance hint sessions.
    static bool available() { return api().manager != nullptr; }

    /// Kernel id of the calling thread, 0 where there is none to give.
    static int32_t currentThreadId() {
#if defined(__ANDROID__)
        return static_cast<int32_t>(syscall(SYS_gettid));
#else
        return 0;
#endif
    }

    /// Opens a session for these threads. Any open session is closed first. False if refused.
    bool open(const int32_t* tids, size_t count, int64_t targetNs) {
        close();
        const Api& a = api();
        if (!a.manager || !tids || count == 0 || targetNs <= 0) return false;
        session_ = a.createSession(a.manager, tids, count, targetNs);
        return session_ != nullptr;
    }

    /// Reports how long one frame's work took.
    void report(int64_t actualNs) {
        if (session_ && actualNs > 0) api().reportActual(session_, actualNs);
    }

    void close() {
        if (session_) {
            api().closeSession(session_);
            session_ = nullptr;
        }
    }

    bool active() const { return session_ != nullptr; }

private:
    using GetManagerFn = void* (*)();
    using CreateSessionFn = void* (*)(void*, const int32_t*, size_t, int64_t);
    using ReportActualFn = int (*)(void*, int64_t);
    using CloseSessionFn = void (*)(void*);

    struct Api {
        void* manager = nullptr;   // null means: no hint support, every call is a no-op
        CreateSessionFn createSession = nullptr;
        ReportActualFn reportActual = nullptr;
        CloseSessionFn closeSession = nullptr;
    };

    static Api load() {
        Api a;
#if defined(__ANDROID__)
        // libandroid.so is already loaded by every app process; this only takes a reference.
        void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return a;
        auto getManager = reinterpret_cast<GetManagerFn>(dlsym(lib, "APerformanceHint_getManager"));
        a.createSession = reinterpret_cast<CreateSessionFn>(dlsym(lib, "APerformanceHint_createSession"));
        a.reportActual = reinterpret_cast<ReportActualFn>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
        a.closeSession = reinterpret_cast<CloseSessionFn>(dlsym(lib, "APerformanceHint_closeSession"));
        if (getManager && a.createSession && a.reportActual && a.closeSession) a.manager = getManager();
#endif
        return a;
    }

    static const Api& api() {
        static const Api a = load();
        return a;
    }

    void* session_ = nullptr;
};

} // namespace omt
