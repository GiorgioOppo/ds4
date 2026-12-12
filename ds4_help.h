#ifndef DS4_HELP_H
#define DS4_HELP_H

#include "ds4.h"
#include <stdio.h>
#include <string.h>

/* CPU builds share ds4_help.o with graph builds. Keep the backend selection
 * in the frontend translation unit so it sees the correct build flags. */
static inline ds4_backend default_backend(void) {
#ifdef DS4_OPENGL
    return DS4_BACKEND_OPENGL;
#elif defined(DS4_NO_GPU)
    return DS4_BACKEND_CPU;
#elif defined(__APPLE__)
    return DS4_BACKEND_METAL;
#else
    return DS4_BACKEND_CUDA;
#endif
}

#ifdef DS4_OPENGL
#define DS4_BACKEND_NAMES "opengl, cpu"
#elif defined(DS4_ROCM_BUILD)
#define DS4_BACKEND_NAMES "metal, rocm, cpu"
#else
#define DS4_BACKEND_NAMES "metal, cuda, cpu"
#endif

static inline bool ds4_parse_backend_name(const char *name, ds4_backend *backend) {
    if (!strcmp(name, "cpu")) *backend = DS4_BACKEND_CPU;
#ifdef DS4_OPENGL
    else if (!strcmp(name, "opengl")) *backend = DS4_BACKEND_OPENGL;
#else
    else if (!strcmp(name, "metal")) *backend = DS4_BACKEND_METAL;
#ifdef DS4_ROCM_BUILD
    else if (!strcmp(name, "rocm")) *backend = DS4_BACKEND_CUDA;
#else
    else if (!strcmp(name, "cuda")) *backend = DS4_BACKEND_CUDA;
#endif
#endif
    else return false;
    return true;
}

static inline bool ds4_parse_backend_switch(const char *arg, ds4_backend *backend) {
    return !strncmp(arg, "--", 2) && ds4_parse_backend_name(arg + 2, backend);
}

typedef enum {
    DS4_HELP_DS4,
    DS4_HELP_SERVER,
    DS4_HELP_AGENT,
    DS4_HELP_BENCH,
    DS4_HELP_EVAL,
} ds4_help_tool;

void ds4_help_print(FILE *fp, ds4_help_tool tool, const char *topic);

#endif
