# make -f /guest/Makefile DS4_SRC=/src in a writable build directory
guest := $(dir $(lastword $(MAKEFILE_LIST)))
DS4_SRC ?= /src
CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -Werror

libds4metal.so: $(guest)bridge.c shader-allowlist.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -I. -fPIC -shared -o $@ $< \
		$(LDFLAGS) -Wl,-z,defs -Wl,-z,relro,-z,now -lEGL -lGL -ldl -pthread

# Always verify the source, including when a different checkout is mounted.
.PHONY: check-shaders
shader-allowlist.h: check-shaders
	sh $(guest)shaders.sh "$(DS4_SRC)/ds4_opengl.c" > $@.tmp
	mv $@.tmp $@
