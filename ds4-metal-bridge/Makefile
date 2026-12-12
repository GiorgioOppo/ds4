SWIFTC = xcrun swiftc
FLAGS = -O -warnings-as-errors -module-cache-path .build/modules

.PHONY: all reference
all: .build/ds4-metal-host

.build/ds4-metal-host: MetalCompute.swift main.swift Makefile
	@mkdir -p .build
	$(SWIFTC) $(FLAGS) MetalCompute.swift main.swift -o $@

.build/metal-ref: MetalCompute.swift tests/MetalReference/main.swift Makefile
	@mkdir -p .build
	$(SWIFTC) $(FLAGS) MetalCompute.swift tests/MetalReference/main.swift -o $@

reference: .build/metal-ref
	./.build/metal-ref
