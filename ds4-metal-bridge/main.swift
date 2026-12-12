import Darwin
import Foundation

// DS4 projection protocol v1. One sequential connection per OpenGL context.
// This endpoint accepts only numeric tensors, never paths, GPU code or host addresses.
private let magic: UInt32 = 0x314d5344
private let tileLimit = 64 << 20
private let cacheMiB = Int(ProcessInfo.processInfo.environment["DS4_METAL_CACHE_MIB"] ?? "1024") ?? -1
private struct ProtocolError: Error, CustomStringConvertible {
    var description: String
    init(_ text: String) { description = text }
}

private func log(_ text: String) {
    FileHandle.standardError.write(Data(("ds4-host: " + text + "\n").utf8))
}
private func sysError(_ op: String) -> ProtocolError {
    ProtocolError("\(op): \(String(cString: strerror(errno)))")
}

private func receive(_ fd: Int32, _ size: Int) throws -> Data {
    if size == 0 { return Data() }
    var data = Data(count: size)
    try data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
        guard let address = bytes.baseAddress else { throw ProtocolError("Allocation failed") }
        var offset = 0
        while offset < size {
            let count = recv(fd, address.advanced(by: offset), size - offset, 0)
            if count == -1 && errno == EINTR { continue }
            if count < 0 { throw sysError("recv") }
            if count == 0 { throw ProtocolError("Incomplete frame") }
            offset += count
        }
    }
    return data
}

private func sendAll(_ fd: Int32, _ data: Data) throws {
    try data.withUnsafeBytes { bytes in
        guard let address = bytes.baseAddress else { return }
        var offset = 0
        while offset < bytes.count {
            let count = Darwin.send(fd, address.advanced(by: offset), bytes.count - offset, 0)
            if count == -1 && errno == EINTR { continue }
            if count <= 0 { throw sysError("send") }
            offset += count
        }
    }
}

private func reply(_ fd: Int32, status: UInt32, data: Data) throws {
    let words = [magic, status, UInt32(data.count)].map { $0.littleEndian }
    try sendAll(fd, words.withUnsafeBytes { Data($0) })
    try sendAll(fd, data)
}

private final class Context {
    private var cache = [UInt32: MetalCompute.WeightTile]()
    private var cachedBytes = 0
    private var q8 = 0, bf16 = 0, hits = 0
    private let metal: MetalCompute
    init(_ metal: MetalCompute) { self.metal = metal }

    func project(_ fd: Int32) throws -> Data {
        let header = try receive(fd, 48)
        let h = header.withUnsafeBytes { bytes in
            (0..<12).map { UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        }
        let kind = h[1], key = h[11]
        let nw = Int(h[8]), nx = Int(h[9]), ns = Int(h[10])
        guard h[0] == magic, MetalCompute.validGrid(kind: kind, rows: h[2], tokens: h[3]),
              nw <= tileLimit, (1...tileLimit).contains(nx), ns <= tileLimit
        else { throw ProtocolError("Bad header or excessive payload") }
        let weights: MetalCompute.WeightTile
        if nw == 0 {
            guard key != 0, let stored = cache[key] else { throw ProtocolError("Unknown cache key") }
            weights = stored
            hits += 1
        } else {
            if key != 0 {
                guard cache.count < 1024, cache[key] == nil, cachedBytes + nw <= (cacheMiB << 20) else {
                    throw ProtocolError("Invalid cache entry or \(cacheMiB) MiB cache budget exceeded")
                }
            }
            weights = try metal.prepareWeights(receive(fd, nw))
        }
        let x = try receive(fd, nx)
        let scales = try receive(fd, ns)
        let result = try metal.project(kind: kind, rows: h[2], tokens: h[3], params: Array(h[4...7]),
                                       weights: weights, inputs: x, scales: scales)
        if key != 0 && nw > 0 {
            cache[key] = weights
            cachedBytes += nw
        }
        if kind == 1 { q8 += 1 } else { bf16 += 1 }
        if (kind == 1 && q8 == 1) || (kind == 2 && bf16 == 1) {
            log("Metal completed \(kind == 1 ? "Q8_0" : "BF16") rows=\(h[2]) tokens=\(h[3]) on \(metal.name)")
        }
        return result
    }

    func serve(_ fd: Int32) {
        let start = metal.gpuSeconds
        defer {
            let micros = Int((metal.gpuSeconds - start) * 1_000_000)
            log("Metal completed Q8_0=\(q8) BF16=\(bf16) cache_hits=\(hits) cache_bytes=\(cachedBytes) gpu_us=\(micros)")
        }
        // Keep idle chat sessions alive. Bound stalls once a frame has begun.
        var timeout = timeval(tv_sec: 45, tv_usec: 0)
        for option in [SO_RCVTIMEO, SO_SNDTIMEO] {
            guard setsockopt(fd, SOL_SOCKET, option, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0
            else { log("Cannot configure socket timeout"); return }
        }
        while true {
            var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            if poll(&p, 1, -1) < 0 {
                if errno == EINTR { continue }
                return
            }
            var byte: UInt8 = 0
            let n = recv(fd, &byte, 1, MSG_PEEK)
            if n < 0 && errno == EINTR { continue }
            if n <= 0 { return }
            do {
                let output = try autoreleasepool { try project(fd) }
                try reply(fd, status: 0, data: output)
            } catch {
                log("Stopping connection: \(error)")
                try? reply(fd, status: 1, data: Data(String(describing: error).utf8.prefix(1024)))
                return
            }
        }
    }
}

private func run(path: String) throws {
    guard (0...65536).contains(cacheMiB) else { throw ProtocolError("Invalid DS4_METAL_CACHE_MIB") }
    let metal = try MetalCompute()
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
    let name = Array(path.utf8) + [UInt8(0)]
    guard path.hasPrefix("/"), name.count <= MemoryLayout.size(ofValue: address.sun_path)
    else { throw ProtocolError("Expected a short absolute socket path") }
    withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: name) }
    let listener = socket(AF_UNIX, SOCK_STREAM, 0)
    guard listener >= 0 else { throw sysError("socket") }
    defer { close(listener) }
    _ = umask(0o177)
    signal(SIGPIPE, SIG_IGN)
    let bound = withUnsafePointer(to: &address) { ptr in
        ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.bind(listener, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    guard bound == 0 else { throw sysError("bind") }
    defer { unlink(path) }
    guard chmod(path, 0o600) == 0, listen(listener, 4) == 0 else { throw sysError("listen") }
    log("Ready on \(metal.name) (Metal, Q8_0, BF16 compensated FP32, cache limit \(cacheMiB) MiB)")
    while true {
        let fd = accept(listener, nil, nil)
        if fd == -1 && errno == EINTR { continue }
        guard fd >= 0 else { throw sysError("accept") }
        autoreleasepool { Context(metal).serve(fd) }
        close(fd)
    }
}

do {
    guard CommandLine.arguments.count == 2 else { throw ProtocolError("Usage: ds4-metal-host /absolute/socket") }
    try run(path: CommandLine.arguments[1])
} catch {
    log("Fatal: \(error)")
    exit(1)
}
