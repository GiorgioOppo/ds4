// From ds4-metal-bridge:
// swiftc -O -warnings-as-errors MetalCompute.swift tests/MetalReference/main.swift -o /tmp/metal-reference
import Foundation

extension MetalCompute {
    func project(kind: UInt32, rows: UInt32, tokens: UInt32, params: [UInt32],
                 weights: Data, inputs: Data, scales: Data) throws -> Data {
        try project(kind: kind, rows: rows, tokens: tokens, params: params,
                    weights: prepareWeights(weights), inputs: inputs, scales: scales)
    }
}

struct TestFailure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func bytes<T>(_ values: [T]) -> Data {
    values.withUnsafeBytes { Data($0) }
}

func runTests() throws {
    let gpu = try MetalCompute()
    var checked = 0, rejected = 0
    var worst: Float = 0

    // Same mixed absolute/relative tolerance as DwarfStar's test_opengl.c.
    func compare(_ label: String, _ result: Data, _ expected: [Float]) throws {
        guard result.count == expected.count * 4 else { throw TestFailure("\(label): bad output size") }
        try result.withUnsafeBytes { raw in
            for (i, ref) in expected.enumerated() {
                let got = raw.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
                let error = abs(got - ref) / (1 + abs(ref))
                guard error <= 5e-5 else { throw TestFailure("\(label)[\(i)]: CPU \(ref), Metal \(got)") }
                checked += 1
                worst = max(worst, error)
            }
        }
    }

    func bf16(width: Int, padded: Bool, tokens: Int = 1) throws {
        let rows = 37
        let x = (0..<(tokens * width)).map { Float(($0 * 43) % 251 - 125) / 131 }
        var w = (0..<(rows * width)).map { UInt16((Float(($0 * 37) % 509 - 254) / 8192).bitPattern >> 16) }
        if padded && !w.count.isMultiple(of: 2) { w.append(0x7fff) }
        let y = try gpu.project(kind: 2, rows: UInt32(rows), tokens: UInt32(tokens),
                                params: [UInt32(width), 0, 0, 0],
                                weights: bytes(w), inputs: bytes(x), scales: Data())
        var reference = [Float]()
        for token in 0..<tokens {
            for row in 0..<rows {
                var sum: Double = 0
                for i in 0..<width {
                    let weight = Float(bitPattern: UInt32(w[row * width + i]) << 16)
                    sum += Double(weight) * Double(x[token * width + i])
                }
                reference.append(Float(sum))
            }
        }
        try compare("BF16 width=\(width) tokens=\(tokens) padded=\(padded)", y, reference)
        if tokens >= 4 && width % 4 == 0 {
            // Both the last token and the last row can be partial tiles.
            // The prefill reduction order must match a decode dispatch.
            let tile = try gpu.prepareWeights(bytes(w))
            for t in [0, 1, tokens - 1] {
                let input = Array(x[(t * width)..<((t + 1) * width)])
                let single = try gpu.project(kind: 2, rows: UInt32(rows), tokens: 1,
                                             params: [UInt32(width), 0, 0, 0],
                                             weights: tile, inputs: bytes(input), scales: Data())
                guard y[(t * rows * 4)..<((t + 1) * rows * 4)] == single else {
                    throw TestFailure("BF16 batch differs from decode at token \(t)")
                }
            }
        }
    }

    func q8(blocks: Int, rows: Int, tokens: Int, row0: Int, padded: Bool) throws {
        let groups = 3, rank = 23
        var w = [UInt8]()
        for b in 0..<(blocks * rows) {
            let d = Float16(Float(b % 17 - 8) / 4096).bitPattern
            w += [UInt8(truncatingIfNeeded: d), UInt8(d >> 8)]
            for j in 0..<32 { w.append(UInt8(truncatingIfNeeded: b * 37 + j * 19)) }
        }
        if padded && !w.count.isMultiple(of: 4) { w += [123, 32] }
        let count = tokens * groups * blocks
        let scales = (0..<count).map { Float(($0 * 19) % 39 - 11) / 3027 }
        let x = (0..<(count * 32)).map { Int8(truncatingIfNeeded: ($0 / 32) * 121 + ($0 % 32) * 53) }
        let y = try gpu.project(kind: 1, rows: UInt32(rows), tokens: UInt32(tokens),
                                params: [blocks, groups, rank, row0].map(UInt32.init),
                                weights: bytes(w), inputs: bytes(x), scales: bytes(scales))
        var reference = [Float]()
        for token in 0..<tokens {
            for row in 0..<rows {
                var sum: Float = 0
                for b in 0..<blocks {
                    let wb = row * blocks + b
                    let xb = (token * groups + (row0 + row) / rank) * blocks + b
                    var dot = 0
                    for j in 0..<32 { dot += Int(Int8(bitPattern: w[wb * 34 + 2 + j])) * Int(x[xb * 32 + j]) }
                    sum += (Float(wb % 17 - 8) / 4096 * scales[xb]) * Float(dot)
                }
                reference.append(sum)
            }
        }
        try compare("Q8 blocks=\(blocks) row0=\(row0)", y, reference)
    }

    for width in [1, 2, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 7168, 8191, 16384] {
        try bf16(width: width, padded: false)
        try bf16(width: width, padded: true)
    }
    try bf16(width: 65, padded: true, tokens: 3)
    try bf16(width: 132, padded: false, tokens: 4)
    try bf16(width: 2048, padded: false, tokens: 45)
    try bf16(width: 2049, padded: false, tokens: 17)
    try bf16(width: 2048, padded: false, tokens: 64)
    for blocks in [1, 3, 7, 63, 64, 65, 128, 224] {
        try q8(blocks: blocks, rows: 69, tokens: 5, row0: 0, padded: false)
        try q8(blocks: blocks, rows: 33, tokens: 16, row0: 12, padded: true)
    }
    // Naive FP32 loses the unit term during cancellation.
    let cancellation = try gpu.project(kind: 2, rows: 1, tokens: 2, params: [3, 0, 0, 0],
                                      weights: bytes([UInt16](repeating: 0x3f80, count: 3)),
                                      inputs: bytes([Float(1e12), 1, -1e12, 1e12, -1e12, -2]), scales: Data())
    try compare("BF16 cancellation", cancellation, [1, -2])
    // The aligned path must keep the residual of (129/128) * (2^24 - 2).
    let residual = try gpu.project(kind: 2, rows: 1, tokens: 2, params: [4, 0, 0, 0],
                                   weights: bytes([UInt16(0x3f81), 0x3f80, 0x3f80, 0x3f80]),
                                   inputs: bytes([Float(16777214), -16908286, 0, 0, 0, 1e12, 1, -1e12]),
                                   scales: Data())
    try compare("BF16 vector cancellation", residual, [-1 / 64, 1])
    let rows = [UInt16(0x3f81), 0x3f80, 0x3f80, 0x3f80]
    let pair = [Float(16777214), -16908286, 0, 0, 0, 1e12, 1, -1e12]
    let tiled = try gpu.project(kind: 2, rows: 3, tokens: 5, params: [4, 0, 0, 0],
                                weights: bytes(rows + rows + rows),
                                inputs: bytes(pair + pair + pair.prefix(4)), scales: Data())
    try compare("BF16 tile cancellation", tiled, (0..<15).map { $0 / 3 % 2 == 0 ? -1 / 64 : 1 })

    func reject(_ kind: UInt32, _ rows: UInt32, _ tokens: UInt32, _ params: [UInt32],
                _ w: Int = 34, _ x: Int = 32, _ s: Int = 4) throws {
        do {
            _ = try gpu.project(kind: kind, rows: rows, tokens: tokens, params: params,
                                weights: Data(count: w), inputs: Data(count: x), scales: Data(count: s))
        } catch { rejected += 1; return }
        throw TestFailure("Invalid request accepted: kind=\(kind) params=\(params) sizes=\(w),\(x),\(s)")
    }
    let valid: [UInt32] = [1, 1, 1, 0]
    try reject(1, 1, 1, [])
    try reject(1, 1, 1, valid, 33)
    try reject(1, 1, 1, valid, 35)
    try reject(1, 1, 1, valid, 34, 31)
    try reject(1, 1, 1, valid, 34, 32, 8)
    for args: [UInt32] in [[1, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0], [.max, .max, .max, .max]] {
        try reject(1, 1, 1, args)
    }
    try reject(1, .max, .max, valid)
    try reject(1, 65535, 16, [.max, .max, 1, .max])
    try reject(1, 1, 17, valid, 34, 17 * 32, 17 * 4)
    try reject(2, 65535, 1, [.max, 0, 0, 0])
    try reject(2, 1, 1, [1, 0, 0, 1], 2, 4, 0)
    try reject(2, 1, 1, [1, 0, 0, 0], 2, 4, 4)
    try reject(2, 1, 2, [1, 0, 0, 0], 2, 4, 0)
    try reject(2, 1, 65, [1, 0, 0, 0], 2, 65 * 4, 0)
    try reject(0, 1, 1, valid)
    print("\(gpu.name): \(checked) values verified, max scaled error \(worst), \(rejected) invalid requests rejected")
}

do {
    try runTests()
} catch {
    FileHandle.standardError.write(Data("Metal reference test failed: \(error)\n".utf8))
    exit(1)
}
